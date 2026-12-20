"""Prepare the additional m120h and m96h chronological validation folds.

Run with ``python -m recsys.up_prepare``.  The fold implementation and export
contract are shared with :mod:`recsys.validation` so feature_connection can
load these artifacts without special handling.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import duckdb

from . import validation

ROOT = validation.ROOT
HOUR_US = validation.HOUR_US
EXTRA_FOLDS = (
    validation.Fold("m144h", -144 * HOUR_US, "additional_train"),
    validation.Fold("m120h", -120 * HOUR_US, "additional_train"),
    validation.Fold("m96h", -96 * HOUR_US, "additional_train"),
)
MIN_FREE_BYTES = 15 * 1024**3


def workspace_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def peak_memory_bytes() -> int | None:
    """Best effort process peak RSS; None if the platform exposes no API."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
    try:
        import psutil  # type: ignore
        return int(psutil.Process().memory_info().peak_wset)
    except (ImportError, AttributeError, OSError):
        try:
            import resource
            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(value if os.name == "nt" else value * 1024)
        except (ImportError, AttributeError, OSError):
            return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "public_dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "v2" / "validation")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "up_prepare_resources.json")
    parser.add_argument("--sample-users", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--folds", nargs="+", choices=[f.name for f in EXTRA_FOLDS], default=[f.name for f in EXTRA_FOLDS],
                        help="Extra folds to build; defaults to m144h, m120h and m96h")
    parser.add_argument("--min-free-gb", type=float, default=15)
    args = parser.parse_args()
    if args.sample_users <= 0:
        parser.error("--sample-users must be positive")

    history = (args.data_dir / "history.parquet").resolve()
    source = {"bytes": history.stat().st_size, "mtime_ns": history.stat().st_mtime_ns}
    code_hash = hashlib.sha256(Path(validation.__file__).read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(args.output_dir)
    min_free = int(args.min_free_gb * 1024**3)
    if disk.free < min_free:
        raise OSError(f"Need {args.min_free_gb:g} GB free; found {disk.free / 1024**3:.2f} GB")
    before_bytes = workspace_size(ROOT)
    start = time.perf_counter()
    con = validation.connect(args.output_dir / "work.duckdb", "2500MB", 1)
    con.execute("SET temp_directory = ?", [str((args.output_dir / "spill").resolve())])
    con.execute(f"CREATE OR REPLACE VIEW history AS SELECT * FROM read_parquet({validation.sql_path(history)})")
    bounds = validation.rows(con, "SELECT min(event_time_offset_us) AS start_us, max(event_time_offset_us) AS last_us FROM history")[0]
    if bounds["last_us"] >= 0:
        raise ValueError("history must end before the dataset cutoff at offset 0")

    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "duckdb_version": duckdb.__version__, "folds": {}}
    for fold in (f for f in EXTRA_FOLDS if f.name in args.folds):
        if fold.cutoff_us - fold.anchor_window_us < bounds["start_us"]:
            raise ValueError(f"Anchor window is not covered for {fold.name}")
        if fold.cutoff_us + fold.horizon_us > 0:
            raise ValueError(f"Target window is not fully observed for {fold.name}")
        folder = args.output_dir / fold.name
        manifest_path = folder / "manifest.json"
        config = {"fold": asdict(fold), "sample_users": args.sample_users, "seed": args.seed,
                  "source": source, "code_sha256": code_hash, "catalog_mode": "observed_asof",
                  "history_end_us": 0}
        if args.resume and manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("status") == "complete":
                if any(previous.get(k) != v for k, v in config.items()):
                    raise ValueError(f"Changed configuration, code or input for {fold.name}")
                for filename, info in previous["files"].items():
                    if not (folder / filename).exists() or (folder / filename).stat().st_size != info["bytes"]:
                        raise ValueError(f"Missing or changed artifact: {folder / filename}")
                report["folds"][fold.name] = previous
                continue
        folder.mkdir(parents=True, exist_ok=True)
        manifest = {**config, "status": "building", "history_path": os.path.relpath(history, folder).replace("\\", "/")}
        validation.write_json(manifest_path, manifest)
        began = time.perf_counter()
        manifest.update(validation.build_fold(con, fold, args.sample_users, args.seed))
        manifest["files"] = validation.export_fold(con, folder)
        manifest["elapsed_seconds"] = round(time.perf_counter() - began, 3)
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        validation.write_json(manifest_path, manifest)
        report["folds"][fold.name] = manifest

    con.close()
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    after_bytes = workspace_size(ROOT)
    report["resources"] = {"elapsed_seconds": round(time.perf_counter() - start, 3),
                "process_peak_memory_bytes": peak_memory_bytes(), "workspace_bytes_before": before_bytes,
                "workspace_bytes_after": after_bytes, "workspace_disk_delta_bytes": after_bytes - before_bytes,
                "disk_free_bytes_before": disk.free, "disk_free_bytes_after": shutil.disk_usage(args.output_dir).free,
                "duckdb_memory_limit": "2500MB", "duckdb_threads": 1,
                "folds": {name: {"source": value["source"], "seed": value["seed"], "role": value["fold"]["role"]}
                          for name, value in report["folds"].items()}}
    validation.write_json(args.report, report)


if __name__ == "__main__":
    main()
