"""Build chronological folds using only pre-cutoff events for model inputs.

Run: python -m recsys.validation
The historical catalog is an observed-items proxy, not a reconstruction of activity.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import duckdb

ROOT = Path(__file__).resolve().parents[1]
HOUR_US = 3_600_000_000
DAY_US = 24 * HOUR_US


def sql_path(path: Path) -> str:
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def connect(path: str | Path = ":memory:", memory_limit: str = "1500MB", threads: int = 2):
    con = duckdb.connect(str(path))
    con.execute("SET memory_limit = ?", [memory_limit])
    con.execute("SET threads = ?", [threads])
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    return con


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff_us: int
    role: str
    anchor_window_us: int = 6 * HOUR_US
    horizon_us: int = DAY_US

    def __post_init__(self):
        if self.anchor_window_us <= 0 or self.horizon_us <= 0:
            raise ValueError("Windows must be positive")


DEFAULT_FOLDS = [
    Fold("m72h", -72 * HOUR_US, "development_train"),
    Fold("m48h", -48 * HOUR_US, "development_tune"),
    Fold("m24h", -24 * HOUR_US, "holdout"),
]


def rows(con, sql: str) -> list[dict]:
    cursor = con.execute(sql)
    names = [entry[0] for entry in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def build_fold(con, fold: Fold, sample_users: int = 12_000, seed: int = 42) -> dict:
    """Consume a `history` relation and create v_* tables. No current catalog is read.

    Inputs: v_catalog, v_requests[_sample], v_blocked_pairs, feature_history.
    Evaluation only: v_targets[_sample]. Every input is invariant to future events.
    """
    if sample_users <= 0:
        raise ValueError("sample_users must be positive")
    cutoff = int(fold.cutoff_us)
    start = cutoff - fold.anchor_window_us
    end = cutoff + fold.horizon_us
    timings = {}

    def run(name: str, sql: str):
        print(f"[{fold.name}] {name}", flush=True)
        began = perf_counter()
        con.execute(sql)
        timings[name] = round(perf_counter() - began, 3)

    # Exact event duplicates do not affect max/min aggregates used below.
    # DISTINCT remains part of the feature-history contract for later frequency features.
    run("feature_history", f"""
        CREATE OR REPLACE VIEW feature_history AS
        SELECT DISTINCT * FROM history WHERE event_time_offset_us < {cutoff}
    """)
    # Keep aggregate states numeric: arg_max over large structs can exceed the
    # engine memory limit even when spilling is enabled on this 100M-row history.
    run("item_times_asof", f"""
        CREATE OR REPLACE TABLE v_item_times AS
        SELECT item_id,
               min(event_time_offset_us) AS first_seen_offset_us,
               max(event_time_offset_us) AS last_seen_offset_us
        FROM history WHERE event_time_offset_us < {cutoff} GROUP BY item_id
    """)
    run("latest_item_events", f"""
        CREATE OR REPLACE TABLE v_latest_item_events AS
        SELECT h.item_id, h.microcat_id, h.region_id, h.location_id,
               t.first_seen_offset_us, t.last_seen_offset_us
        FROM history h JOIN v_item_times t
          ON h.item_id = t.item_id AND h.event_time_offset_us = t.last_seen_offset_us
        WHERE h.event_time_offset_us < {cutoff}
    """)
    run("item_metadata_asof", """
        CREATE OR REPLACE TABLE v_item_state AS
        SELECT item_id,
               struct_pack(microcat_id := microcat_id, region_id := region_id,
                           location_id := location_id) AS meta,
               first_seen_offset_us, last_seen_offset_us
        FROM v_latest_item_events
        QUALIFY row_number() OVER (
            PARTITION BY item_id ORDER BY (region_id IS NOT NULL) DESC,
                        microcat_id DESC, region_id DESC, location_id DESC
        ) = 1
    """)
    run("catalog", """
        CREATE OR REPLACE TABLE v_catalog AS
        SELECT item_id, meta.microcat_id AS microcat_id, meta.region_id AS region_id,
               meta.location_id AS location_id, first_seen_offset_us, last_seen_offset_us
        FROM v_item_state WHERE meta.region_id IS NOT NULL
    """)
    run("recent_views", f"""
        CREATE OR REPLACE TABLE v_recent_views AS
        SELECT user_id, item_id, max(event_time_offset_us) AS anchor_view_offset_us
        FROM history WHERE event_type = 'view'
          AND event_time_offset_us >= {start} AND event_time_offset_us < {cutoff}
        GROUP BY user_id, item_id
    """)
    run("requests", f"""
        CREATE OR REPLACE TABLE v_requests AS
        SELECT 'v_' || CAST({cutoff} AS VARCHAR) || '_' || CAST(user_id AS VARCHAR)
                    || '_' || CAST(item_id AS VARCHAR) AS request_id,
               user_id, item_id AS anchor_item_id, anchor_view_offset_us,
               microcat_id, region_id, location_id
        FROM v_recent_views JOIN v_catalog USING (item_id)
        QUALIFY row_number() OVER (
            PARTITION BY user_id, microcat_id, region_id
            ORDER BY anchor_view_offset_us DESC, item_id ASC
        ) = 1
    """)
    run("past_contacts", f"""
        CREATE OR REPLACE TABLE v_blocked_pairs AS
        SELECT user_id, item_id, min(event_time_offset_us) AS first_contact_offset_us
        FROM history WHERE event_type = 'first_text_message'
                          AND event_time_offset_us < {cutoff}
        GROUP BY user_id, item_id
    """)
    run("future_contacts_for_labels_only", f"""
        CREATE OR REPLACE TABLE v_future_contacts AS
        SELECT user_id, item_id, min(event_time_offset_us) AS first_contact_offset_us
        FROM history WHERE event_type = 'first_text_message'
            AND event_time_offset_us >= {cutoff} AND event_time_offset_us < {end}
        GROUP BY user_id, item_id
    """)
    run("targets", """
        CREATE OR REPLACE TABLE v_targets AS
        SELECT r.request_id, f.item_id, f.first_contact_offset_us
        FROM v_future_contacts f
        JOIN v_catalog c ON c.item_id = f.item_id
        JOIN v_requests r ON r.user_id = f.user_id
                         AND r.microcat_id = c.microcat_id AND r.region_id = c.region_id
        ANTI JOIN v_blocked_pairs b ON b.user_id = f.user_id AND b.item_id = f.item_id
        WHERE f.item_id <> r.anchor_item_id
    """)
    run("sample_users", f"""
        CREATE OR REPLACE TABLE v_sample_users AS
        SELECT DISTINCT user_id FROM v_requests
        ORDER BY md5(CAST(user_id AS VARCHAR) || ':{int(seed)}'), user_id
        LIMIT {int(sample_users)}
    """)
    run("sample_requests", """
        CREATE OR REPLACE TABLE v_requests_sample AS
        SELECT r.* FROM v_requests r SEMI JOIN v_sample_users u USING (user_id)
    """)
    run("sample_targets", """
        CREATE OR REPLACE TABLE v_targets_sample AS
        SELECT t.* FROM v_targets t SEMI JOIN v_requests_sample r USING (request_id)
    """)

    checks = rows(con, f"""
        SELECT
        (SELECT count(*) FROM v_catalog WHERE last_seen_offset_us >= {cutoff}
             OR first_seen_offset_us > last_seen_offset_us OR region_id IS NULL) AS invalid_catalog,
        (SELECT count(*) FROM v_requests WHERE anchor_view_offset_us < {start}
             OR anchor_view_offset_us >= {cutoff}) AS invalid_anchor_times,
        (SELECT count(*) - count(DISTINCT request_id) FROM v_requests) AS duplicate_requests,
        (SELECT count(*) - count(DISTINCT (user_id, microcat_id, region_id))
             FROM v_requests) AS duplicate_user_segments,
        (SELECT count(*) FROM v_blocked_pairs WHERE first_contact_offset_us >= {cutoff}) AS future_blocks,
        (SELECT count(*) FROM v_targets WHERE first_contact_offset_us < {cutoff}
             OR first_contact_offset_us >= {end}) AS invalid_target_times,
        (SELECT count(*) - count(DISTINCT (request_id, item_id)) FROM v_targets) AS duplicate_targets,
        (SELECT count(*) FROM v_targets t JOIN v_requests r USING (request_id)
             WHERE t.item_id = r.anchor_item_id) AS target_is_anchor,
        (SELECT count(*) FROM v_targets t JOIN v_requests r USING (request_id)
             JOIN v_blocked_pairs b ON b.user_id = r.user_id AND b.item_id = t.item_id) AS previously_contacted_targets,
        (SELECT count(*) FROM v_targets t JOIN v_requests r USING (request_id)
             LEFT JOIN v_catalog c ON c.item_id = t.item_id
             WHERE c.item_id IS NULL OR c.microcat_id IS DISTINCT FROM r.microcat_id
                                    OR c.region_id IS DISTINCT FROM r.region_id) AS ineligible_targets,
        (SELECT count(*) FROM v_requests r JOIN v_sample_users u USING (user_id)
             ANTI JOIN v_requests_sample s USING (request_id)) AS missing_sample_user_requests
    """)[0]
    if any(checks.values()):
        raise AssertionError(f"Fold integrity failed: {checks}")

    populations = {}
    for suffix in ("", "_sample"):
        populations[suffix.removeprefix("_") or "full"] = rows(con, f"""
            WITH counts AS (
                SELECT r.request_id, r.user_id, count(t.item_id) AS relevant_items
                FROM v_requests{suffix} r LEFT JOIN v_targets{suffix} t USING (request_id)
                GROUP BY r.request_id, r.user_id
            )
            SELECT count(*) AS requests, count(DISTINCT user_id) AS users,
                   count(*) FILTER (WHERE relevant_items > 0) AS positive_requests,
                   count(*) FILTER (WHERE relevant_items = 0) AS empty_target_requests,
                   coalesce(sum(relevant_items), 0)::BIGINT AS target_pairs,
                   coalesce(max(relevant_items), 0) AS max_targets_per_request,
                   coalesce(avg((relevant_items > 0)::INTEGER), 0) AS positive_request_fraction
            FROM counts
        """)[0]
    if not populations["full"]["requests"]:
        raise ValueError(f"No requests in {fold.name}; check the time range")
    stats = rows(con, f"""
        SELECT (SELECT count(*) FROM v_item_state) AS observed_items,
               (SELECT count(*) FROM v_catalog) AS catalog_items,
               (SELECT count(*) FROM v_blocked_pairs) AS blocked_user_item_pairs,
               (SELECT count(*) FROM v_future_contacts) AS future_contact_pairs,
               (SELECT count(*) FROM v_future_contacts f ANTI JOIN v_catalog c USING (item_id))
                   AS future_contact_pairs_outside_catalog,
               min(event_time_offset_us) AS feature_min_time_us,
               max(event_time_offset_us) AS feature_max_time_us,
               count(*) AS raw_feature_event_rows
        FROM history WHERE event_time_offset_us < {cutoff}
    """)[0]
    return {"populations": populations, "data": stats, "checks": checks, "timings_seconds": timings}


EXPORTS = {
    "catalog.parquet": "v_catalog",
    "requests.parquet": "v_requests",
    "requests_sample.parquet": "v_requests_sample",
    "blocked_pairs.parquet": "v_blocked_pairs",
    "targets.parquet": "v_targets",
    "targets_sample.parquet": "v_targets_sample",
}


def export_fold(con, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    exported = {}
    for filename, table in EXPORTS.items():
        destination = folder / filename
        temporary = folder / (filename + ".tmp")
        con.execute(f"COPY {table} TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)")
        temporary.replace(destination)
        exported[filename] = {"bytes": destination.stat().st_size}
    return exported


def feature_connection(folder: Path, sample: bool = False, memory_limit: str = "1500MB"):
    """Load only safe model inputs. Targets are intentionally not registered here."""
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Incomplete validation fold")
    history = (folder / manifest["history_path"]).resolve()
    fingerprint = manifest["source"]
    if history.stat().st_size != fingerprint["bytes"] or history.stat().st_mtime_ns != fingerprint["mtime_ns"]:
        raise ValueError("Source history changed after this fold was built")
    con = connect(memory_limit=memory_limit)
    cutoff = int(manifest["fold"]["cutoff_us"])
    con.execute(f"""CREATE VIEW feature_history AS SELECT DISTINCT * FROM read_parquet({sql_path(history)})
                    WHERE event_time_offset_us < {cutoff}""")
    for view, filename in (("catalog", "catalog.parquet"), ("blocked_pairs", "blocked_pairs.parquet"),
                           ("requests", "requests_sample.parquet" if sample else "requests.parquet")):
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet({sql_path(folder / filename)})")
    return con


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "public_dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "validation")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "validation.json")
    parser.add_argument("--folds", nargs="+", choices=[f.name for f in DEFAULT_FOLDS], default=None)
    parser.add_argument("--sample-users", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--memory-limit", default="1500MB")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--history-end-us", type=int, default=0,
                        help="Known exclusive end of the observation window; default is dataset cutoff 0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    history = (args.data_dir / "history.parquet").resolve()
    source = {"bytes": history.stat().st_size, "mtime_ns": history.stat().st_mtime_ns}
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    con = connect(args.output_dir / "work.duckdb", args.memory_limit, args.threads)
    con.execute("SET temp_directory = ?", [str((args.output_dir / "spill").resolve())])
    con.execute(f"CREATE OR REPLACE VIEW history AS SELECT * FROM read_parquet({sql_path(history)})")
    bounds = rows(con, "SELECT min(event_time_offset_us) AS start_us, max(event_time_offset_us) AS last_us FROM history")[0]
    if bounds["last_us"] >= args.history_end_us:
        raise ValueError("history-end-us must be beyond the last event")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "catalog_mode": "observed_asof", "duckdb_version": duckdb.__version__, "folds": {}}
    for fold in DEFAULT_FOLDS:
        if args.folds and fold.name not in args.folds:
            continue
        if fold.cutoff_us - fold.anchor_window_us < bounds["start_us"]:
            raise ValueError(f"Anchor window is not covered for {fold.name}")
        if fold.cutoff_us + fold.horizon_us > args.history_end_us:
            raise ValueError(f"Target window is not fully observed for {fold.name}")
        folder = args.output_dir / fold.name
        manifest_path = folder / "manifest.json"
        config = {"fold": asdict(fold), "sample_users": args.sample_users, "seed": args.seed,
                  "source": source, "code_sha256": code_hash, "catalog_mode": "observed_asof",
                  "history_end_us": args.history_end_us}
        if args.resume and manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous.get("status") == "complete":
                if any(previous.get(k) != v for k, v in config.items()):
                    raise ValueError(f"Changed configuration, code or input for {fold.name}; rebuild without --resume")
                for filename, info in previous["files"].items():
                    if not (folder / filename).exists() or (folder / filename).stat().st_size != info["bytes"]:
                        raise ValueError(f"Missing or changed artifact: {folder / filename}")
                print(f"[{fold.name}] reused completed fold", flush=True)
                report["folds"][fold.name] = previous
                write_json(args.report, report)
                continue
        manifest = {**config, "status": "building",
                    "history_path": os.path.relpath(history, folder).replace("\\", "/")}
        write_json(manifest_path, manifest)
        began = perf_counter()
        summary = build_fold(con, fold, args.sample_users, args.seed)
        manifest.update(summary)
        manifest["files"] = export_fold(con, folder)
        manifest["elapsed_seconds"] = round(perf_counter() - began, 3)
        manifest["status"] = "complete"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        report["folds"][fold.name] = manifest
        write_json(args.report, report)
        print(json.dumps({"fold": fold.name, **summary["populations"]}), flush=True)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(args.report, report)
    con.close()


if __name__ == "__main__":
    main()
