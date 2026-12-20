"""Freeze the original V1 model, outputs, reports and source files."""

import hashlib
import shutil
from pathlib import Path

from recsys.validation import ROOT, write_json


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot():
    destination = ROOT / "artifacts" / "v2" / "v1"
    files = [
        "answer.csv", "answer_extra.csv", "requirements.txt", "README.md",
        "PLAN.md", "task.md", "artifacts/ranking/final.cbm",
        "artifacts/ranking/holdout.cbm", "artifacts/ranking/selection.json",
        "reports/ranking.json", "reports/ranking.md",
        "reports/ranking_target_breakdown.json", "reports/validation.json",
        "reports/full_candidates.json", "reports/favorite_trial.json",
        "docs/production.md",
    ]
    sources = [ROOT / file for file in files]
    sources += sorted(p for p in (ROOT / "recsys").glob("*.py")
                      if not p.name.startswith("up_"))
    sources += sorted(p for p in (ROOT / "tests").glob("*.py")
                      if not p.name.startswith("test_up_"))
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, info in manifest["files"].items():
            saved = destination / name
            if digest(saved) != info["sha256"] or saved.stat().st_size != info["bytes"]:
                raise ValueError(f"V1 snapshot damaged: {saved}")
        return manifest
    manifest = {"version": "V1", "files": {}}
    for source in sources:
        relative = source.relative_to(ROOT)
        saved = destination / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        if not saved.exists():
            shutil.copy2(source, saved)
        checksum = digest(source)
        if digest(saved) != checksum:
            raise ValueError(f"V1 snapshot differs from source: {saved}")
        manifest["files"][relative.as_posix()] = {
            "sha256": checksum, "bytes": saved.stat().st_size,
        }
    write_json(manifest_path, manifest)
    return manifest


if __name__ == "__main__":
    result = snapshot()
    print(f"Verified V1 files: {len(result['files'])}")
