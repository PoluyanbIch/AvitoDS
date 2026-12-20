"""Build the compact feature source set consumed by the v2 candidate pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import popularity
from .baseline import bind_submission_requests, ensure_stats, view, fingerprint
from .candidate_graph import BUCKETS, USER_ITEM_CAP, WINDOW_DAYS, build_recent, export
from .validation import ROOT, connect, sql_path, write_json

FOLDS = ("m144h", "m120h", "m96h", "m72h", "m48h", "m24h", "submission")


def build_sources(fold: str, positive_only: bool = False,
                  validation_root: Path | None = None, resume: bool = True,
                  main_only: bool = False) -> Path:
    """Export graph-compatible requests, popularity pools, capped recents and personal parts.

    Historical folds use full request sets for stats/segment restriction; with
    ``positive_only`` only complete positive query groups are exported.
    """
    if fold not in FOLDS:
        raise ValueError(f"fold must be one of {FOLDS}")
    if fold == "submission" and positive_only:
        raise ValueError("positive_only is only valid for historical folds")
    if main_only and fold!="submission":
        raise ValueError("main_only requires submission")
    folder = ROOT / "artifacts" / "v2" / "sources" / ("submission_main" if main_only else fold)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path=folder/"metadata.json"
    if resume and meta_path.exists():
        old=json.loads(meta_path.read_text(encoding="utf-8"))
        required=[folder/"requests.parquet",folder/"pop200.parquet",folder/"popularity.parquet",folder/"recent.parquet",
                  *[folder/"personal"/f"part-{b:02d}.parquet" for b in range(BUCKETS)]]
        if old.get("positive_only")==positive_only and old.get("main_only",False)==main_only and all(p.exists() for p in required):
            return folder
    data = ROOT / "public_dataset"
    con = connect(folder / "work.duckdb", "2500MB", 1)
    con.execute("SET temp_directory = ?",[str(folder/"spill")])
    try:
        if fold == "submission":
            history = data / "history.parquet"
            cutoff = 0
            view(con, "history", history)
            view(con, "catalog", data / "catalog.parquet")
            bind_submission_requests(con, "requests_extra.parquet")
            con.execute("""CREATE OR REPLACE TABLE b_submission_blocks AS
                SELECT user_id,item_id,min(event_time_offset_us) AS first_contact_offset_us
                FROM history WHERE event_type='first_text_message' AND event_time_offset_us<0
                GROUP BY user_id,item_id""")
            con.execute("CREATE OR REPLACE VIEW blocked_pairs AS SELECT * FROM b_submission_blocks")
            positive_ids = None
        else:
            base = validation_root or ROOT / "artifacts" / "validation"
            fold_dir = base / fold
            if not (fold_dir / "manifest.json").exists() and validation_root is None:
                fold_dir = ROOT / "artifacts" / "v2" / "validation" / fold
            manifest = json.loads((fold_dir / "manifest.json").read_text(encoding="utf-8"))
            history = (fold_dir / manifest["history_path"]).resolve()
            cutoff = int(manifest["fold"]["cutoff_us"])
            view(con, "history", history)
            view(con, "catalog", fold_dir / "catalog.parquet")
            view(con, "requests", fold_dir / "requests.parquet")
            view(con, "blocked_pairs", fold_dir / "blocked_pairs.parquet")
            positive_ids = None
            if positive_only:
                targets = fold_dir / "targets.parquet"
                con.execute(f"CREATE OR REPLACE TEMP VIEW positive_ids AS SELECT DISTINCT request_id FROM read_parquet({sql_path(targets)})")
                positive_ids = "positive_ids"

        # Statistics and popularity pools are restricted using every request in
        # the fold, matching the candidate graph's segment pool construction.
        ensure_stats(con, fold, history, cutoff, resume=resume)
        popularity.prepare_ranking(con, k=200)
        popularity.build_pool(con, "favorite_1d")
        export(con, "b_pool", folder / "pop200.parquet")
        export(con, "b_pool", folder / "popularity.parquet")

        con.execute(f"""CREATE OR REPLACE TABLE us_requests AS
            SELECT *, (hash(anchor_item_id)%{BUCKETS})::INTEGER AS bucket,
              row_number() OVER(ORDER BY hash(anchor_item_id)%{BUCKETS},request_id)::INTEGER AS query_index
            FROM requests""")
        if main_only:
            con.execute(f"""CREATE OR REPLACE TABLE us_requests_export AS SELECT q.* FROM us_requests q
                SEMI JOIN read_parquet({sql_path(data/'requests.parquet')}) r USING(request_id)""")
            export(con,"us_requests_export",folder/"requests.parquet")
        elif positive_ids:
            con.execute("CREATE OR REPLACE TABLE us_requests_export AS SELECT q.* FROM us_requests q SEMI JOIN positive_ids USING(request_id)")
            export(con, "us_requests_export", folder / "requests.parquet")
        else:
            export(con, "us_requests", folder / "requests.parquet")

        recent_path = folder / "recent.parquet"
        # Reuse an existing full capped source when present; never duplicate its
        # large data payload when a workspace hard link is supported.
        existing = [ROOT/"artifacts"/"candidates"/(fold+"_full" if fold in ("m72h","m48h") else fold)/"recent.parquet"]
        reusable = next((p for p in existing if p.exists()), None)
        if reusable and not recent_path.exists():
            try:
                os.link(reusable, recent_path)
            except OSError:
                reusable = None
        if not recent_path.exists() or (not resume and reusable is None):
            build_recent(con, cutoff, cap=USER_ITEM_CAP)
            export(con, "cg_recent", recent_path)
        view(con, "us_recent", recent_path)
        query_table="us_requests_export" if positive_only or main_only else "us_requests"
        for bucket in range(BUCKETS):
            con.execute(f"""CREATE OR REPLACE TABLE us_personal AS
                SELECT r.query_index,i.item_id,i.recent_rank,i.last_time_us,i.is_view,i.is_favorite
                FROM {query_table} r JOIN us_recent i USING(user_id,microcat_id,region_id)
                WHERE r.bucket={bucket} AND i.item_id<>r.anchor_item_id""")
            export(con, "us_personal", folder / "personal" / f"part-{bucket:02d}.parquet")
        write_json(folder / "metadata.json", {
            "fold": fold, "cutoff_us": cutoff, "positive_only": positive_only,"main_only":main_only,
            "request_count": con.execute(f"SELECT count(*) FROM {query_table}").fetchone()[0],
            "bucket_count": BUCKETS, "recent_cap": USER_ITEM_CAP, "recent_window_days": WINDOW_DAYS,
            "recent_reused_from": str(reusable) if reusable else None,
            "popularity_k": 200,
        })
    finally:
        con.close()
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=FOLDS)
    parser.add_argument("--positive-only", action="store_true")
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    print(build_sources(args.fold, args.positive_only, args.validation_root, not args.no_resume))


if __name__ == "__main__":
    main()
