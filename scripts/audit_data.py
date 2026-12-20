r"""Reproducible, disk-backed audit of all supplied recommendation data.

Run from the repository root: .venv\Scripts\python.exe scripts\audit_data.py
The JSON is checkpointed after each query; SQL and timings are included.
No input files are changed. All counts are exact (no sampled estimates).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DAY_US = 86_400_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-limit", default="1500MB")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse completed checks and their cached tables")
    args = parser.parse_args()
    reports = ROOT / "reports"
    scratch = ROOT / "artifacts" / "audit"
    reports.mkdir(exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    output = reports / "audit.json"
    con = duckdb.connect(str(scratch / "audit.duckdb"))
    con.execute("SET memory_limit = ?", [args.memory_limit])
    con.execute("SET threads = ?", [args.threads])
    con.execute("SET temp_directory = ?", [str(scratch / "spill")])
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "duckdb_version": duckdb.__version__,
        "memory_limit": args.memory_limit,
        "threads": args.threads,
        "files": {},
        "checks": {},
    }
    if args.resume:
        result = json.loads(output.read_text(encoding="utf-8"))
        created_at = datetime.fromisoformat(result["created_at_utc"]).timestamp()
        for name, info in result["files"].items():
            path = ROOT / "public_dataset" / f"{name}.parquet"
            if path.stat().st_size != info["bytes"] or path.stat().st_mtime > created_at:
                raise ValueError(f"Input changed since the audit started: {path}")
        result.pop("completed_at_utc", None)
        result.setdefault("resumed_at_utc", []).append(datetime.now(timezone.utc).isoformat())

    def save() -> None:
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(output)

    def check(name: str, sql: str) -> list[dict]:
        if args.resume and name in result["checks"]:
            previous = result["checks"][name]
            if previous["sql"] != sql:
                raise ValueError(f"SQL changed for completed check {name}; run a fresh audit")
            print(f"CACHED {name}", flush=True)
            return previous["rows"]
        print(f"START {name}", flush=True)
        start = perf_counter()
        cursor = con.execute(sql)
        columns = [column[0] for column in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        elapsed = round(perf_counter() - start, 3)
        result["checks"][name] = {"seconds": elapsed, "sql": sql, "rows": rows}
        save()
        preview = json.dumps(rows, ensure_ascii=True)
        print(f"DONE {name} ({elapsed}s): {preview[:2500]}", flush=True)
        return rows

    for name in ("catalog", "history", "requests", "requests_extra"):
        path = ROOT / "public_dataset" / f"{name}.parquet"
        escaped = path.as_posix().replace("'", "''")
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{escaped}')")
        schema = con.execute(f"DESCRIBE {name}").fetchall()
        metadata = con.execute(
            "SELECT num_rows, num_row_groups FROM parquet_file_metadata(?)", [str(path)]
        ).fetchone()
        result["files"][name] = {
            "bytes": path.stat().st_size, "rows": metadata[0], "row_groups": metadata[1],
            "schema": [{"name": row[0], "type": row[1]} for row in schema],
        }
        expressions = ", ".join(
            f'count(*) FILTER (WHERE "{row[0]}" IS NULL) AS "{row[0]}_nulls"' for row in schema
        )
        check(f"{name}_nulls", f"SELECT count(*) AS rows, {expressions} FROM {name}")

    check("catalog_keys", """
        SELECT count(*) AS rows, count(DISTINCT item_id) AS unique_items,
               count(DISTINCT microcat_id) AS microcats,
               count(DISTINCT region_id) AS regions,
               count(DISTINCT location_id) AS locations,
               min(item_id) AS min_item_id, max(item_id) AS max_item_id
        FROM catalog
    """)
    check("history_events", """
        SELECT event_type, count(*) AS events,
               min(event_time_offset_us) AS min_time_us,
               max(event_time_offset_us) AS max_time_us
        FROM history GROUP BY event_type ORDER BY events DESC
    """)
    check("history_daily", f"""
        SELECT floor(event_time_offset_us / {DAY_US})::INTEGER AS day_offset,
               event_type, count(*) AS events
        FROM history GROUP BY ALL ORDER BY day_offset, event_type
    """)
    check("history_entities", """
        SELECT count(DISTINCT user_id) AS users, count(DISTINCT item_id) AS items
        FROM history
    """)
    for name in ("requests", "requests_extra"):
        check(f"{name}_keys", f"""
            SELECT count(*) AS rows, count(DISTINCT request_id) AS unique_request_ids,
                   count(DISTINCT user_id) AS users,
                   count(DISTINCT anchor_item_id) AS anchor_items,
                   min(anchor_view_offset_us) AS min_time_us,
                   max(anchor_view_offset_us) AS max_time_us,
                   quantile_disc(anchor_view_offset_us, [0.1, 0.5, 0.9]) AS time_quantiles_us
            FROM {name}
        """)
    check("requests_subset", """
        SELECT count(*) AS missing_or_different_rows FROM (
            SELECT * FROM requests EXCEPT SELECT * FROM requests_extra
        )
    """)
    check("extra_hourly", """
        SELECT floor(anchor_view_offset_us / 3600000000)::INTEGER AS hour_offset,
               count(*) AS requests
        FROM requests_extra GROUP BY ALL ORDER BY hour_offset
    """)

    check("prepare_anchor_metadata", """
        CREATE OR REPLACE TABLE audit_anchors AS
        SELECT r.*, c.item_id AS catalog_item_id, c.microcat_id, c.region_id, c.location_id
        FROM requests_extra r LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
    """)
    check("anchor_catalog_coverage", """
        SELECT count(*) AS requests,
               count(*) FILTER (WHERE catalog_item_id IS NULL) AS missing_anchors,
               count(DISTINCT (microcat_id, region_id)) AS requested_segments
        FROM audit_anchors
    """)
    check("prepare_segments", """
        CREATE OR REPLACE TABLE audit_segments AS
        SELECT microcat_id, region_id, count(*) AS items
        FROM catalog GROUP BY ALL
    """)
    check("catalog_segments", """
        SELECT count(*) AS segments, min(items) AS min_items, max(items) AS max_items,
               quantile_disc(items, [0.01, 0.1, 0.5, 0.9, 0.99]) AS item_quantiles,
               count(*) FILTER (WHERE items < 11) AS segments_under_11,
               count(*) FILTER (WHERE items < 101) AS segments_under_101
        FROM audit_segments
    """)
    check("request_capacity_before_contact_filter", """
        SELECT count(*) AS requests,
               min(s.items - 1) AS min_candidates,
               quantile_disc(s.items - 1, [0.01, 0.1, 0.5, 0.9, 0.99]) AS candidate_quantiles,
               count(*) FILTER (WHERE s.items - 1 < 10) AS fewer_than_10,
               count(*) FILTER (WHERE s.items - 1 < 100) AS fewer_than_100
        FROM audit_anchors a JOIN audit_segments s USING (microcat_id, region_id)
    """)
    check("history_catalog_consistency", """
        SELECT count(*) AS events,
               count(*) FILTER (WHERE c.item_id IS NULL) AS events_without_catalog_item,
               count(*) FILTER (WHERE c.item_id IS NOT NULL AND
                   h.microcat_id IS DISTINCT FROM c.microcat_id) AS microcat_mismatches,
               count(*) FILTER (WHERE c.item_id IS NOT NULL AND
                   h.region_id IS DISTINCT FROM c.region_id) AS region_mismatches,
               count(*) FILTER (WHERE c.item_id IS NOT NULL AND
                   h.location_id IS DISTINCT FROM c.location_id) AS location_mismatches
        FROM history h LEFT JOIN catalog c USING (item_id)
    """)
    check("prepare_request_user_history", """
        CREATE OR REPLACE TABLE audit_user_history AS
        SELECT h.* FROM history h SEMI JOIN (
            SELECT DISTINCT user_id FROM requests_extra
        ) r USING (user_id)
    """)
    check("request_user_coverage", """
        SELECT count(*) AS request_users,
               count(*) FILTER (WHERE h.user_id IS NULL) AS users_without_history
        FROM (SELECT DISTINCT user_id FROM requests_extra) r
        LEFT JOIN (SELECT DISTINCT user_id FROM audit_user_history) h USING (user_id)
    """)
    check("anchor_event_match", """
        SELECT count(DISTINCT r.request_id) AS matching_requests
        FROM audit_user_history h JOIN requests_extra r
        ON h.user_id = r.user_id AND h.item_id = r.anchor_item_id
           AND h.event_time_offset_us = r.anchor_view_offset_us AND h.event_type = 'view'
        WHERE h.event_time_offset_us >= (SELECT min(anchor_view_offset_us) FROM requests_extra)
    """)
    check("request_history_order", """
        WITH last_views AS (
            SELECT user_id, max(event_time_offset_us) AS last_view_us
            FROM audit_user_history WHERE event_type = 'view'
                AND event_time_offset_us >= (SELECT min(anchor_view_offset_us) FROM requests_extra)
            GROUP BY user_id
        )
        SELECT count(*) AS requests,
               count(*) FILTER (WHERE r.anchor_view_offset_us = h.last_view_us) AS anchors_at_last_view,
               count(*) FILTER (WHERE r.anchor_view_offset_us < h.last_view_us) AS anchors_before_last_view
        FROM requests_extra r JOIN last_views h USING (user_id)
    """)
    check("prepare_contacts", """
        CREATE OR REPLACE TABLE audit_contacts AS
        SELECT user_id, item_id, min(event_time_offset_us) AS first_time_us,
               count(*) AS events
        FROM history WHERE event_type = 'first_text_message' GROUP BY user_id, item_id
    """)
    check("contact_repeats", """
        SELECT count(*) AS unique_user_item_pairs, sum(events) AS contact_events,
               sum(events - 1) AS repeated_contact_events, max(events) AS max_events_per_pair
        FROM audit_contacts
    """)
    check("request_anchor_already_contacted", """
        SELECT count(*) AS requests_with_contacted_anchor,
               count(*) FILTER (WHERE c.first_time_us <= r.anchor_view_offset_us) AS by_anchor_time,
               count(*) FILTER (WHERE c.first_time_us > r.anchor_view_offset_us) AS after_anchor_time
        FROM requests_extra r JOIN audit_contacts c
        ON r.user_id = c.user_id AND r.anchor_item_id = c.item_id
    """)
    check("request_capacity_after_contact_filter", """
        WITH contact_counts AS (
            SELECT h.user_id, c.microcat_id, c.region_id, count(*) AS contacts
            FROM audit_contacts h JOIN catalog c USING (item_id)
            GROUP BY h.user_id, c.microcat_id, c.region_id
        ), capacity AS (
            SELECT a.request_id,
                   s.items - 1 - coalesce(cc.contacts, 0)
                   + CASE WHEN ac.item_id IS NOT NULL THEN 1 ELSE 0 END AS candidates
            FROM audit_anchors a JOIN audit_segments s USING (microcat_id, region_id)
            LEFT JOIN contact_counts cc USING (user_id, microcat_id, region_id)
            LEFT JOIN audit_contacts ac ON ac.user_id = a.user_id AND ac.item_id = a.anchor_item_id
        )
        SELECT count(*) AS requests, min(candidates) AS min_candidates,
               quantile_disc(candidates, [0.01, 0.1, 0.5, 0.9, 0.99]) AS candidate_quantiles,
               count(*) FILTER (WHERE candidates < 10) AS fewer_than_10,
               count(*) FILTER (WHERE candidates < 100) AS fewer_than_100
        FROM capacity
    """)
    check("history_exact_duplicates", """
        SELECT count(*) AS duplicated_groups, coalesce(sum(n - 1), 0) AS extra_duplicate_rows,
               coalesce(max(n), 1) AS max_copies
        FROM (
            SELECT user_id, item_id, event_type, event_time_offset_us,
                   microcat_id, location_id, region_id, count(*) AS n
            FROM history GROUP BY ALL HAVING count(*) > 1
        )
    """)
    result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    con.close()
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
