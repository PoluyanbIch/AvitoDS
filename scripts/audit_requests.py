"""Inspect how requests relate to history; run after audit_data.py."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import duckdb

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--resume", action="store_true", help="Reuse completed checks on unchanged inputs")
args = parser.parse_args()
con = duckdb.connect(str(ROOT / "artifacts" / "audit" / "audit.duckdb"))
con.execute("SET memory_limit = '1500MB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")
con.execute("SET enable_progress_bar = false")
con.execute("SET temp_directory = ?", [str(ROOT / "artifacts" / "audit" / "spill")])
checks = {
    "anchor_missing_regions": """
        SELECT count(*) FILTER (WHERE region_id IS NULL) AS requests_without_region,
               count(DISTINCT (user_id, anchor_item_id)) AS unique_user_anchor_pairs,
               count(DISTINCT (user_id, microcat_id, region_id)) AS unique_user_segments
        FROM audit_anchors
    """,
    "missing_region_locations": """
        WITH missing_locations AS (
            SELECT DISTINCT location_id FROM catalog WHERE region_id IS NULL
        )
        SELECT c.location_id, count(*) AS items,
               count(*) FILTER (WHERE c.region_id IS NULL) AS missing_regions,
               count(DISTINCT c.region_id) AS known_region_variants
        FROM catalog c SEMI JOIN missing_locations m USING (location_id)
        GROUP BY c.location_id ORDER BY items DESC
    """,
    "request_anchor_latest_view": """
        WITH last_views AS (
            SELECT user_id, item_id, max(event_time_offset_us) AS last_view_us
            FROM audit_user_history WHERE event_type = 'view'
                AND event_time_offset_us >= (SELECT min(anchor_view_offset_us) FROM requests_extra)
            GROUP BY user_id, item_id
        )
        SELECT count(*) AS requests,
               count(*) FILTER (WHERE r.anchor_view_offset_us = h.last_view_us) AS latest_for_user_item,
               count(*) FILTER (WHERE r.anchor_view_offset_us < h.last_view_us) AS older_than_latest
        FROM requests_extra r JOIN last_views h ON r.user_id = h.user_id AND r.anchor_item_id = h.item_id
    """,
    "anchor_event_metadata": """
        SELECT count(*) AS matching_event_rows,
               count(*) FILTER (WHERE h.microcat_id IS DISTINCT FROM a.microcat_id) AS microcat_mismatches,
               count(*) FILTER (WHERE h.region_id IS DISTINCT FROM a.region_id) AS region_mismatches,
               count(*) FILTER (WHERE h.location_id IS DISTINCT FROM a.location_id) AS location_mismatches
        FROM audit_anchors a JOIN audit_user_history h
        ON h.user_id = a.user_id AND h.item_id = a.anchor_item_id
           AND h.event_time_offset_us = a.anchor_view_offset_us AND h.event_type = 'view'
        WHERE h.event_time_offset_us >= (SELECT min(anchor_view_offset_us) FROM requests_extra)
    """,
    "request_counts_per_user": """
        SELECT count(*) AS users, min(n) AS min_requests, max(n) AS max_requests,
               quantile_disc(n, [0.1, 0.5, 0.9, 0.99]) AS request_quantiles
        FROM (SELECT user_id, count(*) AS n FROM requests_extra GROUP BY user_id)
    """,
    "repeated_contacts_detail": """
        SELECT h.user_id, h.item_id, count(*) AS events,
               count(DISTINCT h.event_time_offset_us) AS unique_times,
               min(h.event_time_offset_us) AS first_time_us,
               max(h.event_time_offset_us) AS last_time_us
        FROM history h SEMI JOIN (
            SELECT user_id, item_id FROM audit_contacts WHERE events > 1
        ) c USING (user_id, item_id)
        WHERE h.event_type = 'first_text_message'
        GROUP BY h.user_id, h.item_id ORDER BY events DESC LIMIT 10
    """,
    "user_activity_distribution": """
        SELECT count(*) AS users, min(n) AS min_events, max(n) AS max_events,
               quantile_disc(n, [0.1, 0.5, 0.9, 0.99, 0.999]) AS event_quantiles
        FROM (SELECT user_id, count(*) AS n FROM history GROUP BY user_id)
    """,
    "main_sample_by_user": """
        SELECT count(*) AS extra_requests_for_main_users,
               count(*) FILTER (WHERE r.request_id IS NULL) AS absent_from_main
        FROM requests_extra e
        SEMI JOIN (SELECT DISTINCT user_id FROM requests) u ON e.user_id = u.user_id
        LEFT JOIN requests r USING (request_id)
    """,
    "prepare_recent_views": """
        CREATE OR REPLACE TABLE audit_recent_views AS
        SELECT user_id, item_id, max(event_time_offset_us) AS last_view_us, count(*) AS views
        FROM history WHERE event_type = 'view' AND event_time_offset_us >= -21600000000
        GROUP BY user_id, item_id
    """,
    "recent_views_coverage": """
        SELECT count(*) AS recent_user_item_pairs, sum(v.views) AS views,
               count(DISTINCT v.user_id) AS recent_users,
               count(*) FILTER (WHERE c.item_id IS NULL) AS missing_catalog,
               count(*) FILTER (WHERE c.item_id IS NOT NULL AND c.region_id IS NULL) AS missing_region,
               count(*) FILTER (WHERE r.request_id IS NOT NULL) AS matching_requests,
               count(*) FILTER (WHERE r.request_id IS NULL AND c.item_id IS NOT NULL
                                     AND c.region_id IS NOT NULL) AS eligible_pairs_without_request
        FROM audit_recent_views v
        LEFT JOIN catalog c USING (item_id)
        LEFT JOIN requests_extra r ON r.user_id = v.user_id AND r.anchor_item_id = v.item_id
    """,
    "recent_unrequested_pairs": """
        SELECT count(*) AS pairs,
               count(*) FILTER (WHERE ac.item_id IS NOT NULL) AS already_contacted,
               count(*) FILTER (WHERE s.items <= 1) AS no_other_segment_items,
               count(*) FILTER (WHERE u.user_id IS NOT NULL) AS users_with_other_requests
        FROM audit_recent_views v JOIN catalog c USING (item_id)
        JOIN audit_segments s USING (microcat_id, region_id)
        LEFT JOIN requests_extra r ON r.user_id = v.user_id AND r.anchor_item_id = v.item_id
        LEFT JOIN audit_contacts ac ON ac.user_id = v.user_id AND ac.item_id = v.item_id
        LEFT JOIN (SELECT DISTINCT user_id FROM requests_extra) u ON u.user_id = v.user_id
        WHERE r.request_id IS NULL
    """,
    "request_selection_rule": """
        WITH eligible AS (
            SELECT v.*, c.microcat_id, c.region_id
            FROM audit_recent_views v JOIN catalog c USING (item_id)
            WHERE c.region_id IS NOT NULL
        ), last_by_segment AS (
            SELECT user_id, microcat_id, region_id, max(last_view_us) AS last_time_us
            FROM eligible GROUP BY user_id, microcat_id, region_id
        ), latest AS (
            SELECT e.user_id, e.microcat_id, e.region_id, s.last_time_us,
                   count(*) AS tied_anchor_items
            FROM eligible e JOIN last_by_segment s USING (user_id, microcat_id, region_id)
            WHERE e.last_view_us = s.last_time_us
            GROUP BY e.user_id, e.microcat_id, e.region_id, s.last_time_us
        )
        SELECT count(*) AS expected_segments,
               count(*) FILTER (WHERE a.request_id IS NULL) AS segments_without_request,
               count(*) FILTER (WHERE a.anchor_view_offset_us < l.last_time_us) AS earlier_anchor_times,
               count(*) FILTER (WHERE a.anchor_view_offset_us > l.last_time_us) AS later_anchor_times,
               count(*) FILTER (WHERE l.tied_anchor_items > 1) AS tied_latest_view_segments
        FROM latest l LEFT JOIN audit_anchors a USING (user_id, microcat_id, region_id)
    """,
    "anchor_tie_break": """
        WITH tied_items AS (
            SELECT a.request_id, a.anchor_item_id, min(v.item_id) AS min_item,
                   max(v.item_id) AS max_item, count(*) AS tied_items
            FROM audit_recent_views v JOIN catalog c USING (item_id)
            JOIN audit_anchors a ON a.user_id = v.user_id AND a.microcat_id = c.microcat_id
               AND a.region_id = c.region_id AND a.anchor_view_offset_us = v.last_view_us
            GROUP BY a.request_id, a.anchor_item_id HAVING count(*) > 1
        )
        SELECT count(*) AS tied_requests,
               count(*) FILTER (WHERE anchor_item_id = min_item) AS selected_min_item_id,
               count(*) FILTER (WHERE anchor_item_id = max_item) AS selected_max_item_id,
               max(tied_items) AS max_tied_items
        FROM tied_items
    """,
}
output = ROOT / "reports" / "request_audit.json"
results = json.loads(output.read_text(encoding="utf-8")) if args.resume else {}
if args.resume:
    audit = json.loads((ROOT / "reports" / "audit.json").read_text(encoding="utf-8"))
    started = datetime.fromisoformat(audit["created_at_utc"]).timestamp()
    for name, info in audit["files"].items():
        path = ROOT / "public_dataset" / f"{name}.parquet"
        if path.stat().st_size != info["bytes"] or path.stat().st_mtime > started:
            raise ValueError(f"Input changed since the audit started: {path}")
for name, sql in checks.items():
    if name in results:
        if results[name]["sql"] != sql:
            raise ValueError(f"SQL changed for completed check {name}; run a fresh audit")
        print(f"CACHED {name}", flush=True)
        continue
    print(f"START {name}", flush=True)
    start = perf_counter()
    cursor = con.execute(sql)
    columns = [column[0] for column in cursor.description]
    rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    seconds = round(perf_counter() - start, 3)
    results[name] = {"seconds": seconds, "sql": sql, "rows": rows}
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {name} ({seconds}s): {json.dumps(rows)[:3000]}", flush=True)
con.close()
