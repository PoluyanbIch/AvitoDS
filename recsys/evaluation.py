"""Validate a local prediction CSV and calculate NDCG@10 and Recall@100.

CSV schema: request_id,item_ids; one row per request, including empty lists.
Up to 100 IDs can be supplied for candidate-stage evaluation; submissions allow 10.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import log2
from pathlib import Path

from .validation import feature_connection, rows, sql_path, write_json


def load_predictions(con, path: Path, max_items: int = 100) -> None:
    if not 1 <= max_items <= 100:
        raise ValueError("max_items must be between 1 and 100")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if next(csv.reader(handle), None) != ["request_id", "item_ids"]:
            raise ValueError("Expected CSV header request_id,item_ids")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE prediction_requests AS
        SELECT request_id,
               CASE WHEN trim(coalesce(item_ids, '')) = '' THEN []::VARCHAR[]
                    ELSE regexp_split_to_array(trim(item_ids), '\\s+') END AS tokens
        FROM read_csv({sql_path(path)}, header=true, auto_detect=false, delim=',',
                      columns={{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}})
    """)
    checks = rows(con, f"""
        SELECT
        (SELECT count(*) FROM prediction_requests WHERE request_id IS NULL OR request_id = '') AS empty_request_ids,
        (SELECT count(*) - count(DISTINCT request_id) FROM prediction_requests) AS duplicate_request_ids,
        (SELECT count(*) FROM prediction_requests WHERE len(tokens) > {int(max_items)}) AS too_many_items,
        (SELECT count(*) FROM prediction_requests p ANTI JOIN requests r USING (request_id)) AS unknown_requests,
        (SELECT count(*) FROM requests r ANTI JOIN prediction_requests p USING (request_id)) AS missing_requests
    """)[0]
    if any(checks.values()):
        raise ValueError(f"Invalid prediction coverage: {checks}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE predictions AS
        SELECT request_id, token, try_cast(token AS INTEGER) AS item_id, rank
        FROM prediction_requests, UNNEST(tokens) WITH ORDINALITY AS t(token, rank)
    """)
    malformed = con.execute("""
        SELECT count(*) FROM predictions WHERE item_id IS NULL OR NOT regexp_full_match(token, '-?[0-9]+')
    """).fetchone()[0]
    if malformed:
        raise ValueError(f"Malformed item IDs: {malformed}")


def validate_recommendations(con) -> dict:
    """Check loaded predictions without needing future targets (also for submission)."""
    checks = rows(con, """
        SELECT
        (SELECT count(*) - count(DISTINCT (request_id, item_id)) FROM predictions) AS duplicate_items,
        (SELECT count(*) FROM predictions p JOIN requests r USING (request_id)
             WHERE p.item_id = r.anchor_item_id) AS anchor_items,
        (SELECT count(*) FROM predictions p LEFT JOIN catalog c USING (item_id)
             WHERE c.item_id IS NULL) AS outside_catalog,
        (SELECT count(*) FROM predictions p JOIN requests r USING (request_id)
             JOIN catalog c ON c.item_id = p.item_id
             WHERE c.microcat_id IS DISTINCT FROM r.microcat_id
                OR c.region_id IS DISTINCT FROM r.region_id) AS wrong_segments,
        (SELECT count(*) FROM predictions p JOIN requests r USING (request_id)
             JOIN blocked_pairs b ON b.user_id = r.user_id AND b.item_id = p.item_id) AS prior_contacts
    """)[0]
    if any(checks.values()):
        raise ValueError(f"Ineligible recommendations: {checks}")
    return checks


def evaluate_tables(con) -> dict:
    """Use requests, catalog, blocked_pairs, targets and loaded prediction tables."""
    checks = validate_recommendations(con)
    con.execute("CREATE OR REPLACE TEMP TABLE ideal_dcg (n INTEGER, value DOUBLE)")
    con.executemany("INSERT INTO ideal_dcg VALUES (?, ?)", [
        (n, sum(1 / log2(i + 1) for i in range(1, n + 1))) for n in range(11)
    ])
    con.execute("""
        CREATE OR REPLACE TEMP TABLE per_request_metrics AS
        WITH truth AS (
            SELECT request_id, count(*) AS relevant FROM targets GROUP BY request_id
        ), ranked AS (
            SELECT p.request_id, count(*) AS recommended,
                   sum(CASE WHEN p.rank <= 10 AND t.item_id IS NOT NULL
                            THEN 1.0 / log2(p.rank + 1) ELSE 0 END) AS dcg10,
                   count(*) FILTER (WHERE p.rank <= 100 AND t.item_id IS NOT NULL) AS hits100
            FROM predictions p LEFT JOIN targets t USING (request_id, item_id)
            GROUP BY p.request_id
        )
        SELECT r.request_id, coalesce(t.relevant, 0) AS relevant,
               coalesce(p.recommended, 0) AS recommended,
               CASE WHEN coalesce(t.relevant, 0) = 0 THEN 0
                    ELSE coalesce(p.dcg10, 0) / d.value END AS ndcg10,
               CASE WHEN coalesce(t.relevant, 0) = 0 THEN 0
                    ELSE coalesce(p.hits100, 0)::DOUBLE / t.relevant END AS recall100
        FROM requests r LEFT JOIN truth t USING (request_id)
        LEFT JOIN ranked p USING (request_id)
        JOIN ideal_dcg d ON d.n = least(coalesce(t.relevant, 0), 10)
    """)
    summary = rows(con, """
        SELECT count(*) AS requests,
               count(*) FILTER (WHERE relevant > 0) AS positive_requests,
               count(*) FILTER (WHERE relevant = 0) AS empty_target_requests,
               count(*) FILTER (WHERE recommended = 0) AS empty_predictions,
               avg(recommended) AS mean_recommendations,
               max(recommended) AS max_recommendations,
               avg(ndcg10) AS ndcg_at_10_all,
               avg(ndcg10) FILTER (WHERE relevant > 0) AS ndcg_at_10_nonempty,
               avg(recall100) AS recall_at_100_all,
               avg(recall100) FILTER (WHERE relevant > 0) AS recall_at_100_nonempty
        FROM per_request_metrics
    """)[0]
    if summary["requests"] == 0:
        raise ValueError("Cannot evaluate an empty request population")
    summary["eligibility_checks"] = checks
    summary["aggregation"] = "macro_by_request; empty targets = 0 for all-request metrics"
    return summary


def evaluate_csv(folder: Path, predictions: Path, sample: bool = False, max_items: int = 100) -> dict:
    con = feature_connection(folder, sample=sample)
    try:
        target_path = folder / ("targets_sample.parquet" if sample else "targets.parquet")
        con.execute(f"CREATE VIEW targets AS SELECT * FROM read_parquet({sql_path(target_path)})")
        load_predictions(con, predictions, max_items)
        return evaluate_tables(con)
    finally:
        con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_csv(args.fold_dir, args.predictions, args.sample, args.max_items)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
