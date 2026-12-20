"""Reproduce the V1 holdout metrics and measure the candidate oracle."""
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker

from .rank_experiment import load_data
from .up_evaluation import evaluate_candidates, comparison_report, save_report
from .validation import ROOT, DAY_US, connect, sql_path


def main():
    v2 = ROOT / "artifacts" / "v2"
    snapshot = v2 / "v1"
    state = json.loads((snapshot / "reports" / "ranking.json").read_text(encoding="utf-8"))
    val = ROOT / "artifacts" / "validation" / "m24h"
    requests, targets = val / "requests.parquet", val / "targets.parquet"
    history = ROOT / "public_dataset" / "history.parquet"
    features = ROOT / "artifacts" / "ranking" / "favorites" / "m24h" / "features"
    columns = state["holdout_model"]["columns"]
    con = connect(memory_limit="2500MB", threads=1)
    try:
        fold = load_data(con, features, requests, targets, columns)
        truth = con.execute(f"""
            WITH targets AS (
                SELECT t.request_id,t.item_id,r.user_id
                FROM read_parquet({sql_path(targets)}) t
                JOIN read_parquet({sql_path(requests)}) r USING(request_id)
            ), seen AS (
                SELECT DISTINCT h.user_id,h.item_id
                FROM read_parquet({sql_path(history)}) h
                SEMI JOIN targets t USING(user_id,item_id)
                WHERE event_time_offset_us < {-DAY_US} AND event_type='view'
            )
            SELECT t.request_id,t.item_id,s.user_id IS NOT NULL AS seen
            FROM targets t LEFT JOIN seen s USING(user_id,item_id)
        """).df()
        total_requests = con.execute(f"SELECT count(*) FROM read_parquet({sql_path(requests)})").fetchone()[0]
    finally:
        con.close()
    model = CatBoostRanker()
    model.load_model(str(snapshot / "artifacts" / "ranking" / "holdout.cbm"))
    candidates = pd.DataFrame({
        "request_id": fold.queries.request_id.to_numpy()[fold.group],
        "item_id": fold.items, "rank": fold.x["rank"].to_numpy(),
        "score": model.predict(fold.x.loc[:, columns], thread_count=2),
    })
    metrics = evaluate_candidates(candidates, truth, total_requests=total_requests)
    for key in ("ndcg_at_10_all", "ndcg_at_10_nonempty", "recall_at_100_all", "recall_at_100_nonempty"):
        if abs(metrics[key] - state["holdout"]["ranked"][key]) > 1e-8:
            raise ValueError(f"V1 metric mismatch: {key}")
    resources = json.loads((ROOT / "reports" / "up_prepare_resources.json").read_text(encoding="utf-8"))["resources"]
    result = comparison_report([{"name": "V1", "metrics": metrics}], context={
        "fold": "m24h", "cutoff_us": -DAY_US, "reused_holdout": True,
        "preparation_resources": resources,
    })
    path = v2 / "reports" / "comparison.json"
    save_report(result, path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
