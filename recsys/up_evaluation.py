"""Evaluation and comparison helpers for stage 11 recommender experiments.

Input rows are candidate items with a score; truth rows are the complete set of
relevant request/item pairs. Ranking metrics are macro averages over positive
requests. NDCG's ideal denominator includes every relevant item, even when it
was not retrieved into the candidate set.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def evaluate_candidates(candidates: pd.DataFrame, truth: pd.DataFrame, *,
                        request_col: str = "request_id", item_col: str = "item_id",
                        score_col: str = "score", seen_col: str = "seen", tie_col: str = "rank",
                        ks: tuple[int, ...] = (10, 100), total_requests: int | None = None) -> dict:
    """Evaluate scored candidates against full truth, with seen/unseen slices.

    Duplicate candidate or truth pairs are rejected to keep denominators clear.
    Ties are resolved by preliminary rank, then ascending item id.
    """
    required_c = {request_col, item_col, score_col}
    required_t = {request_col, item_col}
    if not required_c.issubset(candidates) or not required_t.issubset(truth):
        raise ValueError("candidate/truth frames are missing required columns")
    if seen_col not in truth:
        raise ValueError(f"full truth must contain the {seen_col!r} target attribute")
    if candidates.duplicated([request_col, item_col]).any() or truth.duplicated([request_col, item_col]).any():
        raise ValueError("candidate and truth request/item pairs must be unique")
    if candidates[score_col].isna().any() or not np.isfinite(candidates[score_col].to_numpy(dtype=float)).all():
        raise ValueError("candidate scores must be finite")
    t = truth[[request_col, item_col]].copy()
    if truth[seen_col].isna().any():
        raise ValueError(f"full truth {seen_col!r} flags cannot be null")
    t[seen_col] = truth[seen_col].astype(bool)
    counts = t.groupby(request_col).size()
    if counts.empty:
        raise ValueError("truth must contain at least one target")
    total_requests = len(counts) if total_requests is None else total_requests
    if total_requests < len(counts):
        raise ValueError("total_requests is smaller than the number of positive groups")

    order_columns = [request_col, score_col]
    ascending = [True, False]
    if tie_col in candidates:
        order_columns.append(tie_col)
        ascending.append(True)
    order_columns.append(item_col)
    ascending.append(True)
    merged = candidates[[request_col, item_col, score_col] + ([tie_col] if tie_col in candidates and tie_col != score_col else [])].merge(
        t[[request_col, item_col]], on=[request_col, item_col], how="left", indicator=True)
    merged["hit"] = merged["_merge"].eq("both")
    ranked = merged.sort_values(order_columns, ascending=ascending, kind="mergesort")
    ranked["rank"] = ranked.groupby(request_col).cumcount() + 1
    metrics = {"requests": total_requests, "positive_requests": int(len(counts)), "truth_targets": int(counts.sum()),
               "candidate_targets": int(merged.loc[merged.hit].shape[0]),
               "target_coverage": float(merged.hit.sum() / counts.sum())}
    dcg = {}
    for k in ks:
        top = ranked[ranked["rank"] <= k]
        top_hits = top.loc[top.hit]
        hit_counts = top_hits.groupby(request_col).size()
        metrics[f"recall_at_{k}"] = float((hit_counts.reindex(counts.index, fill_value=0) / counts).mean())
        gains = top_hits.assign(gain=lambda f: 1 / np.log2(f["rank"] + 1))
        dcg[k] = gains.groupby(request_col).gain.sum().reindex(counts.index, fill_value=0.)
    ideal_disc = 1 / np.log2(np.arange(2, max(ks, default=1) + 2))
    for k in ks:
        ideal = counts.map(lambda n: ideal_disc[:min(int(n), k)].sum())
        metrics[f"ndcg_at_{k}"] = float((dcg[k] / ideal).mean())
        retrieved = ranked.loc[ranked.hit].groupby(request_col).size().reindex(counts.index, fill_value=0)
        oracle = retrieved.map(lambda n: ideal_disc[:min(int(n), k)].sum())
        metrics[f"oracle_ndcg_at_{k}"] = float((oracle / ideal).mean())
        for key in (f"recall_at_{k}", f"ndcg_at_{k}", f"oracle_ndcg_at_{k}"):
            metrics[f"{key}_nonempty"] = metrics[key]
            metrics[f"{key}_all"] = metrics[key] * len(counts) / total_requests
    for label, mask in (("seen", t[seen_col]), ("unseen", ~t[seen_col])):
        subset = t.loc[mask]
        n = len(subset)
        target_keys = pd.MultiIndex.from_frame(subset[[request_col, item_col]])
        found_keys = pd.MultiIndex.from_frame(merged.loc[merged.hit, [request_col, item_col]])
        found = target_keys.isin(found_keys)
        metrics[f"{label}_targets"] = n
        metrics[f"{label}_candidate_coverage"] = float(found.mean()) if n else None
    return metrics


def comparison_report(results: Iterable[dict], *, baseline: str = "V1",
                      context: dict | None = None) -> dict:
    """Build a stable report schema with deltas and optional resource metadata.

    Each result is ``{"name": ..., "metrics": {...}, "resources": {...}}``.
    Resource fields (seconds, peak_memory_mb, disk_bytes) are passed through,
    so future variants can report them without changing this schema.
    """
    rows = list(results)
    by_name = {r["name"]: r for r in rows}
    if len(by_name) != len(rows):
        raise ValueError("variant names must be unique")
    base = by_name.get(baseline)
    report_rows = []
    for result in rows:
        metrics = result.get("metrics", {})
        delta = {}
        if base:
            for key, value in metrics.items():
                reference = base.get("metrics", {}).get(key)
                if isinstance(value, (int, float)) and isinstance(reference, (int, float)):
                    delta[key] = value - reference
        report_rows.append({"name": result["name"], "metrics": metrics,
                            "delta_vs_baseline": delta,
                            "resources": result.get("resources", {})})
    return {"schema_version": 1, "baseline": baseline, "context": context or {}, "variants": report_rows}


def save_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
