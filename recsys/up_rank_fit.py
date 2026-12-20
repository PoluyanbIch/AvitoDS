"""Reusable CatBoost ranker experiments for stages 16–19."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from . import rank_experiment as legacy
from .up_prepare import peak_memory_bytes

RANKERS = {
    "R0": ("YetiRank", 5, .05, 300),
    "R1": ("YetiRank", 5, .03, 600),
    "R2": ("YetiRank", 6, .05, 500),
    "R3": ("YetiRank", 7, .03, 600),
    "R4": ("YetiRank:mode=NDCG;top=10", 6, .03, 600),
    "R5": ("QuerySoftMax", 6, .05, 500),
}


def cutoff_recency_weights(fold: legacy.FoldData, age_hours: float = 0,
                           half_life_hours: float | None = None) -> np.ndarray:
    """All groups from one date have equal weight, decaying across dates."""
    weight = 1.0 if half_life_hours is None else 2**(-age_hours/half_life_hours)
    return np.full(len(fold.group),weight,dtype=np.float32)


def score_fold(fold: legacy.FoldData, prediction: np.ndarray, pool_limit: int = 100) -> pd.DataFrame:
    """Metrics per positive query; recall/hits are capped at actual candidate pool size."""
    if len(prediction) != len(fold.group) or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction scores")
    idx = np.lexsort((fold.items, fold.x["rank"].to_numpy(), -prediction, fold.group))
    groups = fold.group[idx]
    counts = np.bincount(groups, minlength=len(fold.queries))
    rank = np.arange(len(groups)) - np.repeat(counts.cumsum() - counts, counts)
    hit = fold.y[idx].astype(bool)
    top = hit & (rank < 10)
    disc = 1 / np.log2(np.arange(2, 12))
    dcg = np.bincount(groups[top], weights=disc[rank[top]], minlength=len(fold.queries))
    relevant = fold.queries.relevant.to_numpy(dtype=int)
    denom = np.minimum(relevant, 10)
    ideal = np.r_[0., (1 / np.log2(np.arange(2, 12))).cumsum()]
    return pd.DataFrame({
        "ndcg_at_10": dcg / ideal[denom],
        "recall_at_100": np.bincount(groups[hit & (rank < pool_limit)], minlength=len(fold.queries)) / relevant,
        "hits100": np.bincount(groups[hit & (rank < pool_limit)], minlength=len(fold.queries)),
        "hits10": np.bincount(groups[top], minlength=len(fold.queries)),
    })


def fit_experiment(folds, dev, columns, variant, output: Path, *, seed=42, l2=None,
                   ages_hours=None, half_life_hours=None, checkpoints=None):
    loss, depth, rate, max_trees = RANKERS[variant]
    checkpoints=tuple(range(100,max_trees+1,100)) if checkpoints is None else tuple(checkpoints)
    if not checkpoints or any(t <= 0 or t > max_trees or t % 100 for t in checkpoints):
        raise ValueError("checkpoints must be positive multiples of 100 within ranker tree count")
    output.mkdir(parents=True,exist_ok=True)
    train_dir=(output/f"catboost_seed{seed}").resolve()
    train_dir.mkdir(parents=True,exist_ok=True)
    params = dict(iterations=max(checkpoints), learning_rate=rate, depth=depth, l2_leaf_reg=5 if l2 is None else l2,
                  random_seed=seed, thread_count=2, task_type="CPU", allow_writing_files=True,
                  train_dir=str(train_dir),save_snapshot=True,snapshot_interval=120,
                  snapshot_file=str(train_dir/"training.snapshot"),
                  loss_function=loss, eval_metric="NDCG:top=10", verbose=False)
    xs, ys, gids, weights = [], [], [], []
    offset = 0
    ages_hours=[0]*len(folds) if ages_hours is None else ages_hours
    if len(ages_hours)!=len(folds):
        raise ValueError("One age per training fold is required")
    for fold,age in zip(folds,ages_hours):
        mask = fold.train_mask()
        xs.append(fold.x.loc[mask, columns]); ys.append(fold.y[mask]); gids.append(fold.group[mask] + offset)
        weights.append(cutoff_recency_weights(fold, age, half_life_hours)[mask]); offset += len(fold.queries)
    pool = Pool(pd.concat(xs, ignore_index=True), label=np.concatenate(ys), group_id=np.concatenate(gids),
                group_weight=np.concatenate(weights), thread_count=2)
    start=perf_counter()
    print(f"{variant}: {pool.num_row()} training rows, {params['iterations']} trees",flush=True)
    model = CatBoostRanker(**params).fit(pool)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output / f"{variant}_seed{seed}_l2{params['l2_leaf_reg']}.cbm"))
    report = {"variant": variant, "params": params, "columns": list(columns), "checkpoints": {},
              "seconds":perf_counter()-start,"rows":pool.num_row(),"ages_hours":list(ages_hours),
              "half_life_hours":half_life_hours,"peak_memory_bytes":peak_memory_bytes()}
    for trees in checkpoints:
        pred = np.asarray(model.predict(dev.x.loc[:, columns], ntree_end=trees, thread_count=2))
        perq = score_fold(dev, pred)
        key = f"{variant}_s{seed}_l2{params['l2_leaf_reg']}_t{trees}"
        np.save(output/f"{key}_predictions.npy",pred)
        pd.DataFrame({"request_id": dev.queries.request_id, "ndcg_at_10": perq.ndcg_at_10,
                      "recall_at_100": perq.recall_at_100}).to_csv(output / f"{key}_predictions.csv", index=False)
        report["checkpoints"][str(trees)] = legacy.FoldData.metrics(dev, perq)
        report["checkpoints"][str(trees)]["prediction_file"] = f"{key}_predictions.npy"
        print(variant,trees,report["checkpoints"][str(trees)]["ndcg_at_10_nonempty"],flush=True)
    (output / f"{variant}_s{seed}_l2{params['l2_leaf_reg']}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def ensemble_predictions(predictions, groups, method="mean"):
    """Combine same-row model predictions, by score mean or normalized within-query rank."""
    matrix = np.asarray(predictions, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all(): raise ValueError("predictions must be finite 2D array")
    if method == "mean": return matrix.mean(axis=0)
    if method != "rank": raise ValueError("method must be mean or rank")
    result = np.zeros(matrix.shape[1], dtype=float)
    groups = np.asarray(groups)
    boundaries=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(groups)]
    for first,last in zip(boundaries[:-1],boundaries[1:]):
        ix=np.arange(first,last)
        for row in matrix:
            order = np.argsort(row[ix], kind="stable")
            result[ix[order]] += np.arange(len(ix), dtype=float) / max(1, len(ix)-1)
    return result / len(matrix)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="JSON with columns, train[] and dev path specs")
    p.add_argument("--output", type=Path, required=True); p.add_argument("--variants", nargs="+", choices=RANKERS, default=list(RANKERS))
    p.add_argument("--seed", type=int, default=42); p.add_argument("--l2", type=float, default=5)
    p.add_argument("--half-life-hours", type=float)
    a = p.parse_args(); cfg = json.loads(a.config.read_text(encoding="utf-8"))
    from .validation import connect
    con = connect(memory_limit="2500MB",threads=1)
    def load(spec): return legacy.load_data(con, Path(spec["features"]), Path(spec["requests"]), Path(spec["target"]), cfg["columns"])
    train = [load(s) for s in cfg["train"]]; dev = load(cfg["dev"])
    print(json.dumps([fit_experiment(train, dev, cfg["columns"], v, a.output, seed=a.seed, l2=a.l2,
                                      ages_hours=[s.get("age_hours",0) for s in cfg["train"]],
                                      half_life_hours=a.half_life_hours) for v in a.variants], indent=2))


if __name__ == "__main__": main()
