"""Stage 15 candidate source merging and pool experiments.

This module is deliberately independent of retrieval and labels. Callers pass
already filtered, per-request source rows; target data belongs only in the
evaluation path.
"""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping, Any


# Quotas are (favorite, recent, graph, ALS); popularity fills the remaining
# positions up to the requested pool size.
CONFIGS = {
    "C0": (10, 20, 50, 0),
    "C1": (10, 20, 70, 0),
    "C2": (10, 15, 55, 20),
    "C3": (10, 10, 50, 30),
    "C4": (15, 15, 50, 20),
}
SOURCES = ("favorite", "recent", "graph", "als", "popularity")


def _normalized(rows: Iterable[Mapping[str, Any]]) -> dict[Any, dict[str, Any]]:
    """Deduplicate source rows by item, keeping the best rank deterministically."""
    out: dict[Any, dict[str, Any]] = {}
    for row in rows:
        item = row["item_id"]
        rank = int(row.get("rank", 1))
        if rank < 1:
            raise ValueError("source ranks must be positive")
        prev = out.get(item)
        if prev is None or (rank, item) < (prev["rank"], item):
            out[item] = {**row, "rank": rank}
    return out


def merge_request(sources: Mapping[str, Iterable[Mapping[str, Any]]], *,
                  config: str = "C0", pool_size: int = 100,
                  method: str = "quota", als_accepted: bool = False) -> list[dict[str, Any]]:
    """Merge one request's source lists into ranked candidates.

    Every source row has ``item_id`` and one-based ``rank``; optional fields
    such as scores and graph statistics are retained with source prefixes.
    ``quota`` allocates fixed slots in source order. ``rrf`` sorts the union by
    weighted reciprocal rank fusion, using equal source weights and k=60.
    """
    if config not in CONFIGS:
        raise ValueError(f"unknown candidate configuration: {config}")
    if pool_size not in (100, 200):
        raise ValueError("pool_size must be 100 or 200")
    if method not in ("quota", "rrf"):
        raise ValueError("method must be 'quota' or 'rrf'")
    if config in ("C2", "C3", "C4") and not als_accepted:
        raise ValueError(f"{config} requires accepted ALS from stage 14")
    normalized = {s: _normalized(sources.get(s, ())) for s in SOURCES}
    quotas = dict(zip(SOURCES[:4], CONFIGS[config]))
    picked: dict[Any, dict[str, Any]] = {}

    def add(source: str, items: Iterable[tuple[Any, dict[str, Any]]], limit: int) -> None:
        n = 0
        for item, row in items:
            if item in picked:
                continue
            picked[item] = {"item_id": item, "retrieval_sources": [],
                            "source_ranks": {}, "source_scores": {}, "source_metadata": {}}
            n += 1
            if n >= limit:
                break

    base_size = 100
    if method == "quota":
        for source in SOURCES[:4]:
            ranked = sorted(normalized[source].items(), key=lambda pair: (pair[1]["rank"], pair[0]))
            add(source, ranked, quotas[source])
        add("popularity", sorted(normalized["popularity"].items(), key=lambda pair: (pair[1]["rank"], pair[0])), base_size)
    else:
        fused: dict[Any, float] = defaultdict(float)
        for source, rows in normalized.items():
            for item, row in rows.items():
                fused[item] += 1.0 / (60 + row["rank"])
        for item in sorted(fused, key=lambda x: (-fused[x], x))[:base_size]:
            picked[item] = {"item_id": item, "retrieval_sources": [], "source_ranks": {},
                            "source_scores": {}, "source_metadata": {}, "rrf_score": fused[item]}

    for source, rows in normalized.items():
        for item, row in rows.items():
            candidate = picked.get(item)
            if candidate is None:
                continue
            candidate["retrieval_sources"].append(source)
            candidate["source_ranks"][source] = row["rank"]
            if row.get("score") is not None:
                candidate["source_scores"][source] = row["score"]
            metadata = {k: v for k, v in row.items() if k not in ("item_id", "rank", "score")}
            if metadata:
                candidate["source_metadata"][source] = metadata
    order = {s: i for i, s in enumerate(SOURCES)}
    if method == "quota":
        # Source insertion sequence is captured by the source rank tuple.
        positions = {}
        for pos, (item, candidate) in enumerate(picked.items()):
            primary = min(candidate["retrieval_sources"], key=lambda s: order[s])
            positions[item] = (order[primary], candidate["source_ranks"][primary], item)
        ranked_items = sorted(picked, key=lambda item: positions[item])[:base_size]
    else:
        ranked_items = sorted(picked, key=lambda item: (-picked[item]["rrf_score"], item))[:base_size]
    # Widening preserves the exact original first 100 and appends eligible rows
    # from any available source in rank order.
    if pool_size == 200 and len(ranked_items) < 200:
        extras = []
        for source in SOURCES:
            extras.extend((row["rank"], order[source], item) for item, row in normalized[source].items()
                          if item not in picked)
        for _, _, item in sorted(extras):
            if item not in picked:
                row = {"item_id": item, "retrieval_sources": [], "source_ranks": {},
                       "source_scores": {}, "source_metadata": {}}
                picked[item] = row
                for source in SOURCES:
                    source_row = normalized[source].get(item)
                    if source_row:
                        row["retrieval_sources"].append(source)
                        row["source_ranks"][source] = source_row["rank"]
                        if source_row.get("score") is not None:
                            row["source_scores"][source] = source_row["score"]
                        metadata = {k: v for k, v in source_row.items() if k not in ("item_id", "rank", "score")}
                        if metadata:
                            row["source_metadata"][source] = metadata
                if method == "rrf":
                    row["rrf_score"] = sum(1 / (60 + rank) for rank in row["source_ranks"].values())
                ranked_items.append(item)
                if len(ranked_items) >= 200:
                    break
    result = []
    for rank, item in enumerate(ranked_items, 1):
        row = picked[item]
        result.append({**row, "rank": rank, "source_mask": sum(1 << order[s] for s in row["retrieval_sources"])})
    return result


def main() -> None:
    """Merge a JSON file mapping source names to source row arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON: {source: [{item_id, rank, ...}]}")
    parser.add_argument("output", type=Path, help="output JSON candidate array")
    parser.add_argument("--config", choices=tuple(CONFIGS), default="C0")
    parser.add_argument("--pool-size", type=int, choices=(100, 200), default=100)
    parser.add_argument("--method", choices=("quota", "rrf"), default="quota")
    parser.add_argument("--als-accepted", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    candidates = merge_request(data, config=args.config, pool_size=args.pool_size,
                               method=args.method, als_accepted=args.als_accepted)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(candidates, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

