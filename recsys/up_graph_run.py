"""Run stage 12 on fixed validation folds and compare against V1."""
import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import pandas as pd

from .baseline import bind_fold, fingerprint, sha256, view
from .up_evaluation import evaluate_candidates, comparison_report, save_report
from . import up_graph_build
from .up_prepare import peak_memory_bytes
from .validation import ROOT, connect, sql_path, write_json

OUT = ROOT / "artifacts" / "v2" / "graph12"


def evaluate_variant(con, source, favorite, graph_dir, truth, total, full, check=False,
                     per_request_graph=False, save_dir=None):
    results = []
    view(con, "ug_cached", favorite / "part-*.parquet")
    view(con, "ug_request_source", source / "requests.parquet")
    view(con, "ug_pop", source / "popularity.parquet")
    con.register("ug_truth_ids", truth[["request_id"]].drop_duplicates())
    for bucket in range(16):
        condition = "SEMI JOIN ug_truth_ids USING(request_id)" if full else ""
        con.execute(f"""CREATE OR REPLACE TEMP TABLE ug_queries AS
            SELECT r.* FROM ug_request_source r {condition} WHERE bucket={bucket}""")
        con.execute("""CREATE OR REPLACE TEMP TABLE ug_fixed AS
            SELECT f.request_id,f.item_id,CASE WHEN favorite_rank IS NOT NULL THEN 0 ELSE 1 END AS priority,
                coalesce(favorite_rank,recent_rank) AS source_rank
            FROM ug_cached f SEMI JOIN ug_queries USING(request_id)
            WHERE favorite_rank IS NOT NULL OR recent_rank IS NOT NULL""")
        view(con, "ug_graph", graph_dir / f"part-{bucket:02d}.parquet")
        join_graph = "request_id" if per_request_graph else "anchor_item_id"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE ug_chosen AS
            WITH neighbors AS (
                SELECT r.request_id,g.item_id,2 AS priority,g.graph_rank AS source_rank
                FROM ug_queries r JOIN ug_graph g USING({join_graph})
                ANTI JOIN ug_fixed f ON r.request_id=f.request_id AND g.item_id=f.item_id
                ANTI JOIN blocked_pairs b ON r.user_id=b.user_id AND g.item_id=b.item_id
                WHERE g.item_id<>r.anchor_item_id
                QUALIFY row_number() OVER(PARTITION BY r.request_id ORDER BY graph_rank,g.item_id)<=50
            )
            SELECT * FROM ug_fixed UNION ALL SELECT * FROM neighbors""")
        con.execute("""CREATE OR REPLACE TEMP TABLE ug_output AS
            WITH counts AS (SELECT request_id,count(*) n FROM ug_chosen GROUP BY request_id),
            popular AS (
                SELECT r.request_id,p.item_id,3 AS priority,p.rank AS source_rank
                FROM ug_queries r JOIN ug_pop p USING(microcat_id,region_id)
                ANTI JOIN ug_chosen c ON r.request_id=c.request_id AND p.item_id=c.item_id
                ANTI JOIN blocked_pairs b ON r.user_id=b.user_id AND p.item_id=b.item_id
                LEFT JOIN counts n ON r.request_id=n.request_id
                WHERE p.item_id<>r.anchor_item_id
                QUALIFY row_number() OVER(PARTITION BY r.request_id ORDER BY p.rank,p.item_id)<=100-coalesce(n.n,0)
            ), combined AS (SELECT * FROM ug_chosen UNION ALL SELECT * FROM popular)
            SELECT request_id,item_id,row_number() OVER(PARTITION BY request_id
                ORDER BY priority,source_rank,item_id)::INTEGER AS rank FROM combined
            QUALIFY rank<=100""")
        if check:
            mismatch = con.execute("""WITH expected AS (SELECT c.request_id,c.item_id,c.rank
                FROM ug_cached c SEMI JOIN ug_queries USING(request_id))
                SELECT count(*) FROM ((SELECT * FROM ug_output EXCEPT SELECT * FROM expected)
                UNION ALL (SELECT * FROM expected EXCEPT SELECT * FROM ug_output))""").fetchone()[0]
            if mismatch:
                raise ValueError(f"G0 mismatch bucket {bucket}: {mismatch}")
        frame = con.execute("""SELECT o.*, -rank AS score FROM ug_output o
            SEMI JOIN ug_truth_ids USING(request_id)""").df()
        results.append(frame)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / f"part-{bucket:02d}.parquet"
            temporary = path.with_suffix(".tmp.parquet")
            con.execute(f"""COPY (SELECT o.* FROM ug_output o SEMI JOIN ug_truth_ids USING(request_id))
                TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)""")
            temporary.replace(path)
    con.unregister("ug_truth_ids")
    return evaluate_candidates(pd.concat(results, ignore_index=True), truth, total_requests=total)


def run_fold(name, full, variants, resume):
    key = name + ("_full" if full else "")
    output = OUT / key
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "artifacts" / "candidates" / key
    favorite = (ROOT / "artifacts" / "ranking" / "favorites" / name / "candidates" if full
                else ROOT / "artifacts" / "candidate_trials" / name / "favorite10")
    con = connect(output / "work.duckdb", memory_limit="2500MB", threads=1)
    con.execute("SET temp_directory = ?", [str(output / "spill")])
    try:
        history, cutoff, target, inputs = bind_fold(con, name, sample=not full)
        total = con.execute("SELECT count(*) FROM requests").fetchone()[0]
        graph_key = {
            "cutoff_us": cutoff,
            "inputs": {k: v for k,v in inputs.items() if not Path(k).name.startswith("targets")},
            "source": fingerprint(source / "sources.json"),
            "builder_sha256": sha256(Path(up_graph_build.__file__)),
        }
        graph_manifest = output / "graphs" / "manifest.json"
        if graph_manifest.exists() and json.loads(graph_manifest.read_text(encoding="utf-8")) != graph_key:
            raise ValueError(f"Graph cache inputs changed: {graph_manifest}")
        write_json(graph_manifest, graph_key)
        # Truth is read solely for evaluation, after past-only graph construction.
        started = perf_counter()
        disk_before = shutil.disk_usage(ROOT).free
        up_graph_build.build_variants(con, source, output / "graphs", cutoff, variants, resume)
        graph_seconds = perf_counter() - started
        truth = con.execute(f"""WITH t AS (
            SELECT t.request_id,t.item_id,r.user_id FROM read_parquet({sql_path(target)}) t
            JOIN requests r USING(request_id)
        ), seen AS (
            SELECT DISTINCT h.user_id,h.item_id FROM history h SEMI JOIN t USING(user_id,item_id)
            WHERE event_type='view' AND event_time_offset_us<{cutoff}
        )
        SELECT t.request_id,t.item_id,s.user_id IS NOT NULL AS seen FROM t
        LEFT JOIN seen s USING(user_id,item_id)""").df()
        reports = []
        for variant in ["G0", *variants]:
            began = perf_counter()
            graph_dir = source / "graph" if variant == "G0" else output / "graphs" / variant
            metrics = evaluate_variant(con, source, favorite, graph_dir, truth, total, full, check=variant == "G0")
            reports.append({"name": variant, "metrics": metrics,
                            "resources": {"evaluation_seconds": perf_counter()-began}})
            print(name, variant, metrics["recall_at_100_nonempty"], metrics["unseen_candidate_coverage"], flush=True)
            save_report(comparison_report(reports, baseline="G0", context={
                "fold": name, "full": full, "graph_seconds": graph_seconds,
                "peak_memory_bytes": peak_memory_bytes(), "disk_free_bytes": shutil.disk_usage(ROOT).free,
                "disk_free_bytes_before": disk_before, "graph_key": graph_key,
                "g0_exact": True,
            }), output / "comparison.json")
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("m72h", "m48h"), required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--variants", nargs="*", choices=[f"G{i}" for i in range(1,7)], default=[f"G{i}" for i in range(1,7)])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if shutil.disk_usage(ROOT).free < 15 * 1024**3:
        raise OSError("Insufficient disk space")
    run_fold(args.fold, args.full, args.variants, args.resume)


if __name__ == "__main__":
    main()
