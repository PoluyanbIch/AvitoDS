"""Stage 13 personalized graph anchors and rank aggregation."""
from __future__ import annotations

from pathlib import Path

from . import candidate_graph as cg
from .baseline import view
from .validation import sql_path

WEIGHTS = (1.0, .7, .5, .35, .25)


def build_personal_graphs(con, source: Path, output: Path, cutoff: int, resume=True,
                          request_filter=None):
    """Build candidate_graph-style full-pool rankings for every request seed.

    Request anchors are rank one. Up to five latest distinct view seeds in the
    same segment follow; up to three favorites are appended when enabled.
    All construction reads past-only cached interactions, never targets.
    """
    output.mkdir(parents=True, exist_ok=True)
    view(con, 'cg_requests', source / 'requests.parquet')
    if request_filter is not None:
        con.execute(f"""CREATE OR REPLACE TEMP TABLE p13_selected_requests AS
            SELECT r.* FROM cg_requests r SEMI JOIN {request_filter} USING(request_id)""")
        con.execute("CREATE OR REPLACE TEMP VIEW cg_requests AS SELECT * FROM p13_selected_requests")
    view(con, 'cg_pop', source / 'popularity.parquet')
    recent = source / 'recent.parquet'
    con.execute(f"CREATE OR REPLACE TABLE cg_recent AS SELECT * FROM read_parquet({sql_path(recent)})")
    print("personal13 aggregate view/favorite seeds", flush=True)
    count=con.execute("SELECT count(*) FROM cg_requests").fetchone()[0]
    batches=8 if count>100_000 else 1
    con.execute("""CREATE OR REPLACE TABLE p13_seeds AS SELECT query_index,anchor_item_id AS seed_item_id,
        1::BIGINT AS seed_rank,1.0::DOUBLE AS seed_weight FROM cg_requests""")
    for batch in range(batches):
        con.execute(f"""CREATE OR REPLACE TEMP TABLE p13_requests_batch AS
            SELECT * FROM cg_requests WHERE hash(user_id)%{batches}={batch}""")
        con.execute(f"""CREATE OR REPLACE TABLE p13_history AS
            SELECT h.user_id,h.item_id,h.event_type,max(h.event_time_offset_us) AS last_time_us
            FROM history h SEMI JOIN (SELECT DISTINCT user_id FROM p13_requests_batch) r USING(user_id)
            WHERE event_type IN ('view','favorite') AND event_time_offset_us<{cutoff}
            GROUP BY h.user_id,h.item_id,h.event_type""")
        con.execute("""CREATE OR REPLACE TABLE p13_catalog_history AS
            SELECT h.*,c.microcat_id,c.region_id FROM p13_history h JOIN catalog c USING(item_id)
            SEMI JOIN p13_requests_batch r USING(user_id,microcat_id,region_id)""")
        con.execute("""CREATE OR REPLACE TABLE p13_context AS
            SELECT r.query_index,r.anchor_item_id,h.item_id,h.event_type,h.last_time_us
            FROM p13_catalog_history h JOIN p13_requests_batch r USING(user_id,microcat_id,region_id)
            WHERE h.item_id<>r.anchor_item_id""")
        con.execute("""INSERT INTO p13_seeds
      WITH views AS (
        SELECT query_index,anchor_item_id,item_id,
          row_number() OVER(PARTITION BY query_index ORDER BY last_time_us DESC,item_id) n
        FROM p13_context WHERE event_type='view'
      ), favs AS (
        SELECT query_index,anchor_item_id,item_id,
          row_number() OVER(PARTITION BY query_index ORDER BY last_time_us DESC,item_id) n
        FROM p13_context WHERE event_type='favorite'
      )
      SELECT query_index,item_id,n+1,CASE n WHEN 1 THEN .7 WHEN 2 THEN .5 WHEN 3 THEN .35 ELSE .25 END
      FROM views WHERE n<=4
      UNION ALL SELECT query_index,item_id,n+5,1.5*CASE n WHEN 1 THEN 1.0 WHEN 2 THEN .7 ELSE .5 END FROM favs WHERE n<=3""")
        con.execute("DROP TABLE p13_history")
        con.execute("DROP TABLE p13_catalog_history")
        con.execute("DROP TABLE p13_context")
        print(f"personal13 seed batch {batch+1}/{batches}",flush=True)
    # One graph per unique seed anchor, built with the exact G0 score/rank logic.
    con.execute("""CREATE OR REPLACE TABLE cg_anchors AS
      SELECT DISTINCT seed_item_id AS anchor_item_id,c.microcat_id,c.region_id,
        (hash(seed_item_id)%16)::INTEGER bucket FROM p13_seeds s JOIN catalog c ON c.item_id=s.seed_item_id""")
    con.execute("""CREATE OR REPLACE TABLE cg_degrees AS
      SELECT item_id,count(*)::INTEGER users FROM cg_recent GROUP BY item_id""")
    con.execute("""CREATE OR REPLACE TABLE cg_limits AS
      SELECT microcat_id,region_id,max(rank)::INTEGER pool_size FROM cg_pop GROUP BY 1,2""")
    for bucket in range(16):
        path=output/f'part-{bucket:02d}.parquet'
        if resume and path.exists():
            continue
        con.execute(f"""CREATE OR REPLACE TABLE p13_edges AS
          WITH pairs AS (
            SELECT a.item_id anchor_item_id,b.item_id,
              count(*) co_users,count(*) FILTER(WHERE a.is_view AND b.is_view) co_views,
              count(*) FILTER(WHERE a.is_favorite AND b.is_favorite) co_favorites,
              count(*) FILTER(WHERE b.is_favorite) favorite_users,
              count(*) FILTER(WHERE b.is_contact) contact_users
            FROM (SELECT i.* FROM cg_recent i SEMI JOIN cg_anchors x
              ON x.anchor_item_id=i.item_id WHERE hash(i.item_id)%16={bucket}) a
            JOIN cg_recent b USING(user_id,microcat_id,region_id)
            WHERE a.item_id<>b.item_id
              AND abs(a.last_time_us-b.last_time_us)<={cg.PAIR_WINDOW_US}
            GROUP BY 1,2
          ), scored AS (
            SELECT p.*,(co_users+2.0*favorite_users+4.0*contact_users)/
              sqrt((da.users+5.0)*(db.users+5.0)) graph_score,l.pool_size
            FROM pairs p JOIN cg_degrees da ON da.item_id=p.anchor_item_id
            JOIN cg_degrees db ON db.item_id=p.item_id
            JOIN cg_anchors a USING(anchor_item_id) JOIN cg_limits l USING(microcat_id,region_id)
          ) SELECT * EXCLUDE(pool_size),row_number() OVER(PARTITION BY anchor_item_id
            ORDER BY graph_score DESC,co_users DESC,item_id) graph_rank
          FROM scored QUALIFY graph_rank<=50""")
        cg.export(con,'p13_edges',path)
        print(f"personal13 seed graph {bucket+1}/16", flush=True)
    con.execute('DROP TABLE cg_recent')


def rrf_sql(seed_table='p13_seeds', edge_table='p13_edges'):
    """SQL expression to aggregate ranked seed neighbors per query."""
    return f"""SELECT s.query_index,e.item_id,sum(s.seed_weight/(60.0+e.graph_rank)) rrf
      FROM {seed_table} s JOIN {edge_table} e ON e.anchor_item_id=s.seed_item_id
      WHERE e.item_id<>s.seed_item_id GROUP BY 1,2"""


def materialize_request_rankings(con, source: Path, output: Path, variant: str, resume=True):
    """Expand seed graphs into query keyed RRF top-K parquet partitions."""
    view(con, 'cg_requests', source / 'requests.parquet')
    edge_files = [output / f'part-{i:02d}.parquet' for i in range(16)]
    edge_sql = '[' + ','.join(sql_path(p) for p in edge_files) + ']'
    seed_limit = {"P3": 3, "P5": 5, "P5F3": 8}[variant]
    for bucket in range(16):
        destination = output / variant / f'part-{bucket:02d}.parquet'
        if resume and destination.exists():
            continue
        con.execute(f"""CREATE OR REPLACE TABLE p13_ranked AS
          WITH e AS (SELECT * FROM read_parquet({edge_sql})),
          seeds AS (SELECT s.query_index,s.seed_item_id,max(s.seed_weight) seed_weight
            FROM p13_seeds s JOIN cg_requests r USING(query_index)
            WHERE r.bucket={bucket} AND seed_rank<={seed_limit} GROUP BY 1,2),
          agg AS (
            SELECT s.query_index,e.item_id,sum(s.seed_weight/e.graph_rank) graph_score,
              count(*) seed_support,min(e.graph_rank) best_seed_rank,
              max(e.co_users) co_users,max(e.co_views) co_views,max(e.co_favorites) co_favorites,
              max(e.favorite_users) favorite_users,max(e.contact_users) contact_users
            FROM seeds s JOIN e ON e.anchor_item_id=s.seed_item_id
            WHERE e.item_id<>s.seed_item_id GROUP BY 1,2
          ), ranked AS (
            SELECT r.request_id,a.* EXCLUDE(query_index),
              row_number() OVER(PARTITION BY r.request_id ORDER BY a.graph_score DESC,a.item_id) graph_rank
            FROM agg a JOIN cg_requests r USING(query_index) WHERE r.bucket={bucket}
          ) SELECT * FROM ranked""")
        cg.export(con,'p13_ranked',destination)
        print(f"personal13 {variant} request graph {bucket+1}/16", flush=True)


def main():
    import argparse
    import shutil
    from time import perf_counter
    from .baseline import bind_fold
    from .up_graph_run import evaluate_variant
    from .up_evaluation import save_report, comparison_report
    from .up_prepare import peak_memory_bytes
    from .validation import ROOT, connect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("m72h", "m48h"), required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=("P3", "P5", "P5F3"), default=["P3", "P5", "P5F3"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if shutil.disk_usage(ROOT).free < 15 * 1024**3:
        raise OSError("Insufficient disk space")
    name = args.fold
    key = name + ("_full" if args.full else "")
    output = ROOT / "artifacts" / "v2" / "personal13" / key
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "artifacts" / "candidates" / key
    favorite = (ROOT / "artifacts" / "ranking" / "favorites" / name / "candidates" if args.full
                else ROOT / "artifacts" / "candidate_trials" / name / "favorite10")
    con = connect(output / "work.duckdb", memory_limit="2500MB", threads=1)
    con.execute("SET temp_directory = ?", [str(output / "spill")])
    start = perf_counter()
    try:
        _, cutoff, target, _ = bind_fold(con, name, sample=not args.full)
        total = con.execute("SELECT count(*) FROM requests").fetchone()[0]
        # When evaluating the already frozen configuration on the full slice,
        # skip queries with zero contribution. Edge statistics still use all
        # capped past interactions, and only request IDs are passed to retrieval.
        if args.full:
            con.execute(f"""CREATE OR REPLACE TEMP TABLE p13_compute_ids AS
                SELECT DISTINCT request_id FROM read_parquet({sql_path(target)})""")
        build_personal_graphs(con, source, output / "graphs", cutoff, args.resume,
                              request_filter="p13_compute_ids" if args.full else None)
        for variant in args.variants:
            materialize_request_rankings(con, source, output / "graphs", variant, args.resume)
        graph_seconds = perf_counter()-start
        truth = con.execute(f"""WITH t AS (
            SELECT t.request_id,t.item_id,r.user_id FROM read_parquet({sql_path(target)}) t JOIN requests r USING(request_id)
        ), seen AS (
            SELECT DISTINCT h.user_id,h.item_id FROM history h SEMI JOIN t USING(user_id,item_id)
            WHERE event_type='view' AND event_time_offset_us<{cutoff}
        ) SELECT t.request_id,t.item_id,s.user_id IS NOT NULL AS seen FROM t LEFT JOIN seen s USING(user_id,item_id)""").df()
        reports = []
        for variant in ["G0", *args.variants]:
            began = perf_counter()
            graph_dir = source/"graph" if variant=="G0" else output/"graphs"/variant
            metrics = evaluate_variant(con, source, favorite, graph_dir, truth, total, args.full,
                                       check=variant=="G0", per_request_graph=variant!="G0",
                                       save_dir=output/"retained"/variant)
            reports.append({"name": variant, "metrics": metrics,
                            "resources": {"evaluation_seconds": perf_counter()-began}})
            print(name, variant, metrics["recall_at_100_nonempty"], metrics["unseen_candidate_coverage"], flush=True)
            save_report(comparison_report(reports, baseline="G0", context={
                "fold": name, "full": args.full, "graph_seconds": graph_seconds,
                "peak_memory_bytes": peak_memory_bytes(), "disk_free_bytes": shutil.disk_usage(ROOT).free,
                "g0_exact": True,
            }), output/"comparison.json")
    finally:
        con.close()


if __name__ == "__main__":
    main()
