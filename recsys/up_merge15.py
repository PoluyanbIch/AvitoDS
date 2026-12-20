"""Merge fixed candidate sources and export ranker-compatible retained groups."""
import argparse
from pathlib import Path
from time import perf_counter

from . import popularity
from .baseline import bind_fold, ensure_stats, view
from .candidate_graph import export
from .up_evaluation import evaluate_candidates, comparison_report, save_report
from .validation import ROOT, HOUR_US, connect, sql_path

CONFIGS = {"C0": (10,20,50,0), "C1": (10,20,70,0), "C2": (10,15,55,20),
           "C3": (10,10,50,30), "C4": (15,15,50,20)}


def create_union(con, cutoff):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE m_union AS
        WITH sources AS (
            SELECT q.request_id,f.item_id, f.favorite_rank, NULL::BIGINT recent_rank,
                NULL::BIGINT graph_rank,NULL::BIGINT als_rank,NULL::BIGINT popularity_rank,
                NULL::DOUBLE graph_score,NULL::DOUBLE als_score,NULL::DOUBLE recent_age_hours,
                NULL::BIGINT co_users,NULL::BIGINT co_views,NULL::BIGINT co_favorites,
                NULL::BIGINT favorite_users,NULL::BIGINT contact_users,NULL::BIGINT seed_support,8 AS mask
            FROM m_q q JOIN m_favorites f USING(request_id)
            UNION ALL
            SELECT q.request_id,p.item_id,NULL,p.recent_rank,NULL,NULL,NULL,NULL,NULL,
                ({cutoff}-p.last_time_us)/{HOUR_US}.0,NULL,NULL,NULL,NULL,NULL,NULL,2
            FROM m_q q JOIN m_personal p USING(query_index)
            UNION ALL
            SELECT q.request_id,g.item_id,NULL,NULL,g.graph_rank,NULL,NULL,g.graph_score,NULL,NULL,
                g.co_users,g.co_views,g.co_favorites,g.favorite_users,g.contact_users,g.seed_support,1
            FROM m_q q JOIN m_graph g USING(request_id)
            UNION ALL
            SELECT q.request_id,a.item_id,NULL,NULL,NULL,a.rank,NULL,NULL,a.score,NULL,
                NULL,NULL,NULL,NULL,NULL,NULL,16 FROM m_q q JOIN m_als a USING(request_id)
            UNION ALL
            SELECT q.request_id,p.item_id,NULL,NULL,NULL,NULL,p.rank,NULL,NULL,NULL,
                NULL,NULL,NULL,NULL,NULL,NULL,4 FROM m_q q JOIN m_pop p USING(microcat_id,region_id)
        )
        SELECT s.request_id,s.item_id,min(favorite_rank) favorite_rank,min(recent_rank) recent_rank,
            min(graph_rank) graph_rank,min(als_rank) als_rank,min(popularity_rank) popularity_rank,
            coalesce(max(graph_score),0)::DOUBLE graph_score,max(als_score)::DOUBLE als_score,
            coalesce(max(recent_age_hours),-1)::FLOAT recent_age_hours,
            coalesce(max(co_users),0)::INTEGER co_users,coalesce(max(co_views),0)::INTEGER co_views,
            coalesce(max(co_favorites),0)::INTEGER co_favorites,coalesce(max(favorite_users),0)::INTEGER favorite_users,
            coalesce(max(contact_users),0)::INTEGER contact_users,coalesce(max(seed_support),0)::INTEGER seed_support,
            bit_or(mask)::UTINYINT source_mask
        FROM sources s JOIN m_q q USING(request_id)
        ANTI JOIN blocked_pairs b ON q.user_id=b.user_id AND s.item_id=b.item_id
        WHERE s.item_id<>q.anchor_item_id GROUP BY s.request_id,s.item_id""")


def select(con, config, method):
    f,r,g,a = CONFIGS[config]
    con.execute("""CREATE OR REPLACE TEMP TABLE m_scored AS SELECT *,
        coalesce(2.0/favorite_rank,0)+coalesce(1.0/recent_rank,0)+coalesce(1.0/graph_rank,0)
        +coalesce(1.0/als_rank,0)+coalesce(.2/popularity_rank,0) AS rrf FROM m_union""")
    if method == "rrf":
        con.execute("""CREATE OR REPLACE TEMP TABLE m_first AS SELECT *,CASE WHEN favorite_rank IS NOT NULL THEN 3
            WHEN recent_rank IS NOT NULL THEN 0 WHEN graph_rank IS NOT NULL THEN 1 WHEN als_rank IS NOT NULL THEN 4 ELSE 2 END retrieval_source,
            row_number() OVER(PARTITION BY request_id ORDER BY rrf DESC,item_id)::INTEGER rank
            FROM m_scored QUALIFY rank<=100""")
    else:
        con.execute(f"""CREATE OR REPLACE TEMP TABLE m_first AS
            WITH fav AS (SELECT *,3 AS retrieval_source,0 AS priority,favorite_rank AS source_rank FROM m_scored
                         WHERE favorite_rank IS NOT NULL QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY favorite_rank,item_id)<={f}),
            recent AS (SELECT s.*,0 AS retrieval_source,1 AS priority,recent_rank AS source_rank FROM m_scored s
                       ANTI JOIN fav USING(request_id,item_id) WHERE recent_rank IS NOT NULL
                       QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY recent_rank,item_id)<={r}),
            graph AS (SELECT s.*,1 AS retrieval_source,2 AS priority,graph_rank AS source_rank FROM m_scored s
                      ANTI JOIN fav USING(request_id,item_id) ANTI JOIN recent USING(request_id,item_id)
                      WHERE graph_rank IS NOT NULL QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY graph_rank,item_id)<={g}),
            als AS (SELECT s.*,4 AS retrieval_source,3 AS priority,als_rank AS source_rank FROM m_scored s
                    ANTI JOIN fav USING(request_id,item_id) ANTI JOIN recent USING(request_id,item_id) ANTI JOIN graph USING(request_id,item_id)
                    WHERE als_rank IS NOT NULL QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY als_rank,item_id)<={a}),
            chosen AS (SELECT * FROM fav UNION ALL SELECT * FROM recent UNION ALL SELECT * FROM graph UNION ALL SELECT * FROM als),
            counts AS (SELECT request_id,count(*) n FROM chosen GROUP BY request_id),
            pop AS (SELECT s.*,2 AS retrieval_source,4 AS priority,popularity_rank AS source_rank FROM m_scored s
                    ANTI JOIN chosen USING(request_id,item_id) LEFT JOIN counts USING(request_id)
                    WHERE popularity_rank IS NOT NULL QUALIFY row_number() OVER(PARTITION BY request_id ORDER BY popularity_rank,item_id)<=100-coalesce(n,0)),
            combined AS (SELECT * FROM chosen UNION ALL SELECT * FROM pop)
            SELECT * EXCLUDE(priority,source_rank),row_number() OVER(PARTITION BY request_id ORDER BY priority,source_rank,item_id)::INTEGER rank
            FROM combined QUALIFY rank<=100""")
    con.execute("""CREATE OR REPLACE TEMP TABLE m_wide AS
        WITH counts AS (SELECT request_id,count(*) n FROM m_first GROUP BY request_id),
        extra AS (SELECT s.*,CASE WHEN favorite_rank IS NOT NULL THEN 3 WHEN recent_rank IS NOT NULL THEN 0
                    WHEN graph_rank IS NOT NULL THEN 1 WHEN als_rank IS NOT NULL THEN 4 ELSE 2 END retrieval_source,
            (coalesce(n,0)+row_number() OVER(PARTITION BY s.request_id ORDER BY rrf DESC,item_id))::INTEGER rank
            FROM m_scored s ANTI JOIN m_first USING(request_id,item_id) LEFT JOIN counts USING(request_id)
            QUALIFY rank<=200)
        SELECT * FROM m_first UNION ALL SELECT * FROM extra""")


def run(name, full, graph_variant, als_path, configs):
    key = name + ("_full" if full else "")
    source = ROOT/"artifacts"/"candidates"/key
    favorite = (ROOT/"artifacts"/"ranking"/"favorites"/name/"candidates" if full else ROOT/"artifacts"/"candidate_trials"/name/"favorite10")
    graph_base = ROOT/"artifacts"/"v2"/"personal13"/key/"graphs"/graph_variant
    output = ROOT/"artifacts"/"v2"/"merge15"/key
    output.mkdir(parents=True,exist_ok=True)
    con = connect(output/"work.duckdb", memory_limit="2500MB",threads=1)
    con.execute("SET temp_directory = ?",[str(output/"spill")])
    start = perf_counter()
    try:
        history, cutoff, target, _ = bind_fold(con,name,sample=not full)
        total=con.execute("SELECT count(*) FROM requests").fetchone()[0]
        pop_path=output/"pop200.parquet"
        if not pop_path.exists():
            ensure_stats(con,name,history,cutoff,resume=True)
            popularity.prepare_ranking(con,k=200)
            popularity.build_pool(con,"favorite_1d")
            export(con,"b_pool",pop_path)
        view(con,"m_pop",pop_path)
        view(con,"m_requests",source/"requests.parquet")
        # Entire past-only favorite source, including C4's additional five favorites.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE m_favorites AS
            WITH favored AS (SELECT user_id,item_id,max(event_time_offset_us) t FROM history
                SEMI JOIN requests USING(user_id)
                WHERE event_type='favorite' AND event_time_offset_us<{cutoff} GROUP BY user_id,item_id)
            SELECT r.request_id,f.item_id,row_number() OVER(PARTITION BY r.request_id ORDER BY t DESC,f.item_id) favorite_rank
            FROM favored f JOIN catalog c USING(item_id) JOIN requests r USING(user_id,microcat_id,region_id)
            ANTI JOIN blocked_pairs b ON f.user_id=b.user_id AND f.item_id=b.item_id
            WHERE f.item_id<>r.anchor_item_id QUALIFY favorite_rank<=15""")
        if als_path:
            view(con,"m_als",als_path)
        else:
            con.execute("CREATE OR REPLACE TEMP TABLE m_als AS SELECT NULL::BIGINT request_id,NULL::BIGINT item_id,NULL::BIGINT rank,NULL::DOUBLE score WHERE false")
        truth=con.execute(f"""WITH t AS (SELECT t.request_id,t.item_id,r.user_id FROM read_parquet({sql_path(target)}) t JOIN requests r USING(request_id)),
            seen AS (SELECT DISTINCT h.user_id,h.item_id FROM history h SEMI JOIN t USING(user_id,item_id)
                     WHERE event_type='view' AND event_time_offset_us<{cutoff})
            SELECT t.request_id,t.item_id,s.user_id IS NOT NULL AS seen FROM t LEFT JOIN seen s USING(user_id,item_id)""").df()
        con.register("positive_ids",truth[["request_id"]].drop_duplicates())
        experiments=[(c,"quota") for c in configs]+[("C0","rrf")]
        for bucket in range(16):
            con.execute(f"""CREATE OR REPLACE TEMP TABLE m_q AS SELECT r.* FROM m_requests r
                SEMI JOIN positive_ids USING(request_id) WHERE bucket={bucket}""")
            view(con,"m_personal",source/"personal"/f"part-{bucket:02d}.parquet")
            view(con,"m_graph",graph_base/f"part-{bucket:02d}.parquet")
            create_union(con,cutoff)
            for config,method in experiments:
                select(con,config,method)
                for pool,table in ((100,"m_first"),(200,"m_wide")):
                    export(con,table,output/f"{config}_{method}_w{pool}"/f"part-{bucket:02d}.parquet")
            print(f"merge15 {key} {bucket+1}/16",flush=True)
        results=[]
        for config,method in experiments:
            for pool in (100,200):
                variant=f"{config}_{method}_w{pool}"
                folder=output/variant
                cand=con.execute(f"SELECT request_id,item_id,rank,-rank AS score FROM read_parquet({sql_path(folder/'part-*.parquet')})").df()
                metrics=evaluate_candidates(cand,truth,ks=(10,100,200),total_requests=total)
                first=evaluate_candidates(cand[cand["rank"]<=100],truth,total_requests=total)
                metrics["unseen_coverage_first100"]=first["unseen_candidate_coverage"]
                metrics["oracle_first100"]=first["oracle_ndcg_at_10_nonempty"]
                results.append({"name":variant,"metrics":metrics})
                print(variant, metrics["recall_at_100_nonempty"], metrics["recall_at_200_nonempty"], flush=True)
        save_report(comparison_report(results,baseline="C0_quota_w100",context={"fold":name,"full":full,
            "graph_variant":graph_variant,"seconds":perf_counter()-start}),output/"comparison.json")
    finally:
        con.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold",choices=("m72h","m48h"),required=True)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--graph-variant",default="P5F3")
    parser.add_argument("--als",type=Path)
    args=parser.parse_args()
    run(args.fold,args.full,args.graph_variant,args.als,tuple(CONFIGS) if args.als else ("C0","C1"))


if __name__=="__main__":
    main()
