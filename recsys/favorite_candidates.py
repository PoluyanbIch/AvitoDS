"""One bounded trial adding the user's older favorites to stage 4 candidates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from . import candidate_graph as graph
from .baseline import DATA, fingerprint, log, read_json
from .validation import DAY_US, ROOT, connect, rows, sql_path, write_json

TOP_FAVORITES = 10


def generate(con, name: str, source: Path, output: Path, resume: bool,
             validation_root: Path | None = None) -> None:
    """Export candidates, prioritizing up to ten past favorites per request."""
    if name not in {"m144h", "m120h", "m96h", "m72h", "m48h", "m24h", "submission"}:
        raise ValueError(f"Unsupported context {name}")
    validation = (validation_root or ROOT / "artifacts" / "validation") / name
    cutoff = 0 if name == "submission" else read_json(validation / "manifest.json")["fold"]["cutoff_us"]
    request_path = source / "requests.parquet"
    catalog = DATA / "catalog.parquet" if name == "submission" else validation / "catalog.parquet"
    history = DATA / "history.parquet"
    contacts = None if name == "submission" else validation / "blocked_pairs.parquet"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    key = {"name": name, "cutoff_us": cutoff, "top_favorites": TOP_FAVORITES,
           "source": str(source.resolve()), "source_manifest": fingerprint(source / "recent20_graph60_pop" / "manifest.json"),
           "history": fingerprint(history), "requests": fingerprint(request_path),
           "catalog": fingerprint(catalog), "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = read_json(manifest_path) if resume and manifest_path.exists() else {}
    if manifest.get("key") != key:
        manifest = {"key": key, "status": "running", "parts": {}}

    if resume and manifest.get('status')=='complete' and manifest['parts'] and all(
            (output/file).exists() and (output/file).stat().st_size==info['bytes']
            for file,info in manifest['parts'].items()):
        return
    con.execute(f"CREATE OR REPLACE VIEW fav_requests AS SELECT * FROM read_parquet({sql_path(request_path)})")
    con.execute(f"CREATE OR REPLACE VIEW fav_catalog AS SELECT item_id,microcat_id,region_id FROM read_parquet({sql_path(catalog)}) WHERE region_id IS NOT NULL")
    con.execute(f"CREATE OR REPLACE VIEW fav_history AS SELECT user_id,item_id,event_time_offset_us FROM read_parquet({sql_path(history)}) WHERE event_type='favorite' AND event_time_offset_us<{cutoff}")
    if contacts is not None:
        con.execute(f"CREATE OR REPLACE VIEW fav_blocked AS SELECT user_id,item_id FROM read_parquet({sql_path(contacts)})")
    else:
        # For submission use all past first contacts directly from history.
        con.execute(f"""CREATE OR REPLACE VIEW fav_blocked AS SELECT user_id,item_id FROM read_parquet({sql_path(history)})
            WHERE event_type='first_text_message' AND event_time_offset_us<0""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE fav_excluded AS
        SELECT DISTINCT b.user_id,b.item_id FROM fav_blocked b SEMI JOIN fav_requests r USING(user_id)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE fav_all AS
        WITH candidates AS (
            SELECT user_id,item_id,max(event_time_offset_us) AS last_favorite_us
            FROM fav_history SEMI JOIN fav_requests USING(user_id)
            ANTI JOIN fav_excluded USING(user_id,item_id) GROUP BY user_id,item_id
        )
        SELECT r.request_id,f.item_id,f.last_favorite_us,
               row_number() OVER(PARTITION BY r.request_id ORDER BY f.last_favorite_us DESC,f.item_id) AS favorite_rank
        FROM candidates f JOIN fav_catalog c USING(item_id)
        JOIN fav_requests r USING(user_id,microcat_id,region_id)
        WHERE f.item_id<>r.anchor_item_id QUALIFY favorite_rank<={TOP_FAVORITES}""")
    parts = sorted((source / "recent20_graph60_pop").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError("Stage 4 source candidates are missing")
    for index, part in enumerate(parts):
        out = output / part.name
        old = manifest["parts"].get(part.name, {})
        if resume and out.exists() and old.get("bytes") == out.stat().st_size and old.get("source_bytes") == part.stat().st_size:
            continue
        con.execute(f"""CREATE OR REPLACE TEMP VIEW fav_base AS SELECT * FROM read_parquet({sql_path(part)})""")
        con.execute("""CREATE OR REPLACE TEMP TABLE fav_query_ids AS
            SELECT request_id FROM fav_base GROUP BY request_id""")
        con.execute("""CREATE OR REPLACE TEMP TABLE fav_additions AS
            SELECT * FROM fav_all SEMI JOIN fav_query_ids USING(request_id)""")
        con.execute(f"""CREATE OR REPLACE TEMP VIEW fav_popularity AS SELECT * FROM read_parquet({sql_path(source/'popularity.parquet')})""")
        # Build a complete candidate source union. The popularity pool supplies
        # replacement items when favorites or neighbors overlap.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE fav_output AS
            WITH request_meta AS (SELECT r.request_id,r.user_id,r.anchor_item_id,r.microcat_id,r.region_id
                FROM fav_requests r SEMI JOIN fav_query_ids q USING(request_id)),
            source_union AS (
                SELECT b.request_id,b.item_id,b.retrieval_source,b.source_mask,b.graph_score,b.co_users,b.co_views,
                    b.co_favorites,b.favorite_users,b.contact_users,b.graph_rank,b.popularity_rank,b.recent_rank,
                    b.recent_age_hours,a.favorite_rank,a.last_favorite_us
                FROM fav_base b LEFT JOIN fav_additions a USING(request_id,item_id)
                UNION ALL
                SELECT a.request_id,a.item_id,3,8,0.0,0,0,0,0,0,NULL,NULL,NULL,-1.0,a.favorite_rank,a.last_favorite_us
                FROM fav_additions a ANTI JOIN fav_base b USING(request_id,item_id)
                UNION ALL
                SELECT r.request_id,p.item_id,2,4,0.0,0,0,0,0,0,NULL,p.rank,NULL,-1.0,NULL,NULL
                FROM request_meta r JOIN fav_popularity p USING(microcat_id,region_id)
                ANTI JOIN fav_excluded x ON x.user_id=r.user_id AND x.item_id=p.item_id
                WHERE p.item_id<>r.anchor_item_id
            ), dedup AS (
                SELECT request_id,item_id,min(retrieval_source)::INTEGER AS retrieval_source,
                    bit_or(source_mask)::UTINYINT AS source_mask,max(graph_score)::DOUBLE AS graph_score,
                    max(co_users)::INTEGER AS co_users,max(co_views)::INTEGER AS co_views,
                    max(co_favorites)::INTEGER AS co_favorites,max(favorite_users)::INTEGER AS favorite_users,
                    max(contact_users)::INTEGER AS contact_users,min(graph_rank)::INTEGER AS graph_rank,
                    min(popularity_rank)::INTEGER AS popularity_rank,min(recent_rank)::INTEGER AS recent_rank,
                    max(recent_age_hours)::FLOAT AS recent_age_hours,min(favorite_rank)::INTEGER AS favorite_rank,
                    max(last_favorite_us)::BIGINT AS last_favorite_us
                FROM source_union GROUP BY request_id,item_id
            ), tagged AS (
                SELECT *, CASE WHEN favorite_rank IS NULL AND recent_rank IS NULL AND graph_rank IS NOT NULL
                    THEN row_number() OVER(PARTITION BY request_id,
                      (favorite_rank IS NULL AND recent_rank IS NULL AND graph_rank IS NOT NULL)
                      ORDER BY graph_rank,item_id) END AS graph_pos
                FROM dedup
            ), chosen AS (
                SELECT * REPLACE (CASE WHEN favorite_rank IS NOT NULL THEN 3
                    WHEN recent_rank IS NOT NULL THEN 0 WHEN graph_pos<=50 THEN 1 ELSE 2 END AS retrieval_source)
                FROM tagged WHERE favorite_rank IS NOT NULL OR recent_rank IS NOT NULL
                    OR graph_pos<=50 OR popularity_rank IS NOT NULL
            )
            SELECT * EXCLUDE(graph_pos,last_favorite_us) REPLACE(
                (source_mask | CASE WHEN favorite_rank IS NOT NULL THEN 8 ELSE 0 END)::UTINYINT AS source_mask),
                row_number() OVER(PARTITION BY request_id ORDER BY
                  CASE WHEN retrieval_source=3 THEN -1 ELSE retrieval_source END,
                  CASE retrieval_source WHEN 0 THEN recent_rank WHEN 1 THEN graph_rank
                      WHEN 2 THEN popularity_rank ELSE favorite_rank END,item_id)::INTEGER AS rank
            FROM chosen QUALIFY rank<=100
        """)
        if con.execute("""SELECT count(*) FROM (
            SELECT request_id,count(*) n FROM fav_base GROUP BY request_id
            EXCEPT SELECT request_id,count(DISTINCT item_id) FROM fav_output GROUP BY request_id
        )""").fetchone()[0]:
            raise AssertionError('Changed candidate count or duplicated item')
        graph.export(con,"fav_output",out)
        manifest["parts"][part.name] = {"bytes":out.stat().st_size,"source_bytes":part.stat().st_size,
            "requests":con.execute("SELECT count(DISTINCT request_id) FROM fav_output").fetchone()[0],
            "candidates":con.execute("SELECT count(*) FROM fav_output").fetchone()[0]}
        write_json(manifest_path,manifest)
        if index % 20 == 0:
            log(f"{name}: favorite trial {index+1}/{len(parts)}")
    manifest["status"]="complete"
    manifest["completed_at_utc"]=datetime.now(timezone.utc).isoformat()
    manifest["parts_total"]=len(parts)
    write_json(manifest_path,manifest)


def evaluate(name: str, folder: Path) -> dict:
    validation=ROOT/"artifacts"/"validation"/name
    target=validation/"targets_sample.parquet"
    con=connect(":memory:",memory_limit="800MB",threads=1)
    try:
        con.execute(f"CREATE VIEW truth AS SELECT * FROM read_parquet({sql_path(target)})")
        con.execute(f"CREATE VIEW candidate AS SELECT * FROM read_parquet({sql_path(folder/'part-*.parquet')})")
        result=rows(con,"""WITH relevant AS (SELECT request_id,count(*) AS relevant FROM truth GROUP BY request_id),
        matched AS (SELECT request_id,count(*) AS k FROM candidate INNER JOIN truth USING(request_id,item_id)
                    GROUP BY request_id),
        per AS (SELECT request_id,relevant,coalesce(k,0) AS hits FROM relevant LEFT JOIN matched USING(request_id))
        SELECT count(*) AS positive_requests,sum(hits) AS hits,
            avg(hits::DOUBLE/relevant) AS recall_at_100_nonempty FROM per""")[0]
        base=read_json(ROOT/"artifacts"/"candidates"/name/"recent20_graph60_pop"/"manifest.json")["result"]["metrics"]
        result["baseline_recall_at_100_nonempty"]=base["recall_at_100_nonempty"]
        result["delta_recall_at_100_nonempty"]=result["recall_at_100_nonempty"]-base["recall_at_100_nonempty"]
        result["name"]=name
        return result
    finally:
        con.close()


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if not args.trial:
        parser.error("--trial runs the bounded m72h/m48h experiment")
    reports={}
    con=connect(":memory:",memory_limit="800MB",threads=1)
    try:
        for name in ("m72h","m48h"):
            source=ROOT/"artifacts"/"candidates"/name
            output=ROOT/"artifacts"/"candidate_trials"/name/"favorite10"
            generate(con,name,source,output,args.resume)
            reports[name]=evaluate(name,output)
    finally:
        con.close()
    requests=sum(read_json(ROOT/"artifacts"/"candidates"/n/"recent20_graph60_pop"/"manifest.json")["result"]["metrics"]["requests"] for n in reports)
    positives=sum(r["positive_requests"] for r in reports.values())
    base=sum(r["baseline_recall_at_100_nonempty"]*r["positive_requests"] for r in reports.values())/positives
    trial=sum(r["recall_at_100_nonempty"]*r["positive_requests"] for r in reports.values())/positives
    result={"status":"complete","folds":reports,"pooled":{"requests":requests,"positive_requests":positives,
        "baseline_recall_at_100_nonempty":base,"trial_recall_at_100_nonempty":trial,
        "delta":trial-base,"threshold":0.005,"keep_trial":trial-base>=0.005}}
    write_json(ROOT/"reports"/"favorite_trial.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
