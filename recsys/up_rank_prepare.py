"""Prepare fixed personalized candidates and base rank features for one cutoff."""
import argparse
from pathlib import Path

from . import up_merge15, up_personal13
from .baseline import view, read_json, fingerprint
from .candidate_graph import export
from .rank_features import build_features
from .up_sources import build_sources
from .validation import ROOT, connect, sql_path, write_json

OUT = ROOT / "artifacts" / "v2" / "rank_data"


def prepare(name, config, method, pool, als_path=None, resume=True, main_only=False):
    test = name == "submission"
    val_root = ROOT/"artifacts"/"validation"
    if not test and not (val_root/name/"manifest.json").exists():
        val_root = ROOT/"artifacts"/"v2"/"validation"
    source = build_sources(name, positive_only=not test, validation_root=val_root, resume=resume,main_only=main_only)
    work = OUT/("submission_main" if main_only else name)
    work.mkdir(parents=True,exist_ok=True)
    dest=work/f"{config}_{method}_w{pool}"
    candidates=dest/"candidates"
    features=dest/"features"
    candidate_manifest=dest/"candidates.json"
    old_key={"name":name,"config":config,"method":method,"pool":pool,"als":str(als_path) if als_path else None}
    key={**old_key,"requests_artifact":fingerprint(source/"requests.parquet"),
         "recent_artifact":fingerprint(source/"recent.parquet"),
         "pop_artifact":fingerprint(source/"pop200.parquet"),
         "als_artifact":fingerprint(als_path) if als_path else None}
    con=connect(work/"work.duckdb",memory_limit="2500MB",threads=1)
    con.execute("SET temp_directory = ?",[str(work/"spill")])
    try:
        if test:
            history=ROOT/"public_dataset"/"history.parquet"
            cutoff=0
            view(con,"catalog",ROOT/"public_dataset"/"catalog.parquet")
            view(con,"history",history)
            view(con,"requests",source/"requests.parquet")
            con.execute("""CREATE OR REPLACE TABLE v2_blocks AS SELECT user_id,item_id,
                min(event_time_offset_us) first_contact_offset_us FROM history
                WHERE event_type='first_text_message' AND event_time_offset_us<0 GROUP BY user_id,item_id""")
            con.execute("CREATE OR REPLACE VIEW blocked_pairs AS SELECT * FROM v2_blocks")
        else:
            data=val_root/name
            manifest=read_json(data/"manifest.json")
            history=(data/manifest["history_path"]).resolve()
            cutoff=manifest["fold"]["cutoff_us"]
            for table,path in (("history",history),("catalog",data/"catalog.parquet"),
                               ("requests",source/"requests.parquet"),("blocked_pairs",data/"blocked_pairs.parquet")):
                view(con,table,path)
        previous=read_json(candidate_manifest) if resume and candidate_manifest.exists() else {}
        done=(previous==old_key and len(list(candidates.glob("part-*.parquet")))==16) or (
            previous.get("key") in (key,old_key) and previous.get("parts") and all((candidates/p).exists() for p in previous["parts"]))
        if not done:
            build_key=dest/"build_key.json"
            if resume and build_key.exists() and read_json(build_key)!=key:
                raise ValueError(f"Candidate source changed for {dest}")
            write_json(build_key,key)
            graph_path=work/"graphs"
            up_personal13.build_personal_graphs(con,source,graph_path,cutoff,resume)
            up_personal13.materialize_request_rankings(con,source,graph_path,"P5F3",resume)
            view(con,"m_requests",source/"requests.parquet")
            view(con,"m_pop",source/"pop200.parquet")
            con.execute(f"""CREATE OR REPLACE TEMP TABLE v2_favored AS
                SELECT user_id,item_id,max(event_time_offset_us) t FROM history
                SEMI JOIN requests USING(user_id)
                WHERE event_type='favorite' AND event_time_offset_us<{cutoff} GROUP BY user_id,item_id""")
            con.execute("""CREATE OR REPLACE TEMP TABLE v2_favored_catalog AS
                SELECT f.*,c.microcat_id,c.region_id FROM v2_favored f JOIN catalog c USING(item_id)
                SEMI JOIN requests r USING(user_id,microcat_id,region_id)""")
            con.execute("""CREATE OR REPLACE TEMP TABLE m_favorites AS
                SELECT r.request_id,f.item_id,row_number() OVER(PARTITION BY r.request_id ORDER BY t DESC,f.item_id) favorite_rank
                FROM v2_favored_catalog f JOIN requests r USING(user_id,microcat_id,region_id)
                ANTI JOIN blocked_pairs b ON f.user_id=b.user_id AND f.item_id=b.item_id
                WHERE f.item_id<>r.anchor_item_id QUALIFY favorite_rank<=15""")
            if als_path:
                view(con,"m_als",als_path)
            else:
                con.execute("CREATE OR REPLACE TEMP TABLE m_als AS SELECT NULL::BIGINT request_id,NULL::BIGINT item_id,NULL::BIGINT rank,NULL::DOUBLE score WHERE false")
            part_names=[]
            for bucket in range(16):
                view(con,"m_personal",source/"personal"/f"part-{bucket:02d}.parquet")
                view(con,"m_graph",graph_path/"P5F3"/f"part-{bucket:02d}.parquet")
                bounds=con.execute(f"SELECT min(query_index),max(query_index) FROM m_requests WHERE bucket={bucket}").fetchone()
                if bounds[0] is None:
                    continue
                chunk=2048 if test else bounds[1]-bounds[0]+1
                for start in range(bounds[0],bounds[1]+1,chunk):
                    filename=f"part-{bucket:02d}-{start:08d}.parquet" if test else f"part-{bucket:02d}.parquet"
                    part_names.append(filename)
                    if resume and (candidates/filename).exists():
                        continue
                    con.execute(f"""CREATE OR REPLACE TEMP TABLE m_q AS SELECT * FROM m_requests
                        WHERE bucket={bucket} AND query_index BETWEEN {start} AND {start+chunk-1}""")
                    up_merge15.create_union(con,cutoff)
                    up_merge15.select(con,config,method)
                    export(con,"m_wide" if pool==200 else "m_first",candidates/filename)
                print(f"{name} candidate bucket {bucket+1}/16",flush=True)
            write_json(candidate_manifest,{"key":key,"parts":part_names})
        build_features(con,name,candidates,source/"requests.parquet",features,resume,
                       validation_root=val_root)
    finally:
        con.close()
    return features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--config",default="C0",choices=up_merge15.CONFIGS)
    parser.add_argument("--method",default="quota",choices=("quota","rrf"))
    parser.add_argument("--pool",type=int,default=100,choices=(100,200))
    parser.add_argument("--als",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    print(prepare(args.name,args.config,args.method,args.pool,args.als,args.resume))


if __name__=="__main__":
    main()
