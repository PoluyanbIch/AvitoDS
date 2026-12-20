"""Publish the main answer using the already validated V2 control model."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
from catboost import CatBoostRanker

from .baseline import bind_submission_requests,check_csv,sha256,view
from .rank_features import FEATURES
from .up_rank_prepare import prepare
from .validation import ROOT,connect,sql_path,write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"urgent_main"


def main():
    started=perf_counter()
    decision_path=ART/"v2"/"stage20"/"comparison.json"
    if not decision_path.exists():
        decision_path=ROOT/"models"/"selection.json"
    decision=json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision["accepted"]:
        raise ValueError("V2 not accepted")
    config=decision["configuration"]
    ranker=config["ranker"]
    if config["method"]!="single" or ranker["columns"]!=FEATURES:
        raise ValueError("Urgent main runner expects the validated single base-feature model")
    seed=config["seeds"][0]
    model_path=ART/"v2"/"stage20"/f"seed{seed}"/f"{ranker['variant']}_seed{seed}_l2{ranker['l2']}.cbm"
    if not model_path.exists():
        model_path=ROOT/"models"/"v2.cbm"
    if "published_model_sha256" in decision and sha256(model_path)!=decision["published_model_sha256"]:
        raise ValueError("Bundled model checksum mismatch")
    als_dir=ART/"v2"/"als14"/"submission_main"
    als_path=als_dir/"als_f64.parquet"
    OUT.mkdir(parents=True,exist_ok=True)
    if not als_path.exists():
        subprocess.run([sys.executable,"-m","recsys.up_als14","--fold","submission","--full","--segment-fraction","0.4",
            "--factors","64","--output",str(als_dir),"--source-only","--main-only","--resume"],cwd=ROOT,check=True)
    features=prepare("submission","C0","rrf",ranker["pool"],als_path,True,main_only=True)
    model=CatBoostRanker()
    model.load_model(str(model_path))
    con=connect(OUT/"work.duckdb",memory_limit="2500MB",threads=1)
    con.execute("SET temp_directory = ?",[str(OUT/"spill")])
    try:
        predictions=[]
        selected=",".join(dict.fromkeys(["request_id","item_id","rank",*FEATURES]))
        for part in sorted(features.glob("part-*.parquet")):
            frame=con.execute(f"SELECT {selected} FROM read_parquet({sql_path(part)})").df()
            if frame.empty:
                continue
            frame["score"]=model.predict(frame[FEATURES],thread_count=2)
            frame=frame.sort_values(["request_id","score","rank","item_id"],ascending=[True,False,True,True])
            predictions.append(frame.groupby("request_id",sort=False).head(10)[["request_id","item_id","rank","score"]])
            print(f"main predictions {part.name}",flush=True)
        con.register("v2_predictions",pd.concat(predictions,ignore_index=True))
        view(con,"catalog",ROOT/"public_dataset"/"catalog.parquet")
        bind_submission_requests(con,"requests.parquet")
        view(con,"history",ROOT/"public_dataset"/"history.parquet")
        con.execute("""CREATE OR REPLACE VIEW blocked_pairs AS SELECT user_id,item_id,
            min(event_time_offset_us) first_contact_offset_us FROM history
            WHERE event_type='first_text_message' AND event_time_offset_us<0 GROUP BY user_id,item_id""")
        answer=OUT/"answer.csv"
        temporary=answer.with_suffix(".tmp.csv")
        con.execute(f"""COPY (WITH ranked AS (SELECT request_id,string_agg(item_id::VARCHAR,' ' ORDER BY score DESC,rank,item_id) item_ids
            FROM v2_predictions GROUP BY request_id)
            SELECT r.request_id,coalesce(p.item_ids,'') item_ids FROM requests r LEFT JOIN ranked p USING(request_id)
            ORDER BY r.request_id) TO {sql_path(temporary)} (FORMAT CSV,HEADER true,DELIMITER ',')""")
        temporary.replace(answer)
        if answer.stat().st_size>5_000_000:
            raise ValueError("Main submission exceeds file size limit")
        checks=check_csv(con,answer,None,{"requests":31038})
        destination=ROOT/"answer.csv"
        backup=OUT/"previous_answer.csv"
        if destination.exists() and not backup.exists():
            shutil.copyfile(destination,backup)
        tmp=destination.with_suffix(".csv.tmp")
        shutil.copyfile(answer,tmp)
        tmp.replace(destination)
        write_json(OUT/"result.json",{"selected":"V2","model":str(model_path),"model_sha256":sha256(model_path),
            "model_training_dates":decision["training_dates"],"retrained_on_m24h":False,
            "answer_bytes":answer.stat().st_size,"answer_sha256":sha256(answer),"checks":checks,"seconds":perf_counter()-started,
            "extra_status":"V1 retained pending full V2 reranking"})
        print("V2 main answer verified and published locally",flush=True)
    finally:
        con.close()


if __name__=="__main__":
    main()
