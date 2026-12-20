"""Prepare selected V2 rank data and compare training dates and candidate budget."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import rank_experiment as legacy
from .rank_features import FEATURES, build_features
from .up_rank_prepare import prepare
from .up_rank_fit import fit_experiment
from .validation import ROOT, connect, write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage16"
DATES=("m72h","m96h","m120h","m144h")


def paths(name):
    val=ART/"validation"/name
    if not val.exists():
        val=ART/"v2"/"validation"/name
    if name=="m48h":
        feature=ART/"v2"/"rank_data"/name/"C0_rrf_w200"/"features"
    else:
        feature=ART/"v2"/"rank_data"/name/"C0_rrf_w200"/"features"
    return feature,val/"requests.parquet",val/"targets.parquet"


def prepare_fold(name):
    als_dir=ART/"v2"/"als14"/(name+"_full")
    als_path=als_dir/"als_f64.parquet"
    if not als_path.exists():
        subprocess.run([sys.executable,"-m","recsys.up_als14","--fold",name,"--full",
            "--segment-fraction","0.4","--factors","64","--output",str(als_dir),"--source-only","--resume"],
            cwd=ROOT,check=True)
    if name=="m48h":
        # Stage 15 already produced the same complete retained groups.
        candidates=ART/"v2"/"merge15"/"m48h_full"/"C0_rrf_w200"
        requests=ART/"candidates"/"m48h_full"/"requests.parquet"
        output=paths(name)[0]
        output.parent.mkdir(parents=True,exist_ok=True)
        con=connect(output.parent/"feature_work.duckdb",memory_limit="2500MB",threads=1)
        try:
            build_features(con,name,candidates,requests,output,True)
        finally:
            con.close()
    else:
        prepare(name,"C0","rrf",200,als_path,True)
    print(f"stage16 features ready: {name}",flush=True)


def select_training_groups(fold, limit, pool=200):
    # Hash query IDs for stable, label-independent ordering of complete groups.
    eligible=np.unique(fold.group[fold.train_mask()])
    if limit is not None and len(eligible)>limit:
        ids=fold.queries.request_id.iloc[eligible]
        hashes=pd.util.hash_pandas_object(ids,index=False).to_numpy()
        eligible=eligible[np.argsort(hashes,kind="stable")[:limit]]
    mask=np.isin(fold.group,eligible)&(fold.x["rank"].to_numpy()<=pool)
    return legacy.FoldData(fold.x.loc[mask].reset_index(drop=True),fold.y[mask],fold.items[mask],
                           fold.group[mask],fold.queries,fold.user_counts)


def limit_pool(fold,pool):
    mask=fold.x["rank"].to_numpy()<=pool
    return legacy.FoldData(fold.x.loc[mask].reset_index(drop=True),fold.y[mask],fold.items[mask],
                           fold.group[mask],fold.queries,fold.user_counts)


def load(name,columns=FEATURES):
    con=connect(memory_limit="2500MB",threads=1)
    try:
        return legacy.load_data(con,*paths(name),columns)
    finally:
        con.close()


def run_experiments(limit):
    OUT.mkdir(parents=True,exist_ok=True)
    dev=load("m48h")
    folds=[select_training_groups(load(name),limit) for name in DATES]
    configs=[
        ("two_dates_100",2,100,None),
        ("two_dates_200",2,200,None),
        ("four_dates_200",4,200,None),
        ("four_dates_200_decay",4,200,72),
    ]
    results=[]
    for label,num,pool,decay in configs:
        folder=OUT/label
        meta=folder/"R0_s42_l25.json"
        if meta.exists():
            report=json.loads(meta.read_text(encoding="utf-8"))
        else:
            selected=[limit_pool(f,pool) for f in folds[:num]]
            report=fit_experiment(selected,limit_pool(dev,pool),FEATURES,"R0",folder,
                                  ages_hours=[24*i for i in range(num)],half_life_hours=decay)
        results.append({"name":label,"dates":list(DATES[:num]),"pool":pool,"decay":decay,
                        "metrics":report["checkpoints"]["300"],"seconds":report.get("seconds")})
        write_json(OUT/"comparison.json",{"training_group_limit_per_fold":limit,"experiments":results})
    best=max(results,key=lambda r:r["metrics"]["ndcg_at_10_nonempty"])
    write_json(OUT/"selection.json",best)
    print("stage16 selected",best,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",nargs="*",choices=(*DATES,"m48h"))
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--group-limit",type=int,default=2000)
    args=parser.parse_args()
    for name in args.prepare or []:
        prepare_fold(name)
    if args.train:
        run_experiments(args.group_limit)


if __name__=="__main__":
    main()
