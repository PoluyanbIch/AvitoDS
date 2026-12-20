"""Fit the accepted configuration, generate and verify local submission files."""
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool

from .baseline import sha256
from .rank_features import FEATURES
from .rank_submit import submit
from .up_rank_fit import RANKERS,cutoff_recency_weights
from .up_rank_prepare import prepare
from .up_rank_extra_features import build_extra_features
from .up_stage16 import select_training_groups
from .up_stage20 import load_selected
from .validation import ROOT,connect,write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage21"


def train_final(folds,columns,ranker,seed,path):
    loss,depth,rate,_=RANKERS[ranker["variant"]]
    frames=[]; labels=[]; groups=[]; weights=[]
    offset=0
    for i,fold in enumerate(folds):
        mask=fold.train_mask()
        frames.append(fold.x.loc[mask,columns])
        labels.append(fold.y[mask])
        groups.append(fold.group[mask]+offset)
        weights.append(cutoff_recency_weights(fold,24*i,ranker["decay"])[mask])
        offset+=len(fold.queries)
    training=Pool(pd.concat(frames,ignore_index=True),label=np.concatenate(labels),
                  group_id=np.concatenate(groups),group_weight=np.concatenate(weights),thread_count=2)
    del frames,labels,groups,weights
    train_dir=path.parent/f"catboost_final_seed{seed}"
    train_dir.mkdir(parents=True,exist_ok=True)
    model=CatBoostRanker(iterations=ranker["trees"],loss_function=loss,depth=depth,learning_rate=rate,
                         l2_leaf_reg=ranker["l2"],random_seed=seed,thread_count=2,task_type="CPU",
                         allow_writing_files=True,train_dir=str(train_dir.resolve()),save_snapshot=True,
                         snapshot_file=str((train_dir/"training.snapshot").resolve()),snapshot_interval=120,
                         verbose=False,eval_metric="NDCG:top=10")
    start=perf_counter()
    print(f"final CatBoost seed={seed}, rows={training.num_row()}",flush=True)
    model.fit(training)
    path.parent.mkdir(parents=True,exist_ok=True)
    model.save_model(str(path))
    importance=model.get_feature_importance(type="PredictionValuesChange",data=training,thread_count=2)
    info={"seed":seed,"rows":training.num_row(),"seconds":perf_counter()-start,"sha256":sha256(path),
          "feature_importance":dict(sorted(zip(columns,map(float,importance)),key=lambda item:-item[1]))}
    write_json(path.with_suffix(".json"),info)
    return info


def run():
    decision=json.loads((ART/"v2"/"stage20"/"comparison.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True,exist_ok=True)
    if not decision["accepted"]:
        old=json.loads((ART/"v2"/"v1"/"manifest.json").read_text(encoding="utf-8"))
        for name in ("answer.csv","answer_extra.csv"):
            if sha256(ROOT/name)!=old["files"][name]["sha256"]:
                raise ValueError(f"V1 response changed: {name}")
        write_json(OUT/"result.json",{"selected":"V1","verified":True})
        return
    selection=decision["configuration"]
    ranker=selection["ranker"]
    columns,pool=ranker["columns"],ranker["pool"]
    dates=["m24h",*decision["training_dates"]]
    limit=decision["training_group_limit_per_fold"]
    models=[]
    info=[]
    pending=[]
    for seed in selection["seeds"]:
        path=OUT/f"final_seed{seed}.cbm"
        models.append(path)
        if not path.exists() or not path.with_suffix(".json").exists():
            pending.append((seed,path))
        else:
            info.append(json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))
    if pending:
        # Preserve the validated per-date group budget while adding matured dates.
        folds=[select_training_groups(load_selected(name,columns),limit,pool) for name in dates]
        for seed,path in pending:
            info.append(train_final(folds,columns,ranker,seed,path))
        del folds
    write_json(OUT/"models.json",{"training_dates":dates,"group_limit":limit,"models":info,"configuration":selection})
    als_dir=ART/"v2"/"als14"/"submission"
    als_path=als_dir/"als_f64.parquet"
    if not als_path.exists():
        subprocess.run([sys.executable,"-m","recsys.up_als14","--fold","submission","--full","--segment-fraction","0.4",
                        "--factors","64","--output",str(als_dir),"--source-only","--resume"],cwd=ROOT,check=True)
    base=prepare("submission","C0","rrf",pool,als_path,True)
    requests=ART/"v2"/"sources"/"submission"/"requests.parquet"
    feature_dir=base
    if set(columns)!=set(FEATURES):
        from .up_rank_extra_features import GROUPS
        selected_groups=[g for g,fields in GROUPS.items() if set(fields)&set(columns)]
        feature_dir=OUT/"features_extra"
        con=connect(OUT/"extra_features.duckdb",memory_limit="2500MB",threads=1)
        con.execute("SET temp_directory = ?",[str(OUT/"spill")])
        try:
            source=base.parent/"candidates"
            graph=ART/"v2"/"rank_data"/"submission"/"graphs"/"P5F3"
            build_extra_features(con,0,ROOT/"public_dataset"/"history.parquet",ROOT/"public_dataset"/"catalog.parquet",
                base,requests,feature_dir,selected_groups,source,graph)
        finally:
            con.close()
    con=connect(OUT/"submit.duckdb",memory_limit="2500MB",threads=1)
    try:
        report=submit(con,feature_dir,requests,models[0] if selection["method"]=="single" else None,
                      columns,OUT/"submission",True,
                      ensemble_paths=models if selection["method"]!="single" else None,
                      ensemble_method=selection["method"])
    finally:
        con.close()
    write_json(OUT/"result.json",{"selected":"V2","models":info,"training_dates":dates,"submission":report})
    print("stage21 submission verified",flush=True)


if __name__=="__main__":
    run()
