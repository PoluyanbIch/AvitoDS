"""Freeze V2, evaluate the reused m24h control, and gate final model selection."""
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker

from . import rank_experiment as legacy
from .rank_features import FEATURES
from .up_rank_fit import fit_experiment, score_fold, ensemble_predictions
from .up_stage16 import prepare_fold, select_training_groups, limit_pool, load
from .up_stage17 import load_extra, prepare_extra
from .validation import ROOT, connect, write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage20"


def load_selected(name,columns):
    if set(columns)==set(FEATURES):
        return load(name,columns)
    return load_extra(name,columns)


def run():
    frozen_path=OUT/"frozen.json"
    if frozen_path.exists():
        selection=json.loads(frozen_path.read_text(encoding="utf-8"))
    else:
        selection=json.loads((ART/"v2"/"stage19"/"selection.json").read_text(encoding="utf-8"))
        write_json(frozen_path,selection)
    ranker=selection["ranker"]
    columns,pool,decay,variant,trees,l2=(ranker[k] for k in ("columns","pool","decay","variant","trees","l2"))
    # Freeze all choices before opening the latest validation slice.
    prepare_fold("m24h")
    if set(columns)!=set(FEATURES):
        prepare_extra("m24h")
    dev=limit_pool(load_selected("m24h",columns),pool)
    limit=json.loads((ART/"v2"/"stage16"/"comparison.json").read_text(encoding="utf-8"))["training_group_limit_per_fold"]
    dates=["m48h",*ranker["dates"]]
    train=[select_training_groups(load_selected(n,columns),limit,pool) for n in dates]
    predictions=[]
    for seed in selection["seeds"]:
        directory=OUT/f"seed{seed}"
        model_path=directory/f"{variant}_seed{seed}_l2{l2}.cbm"
        if not model_path.exists():
            fit_experiment(train,dev,columns,variant,directory,seed=seed,l2=l2,
                ages_hours=[24*i for i in range(len(dates))],half_life_hours=decay,checkpoints=(trees,))
        model=CatBoostRanker()
        model.load_model(str(model_path))
        predictions.append(np.asarray(model.predict(dev.x.loc[:,columns],ntree_end=trees,thread_count=2)))
    method=selection["method"]
    prediction=predictions[0] if method=="single" else ensemble_predictions(predictions,dev.group,method)
    scores=score_fold(dev,prediction)
    metrics=dev.metrics(scores)
    con=connect(memory_limit="2500MB",threads=1)
    try:
        val=ART/"validation"/"m24h"
        old=legacy.load_data(con,ART/"ranking"/"favorites"/"m24h"/"features",
              val/"requests.parquet",val/"targets.parquet",FEATURES)
    finally:
        con.close()
    model=CatBoostRanker()
    model.load_model(str(ART/"v2"/"v1"/"artifacts"/"ranking"/"holdout.cbm"))
    base=old.scores(np.asarray(model.predict(old.x.loc[:,FEATURES],thread_count=2)))
    base_metrics=old.metrics(base)
    if not old.queries.request_id.equals(dev.queries.request_id) or not old.user_counts.equals(dev.user_counts):
        raise ValueError("V1 and V2 evaluation groups differ")
    if abs(base_metrics["ndcg_at_10_nonempty"]-.20916542720959344)>1e-8:
        raise ValueError("V1 holdout baseline failed to reproduce")
    interval=legacy.bootstrap(dev,base,scores)
    delta=metrics["ndcg_at_10_nonempty"]-base_metrics["ndcg_at_10_nonempty"]
    accepted=delta>=.003 and interval["ci95_all"][0]>0
    result={"accepted":accepted,"selected":"V2" if accepted else "V1","v1":base_metrics,"v2":metrics,
            "delta_ndcg_nonempty":delta,"bootstrap":interval,"training_dates":dates,
            "training_group_limit_per_fold":limit,"reused_holdout":True,"configuration":selection,
            "diagnostics":{"v1":legacy.diagnostics(old,base),"v2":legacy.diagnostics(dev,scores)}}
    write_json(OUT/"comparison.json",result)
    print("stage20",result,flush=True)


if __name__=="__main__":
    run()
