"""Evaluate seed ensembles on the fixed stage 18 training budget."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from catboost import CatBoostRanker

from .up_stage16 import select_training_groups,limit_pool
from .up_stage17 import load_extra
from .up_rank_fit import fit_experiment,score_fold,ensemble_predictions
from .validation import ROOT,write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage19"


def run():
    selected=json.loads((ART/"v2"/"stage18"/"selection.json").read_text(encoding="utf-8"))
    limit=json.loads((ART/"v2"/"stage16"/"comparison.json").read_text(encoding="utf-8"))["training_group_limit_per_fold"]
    dates,pool,columns,decay,variant,trees,l2=(selected[k] for k in ("dates","pool","columns","decay","variant","trees","l2"))
    dev=limit_pool(load_extra("m48h",columns),pool)
    train=[select_training_groups(load_extra(n,columns),limit,pool) for n in dates]
    preds=[]
    results=[]
    prediction_times=[]
    for seed in (42,43,44):
        if seed==42:
            path=Path(selected["folder"])/f"{variant}_seed42_l2{l2}.cbm"
        else:
            folder=OUT/f"seed{seed}"
            path=folder/f"{variant}_seed{seed}_l2{l2}.cbm"
            if not path.exists():
                fit_experiment(train,dev,columns,variant,folder,seed=seed,l2=l2,
                    ages_hours=[24*i for i in range(len(dates))],half_life_hours=decay,checkpoints=(trees,))
        model=CatBoostRanker()
        model.load_model(str(path))
        started=perf_counter()
        pred=np.asarray(model.predict(dev.x.loc[:,columns],ntree_end=trees,thread_count=2))
        elapsed=perf_counter()-started
        prediction_times.append(elapsed)
        preds.append(pred)
        results.append({"name":f"seed{seed}","metrics":dev.metrics(score_fold(dev,pred)),
                        "prediction_seconds":elapsed})
    for method in ("mean","rank"):
        started=perf_counter()
        prediction=ensemble_predictions(preds,dev.group,method)
        elapsed=sum(prediction_times)+perf_counter()-started
        results.append({"name":method,"seeds":[42,43,44],"method":method,
                        "metrics":dev.metrics(score_fold(dev,prediction)),"prediction_seconds":elapsed})
    best_two=sorted(range(3),key=lambda i:-results[i]["metrics"]["ndcg_at_10_nonempty"])[:2]
    started=perf_counter()
    prediction=ensemble_predictions([preds[i] for i in best_two],dev.group,"rank")
    elapsed=sum(prediction_times[i] for i in best_two)+perf_counter()-started
    results.append({"name":"rank_two","method":"rank","seeds":[42+i for i in best_two],
                    "metrics":dev.metrics(score_fold(dev,prediction)),"prediction_seconds":elapsed})
    best_single=max(results[:3],key=lambda r:r["metrics"]["ndcg_at_10_nonempty"])
    eligible=[r for r in results[3:] if r["prediction_seconds"]<=3*best_single["prediction_seconds"]]
    best_ensemble=max(eligible,key=lambda r:r["metrics"]["ndcg_at_10_nonempty"]) if eligible else None
    if best_ensemble is not None and best_ensemble["metrics"]["ndcg_at_10_nonempty"]-best_single["metrics"]["ndcg_at_10_nonempty"]>=.002:
        chosen={"method":best_ensemble["method"],"seeds":best_ensemble["seeds"]}
    else:
        chosen={"method":"single","seeds":[int(best_single["name"][4:])]}
    chosen.update({"ranker":selected,"results":results})
    write_json(OUT/"selection.json",chosen)
    print("stage19 selected",chosen["method"],chosen["seeds"],flush=True)


if __name__=="__main__":
    run()
