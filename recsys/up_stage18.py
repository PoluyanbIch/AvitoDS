"""Screen rankers and regularization, confirm on the common training budget."""
import json
from pathlib import Path

from .up_stage16 import select_training_groups, limit_pool
from .up_stage17 import load_extra
from .up_rank_fit import fit_experiment, RANKERS
from .validation import ROOT, write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage18"


def run():
    selection=json.loads((ART/"v2"/"stage17"/"selection.json").read_text(encoding="utf-8"))
    stage16=json.loads((ART/"v2"/"stage16"/"selection.json").read_text(encoding="utf-8"))
    limit=json.loads((ART/"v2"/"stage16"/"comparison.json").read_text(encoding="utf-8"))["training_group_limit_per_fold"]
    dates,pool,decay,columns=(selection[k] for k in ("dates","pool","decay","columns"))
    dev=limit_pool(load_extra("m48h",columns),pool)
    train=[select_training_groups(load_extra(n,columns),600,pool) for n in dates]
    def trial(label,variant,folds,seed=42,l2=5,trees=None):
        path=OUT/label
        meta=path/f"{variant}_s{seed}_l2{l2}.json"
        if meta.exists():
            return json.loads(meta.read_text(encoding="utf-8"))
        return fit_experiment(folds,dev,columns,variant,path,seed=seed,l2=l2,
            ages_hours=[24*i for i in range(len(dates))],half_life_hours=decay,
            checkpoints=None if trees is None else (trees,))
    screen=[]
    for variant in RANKERS:
        report=trial("screen_"+variant,variant,train)
        for trees,metrics in report["checkpoints"].items():
            screen.append({"variant":variant,"trees":int(trees),"l2":5,"metrics":metrics})
        write_json(OUT/"screening.json",{"results":screen})
    best=max(screen,key=lambda r:r["metrics"]["ndcg_at_10_nonempty"])
    regularization=[best]
    for l2 in (3,10):
        report=trial(f"screen_l2_{l2}",best["variant"],train,l2=l2,trees=best["trees"])
        regularization.append({"variant":best["variant"],"trees":best["trees"],"l2":l2,
                               "metrics":report["checkpoints"][str(best["trees"])]})
    best=max(regularization,key=lambda r:r["metrics"]["ndcg_at_10_nonempty"])
    write_json(OUT/"regularization.json",{"results":regularization})
    full=[select_training_groups(load_extra(n,columns),limit,pool) for n in dates]
    # R0 was already fitted on the same deterministic groups in stages 16/17.
    if selection["groups"]:
        baseline_path=ART/"v2"/"stage17"/"confirm"
        baseline_metrics=selection["confirmation"]
    else:
        baseline_path=ART/"v2"/"stage16"/stage16["name"]
        baseline_metrics=stage16["metrics"]
    baseline={"variant":"R0","trees":300,"l2":5,"seed":42,"metrics":baseline_metrics,
              "folder":str(baseline_path)}
    if (best["variant"],best["trees"],best["l2"])==("R0",300,5):
        chosen=baseline
        confirmed=baseline
    else:
        report=trial("confirm",best["variant"],full,l2=best["l2"],trees=best["trees"])
        confirmed={**best,"seed":42,"metrics":report["checkpoints"][str(best["trees"])],
                   "folder":str(OUT/"confirm")}
        chosen=confirmed if confirmed["metrics"]["ndcg_at_10_nonempty"]-baseline_metrics["ndcg_at_10_nonempty"]>=.002 else baseline
    write_json(OUT/"selection.json",{**chosen,"dates":dates,"pool":pool,"decay":decay,
                "columns":columns,"baseline":baseline,"confirmation":confirmed})
    print("stage18 chosen",chosen,flush=True)


if __name__=="__main__":
    run()
