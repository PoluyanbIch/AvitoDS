"""Screen feature groups, then confirm the winning set on the stage 16 budget."""
import argparse
import json
from pathlib import Path

from . import rank_experiment as legacy
from .rank_features import FEATURES
from .up_rank_extra_features import GROUPS, build_extra_features
from .up_rank_fit import fit_experiment
from .up_stage16 import paths, select_training_groups, limit_pool
from .validation import ROOT, connect, write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"stage17"
BLOCKS=(("relative_ranks","seed_support"),("time","session"),("popularity",),("geography",))


def extra_path(name):
    return OUT/"features"/name


def prepare_extra(name):
    output=extra_path(name)
    if (output/"complete.json").exists():
        return
    base,requests,_=paths(name)
    folder=requests.parent
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    history=(folder/manifest["history_path"]).resolve()
    if name=="m48h":
        source=ART/"v2"/"merge15"/"m48h_full"/"C0_rrf_w200"
        graph=ART/"v2"/"personal13"/"m48h_full"/"graphs"/"P5F3"
    else:
        source=ART/"v2"/"rank_data"/name/"C0_rrf_w200"/"candidates"
        graph=ART/"v2"/"rank_data"/name/"graphs"/"P5F3"
    work=OUT/"work"
    work.mkdir(parents=True,exist_ok=True)
    con=connect(work/f"{name}.duckdb",memory_limit="2500MB",threads=1)
    con.execute("SET temp_directory = ?",[str(work/f"{name}_spill")])
    try:
        build_extra_features(con,int(manifest["fold"]["cutoff_us"]),history,folder/"catalog.parquet",
                             base,requests,output,source_candidates=source,graph_candidates=graph)
    finally:
        con.close()
    write_json(output/"complete.json",{"fold":name,"groups":list(GROUPS)})
    print(f"stage17 features ready: {name}",flush=True)


def load_extra(name,columns):
    _,requests,target=paths(name)
    con=connect(memory_limit="2500MB",threads=1)
    try:
        return legacy.load_data(con,extra_path(name),requests,target,columns)
    finally:
        con.close()


def run():
    choice=json.loads((ART/"v2"/"stage16"/"selection.json").read_text(encoding="utf-8"))
    dates=choice["dates"]
    pool=choice["pool"]
    decay=choice["decay"]
    for name in [*dates,"m48h"]:
        prepare_extra(name)
    all_columns=[*FEATURES,*[c for group in GROUPS.values() for c in group]]
    dev=limit_pool(load_extra("m48h",all_columns),pool)
    train=[select_training_groups(load_extra(name,all_columns),800,pool) for name in dates]
    accepted=[]
    reports=[]
    def trial(label,columns,folds,trees):
        target=OUT/label
        meta=target/"R0_s42_l25.json"
        if meta.exists():
            return json.loads(meta.read_text(encoding="utf-8"))["checkpoints"][str(trees)]
        return fit_experiment(folds,dev,columns,"R0",target,ages_hours=[24*i for i in range(len(dates))],
                              half_life_hours=decay,checkpoints=(trees,))["checkpoints"][str(trees)]
    base=trial("screen_base",FEATURES,train,200)
    best=base["ndcg_at_10_nonempty"]
    reports.append({"groups":[],"metrics":base})
    for block in BLOCKS:
        proposed=[*accepted,*block]
        columns=[*FEATURES,*[c for g in proposed for c in GROUPS[g]]]
        metrics=trial("screen_"+"_".join(block),columns,train,200)
        delta=metrics["ndcg_at_10_nonempty"]-best
        if delta>=.001:
            accepted=proposed
            best=metrics["ndcg_at_10_nonempty"]
        reports.append({"groups":proposed,"metrics":metrics,"delta":delta,"accepted":delta>=.001})
        write_json(OUT/"screening.json",{"results":reports})
    chosen_columns=FEATURES
    confirmation=None
    if accepted:
        limit=json.loads((ART/"v2"/"stage16"/"comparison.json").read_text(encoding="utf-8"))["training_group_limit_per_fold"]
        full_train=[select_training_groups(load_extra(n,all_columns),limit,pool) for n in dates]
        candidate_columns=[*FEATURES,*[c for g in accepted for c in GROUPS[g]]]
        confirmation=trial("confirm",candidate_columns,full_train,300)
        if confirmation["ndcg_at_10_nonempty"]-choice["metrics"]["ndcg_at_10_nonempty"]>=.001:
            chosen_columns=candidate_columns
        else:
            accepted=[]
    result={"groups":accepted,"columns":list(chosen_columns),"confirmation":confirmation,
            "dates":dates,"pool":pool,"decay":decay}
    write_json(OUT/"selection.json",result)
    print("stage17 selected",result,flush=True)


if __name__=="__main__":
    run()
