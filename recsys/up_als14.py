"""Stage 14: segment-local implicit ALS candidate retrieval.

Training/scoring consume only requests and history before the fold cutoff. Truth
is loaded only by the evaluation path after candidates have been persisted.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

from . import validation

ROOT = validation.ROOT
DAY_US = 86_400_000_000
WEIGHTS = {"view": 1.0, "favorite": 3.0, "contact": 6.0}


def interaction_matrix(history: pd.DataFrame, cutoff_us: int, days: int = 14):
    """Return confidence-weighted binary user-item CSR; contact uses first contact."""
    h = history.loc[(history.event_time_offset_us < cutoff_us) &
                    (history.event_time_offset_us >= cutoff_us-days*DAY_US)].copy()
    h = h[h.event_type.isin(WEIGHTS)]
    # Repeated events of a type are binary; distinct event types add confidence.
    h = h.drop_duplicates(["user_id", "item_id", "event_type"])
    h["w"] = h.event_type.map(WEIGHTS)
    pairs = h.groupby(["user_id", "item_id"], as_index=False).w.sum()
    users, items = pd.Index(pairs.user_id.unique()), pd.Index(pairs.item_id.unique())
    mat = coo_matrix((pairs.w.to_numpy(np.float32),
                      (users.get_indexer(pairs.user_id), items.get_indexer(pairs.item_id))),
                     shape=(len(users), len(items)), dtype=np.float32).tocsr()
    return mat, users, items


def _solve(mat: csr_matrix, factors: int, iterations: int = 15, reg: float = .1,
           alpha: float = 1.0, seed: int = 42):
    """Implicit ALS with three conjugate-gradient steps per alternating update."""
    rng = np.random.default_rng(seed)
    n_users, n_items = mat.shape
    x = rng.normal(0, .01, (n_users, factors)).astype(np.float32)
    y = rng.normal(0, .01, (n_items, factors)).astype(np.float32)
    eye = np.eye(factors, dtype=np.float32)
    transposed = mat.T.tocsr()
    for iteration in range(iterations):
        for rows, fixed, out in ((mat, y, x), (transposed, x, y)):
            gram = fixed.T @ fixed + reg*eye
            lengths=np.diff(rows.indptr)
            out[lengths==0]=0
            # Group comparable degrees so padding remains bounded.
            bounds=np.ceil(np.log2(np.maximum(lengths,1))).astype(int)
            for bound in np.unique(bounds[lengths>0]):
                ids=np.flatnonzero((bounds==bound)&(lengths>0))
                width=int(lengths[ids].max())
                batch=max(1,min(2048,2_000_000//(width*factors)))
                if width*factors>2_000_000:
                    batch=1
                offsets=np.arange(width)
                for start in range(0,len(ids),batch):
                    ix=ids[start:start+batch]
                    mask=offsets[None,:]<lengths[ix,None]
                    locations=rows.indptr[ix,None]+offsets
                    locations=np.where(mask,locations,0)
                    vec=fixed[rows.indices[locations]]
                    conf=np.where(mask,alpha*rows.data[locations],0).astype(np.float32)
                    rhs=np.einsum("br,brf->bf",mask+conf,vec,optimize=True)
                    def apply(z):
                        dot=np.einsum("brf,bf->br",vec,z,optimize=True)
                        return z@gram+np.einsum("br,brf->bf",conf*dot,vec,optimize=True)
                    z=out[ix].copy()
                    residual=rhs-apply(z)
                    direction=residual.copy()
                    norm=np.einsum("bf,bf->b",residual,residual)
                    for _ in range(3):
                        applied=apply(direction)
                        denom=np.einsum("bf,bf->b",direction,applied)
                        step=np.divide(norm,denom,out=np.zeros_like(norm),where=denom>1e-20)
                        z+=step[:,None]*direction
                        residual-=step[:,None]*applied
                        updated=np.einsum("bf,bf->b",residual,residual)
                        ratio=np.divide(updated,norm,out=np.zeros_like(norm),where=norm>1e-20)
                        direction=residual+ratio[:,None]*direction
                        norm=updated
                    out[ix]=z
        if (iteration+1)%5==0:
            print(f"ALS factors={factors} iteration={iteration+1}/{iterations}",flush=True)
    return x, y


def top_segments(requests: pd.DataFrame, fraction=.20):
    counts = requests.dropna(subset=["microcat_id","region_id"]).groupby(
        ["microcat_id", "region_id"]).size().sort_values(ascending=False)
    limit = max(1, int(np.ceil(len(requests)*fraction)))
    keep, total = [], 0
    for key, n in counts.items():
        keep.append(key); total += int(n)
        if total >= limit: break
    return keep


def recommend(mat, users, items, query_rows, blocked, factors, batch_size=256):
    """Score segment catalog by exact factor dot product in bounded batches."""
    u, v = _solve(mat, factors)
    user_ix, item_ids = pd.Index(users), np.asarray(items)
    lookup = {int(k): i for i, k in enumerate(user_ix)}
    results=[]
    for start in range(0, len(query_rows), batch_size):
        chunk=query_rows.iloc[start:start+batch_size]
        scores=u[[lookup.get(int(uid), -1) for uid in chunk.user_id]] @ v.T
        for j, row in enumerate(chunk.itertuples()):
            ui=lookup.get(int(row.user_id), -1)
            if ui < 0: continue
            s=scores[j]
            excluded=blocked.get((row.request_id, row.user_id), set()) | {int(row.anchor_item_id)}
            if excluded: s[np.isin(item_ids, list(excluded))]=-np.inf
            n=min(100, np.isfinite(s).sum())
            if not n: continue
            ix=np.argpartition(s, -n)[-n:]
            ix=ix[np.argsort(-s[ix], kind="stable")]
            results.extend((row.request_id, int(item_ids[k]), float(s[k]), rank)
                           for rank,k in enumerate(ix,1))
    return pd.DataFrame(results, columns=["request_id","item_id","score","rank"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", choices=("m144h","m120h","m96h","m72h","m48h","m24h","submission"), default="m48h")
    p.add_argument("--full", action="store_true")
    p.add_argument("--segment-fraction", type=float, default=.20)
    p.add_argument("--factors", type=int, choices=(32,64), nargs="+", default=(32,64))
    p.add_argument("--output", type=Path, default=ROOT/"artifacts"/"v2"/"als14"/"m48h")
    p.add_argument("--baseline", type=Path, default=ROOT/"artifacts"/"candidate_trials"/"m48h"/"favorite10",
                   help="V1 candidate parts (default: fixed m48h favorite10 source)")
    p.add_argument("--personal-graph", type=Path, help="Evaluate against a fixed stage 13 graph")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--source-only", action="store_true", help="Export candidates without evaluation")
    p.add_argument("--main-only", action="store_true")
    args=p.parse_args()
    import duckdb
    from .baseline import bind_fold, sql_path, view, write_json, fingerprint, read_json
    from .up_evaluation import evaluate_candidates
    args.output.mkdir(parents=True, exist_ok=True)
    con=validation.connect(args.output/"work.duckdb", "2500MB", 1)
    con.execute("SET temp_directory = ?", [str(args.output/"spill")])
    try:
        if args.fold=="submission":
            from .baseline import bind_submission_requests
            history=ROOT/"public_dataset"/"history.parquet"
            cutoff=0
            target_path=None
            provenance={}
            view(con,"history",history)
            view(con,"catalog",ROOT/"public_dataset"/"catalog.parquet")
            bind_submission_requests(con,"requests_extra.parquet")
            con.execute("""CREATE OR REPLACE TABLE als_blocks AS SELECT user_id,item_id,
                min(event_time_offset_us) first_contact_offset_us FROM history
                WHERE event_type='first_text_message' AND event_time_offset_us<0 GROUP BY user_id,item_id""")
            con.execute("CREATE OR REPLACE VIEW blocked_pairs AS SELECT * FROM als_blocks")
        elif args.fold in ("m144h","m120h","m96h"):
            from .baseline import read_json
            folder=ROOT/"artifacts"/"v2"/"validation"/args.fold
            manifest=read_json(folder/"manifest.json")
            history=(folder/manifest["history_path"]).resolve()
            cutoff=manifest["fold"]["cutoff_us"]
            suffix="" if args.full else "_sample"
            target_path=folder/f"targets{suffix}.parquet"
            provenance=manifest["source"]
            for table,path in (("history",history),("catalog",folder/"catalog.parquet"),
                               ("requests",folder/f"requests{suffix}.parquet"),("blocked_pairs",folder/"blocked_pairs.parquet")):
                view(con,table,path)
        else:
            history, cutoff, target_path, provenance=bind_fold(con,args.fold,sample=not args.full)
        request_df=con.execute("SELECT * FROM requests").df()
        chosen=top_segments(request_df,args.segment_fraction)
        run_key={"fold":args.fold,"cutoff":cutoff,"history":fingerprint(history),
                 "full":args.full,"main_only":args.main_only,"fraction":args.segment_fraction,
                 "segments":[[int(a),int(b)] for a,b in chosen],
                 "factors":list(args.factors),"iterations":15,"regularization":.1,
                 "weight":WEIGHTS,"solver":"CG3"}
        key_path=args.output/"source_key.json"
        if args.resume and key_path.exists() and read_json(key_path)!=run_key:
            raise ValueError(f"ALS inputs changed: {key_path}")
        write_json(key_path,run_key)
        compute_df=request_df
        if args.main_only:
            if args.fold!="submission": raise ValueError("main-only requires submission")
            ids=con.execute(f"SELECT request_id FROM read_parquet({sql_path(ROOT/'public_dataset'/'requests.parquet')})").df()
            compute_df=request_df.merge(ids,on="request_id",how="inner",validate="one_to_one")
        if args.full and target_path is not None:
            ids=con.execute(f"SELECT DISTINCT request_id FROM read_parquet({sql_path(target_path)})").df()
            compute_df=request_df.merge(ids,on="request_id",how="inner",validate="one_to_one")
        # Training rows are past interactions for items in each request segment.
        # Restrict to the shared catalog taxonomy, never to target items.
        outputs=[]; segment_info=[]
        export_parts={f:[] for f in args.factors}
        blocked_df=con.execute("SELECT b.user_id,b.item_id FROM blocked_pairs b SEMI JOIN requests r USING(user_id)").df()
        blocked_by_user=blocked_df.groupby("user_id").item_id.apply(lambda x:set(map(int,x))).to_dict()
        con.register("als_segments",pd.DataFrame(chosen, columns=["microcat_id","region_id"]))
        lower = cutoff-14*DAY_US
        con.execute(f"""CREATE OR REPLACE TABLE als_events AS
            SELECT h.user_id,h.item_id,h.event_type,max(h.event_time_offset_us) AS event_time_offset_us,
                c.microcat_id,c.region_id
            FROM history h JOIN catalog c USING(item_id)
            SEMI JOIN als_segments s ON c.microcat_id=s.microcat_id AND c.region_id=s.region_id
            WHERE h.event_time_offset_us >= {lower} AND h.event_time_offset_us < {cutoff}
                AND h.event_type IN ('view','favorite')
            GROUP BY h.user_id,h.item_id,h.event_type,c.microcat_id,c.region_id
            UNION ALL
            SELECT b.user_id,b.item_id,'contact',b.first_contact_offset_us,c.microcat_id,c.region_id
            FROM blocked_pairs b JOIN catalog c USING(item_id)
            SEMI JOIN als_segments s ON c.microcat_id=s.microcat_id AND c.region_id=s.region_id
            WHERE b.first_contact_offset_us >= {lower} AND b.first_contact_offset_us < {cutoff}""")
        for segnum,(microcat,region) in enumerate(chosen,1):
            all_segment=request_df[(request_df.microcat_id==microcat)&(request_df.region_id==region)]
            q=compute_df[(compute_df.microcat_id==microcat)&(compute_df.region_id==region)]
            if q.empty:
                segment_info.append({"segment":[int(microcat),int(region)],"requests":len(all_segment),"training_pairs":0})
                continue
            ev=con.execute("""SELECT user_id,item_id,event_type,event_time_offset_us FROM als_events
                WHERE microcat_id IS NOT DISTINCT FROM ? AND region_id IS NOT DISTINCT FROM ?""",
                [int(microcat),int(region)]).df()
            if ev.empty:
                segment_info.append({"segment":[microcat,region],"requests":len(q),"training_pairs":0}); continue
            mat,us,it=interaction_matrix(ev,cutoff)
            blocked={(r.request_id,int(r.user_id)):blocked_by_user.get(int(r.user_id),set()) for r in q.itertuples()}
            for f in args.factors:
                part=args.output/f"segment_{segnum:03d}_f{f}.parquet"
                if args.resume and part.exists():
                    cand=None if args.source_only else con.execute(f"SELECT * FROM read_parquet({sql_path(part)})").df()
                else:
                    cand=recommend(mat,us,it,q,blocked,f,batch_size=args.batch_size)
                    cand["factor"]=f
                    tmp=part.with_suffix(".tmp.parquet")
                    con.register("als_segment_result",cand)
                    con.execute(f"COPY als_segment_result TO {sql_path(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
                    con.unregister("als_segment_result")
                    tmp.replace(part)
                export_parts[f].append(part)
                if not args.source_only:
                    outputs.append(cand)
            segment_info.append({"segment":[int(microcat),int(region)],"requests":len(all_segment),
                                 "scored_requests":len(q),"training_pairs":int(mat.nnz),"users":len(us),"items":len(it)})
            print(f"ALS segment {segnum}/{len(chosen)} requests={len(q)} pairs={mat.nnz}",flush=True)
        if args.source_only:
            for f,parts in export_parts.items():
                dst=args.output/f"als_f{f}.parquet"
                tmp=dst.with_suffix(".tmp.parquet")
                if not parts:
                    raise ValueError(f"No ALS segment candidates for factor {f}")
                listing=",".join(sql_path(p) for p in parts)
                con.execute(f"COPY (SELECT * FROM read_parquet([{listing}])) TO {sql_path(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
                tmp.replace(dst)
            write_json(args.output/"source_report.json",{"fold":args.fold,"cutoff_us":cutoff,"segment_fraction":args.segment_fraction,
                "segments":segment_info,"factors":args.factors,"training_days":14,"iterations":15,"regularization":.1})
            return
        allcand=pd.concat(outputs,ignore_index=True) if outputs else pd.DataFrame(columns=["request_id","item_id","score","rank","factor"])
        for f in args.factors:
            dst=args.output/f"als_f{f}.parquet"; tmp=dst.with_suffix(".tmp.parquet")
            con.register("als_export",allcand[allcand.factor==f])
            con.execute(f"COPY als_export TO {sql_path(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
            con.unregister("als_export")
            tmp.replace(dst)
        if args.source_only or target_path is None:
            write_json(args.output/"source_report.json",{"fold":args.fold,"cutoff_us":cutoff,"segment_fraction":args.segment_fraction,
                "segments":segment_info,"factors":args.factors,"training_days":14,"iterations":15,"regularization":.1})
            return
        # Labels only enter this block after candidate files are fixed.
        truth=con.execute(f"""WITH t AS (
            SELECT t.request_id,t.item_id,r.user_id FROM read_parquet({sql_path(target_path)}) t JOIN requests r USING(request_id)
        ), seen AS (SELECT DISTINCT h.user_id,h.item_id FROM history h SEMI JOIN t USING(user_id,item_id)
            WHERE event_type='view' AND event_time_offset_us<{cutoff})
        SELECT t.request_id,t.item_id,s.user_id IS NOT NULL AS seen FROM t LEFT JOIN seen s USING(user_id,item_id)""").df()
        if args.personal_graph:
            from .up_graph_run import evaluate_variant
            source=ROOT/"artifacts"/"candidates"/args.fold
            favorite=ROOT/"artifacts"/"candidate_trials"/args.fold/"favorite10"
            args.baseline=args.output/"personal_baseline"
            evaluate_variant(con,source,favorite,args.personal_graph,truth,len(request_df),True,
                             per_request_graph=True,save_dir=args.baseline)
        report={"fold":args.fold,"sample":not args.full,"cutoff_us":cutoff,"targets_used_for_training_or_scoring":False,
          "positive_group_only_scoring":args.full,"segment_fraction":args.segment_fraction,
          "factors":list(args.factors),"iterations":15,"regularization":.1,"confidence_alpha":1.,
          "backend":"scipy sparse user-item matrix with batched NumPy ALS, 3 CG steps per update; implicit unavailable on Windows",
          "training_days":14,"event_weights":WEIGHTS,"segments":segment_info,"provenance":provenance,"metrics":{}}
        for f in args.factors:
            c=allcand[allcand.factor==f][["request_id","item_id","score","rank"]].drop_duplicates(["request_id","item_id"])
            report["metrics"][str(f)]=evaluate_candidates(c,truth,total_requests=len(request_df))
            # Compare on identical fixed m48 sample requests and preserve a 100-row quota.
            schema=con.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_path(args.baseline/'part-*.parquet')})").df().column_name.tolist()
            rank_expr="rank"
            baseline=con.execute(f"""SELECT request_id,item_id,
                {rank_expr} AS br
                FROM read_parquet({sql_path(args.baseline/'part-*.parquet')})
                SEMI JOIN requests USING(request_id)""").df()
            baseline=baseline.sort_values(["request_id","br","item_id"],kind="mergesort").drop_duplicates(["request_id","item_id"])
            baseline["rank"]=baseline.groupby("request_id").cumcount()+1
            als=c.copy().sort_values(["request_id","score","rank","item_id"],ascending=[True,False,True,True],kind="mergesort")
            als["als_rank"]=als.groupby("request_id").cumcount()+1
            report["metrics"][str(f)+"_baseline"]=evaluate_candidates(baseline.assign(score=-baseline.br),truth,total_requests=len(request_df))
            for quota in (10,20,30,50):
                keep=baseline[baseline["rank"]<=100-quota][["request_id","item_id","rank"]].assign(src=0)
                added=als[["request_id","item_id","als_rank"]].rename(columns={"als_rank":"rank"})
                added=added.merge(keep[["request_id","item_id"]],on=["request_id","item_id"],how="left",indicator=True)
                added=added[added._merge=="left_only"].drop(columns="_merge")
                added=added[added.groupby("request_id").cumcount()<quota].assign(src=1)
                rest=baseline[["request_id","item_id","rank"]].assign(src=2)
                blended=pd.concat([keep,added,rest],ignore_index=True).sort_values(
                    ["request_id","src","rank","item_id"],kind="mergesort").drop_duplicates(["request_id","item_id"])
                blended["rank"]=blended.groupby("request_id").cumcount()+1
                blended=blended[blended["rank"]<=100].assign(score=lambda d:-d["rank"])
                report["metrics"][str(f)+f"_replacement{quota}"]=evaluate_candidates(blended,truth,total_requests=len(request_df))
            union=pd.concat([baseline[["request_id","item_id"]],c[["request_id","item_id"]]],ignore_index=True).drop_duplicates()
            union["score"]=-union.groupby("request_id").cumcount().astype(float)
            report["metrics"][str(f)+"_union"]=evaluate_candidates(union,truth,total_requests=len(request_df),ks=(10,100,200))
            tset=set(map(tuple,truth[["request_id","item_id"]].to_numpy()))
            bset=set(map(tuple,baseline[["request_id","item_id"]].to_numpy()))
            aset=set(map(tuple,c[["request_id","item_id"]].to_numpy()))
            report["metrics"][str(f)+"_marginal_new_truth_targets"]=len((aset& tset)-bset)
        write_json(args.output/"report.json",report)
        print(f"Saved ALS candidates and m48 sample metrics to {args.output}")
    finally: con.close()


if __name__ == "__main__": main()
