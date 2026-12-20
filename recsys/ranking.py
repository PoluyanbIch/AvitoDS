"""Stages 5–9. Run after stage 4. Every cutoff has its own feature store."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from math import isclose
from pathlib import Path
from time import perf_counter

from .baseline import fingerprint, log, read_json, sha256
from .validation import ROOT, connect, sql_path, write_json
from .candidate_graph import export
from . import rank_experiment as exp
from . import rank_features as features

ART = ROOT / 'artifacts'
OUT = ART / 'ranking'
REPORT = ROOT / 'reports' / 'ranking.json'
BASE = 'recent20_graph60_pop'
DATES = ('m72h','m48h','m24h')


def source_dir(name):
    return ART/'candidates'/(name + '_full' if name in DATES[:2] else name)


def subset(con, candidates, target, output, resume):
    """Omit zero-contribution queries only for offline computation, after retrieval.

    No item filter on target, no positive injection. Every candidate in a retained
    query survives. All queries still contribute to the evaluation denominator.
    """
    files = sorted(candidates.glob('part-*.parquet'))
    key = {'inputs':[fingerprint(f) for f in files], 'target':fingerprint(target)}
    meta = output/'subset.json'
    if resume and meta.exists():
        old = read_json(meta)
        if old['key']==key and all((output/f).exists() and fingerprint(output/f)==v
                                  for f,v in old['files'].items()):
            return old
    if not files:
        raise ValueError(f'No candidates at {candidates}')
    con.execute(f"""CREATE OR REPLACE TEMP TABLE retained AS
        SELECT c.* FROM read_parquet({sql_path(candidates/'part-*.parquet')}) c
        SEMI JOIN read_parquet({sql_path(target)}) t USING(request_id)""")
    counts = con.execute('SELECT count(*),count(DISTINCT request_id) FROM retained').fetchone()
    export(con,'retained',output/'part-0000.parquet')
    con.execute('DROP TABLE retained')
    result = {'key':key,'files':{'part-0000.parquet': fingerprint(output/'part-0000.parquet')},
              'rows':counts[0],'groups':counts[1]}
    write_json(meta,result)
    return result


def verify_features(con,inputs,out):
    # Both generators have unique request-item keys. Compare rank and key on disk.
    left = sql_path(inputs/'part-*.parquet')
    right = sql_path(out/'part-*.parquet')
    def signature(path):
        return con.execute(f"""SELECT count(*),bit_xor(hash(request_id,item_id,rank)),
                            sum(hash(request_id,item_id,rank)::HUGEINT) FROM read_parquet({path})""").fetchone()
    if signature(left)!=signature(right):
        raise ValueError(f'Candidate keys or ranks changed during feature construction in {out}')
    names = [f[0] for f in con.execute(f'DESCRIBE SELECT * FROM read_parquet({right})').fetchall()]
    if set(features.FEATURES)-set(names) or len(set(features.FEATURES))!=len(features.FEATURES):
        raise ValueError('Missing or duplicate model features')


def prepare(con,name,alternative,resume):
    source = source_dir(name)
    requests = source/'requests.parquet'
    candidates = source/BASE
    meta = read_json(candidates/'manifest.json')
    if meta['status']!='complete':
        raise ValueError(f'Incomplete candidate set {name}')
    for part,info in meta['chunks'].items():
        if fingerprint(candidates/(part+'.parquet'))!=info['artifact']:
            raise ValueError(f'Candidate cache changed: {name}/{part}')
    work = OUT/('favorites' if alternative else 'original')/name
    if alternative:
        from .favorite_candidates import generate
        candidates = work/'candidates'
        generate(con,name,source,candidates,resume)
    target = ART/'validation'/name/'targets.parquet'
    if name!='submission':
        subset(con,candidates,target,work/'retained',resume)
        candidates = work/'retained'
    out = work/'features'
    log(f'{name} {work.parent.name}: prepare features')
    features.build_features(con,name,candidates,requests,out,resume)
    verify_features(con,candidates,out)
    if name=='submission':
        return out,requests
    fold = exp.load_data(con,out,requests,target,features.FEATURES)
    if not alternative:
        actual = fold.metrics(fold.scores())
        expected = meta['result']['metrics']
        for k in ('requests','positive_requests','recall_at_100_all','ndcg_at_10_all'):
            if not isclose(actual[k],expected[k],abs_tol=1e-12):
                raise ValueError(f'Data or scoring mismatch {name}: {k} {actual[k]} != {expected[k]}')
    return fold


def columns(variant):
    return features.BASE_FEATURES if variant=='M1' else features.FEATURES


def summary(data):
    mask = data.train_mask()
    return {**data.metrics(data.scores()), 'candidate_rows_for_positive_queries':len(mask),
            'training_rows':int(mask.sum()),'training_groups':int(len(set(data.group[mask]))),
            'target_pairs':int(data.queries.relevant.sum()), 'retrieved_pairs':int(data.y.sum())}


def result(variant,trees,data,scores,alternative=False):
    return dict(variant=variant,trees=trees,alternative=alternative,metrics=data.metrics(scores))


def tune(train,dev,trial,state):
    reference = dev.scores()
    state['experiments'] = [result('M0',0,dev,reference)]
    state['models'] = {}
    for variant in exp.VARIANTS:
        cols = columns(variant)
        model,info = exp.fit([train],variant,cols,300,OUT/'tuning'/f'{variant}.cbm')
        state['models'][variant] = info
        for trees in exp.CHECKPOINTS:
            scores = exp.evaluate(model,dev,cols,trees)
            if not scores.hits100.equals(reference.hits100):
                raise AssertionError('Reranking changed candidate membership')
            state['experiments'].append(result(variant,trees,dev,scores))
        write_json(REPORT,state)
    best_model = exp.best(state['experiments'][1:])
    chosen = exp.best(state['experiments'])
    if trial:
        tr,ev = trial
        v,n = best_model['variant'],best_model['trees']
        model,info = exp.fit([tr],v,columns(v),n,OUT/'tuning'/'favorites.cbm')
        state['models']['favorites'] = info
        extra = result(v,n,ev,exp.evaluate(model,ev,columns(v),n),True)
        state['experiments'].append(extra)
        if extra['metrics']['ndcg_at_10_all']>chosen['metrics']['ndcg_at_10_all']:
            chosen = extra
    return chosen


def pool_selection(selection,folds,path):
    variant = selection['variant']
    if variant=='M0':
        return None,{}
    return exp.fit(folds,variant,columns(variant),selection['trees'],path)


def inputs():
    paths = [ROOT/'public_dataset'/f'{name}.parquet' for name in
             ('history','catalog','requests','requests_extra')]
    for name in DATES+('submission',):
        source = source_dir(name)
        paths.extend([source/'requests.parquet',source/BASE/'manifest.json',
                      ART/'baseline'/'features'/name/'item_stats.parquet'])
        if name!='submission':
            paths.extend(ART/'validation'/name/f'{v}.parquet' for v in ('targets','catalog','requests'))
    return {str(p.relative_to(ROOT)):fingerprint(p) for p in paths}


def run(args):
    OUT.mkdir(exist_ok=True,parents=True)
    state = {'status':'running','folds':{},'seconds':{}}
    con = connect(OUT/'working.duckdb',memory_limit=args.memory_limit,threads=1)
    def load(name,alt=False):
        start = perf_counter()
        data = prepare(con,name,alt,args.resume)
        key = name+('_favorites' if alt else '')
        state['seconds'][key] = round(perf_counter()-start,3)
        if name!='submission':
            state['folds'][key] = summary(data)
            log(f"{key}: {state['folds'][key]['training_groups']} useful groups")
        return data
    try:
        trial = read_json(ROOT/'reports'/'favorite_trial.json')
        if trial['status']!='complete':
            raise ValueError('Finish candidate ablation first')
        state['favorite_trial'] = trial['pooled']
        state['versions'] = {p.name:sha256(p) for p in (Path(__file__),Path(exp.__file__),Path(features.__file__),
                                                      Path(__file__).with_name('favorite_candidates.py'))}
        state['inputs'] = inputs()
        if args.resume and REPORT.exists() and args.stop_after=='submission':
            previous = read_json(REPORT)
            if ('final_model' in previous and all(previous.get(k)==state[k] for k in
                    ('versions','inputs','favorite_trial')) and (not previous['final_model'] or
                    ((OUT/'final.cbm').exists() and sha256(OUT/'final.cbm')==previous['final_model']['sha256']))):
                log('Reusing frozen selection, holdout and final model')
                state.update(previous)
                finish(con,state,load,args.resume)
                return
        train,dev = load('m72h'),load('m48h')
        if args.stop_after=='features':
            write_json(OUT/'feature_summary.json',state)
            return
        alt = (load('m72h',True),load('m48h',True)) if trial['pooled']['keep_trial'] else None
        choice = tune(train,dev,alt,state)
        state['selection'] = choice
        state['frozen_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(OUT/'selection.json',{'selection':choice,'frozen_at_utc':state['frozen_at_utc'],
                                         'versions':state['versions']})
        write_json(REPORT,state)
        log(f'Selected {choice}')
        if args.stop_after=='tuning':
            return
        if choice['alternative']:
            train,dev = alt
        del alt
        fitted,info = pool_selection(choice,[train,dev],OUT/'holdout.cbm')
        state['holdout_model'] = info
        base = load('m24h')
        holdout = load('m24h',True) if choice['alternative'] else base
        ref = base.scores()
        scores = holdout.scores() if fitted is None else exp.evaluate(
            fitted,holdout,columns(choice['variant']),choice['trees'])
        if not scores.hits100.equals(holdout.scores().hits100):
            raise AssertionError('Recall changed after ranking')
        state['holdout'] = {'reference':base.metrics(ref),'ranked':holdout.metrics(scores),
                            'bootstrap':exp.bootstrap(holdout,ref,scores),
                            'errors':exp.diagnostics(holdout,scores)}
        log(f"Holdout: {state['holdout']['ranked']}")
        write_json(REPORT,state)
        if args.stop_after=='holdout':
            return
        path = OUT/'final.cbm'
        final,info = pool_selection(choice,[train,dev,holdout],path)
        state['final_model'] = info
        if final is not None:
            state['final_model']['sha256'] = sha256(path)
        del train,dev,holdout,base,fitted,final
        write_json(REPORT,state)
        finish(con,state,load,args.resume)
    finally:
        con.close()


def finish(con,state,load,resume):
    from .rank_submit import submit
    info = state['final_model']
    out,requests = load('submission',state['selection']['alternative'])
    state['submission'] = submit(con,out,requests,OUT/'final.cbm' if info else None,
                                 info.get('columns',[]),OUT/'submission',resume)
    state['status'] = 'complete'
    state['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
    write_json(REPORT,state)
    log('Ranking and both submissions complete')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--memory-limit',default='2500MB')
    parser.add_argument('--stop-after',choices=['features','tuning','holdout','submission'],default='submission')
    run(parser.parse_args())
