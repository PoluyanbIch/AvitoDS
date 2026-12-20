"""Stage 4: build graph candidates, compare Recall@100, save ranker inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from math import isclose, log2
from pathlib import Path
from time import perf_counter

from . import candidate_graph as graph
from . import candidate_retrieval as retrieval
from .baseline import (DATA, bind_fold, bind_submission_requests, ensure_stats, fingerprint,
                       log, read_json, sha256, view)
from .metrics import ndcg_at_k, recall_at_k
from .validation import ROOT, connect, rows, sql_path, write_json

OUT = ROOT / 'artifacts' / 'candidates'
CHUNK_SIZE = 2048


def bind_context(con, name: str, full: bool = False):
    if name != 'submission':
        history, cutoff, target, inputs = bind_fold(con, name, sample=name!='m24h' and not full)
    else:
        history, cutoff, target = DATA / 'history.parquet', 0, None
        view(con, 'history', history)
        view(con, 'catalog', DATA / 'catalog.parquet')
        bind_submission_requests(con, 'requests_extra.parquet')
        con.execute("""CREATE OR REPLACE TABLE cg_submission_blocks AS
            SELECT user_id,item_id,min(event_time_offset_us) AS first_contact_offset_us
            FROM history WHERE event_type='first_text_message' AND event_time_offset_us<0
            GROUP BY user_id,item_id""")
        con.execute('CREATE OR REPLACE VIEW blocked_pairs AS SELECT * FROM cg_submission_blocks')
        inputs = {str(p.relative_to(ROOT)): fingerprint(p) for p in
                  [history,DATA/'catalog.parquet',DATA/'requests_extra.parquet']}
    # Labels do not belong to source cache provenance; they affect evaluation only.
    source_inputs = {k:v for k,v in inputs.items() if not Path(k).name.startswith('targets')}
    ensure_stats(con, name, history, cutoff, resume=True)
    return cutoff, target, source_inputs


def empty_metrics() -> dict:
    return {'requests':0,'positive_requests':0,'candidates':0,'empty_predictions':0,
            'short_predictions':0,'with_graph':0,'with_recent':0,
            'ndcg_at_10_sum':0.0,'recall_at_100_sum':0.0}


def measure(con, truth: dict) -> dict:
    result = empty_metrics()
    records = con.execute("""
        SELECT r.request_id,coalesce(list(p.item_id ORDER BY p.rank) FILTER(WHERE p.item_id IS NOT NULL),[]::INTEGER[]),
               coalesce(bool_or((p.source_mask&1)>0),false),coalesce(bool_or((p.source_mask&2)>0),false)
        FROM cb_requests r LEFT JOIN cb_selected p USING(request_id) GROUP BY r.request_id
    """).fetchall()
    for request, ranked, has_graph, has_recent in records:
        result['requests'] += 1
        result['candidates'] += len(ranked)
        result['empty_predictions'] += not ranked
        result['short_predictions'] += len(ranked)<100
        result['with_graph'] += has_graph
        result['with_recent'] += has_recent
        relevant = truth.get(request)
        if relevant:
            result['positive_requests'] += 1
            result['ndcg_at_10_sum'] += ndcg_at_k(ranked,relevant,10)
            result['recall_at_100_sum'] += recall_at_k(ranked,relevant,100)
    return result


def finish_metrics(total: dict, has_targets: bool) -> dict:
    result = dict(total)
    n, positive = total['requests'],total['positive_requests']
    result['mean_candidates'] = total['candidates']/n
    result['graph_coverage'] = total['with_graph']/n
    result['recent_coverage'] = total['with_recent']/n
    for metric in ('ndcg_at_10','recall_at_100'):
        value = result.pop(metric+'_sum')
        if has_targets:
            result[metric+'_all'] = value/n
            result[metric+'_nonempty'] = value/positive if positive else None
    return result


def validate_output(con, folder: Path, target: Path | None, metrics: dict) -> dict:
    con.execute(f"CREATE OR REPLACE VIEW candidate_output AS SELECT * FROM read_parquet({sql_path(folder/'part-*.parquet')})")
    # Eligibility is checked on the actual exported data, independently of source construction.
    checks = rows(con, """
        SELECT count(*) FILTER(WHERE r.request_id IS NULL) AS unknown_requests,
               count(*) FILTER(WHERE c.item_id IS NULL) AS outside_catalog,
               count(*) FILTER(WHERE c.microcat_id IS DISTINCT FROM r.microcat_id
                                 OR c.region_id IS DISTINCT FROM r.region_id) AS wrong_segments,
               count(*) FILTER(WHERE p.item_id=r.anchor_item_id) AS anchors,
               count(*) FILTER(WHERE b.item_id IS NOT NULL) AS prior_contacts,
               count(*) FILTER(WHERE p.rank<1 OR p.rank>100) AS invalid_ranks
        FROM candidate_output p LEFT JOIN cg_requests r USING(request_id)
        LEFT JOIN catalog c ON c.item_id=p.item_id
        LEFT JOIN blocked_pairs b ON b.user_id=r.user_id AND b.item_id=p.item_id
    """)[0]
    if any(checks.values()):
        raise AssertionError(f'Invalid exported candidates: {checks}')
    coverage = rows(con, """
        WITH lengths AS (SELECT request_id,count(*) AS n,min(rank) AS first,max(rank) AS last
                         FROM candidate_output GROUP BY request_id)
        SELECT count(*) AS requests,sum(coalesce(n,0)) AS candidates,
               count(*) FILTER(WHERE n IS NULL) AS empty_predictions,
               count(*) FILTER(WHERE coalesce(n,0)<100) AS short_predictions,
               count(*) FILTER(WHERE n>100 OR first<>1 OR last<>n) AS invalid_lengths
        FROM cg_requests LEFT JOIN lengths USING(request_id)
    """)[0]
    if coverage['invalid_lengths'] or any(coverage[k]!=metrics[k] for k in
            ('requests','candidates','empty_predictions','short_predictions')):
        raise AssertionError(f'Candidate coverage mismatch: {coverage}')
    result = {'eligibility_checks':checks,'coverage':coverage,'per_chunk_uniqueness_checked':True}
    if target is not None:
        ideal = [0.0]+[sum(1/log2(i+1) for i in range(1,n+1)) for n in range(1,11)]
        actual = rows(con,f"""
            WITH truth AS (SELECT * FROM read_parquet({sql_path(target)})),
            counts AS (SELECT request_id,count(*) AS relevant FROM truth GROUP BY request_id),
            hits AS (
                SELECT p.request_id,count(*) FILTER(WHERE t.item_id IS NOT NULL) AS hits100,
                    sum(CASE WHEN p.rank<=10 AND t.item_id IS NOT NULL THEN 1/log2(p.rank+1) ELSE 0 END) AS dcg
                FROM candidate_output p LEFT JOIN truth t USING(request_id,item_id) GROUP BY p.request_id
            ), scores AS (
                SELECT r.request_id,coalesce(c.relevant,0) AS relevant,
                    CASE WHEN c.relevant>0 THEN coalesce(h.hits100,0)::DOUBLE/c.relevant ELSE 0 END AS recall,
                    CASE WHEN c.relevant>0 THEN coalesce(h.dcg,0)/list_extract({ideal},least(c.relevant,10)+1) ELSE 0 END AS ndcg
                FROM cg_requests r LEFT JOIN counts c USING(request_id) LEFT JOIN hits h USING(request_id)
            )
            SELECT avg(recall) AS recall_at_100_all,avg(recall) FILTER(WHERE relevant>0) AS recall_at_100_nonempty,
                   avg(ndcg) AS ndcg_at_10_all,avg(ndcg) FILTER(WHERE relevant>0) AS ndcg_at_10_nonempty
            FROM scores
        """)[0]
        for key,value in actual.items():
            if value is None and metrics[key] is None:
                continue
            if not isclose(value,metrics[key],rel_tol=1e-10,abs_tol=1e-12):
                raise AssertionError(f'Independent metric mismatch: {key}')
        result['independent_metrics'] = actual
        result['matches_reference_metrics'] = True
    return result


def run_context(con, name: str, configs: tuple[str,...], resume: bool, full: bool = False) -> dict:
    cutoff,target,inputs = bind_context(con,name,full=full)
    folder = OUT/(name+'_full' if full else name)
    sources = graph.ensure_sources(con,folder,cutoff,inputs,resume)
    truth = defaultdict(set)
    if target is not None:
        for request,item in con.execute(f'SELECT request_id,item_id FROM read_parquet({sql_path(target)})').fetchall():
            truth[request].add(item)
    key = {'sources':sources,'retrieval_code':sha256(Path(retrieval.__file__)),
           'runner_code':sha256(Path(__file__)),'target':fingerprint(target) if target else None,
           'chunk_size':CHUNK_SIZE}
    totals = {config:empty_metrics() for config in configs}
    manifests = {}
    for config in configs:
        path = folder/config/'manifest.json'
        old = read_json(path) if resume and path.exists() else {}
        manifests[config] = old if old.get('key')==key else {'key':key,'config':config,'chunks':{},'status':'running'}
    buckets = con.execute('SELECT bucket,min(query_index),max(query_index) FROM cg_requests GROUP BY bucket ORDER BY bucket').fetchall()
    chunk_id = 0
    for bucket,begin,end in buckets:
        for first in range(begin,end+1,CHUNK_SIZE):
            last = min(first+CHUNK_SIZE-1,end)
            chunk_name = f'part-{chunk_id:04d}'
            pending = []
            for config in configs:
                path = folder/config/(chunk_name+'.parquet')
                saved = manifests[config]['chunks'].get(chunk_name,{})
                if resume and path.exists() and saved.get('artifact')==fingerprint(path):
                    for metric,value in saved['metrics'].items():
                        totals[config][metric] += value
                else:
                    pending.append(config)
            if pending:
                log(f'{name}: candidates {first}-{last}, graph partition {bucket+1}/{graph.BUCKETS}')
                retrieval.prepare_chunk(con,folder,bucket,first,last,cutoff)
                for config in pending:
                    retrieval.select_candidates(con,config)
                    checks = retrieval.check_chunk(con)
                    metrics = measure(con,truth)
                    output = folder/config/(chunk_name+'.parquet')
                    graph.export(con,'cb_selected',output)
                    manifests[config]['chunks'][chunk_name] = {'artifact':fingerprint(output),
                        'first_query_index':first,'last_query_index':last,'metrics':metrics,'checks':checks}
                    write_json(folder/config/'manifest.json',manifests[config])
                    for metric,value in metrics.items():
                        totals[config][metric] += value
            chunk_id += 1
    result = {}
    for config in configs:
        metrics = finish_metrics(totals[config],target is not None)
        if target is not None and metrics['positive_requests']!=len(truth):
            raise AssertionError('Missing target requests')
        log(f'{name}: independently validate {config}')
        checks = validate_output(con,folder/config,target,metrics)
        result[config] = {'config':config,'metrics':metrics,'validation':checks,
                          'path':str((folder/config).relative_to(ROOT))}
        manifests[config].update(status='complete',result=result[config])
        write_json(folder/config/'manifest.json',manifests[config])
        if target is not None:
            log(f"{name} {config}: Recall@100(nonempty)={metrics['recall_at_100_nonempty']:.6f}")
    if 'pop100' in result and target is not None:
        previous = read_json(ROOT/'artifacts'/'baseline'/name/'favorite_1d.json')['metrics']
        for metric in ('ndcg_at_10_all','recall_at_100_all'):
            if not isclose(previous[metric],result['pop100']['metrics'][metric],rel_tol=1e-10,abs_tol=1e-12):
                raise AssertionError(f'Popularity control differs from stage 3: {metric}')
        result['pop100']['matches_stage3'] = True
    return result


def choose(development: dict) -> dict:
    scores = []
    for config in retrieval.CONFIGS:
        metrics = [fold[config]['metrics'] for fold in development.values()]
        n = sum(m['requests'] for m in metrics)
        scores.append({'config':config,'recall_at_100_all':sum(m['recall_at_100_all']*m['requests'] for m in metrics)/n,
                       'ndcg_at_10_all':sum(m['ndcg_at_10_all']*m['requests'] for m in metrics)/n})
    scores.sort(key=lambda s:(-s['recall_at_100_all'],-s['ndcg_at_10_all'],s['config']))
    return {'config':scores[0]['config'],'scores':scores,'selected_at_utc':datetime.now(timezone.utc).isoformat(),
            'rule':'Pooled macro Recall@100 on m72h/m48h samples; ties: NDCG@10, config name.',
            'holdout_used_for_selection':False}


def report(state: dict) -> None:
    write_json(ROOT/'reports'/'candidates.json',state)
    lines = ['# Этап 4: кандидаты для ранжирования','','Статус: '+state['status'],
             '', 'Граф совместных взаимодействий строится только по прошлым семи дням. '
             'Настройки выбираются по Recall@100 на выборках m72h и m48h; m24h — отложенная оценка.',
             '', '| Вариант | m72h Recall@100, непустые | m48h Recall@100, непустые |', '|---|---:|---:|']
    if len(state.get('development',{}))==2:
        for config in retrieval.CONFIGS:
            values = [state['development'][f][config]['metrics']['recall_at_100_nonempty'] for f in ('m72h','m48h')]
            lines.append(f'| {config} | {values[0]:.6f} | {values[1]:.6f} |')
    if 'selection' in state:
        lines += ['',f"Выбран **{state['selection']['config']}** до запуска отложенного среза."]
    if 'holdout' in state:
        m = state['holdout']['metrics']
        baseline = read_json(ROOT/'reports'/'baseline.json')['holdout']['metrics']
        lines += ['', '## Отложенный срез m24h', '',f"Запросов: {m['requests']}; непустых целей: {m['positive_requests']}.",
                  '', '| Метрика | Популярность | Выбранные кандидаты |', '|---|---:|---:|']
        for metric in ('recall_at_100_all','recall_at_100_nonempty','ndcg_at_10_all','ndcg_at_10_nonempty'):
            lines.append(f"| {metric} | {baseline[metric]:.8f} | {m[metric]:.8f} |")
        lines += ['', 'NDCG@10 относится к простому порядку источников до обучения ранжирования. '
                  'Критерий этого этапа — Recall@100. Никаких будущих целей в признаки или списки не добавлялось.']
    if state['status']=='complete':
        selected = state['selection']['config']
        lines += ['', '## Сохранённые данные', '']
        for name in ('m72h','m48h','m24h','submission'):
            manifest = read_json(OUT/name/selected/'manifest.json')
            m = manifest['result']['metrics']
            lines.append(f"- `artifacts/candidates/{name}/{selected}/`: {m['requests']} запросов, {m['candidates']} кандидатов.")
        lines += ['', 'm72h и m48h содержат выборки по 12 000 пользователей, m24h и submission — полные запросы. '
                  'Запросы без кандидатов сохранены в отдельных `requests.parquet`. '
                  'Итоговые Parquet содержат до 100 кандидатов на запрос и признаки для CatBoost. '
                  'Файлы baseline `answer.csv` и `answer_extra.csv` относятся к этапу 3.',
                  '', 'Пройдены проверки каталога, сегмента, исключений, уникальности и покрытия. '
                  'Метрики независимо пересчитаны по сохранённым Parquet.']
    lines += ['', '## Ограничения', '', 'Каталог считается допустимым набором активных объявлений; отдельного признака активности нет. '
              'Исторический каталог восстановлен из прошлых событий. Граф ограничен семью днями и последними '
              '20 объявлениями на пользователя в сегменте. Метрики локальной валидации не равны метрикам скрытого теста.', '']
    (ROOT/'reports'/'candidates.md').write_text('\n'.join(lines),encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--memory-limit',default='1500MB')
    parser.add_argument('--stop-after',choices=['development','holdout','submission'],default='submission')
    parser.add_argument('--full-development',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    con = connect(OUT/'work.duckdb',memory_limit=args.memory_limit,threads=1)
    state = {'status':'running','development':{}}
    began = perf_counter()
    try:
        if args.full_development:
            state = {'status':'running','development':{},'full_development':True,
                     'configs':['recent20_graph60_pop']}
            for name in ('m72h','m48h'):
                state['development'][name] = run_context(
                    con,name,('recent20_graph60_pop',),args.resume,full=True)
                write_json(ROOT/'reports'/'full_candidates.json',state)
            state.update(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
                         elapsed_seconds=round(perf_counter()-began,3))
            write_json(ROOT/'reports'/'full_candidates.json',state)
            log('Full development complete: reports/full_candidates.json and artifacts/candidates/*_full/')
            return
        for name in ('m72h','m48h'):
            state['development'][name] = run_context(con,name,tuple(retrieval.CONFIGS),args.resume)
            report(state)
        selection = choose(state['development'])
        selection_path = OUT/'selection.json'
        if args.resume and selection_path.exists():
            previous = read_json(selection_path)
            if previous['scores']==selection['scores']:
                selection = previous
        write_json(selection_path,selection)
        state['selection'] = selection
        report(state)
        if args.stop_after=='development':
            return
        config = selection['config']
        log(f'Selected {config}; evaluating full holdout without tuning')
        state['holdout'] = run_context(con,'m24h',(config,),args.resume)[config]
        report(state)
        if args.stop_after=='holdout':
            return
        state['submission'] = run_context(con,'submission',(config,),args.resume)[config]
        state.update(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=round(perf_counter()-began,3))
        report(state)
        log('Stage 4 complete: reports/candidates.md and artifacts/candidates/')
    finally:
        con.close()


if __name__=='__main__':
    main()
