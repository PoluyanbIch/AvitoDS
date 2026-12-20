"""Readable experiment log derived from verified run outputs."""
from .validation import ROOT
from .baseline import read_json

REPORTS = ROOT/'reports'


def target_breakdown(state):
    """Measure retrieved and ranked targets that the buyer had already seen."""
    import numpy as np
    import pandas as pd
    from catboost import CatBoostRanker
    from .rank_experiment import load_data
    from .validation import connect, sql_path, DAY_US

    choice = state['selection']
    folder = ROOT/'artifacts'/'ranking'
    source = folder/('favorites' if choice['alternative'] else 'original')/'m24h'/'features'
    validation = ROOT/'artifacts'/'validation'/'m24h'
    requests = validation/'requests.parquet'
    targets = validation/'targets.parquet'
    columns = state['holdout_model'].get('columns',['rank'])
    con = connect(folder/'diagnostics.duckdb',memory_limit='800MB',threads=1)
    try:
        fold = load_data(con,source,requests,targets,columns)
        if choice['variant']=='M0':
            idx = np.arange(len(fold.group))
        else:
            model = CatBoostRanker()
            model.load_model(str(folder/'holdout.cbm'))
            prediction = model.predict(fold.x.loc[:,columns],thread_count=2)
            idx = np.lexsort((fold.items,fold.x['rank'].to_numpy(),-prediction,fold.group))
        groups = fold.group[idx]
        counts = np.bincount(groups,minlength=len(fold.queries))
        rank = np.arange(len(groups))-np.repeat(counts.cumsum()-counts,counts)+1
        hit = fold.y[idx].astype(bool)
        ranks = pd.DataFrame({'request_id':fold.queries.request_id.to_numpy()[groups[hit]],
                              'item_id':fold.items[idx][hit],'position':rank[hit]})
        history = ROOT/'public_dataset'/'history.parquet'
        truth = con.execute(f"""
            WITH targets AS (
                SELECT t.request_id,t.item_id,r.user_id
                FROM read_parquet({sql_path(targets)}) t
                JOIN read_parquet({sql_path(requests)}) r USING(request_id)
            ), past AS (
                SELECT h.user_id,h.item_id,bool_or(event_type='view') AS seen,
                       bool_or(event_type='favorite') AS favorited
                FROM read_parquet({sql_path(history)}) h
                SEMI JOIN targets t USING(user_id,item_id)
                WHERE event_time_offset_us<{-DAY_US} AND event_type IN ('view','favorite')
                GROUP BY h.user_id,h.item_id
            )
            SELECT t.request_id,t.item_id,coalesce(p.seen,false) AS seen,
                   coalesce(p.favorited,false) AS favorited
            FROM targets t LEFT JOIN past p USING(user_id,item_id)
        """).df()
    finally:
        con.close()
    merged = truth.merge(ranks,on=['request_id','item_id'],how='left',validate='one_to_one')
    merged['retrieved'] = merged.position.notna()
    merged['top10'] = merged.position<=10
    if int(merged.retrieved.sum())!=int(fold.y.sum()):
        raise ValueError('Diagnostic target counts disagree')
    output = {}
    for field in ('seen','favorited'):
        output[field] = {str(bool(value)):{'targets':len(group),'retrieved':int(group.retrieved.sum()),
                                           'top10':int(group.top10.sum())}
                         for value,group in merged.groupby(field)}
    return output


def render():
    state = read_json(REPORTS/'ranking.json')
    if state['status']!='complete':
        raise ValueError('Finish ranking first')
    choice = state['selection']
    trial = state['favorite_trial']
    holdout = state['holdout']
    model = state['final_model']
    boot = holdout['bootstrap']
    selected = 'избранное за всю историю → недавние → граф → популярность' if choice['alternative'] else 'недавние → граф → популярность'
    lines = [
        '# Этапы 5–9. Обучение и оценка ранжирования','','Выбрана конфигурация **'+choice['variant']+
        '**. Деревьев — '+str(choice['trees'])+'. Порядок источников — '+selected+'.',
        '', '## Полные ранние срезы и эксперимент с избранным','',
        f"На выборках m72h и m48h участвовало {trial['positive_requests']} запросов с целями. "
        f"Добавление до 10 избранных из всей прошлой истории изменило Recall@100 на этих запросах "
        f"с {trial['baseline_recall_at_100_nonempty']:.2%} до {trial['trial_recall_at_100_nonempty']:.2%}. "
        "Порог для расширения эксперимента — 0,5 п.п.",
        '', '| Срез | Запросы | С целями | С обоими классами | Обучающие строки | Recall@100 на непустых |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in state['folds'].items():
        lines.append(f"| {name} | {r['requests']} | {r['positive_requests']} | {r['training_groups']} | "
                     f"{r['training_rows']} | {r['recall_at_100_nonempty']:.5f} |")
    lines += ['', '## Выбор на m48h', '',
        'M0 использует порядок генератора. M1 использует популярность, связи и позиции источников. '
        'M2 добавляет персональные, географические и временные признаки. M1 и M2 обучены с YetiRank. '
        'M3 оптимизирует YetiRank с режимом NDCG и top=10, M4 использует QuerySoftMax. '
        'Метка «+» указывает на эксперимент с избранным.',
        '', '| Модель | Деревья | NDCG@10 все | NDCG@10 непустые | Recall@100 непустые |','|---|---:|---:|---:|---:|']
    for row in state['experiments']:
        r = row['metrics']
        lines.append(f"| {row['variant']}{'+' if row['alternative'] else ''} | {row['trees']} | "
                     f"{r['ndcg_at_10_all']:.8f} | {r['ndcg_at_10_nonempty']:.6f} | {r['recall_at_100_nonempty']:.6f} |")
    lines += ['', '## Проверка на m24h','',
        'Срез уже использовался для сравнения этапов 3 и 4. Параметры нового ранжирования '
        'выбраны только на m48h. Модель переобучена на двух ранних срезах. '
        'В метриках по всем запросам пустая цель даёт ноль. В знаменателе IDCG учитываются '
        'все допустимые цели, включая отсутствующие в сотне.', '',
        '| Метод | NDCG@10 все | NDCG@10 непустые | Recall@100 все | Recall@100 непустые |',
        '|---|---:|---:|---:|---:|']
    for label,r in [('Популярность',read_json(REPORTS/'baseline.json')['holdout']['metrics']),
                    ('Этап 4',holdout['reference']),('Выбранная система',holdout['ranked'])]:
        lines.append(f"| {label} | {r['ndcg_at_10_all']:.8f} | {r['ndcg_at_10_nonempty']:.6f} | "
                     f"{r['recall_at_100_all']:.8f} | {r['recall_at_100_nonempty']:.6f} |")
    lo,hi = boot['ci95_all']
    lines += ['',f"Изменение NDCG@10 по всем запросам относительно этапа 4 — {boot['delta_all']:+.8f}. "
              f"95% интервал [{lo:+.8f}, {hi:+.8f}] получен парным бутстрэпом по пользователям, "
              f"{boot['repeats']} повторов. Он отражает неопределённость внутри одной даты.",
              '', '## Разбор ошибок m24h', '',
              'Группы по просмотрам и избранному определяются наличием таких действий у пользователя '
              'в доступной прошлой истории. Длина истории измеряется числом разных просмотренных объявлений за неделю. '
              'Последние три столбца содержат числа целевых пар. В каждой разбивке учтены все непустые цели.',
              '', '| Разрез | Группа | Запросы | NDCG@10 | Вне сотни | Позиции 11–100 | В десятке |',
              '|---|---|---:|---:|---:|---:|---:|']
    for field,label in [('seen_in_pool','Просмотр'),('favorite_in_pool','Избранное'),('history','История'),('microcat_id','Микрокатегория')]:
        for group,r in holdout['errors'][field].items():
            lines.append(f"| {label} | {group} | {r['positive_requests']} | {r['ndcg_at_10']:.5f} | "
                         f"{r['missed']} | {r['below10']} | {r['top10']} |")
    breakdown = target_breakdown(state)
    lines += ['', '## Попадания по прошлому взаимодействию именно с целевым объявлением','',
              '| Признак | Группа | Целевые пары | В сотне | В десятке |',
              '|---|---|---:|---:|---:|']
    for field,label in [('seen','Ранее просмотрено'),('favorited','Ранее в избранном')]:
        for value,group in breakdown[field].items():
            lines.append(f"| {label} | {'Да' if value=='True' else 'Нет'} | {group['targets']} | "
                         f"{group['retrieved']} | {group['top10']} |")
    if model:
        lines += ['', '## Финальная модель', '',
                  f"После оценки использованы все три даты, {model['groups']} групп, {model['rows']} строк, "
                  f"{len(model['columns'])} признаков. Обучение на CPU заняло {model['seconds']:.1f} с. "
                  "Важность по PredictionValuesChange отражает вклад в изменения предсказаний.",
                  '','| Признак | Важность |','|---|---:|']
        for field,value in list(model['importance'].items())[:12]:
            lines.append(f'| {field} | {value:.3f} |')
    submission = state['submission']
    lines += ['','## Выгрузка','',f"Пакетное ранжирование, запись и проверки заняли {submission['seconds']:.1f} с "
              "на локальной машине. Подготовка признаков считается отдельно. "
              "Время включает только работу текущего запуска при наличии кэша.",'']
    for name,info in submission['files'].items():
        c = info['checks']['coverage']
        lines.append(f"- `{name}` — {c['requests']} запросов, {info['bytes']} байт, "
                     f"коротких списков {c['short_predictions']}, пустых {c['empty_predictions']}.")
    lines += ['', 'Каталог теста считается доступным множеством. На исторических датах статус объявления '
              'приближён по наблюдаемым событиям. Результаты локальной оценки не гарантируют балл Stepik. '
              'Параметры, значения признаков важности, контрольные суммы и проверки собраны в [JSON](ranking.json).','']
    (REPORTS/'ranking.md').write_text('\n'.join(lines),encoding='utf-8')
    plan = ROOT/'PLAN.md'
    if plan.is_file():
        completed = {
            '7.1.': 'Разбор ошибок и важность признаков в reports/ranking.md.',
            '8.': (f"На m24h NDCG@10 {holdout['ranked']['ndcg_at_10_nonempty']:.5f}, "
                   f"Recall@100 {holdout['ranked']['recall_at_100_nonempty']:.2%} по непустым целям. "
                   "Интервал бутстрэпа в reports/ranking.json."),
            'Переобучить на трёх датах': 'Финальные параметры и время обучения в reports/ranking.json.',
            'Сохранить копии baseline.': 'Проверки, размеры и SHA-256 в reports/ranking.json.',
            'Сформировать answer_extra.csv': 'Оба CSV сохранены и проверены.',
        }
        updated = []
        for line in plan.read_text(encoding='utf-8').splitlines():
            for prefix,note in completed.items():
                if line.startswith('- [ ] '+prefix):
                    line = line.replace('- [ ]','- [x]',1)+' '+note
                    break
            updated.append(line)
        plan.write_text('\n'.join(updated)+'\n',encoding='utf-8')


if __name__=='__main__':
    render()
