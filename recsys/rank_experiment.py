"""Evaluate the exact project metric on complete candidate groups with known targets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from .baseline import log
from .validation import sql_path

VARIANTS = {
    'M1': ('YetiRank', 5), 'M2': ('YetiRank', 5),
    'M3': ('YetiRank:mode=NDCG;top=10', 6), 'M4': ('QuerySoftMax', 5)
}
CHECKPOINTS = (50, 100, 200, 300)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0., DISCOUNT.cumsum()]


@dataclass
class FoldData:
    x: pd.DataFrame
    y: np.ndarray
    items: np.ndarray
    group: np.ndarray
    queries: pd.DataFrame
    user_counts: pd.Series

    @property
    def total(self):
        return int(self.user_counts.sum())

    def train_mask(self):
        size = np.bincount(self.group, minlength=len(self.queries))
        pos = np.bincount(self.group, weights=self.y, minlength=len(size))
        return ((pos > 0) & (pos < size))[self.group]

    def scores(self, prediction=None):
        # Indices refer to all positive queries, including those with no candidates.
        idx = np.arange(len(self.group))
        if prediction is not None:
            if len(prediction) != len(idx) or not np.isfinite(prediction).all():
                raise ValueError('Invalid prediction scores')
            idx = np.lexsort((self.items, self.x['rank'].to_numpy(), -prediction, self.group))
        groups = self.group[idx]
        n = len(self.queries)
        counts = np.bincount(groups, minlength=n)
        rank = np.arange(len(groups)) - np.repeat(counts.cumsum()-counts, counts)
        hit = self.y[idx].astype(bool)
        top = hit & (rank < 10)
        dcg = np.bincount(groups[top], weights=DISCOUNT[rank[top]], minlength=n)
        relevant = self.queries['relevant'].to_numpy(dtype=int)
        return pd.DataFrame({
            'ndcg_at_10': dcg / IDEAL[np.minimum(relevant, 10)],
            'recall_at_100': np.bincount(groups[hit], minlength=n) / relevant,
            'hits100': np.bincount(groups[hit], minlength=n),
            'hits10': np.bincount(groups[top], minlength=n)
        })

    def metrics(self, scores):
        result = {'requests': self.total, 'positive_requests': len(scores)}
        for key in ('ndcg_at_10','recall_at_100'):
            result[key+'_all'] = float(scores[key].sum()/self.total)
            result[key+'_nonempty'] = float(scores[key].mean())
        return result


def load_data(con, folder: Path, requests: Path, target: Path, columns: list[str]) -> FoldData:
    con.execute(f"CREATE OR REPLACE TEMP VIEW rr AS SELECT * FROM read_parquet({sql_path(requests)})")
    con.execute(f"CREATE OR REPLACE TEMP VIEW rt AS SELECT request_id,item_id FROM read_parquet({sql_path(target)})")
    con.execute("""CREATE OR REPLACE TEMP TABLE rq AS
        SELECT r.request_id,r.user_id,r.microcat_id,count(*) AS relevant,
            (row_number() OVER(ORDER BY r.request_id)-1)::INTEGER AS gid
        FROM rr r JOIN rt t USING(request_id) GROUP BY r.request_id,r.user_id,r.microcat_id""")
    queries = con.execute("SELECT * FROM rq ORDER BY gid").df()
    users = con.execute("SELECT user_id,count(*) AS n FROM rr GROUP BY user_id ORDER BY user_id").df()
    if not len(queries) or queries.relevant.sum() != con.execute('SELECT count(*) FROM rt').fetchone()[0]:
        raise ValueError('No targets or target set inconsistent with requests')
    if set(columns) & {'request_id','user_id','item_id','anchor_item_id','gid','target','label'}:
        raise ValueError('Identifiers and targets are forbidden as model inputs')
    features = ','.join(f'f."{c}"::FLOAT AS "{c}"' for c in columns)
    frame = con.execute(f"""SELECT q.gid,f.item_id,(t.item_id IS NOT NULL)::TINYINT AS label,{features}
        FROM read_parquet({sql_path(folder/'part-*.parquet')}) f
        JOIN rq q USING(request_id) LEFT JOIN rt t USING(request_id,item_id)
        ORDER BY q.gid,f.rank,f.item_id""").df()
    group,items,y = (frame.pop(k).to_numpy() for k in ('gid','item_id','label'))
    return FoldData(frame, y, items, group, queries, users.set_index('user_id')['n'])


def fit(folds, variant, columns, iterations, path):
    loss, depth = VARIANTS[variant]
    params = dict(iterations=iterations, learning_rate=.05, depth=depth, l2_leaf_reg=5,
                  random_seed=42, thread_count=2, task_type='CPU', allow_writing_files=False,
                  loss_function=loss, eval_metric='NDCG:top=10', verbose=False)
    frames, labels, groups = [], [], []
    offset = 0
    for fold in folds:
        mask = fold.train_mask()
        frames.append(fold.x.loc[mask,columns])
        labels.append(fold.y[mask])
        groups.append(fold.group[mask]+offset)
        offset += len(fold.queries)
    data = pd.concat(frames,ignore_index=True)
    del frames
    pool = Pool(data,label=np.concatenate(labels),group_id=np.concatenate(groups),thread_count=2)
    del data
    log(f'{variant} {iterations} trees, {sum(map(len,groups))} rows')
    start = perf_counter()
    model = CatBoostRanker(**params)
    model.fit(pool)
    path.parent.mkdir(parents=True,exist_ok=True)
    model.save_model(str(path))
    importance = model.get_feature_importance(type='PredictionValuesChange',data=pool,thread_count=2)
    return model, {'params':params,'columns':list(columns),'seconds':round(perf_counter()-start,3),
                   'importance':dict(sorted(zip(columns,map(float,importance)),key=lambda p:-p[1])),
                   'groups':sum(len(np.unique(g)) for g in groups),'rows':pool.num_row()}


def evaluate(model, data, columns, trees):
    prediction = model.predict(data.x.loc[:,columns], ntree_end=trees, thread_count=2)
    return data.scores(np.asarray(prediction))


def best(rows):
    return min(rows,key=lambda x:(-x['metrics']['ndcg_at_10_all'],x['trees'],x['variant']))


def bootstrap(data, base, current, repeats=1000):
    # Resample users, carrying all their requests (including queries with no goals).
    delta = current.ndcg_at_10-base.ndcg_at_10
    by_user = delta.groupby(data.queries.user_id).sum().reindex(data.user_counts.index,fill_value=0.).to_numpy()
    counts = data.user_counts.to_numpy()
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        sample = rng.integers(len(counts),size=len(counts))
        values.append(by_user[sample].sum()/counts[sample].sum())
    return {'repeats':repeats,'seed':42,'delta_all':float(delta.sum()/data.total),
            'ci95_all':np.quantile(values,[.025,.975]).tolist()}


def diagnostics(data, scores):
    q = data.queries.copy()
    q['ndcg'] = scores.ndcg_at_10
    q['missed'] = q.relevant - scores.hits100
    q['below10'] = scores.hits100 - scores.hits10
    q['top10'] = scores.hits10
    history = data.x[['user_views','user_favorites','user_week_items']].groupby(data.group).max()
    q['history'] = pd.cut(history.user_week_items,[-np.inf,5,20,np.inf],labels=['0-5','6-20','21+'])
    q['favorite_in_pool'] = history.user_favorites > 0
    q['seen_in_pool'] = history.user_views > 0
    result = {}
    for key in ('history','favorite_in_pool','seen_in_pool','microcat_id'):
        split = q.groupby(key,observed=True,dropna=False)
        result[key] = {str(k):{'positive_requests':len(f),'ndcg_at_10':float(f.ndcg.mean()),
                            'missed':int(f.missed.sum()),'below10':int(f.below10.sum()),'top10':int(f.top10.sum())}
                       for k,f in split}
    return result
