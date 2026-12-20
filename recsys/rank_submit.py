"""Apply a trained ranker to full submission candidate features."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from time import perf_counter

import duckdb
import pandas as pd
from catboost import CatBoostRanker, Pool

from . import baseline
from .baseline import DATA, bind_submission_requests, check_csv, fingerprint, sha256
from .validation import ROOT, sql_path, write_json

BATCH_ROWS = 50


def _key(features: Path, model_path: Path | None, columns: list[str]) -> dict:
    parts = sorted(features.glob('part-*.parquet'))
    if not parts:
        raise FileNotFoundError(f'No feature parts under {features}')
    return {'parts': {p.name: fingerprint(p) for p in parts},
            'model': sha256(model_path) if model_path else None,
            'columns': columns, 'code': sha256(Path(__file__))}


def submit(con, features: Path, requests: Path, model_path: Path | None,
           columns: list[str], out: Path, resume: bool, ensemble_paths=None,
           ensemble_method="mean") -> dict:
    """Rank cached feature parts and write validated answer.csv and answer_extra.csv.

    `out` is a working directory; published files are copied atomically to the
    repository root after both outputs pass validation. Existing outputs are
    backed up under artifacts/rank_submit/backups before replacement.
    """
    began = perf_counter()
    features, requests, out = features.resolve(), requests.resolve(), out.resolve()
    model_path = model_path.resolve() if model_path else None
    if model_path and 'rank' not in columns:
        raise ValueError('columns must include rank')
    key = _key(features, model_path, columns)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'predictions'
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    ensemble=[]
    if ensemble_paths:
        key["ensemble"]=[sha256(Path(p)) for p in ensemble_paths]
        key["ensemble_method"]=ensemble_method
        for path in ensemble_paths:
            member=CatBoostRanker()
            member.load_model(str(path))
            ensemble.append(member)
    if model_path:
        model = CatBoostRanker()
        model.load_model(str(model_path))

    def predict(frame):
        if ensemble:
            from .up_rank_fit import ensemble_predictions
            features_pool=Pool(frame[columns],feature_names=columns)
            predictions=[member.predict(features_pool,thread_count=2) for member in ensemble]
            return ensemble_predictions(predictions,frame.request_id.to_numpy(),ensemble_method)
        if model:
            return model.predict(Pool(frame[columns], feature_names=columns), thread_count=2)
        return -frame["rank"]

    parts = sorted(features.glob('part-*.parquet'))
    pred_files = []
    for part in parts:
        target = cache / part.name
        meta = target.with_suffix('.json')
        if resume and target.exists() and meta.exists():
            saved = json.loads(meta.read_text(encoding='utf-8'))
            if saved.get('key') == key and saved.get('artifact') == fingerprint(target):
                pred_files.append(target)
                continue
        source = f"read_parquet({sql_path(part)})"
        selected = ','.join(dict.fromkeys(['request_id', 'item_id', 'rank', *columns]))
        cursor = con.execute(f'SELECT {selected} FROM {source} ORDER BY request_id,rank,item_id')
        temporary = target.with_suffix('.parquet.tmp')
        raw_csv = target.with_suffix('.raw.csv.tmp')
        with raw_csv.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle, lineterminator='\n')
            writer.writerow(['request_id', 'item_id', 'rank', 'score'])
            carry = pd.DataFrame()
            while True:
                frame = cursor.fetch_df_chunk(BATCH_ROWS)
                if frame is None or frame.empty:
                    break
                # Keep the trailing request intact so a group is never split
                # across CatBoost prediction calls.
                combined = pd.concat([carry, frame], ignore_index=True) if not carry.empty else frame
                tail_id = combined.iloc[-1]['request_id']
                stable = combined.loc[combined.request_id != tail_id]
                carry = combined.loc[combined.request_id == tail_id].copy()
                if len(carry) > 10_000:
                    raise ValueError(f'Request group exceeds bounded prediction batch in {part.name}')
                if not stable.empty:
                    stable['score'] = predict(stable)
                    stable = stable.sort_values(['request_id','score','rank','item_id'], ascending=[True,False,True,True])
                    stable = stable.groupby('request_id', sort=False).head(10)
                    for rid, iid, rank, score in stable[['request_id','item_id','rank','score']].itertuples(index=False, name=None):
                        writer.writerow([rid,iid,rank,score])
            if not carry.empty:
                stable = carry
                stable['score'] = predict(stable)
                stable = stable.sort_values(['score','rank','item_id'], ascending=[False,True,True]).head(10)
                for rid, iid, rank, score in stable[['request_id','item_id','rank','score']].itertuples(index=False, name=None):
                    writer.writerow([rid,iid,rank,score])
        con.execute(f"COPY (SELECT * FROM read_csv({sql_path(raw_csv)},header=true)) TO {sql_path(temporary)} (FORMAT PARQUET)")
        raw_csv.unlink()
        temporary.replace(target)
        write_json(meta, {'key': key, 'artifact': fingerprint(target)})
        pred_files.append(target)

    union = ','.join(sql_path(p) for p in pred_files)
    con.execute(f"CREATE OR REPLACE TEMP VIEW rs_predictions AS SELECT * FROM read_parquet([{union}])")
    for filename in ('requests.parquet', 'requests_extra.parquet'):
        source = DATA / filename
        if not source.exists():
            raise FileNotFoundError(source)
    missing = con.execute(f"""SELECT count(*) FROM (
        SELECT * FROM read_parquet({sql_path(DATA/'requests.parquet')})
        EXCEPT SELECT * FROM read_parquet({sql_path(DATA/'requests_extra.parquet')}))""").fetchone()[0]
    if missing:
        raise ValueError('Main requests are not an exact subset of extra requests')

    # Validate that feature coverage equals the supplied all-requests universe.
    con.execute(f'CREATE OR REPLACE TEMP VIEW rs_requests AS SELECT * FROM read_parquet({sql_path(requests)})')
    extra_ids = con.execute('SELECT count(*) FROM rs_predictions p ANTI JOIN rs_requests r USING(request_id)').fetchone()[0]
    if extra_ids:
        raise ValueError(f'Candidate requests absent from request universe: {extra_ids}')

    extra = out / 'answer_extra.csv'
    con.execute(f"CREATE OR REPLACE VIEW catalog AS SELECT * FROM read_parquet({sql_path(DATA/'catalog.parquet')})")
    con.execute("""CREATE OR REPLACE TEMP VIEW rs_ranked AS SELECT request_id,
        string_agg(CAST(item_id AS VARCHAR), ' ' ORDER BY score DESC,rank,item_id) AS item_ids
        FROM rs_predictions GROUP BY request_id""")
    con.execute(f"""COPY (SELECT r.request_id,coalesce(p.item_ids,'') AS item_ids
        FROM rs_requests r LEFT JOIN rs_ranked p USING(request_id) ORDER BY r.request_id)
        TO {sql_path(extra)} (FORMAT CSV,HEADER true,DELIMITER ',')""")

    bind_submission_requests(con, 'requests_extra.parquet')
    blocks = DATA / 'history.parquet'
    con.execute(f"CREATE OR REPLACE VIEW rs_history AS SELECT * FROM read_parquet({sql_path(blocks)})")
    con.execute("""CREATE OR REPLACE VIEW blocked_pairs AS SELECT user_id,item_id,
        min(event_time_offset_us) AS first_contact_offset_us FROM rs_history
        WHERE event_type='first_text_message' AND event_time_offset_us<0 GROUP BY user_id,item_id""")
    prior = con.execute("""SELECT count(*) FROM rs_predictions p JOIN requests r USING(request_id)
        JOIN rs_history h ON h.user_id=r.user_id AND h.item_id=p.item_id
        WHERE h.event_type='first_text_message' AND h.event_time_offset_us<0""").fetchone()[0]
    if prior:
        raise ValueError(f'Candidates include {prior} prior-contact pairs')
    extra_checks = check_csv(con, extra, None, {})
    main = out / 'answer.csv'
    con.execute(f"""COPY (SELECT p.request_id,p.item_ids FROM read_csv({sql_path(extra)},header=true,all_varchar=true) p
        SEMI JOIN read_parquet({sql_path(DATA/'requests.parquet')}) r USING(request_id) ORDER BY p.request_id)
        TO {sql_path(main)} (FORMAT CSV, HEADER true, DELIMITER ',')""")
    if main.stat().st_size > 5_000_000:
        raise ValueError(f'Main submission exceeds 5 MB: {main.stat().st_size} bytes')
    bind_submission_requests(con, 'requests.parquet')
    main_checks = check_csv(con, main, None, {})

    backups = ROOT / 'artifacts' / 'rank_submit' / 'backups'
    files = {}
    for path, checks in ((main, main_checks), (extra, extra_checks)):
        destination = ROOT / path.name
        if destination.exists():
            backups.mkdir(parents=True, exist_ok=True)
            backup = backups / (path.stem + '.' + sha256(destination)[:12] + path.suffix)
            if not backup.exists():
                shutil.copyfile(destination, backup)
        temporary = destination.with_suffix('.csv.tmp')
        shutil.copyfile(path, temporary)
        temporary.replace(destination)
        files[path.name] = {'bytes': destination.stat().st_size, 'sha256': sha256(destination), 'checks': checks}
    return {'files': files, 'main_is_subset_of_extra': True, 'prior_contacts': prior,
            'request_source': str(requests), 'model_sha256': key['model'],
            'ensemble_sha256': key.get('ensemble'),
            'seconds': round(perf_counter()-began, 3)}
