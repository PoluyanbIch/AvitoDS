"""As-of item and buyer features. Labels never enter this module."""
from pathlib import Path

from .baseline import fingerprint, log, read_json, sha256
from .validation import DAY_US, HOUR_US, ROOT, sql_path, write_json

POPULARITY = [f'{e}_{w}' for e in ('view','favorite','contact') for w in ('1d','7d','all')]
BASE_FEATURES = [
    'rank','graph_score','co_users','co_views','co_favorites','favorite_users','contact_users',
    'graph_rank','popularity_rank','recent_rank','source_mask','retrieval_source','source_count',
    *POPULARITY,'anchor_favorite_1d','anchor_view_1d','candidate_favorite_rate',
    'candidate_contact_rate','no_history','views_trend','favorites_trend','view_delta','favorite_delta',
]
FEATURES = BASE_FEATURES + [
    'recent_age_hours','same_location','location_share','candidate_age_days','candidate_idle_hours',
    'anchor_elapsed_hours','user_week_items','user_week_views','user_favorites','user_views',
    'user_contacts','segment_views','segment_items','category_share',
    'candidate_user_views','candidate_user_favorites','seen','favorited','interaction_days',
    'candidate_user_age_hours','candidate_user_favorite_age_hours','events_1d','events_7d',
]


def build_features(con,name: str,candidates: Path,requests: Path,output: Path,resume: bool,
                   validation_root: Path | None = None) -> None:
    if name not in {'m144h','m120h','m96h','m72h','m48h','m24h','submission'}:
        raise ValueError(name)
    fold = (validation_root or ROOT/'artifacts'/'validation')/name
    public = ROOT/'public_dataset'
    test = name=='submission'
    manifest = {} if test else read_json(fold/'manifest.json')
    history = public/'history.parquet' if test else (fold/manifest['history_path']).resolve()
    cutoff = 0 if test else int(manifest['fold']['cutoff_us'])
    catalog = (public if test else fold)/'catalog.parquet'
    stats = ROOT/'artifacts'/'baseline'/'features'/name/'item_stats.parquet'
    meta = read_json(stats.with_name('metadata.json'))
    if (meta['key']['cutoff_us']!=cutoff or meta['key']['source']!=fingerprint(history)
            or meta['artifact']!=fingerprint(stats)):
        raise ValueError(f'Inconsistent popularity cache for {name}')
    files = sorted(candidates.glob('part-*.parquet'))
    if not files:
        raise ValueError('No candidate parts')
    key = {'cutoff':cutoff,'code':sha256(Path(__file__)),
           'inputs':{p.name:fingerprint(p) for p in [history,catalog,stats,requests,*files]}}
    output.mkdir(parents=True,exist_ok=True)
    metadata = output/'features.json'
    old = read_json(metadata) if resume and metadata.exists() else {}
    done = old['parts'] if old.get('key')==key else {}
    batches = [files[i:i+6] for i in range(0,len(files),6)]
    def pending(i):
        p = output/f'part-{i:04d}.parquet'
        return not p.exists() or done.get(p.name)!=fingerprint(p)
    if not any(pending(i) for i in range(len(batches))):
        return
    week,day = cutoff-7*DAY_US,cutoff-DAY_US
    con.execute(f"CREATE OR REPLACE TEMP VIEW rf_input AS SELECT * FROM read_parquet({sql_path(candidates/'part-*.parquet')})")
    con.execute(f"CREATE OR REPLACE TEMP VIEW rf_past AS SELECT * FROM read_parquet({sql_path(history)}) WHERE event_time_offset_us<{cutoff}")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rf_req AS
        SELECT r.* FROM read_parquet({sql_path(requests)}) r
        SEMI JOIN (SELECT DISTINCT request_id FROM rf_input) c USING(request_id)""")
    # Restrict the buyer side only. Popularity and exposure dates always span all past users.
    log(f'{name}: distinct past interactions of request users')
    con.execute("""CREATE OR REPLACE TEMP TABLE rf_log AS SELECT DISTINCT h.* FROM rf_past h
        SEMI JOIN (SELECT DISTINCT user_id FROM rf_req) u USING(user_id)""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rf_users AS
        SELECT user_id,count(*) AS events,
            count(*) FILTER(WHERE event_type='view') AS user_views,
            count(*) FILTER(WHERE event_type='favorite') AS user_favorites,
            count(DISTINCT item_id) FILTER(WHERE event_type='first_text_message') AS user_contacts,
            count(*) FILTER(WHERE event_type='view' AND event_time_offset_us>={week}) AS user_week_views,
            count(DISTINCT item_id) FILTER(WHERE event_type='view' AND event_time_offset_us>={week}) AS user_week_items
        FROM rf_log GROUP BY user_id""")
    con.execute("""CREATE OR REPLACE TEMP TABLE rf_loc AS
        SELECT user_id,location_id,count(*) AS loc_events FROM rf_log GROUP BY user_id,location_id""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rf_context AS
        WITH cat AS (SELECT user_id,microcat_id,count(*) AS n FROM rf_log GROUP BY user_id,microcat_id),
        seg AS (SELECT user_id,microcat_id,region_id,count(DISTINCT item_id) AS segment_items,
            count(*) AS segment_views FROM rf_log WHERE event_type='view' GROUP BY user_id,microcat_id,region_id)
        SELECT r.request_id,r.user_id,r.location_id AS anchor_location,
            ({cutoff}-r.anchor_view_offset_us)/{HOUR_US}.0 AS anchor_elapsed_hours,
            coalesce(a.favorite_1d,0) AS anchor_favorite_1d,coalesce(a.view_1d,0) AS anchor_view_1d,
            u.* EXCLUDE(user_id),coalesce(seg.segment_views,0) AS segment_views,
            coalesce(seg.segment_items,0) AS segment_items,coalesce(cat.n,0)/u.events AS category_share
        FROM rf_req r JOIN rf_users u USING(user_id)
        LEFT JOIN seg USING(user_id,microcat_id,region_id)
        LEFT JOIN cat USING(user_id,microcat_id)
        LEFT JOIN read_parquet({sql_path(stats)}) a ON a.item_id=r.anchor_item_id""")
    con.execute('DROP TABLE rf_users')
    log(f'{name}: past exposure dates and popularity')
    if test:
        con.execute("""CREATE OR REPLACE TEMP TABLE rf_dates AS
            SELECT item_id,min(event_time_offset_us) AS first_seen_offset_us,
                max(event_time_offset_us) AS last_seen_offset_us FROM rf_past GROUP BY item_id""")
    dates_join = 'LEFT JOIN rf_dates USING(item_id)' if test else ''
    popularity = ','.join(f'coalesce(s.{p},0) AS {p}' for p in POPULARITY)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rf_items AS
        SELECT c.item_id,c.location_id,{popularity},
               coalesce(({cutoff}-first_seen_offset_us)/{DAY_US}.0,-1)::FLOAT AS candidate_age_days,
               coalesce(({cutoff}-last_seen_offset_us)/{HOUR_US}.0,-1)::FLOAT AS candidate_idle_hours
        FROM (SELECT DISTINCT item_id FROM rf_input) i
        JOIN read_parquet({sql_path(catalog)}) c USING(item_id) {dates_join}
        LEFT JOIN read_parquet({sql_path(stats)}) s USING(item_id)""")
    if test:
        con.execute('DROP TABLE rf_dates')
    # One row per past buyer-item. Use small disjoint batches for the larger test history.
    con.execute("""CREATE OR REPLACE TEMP TABLE rf_events AS
        SELECT user_id,item_id,event_type='view' AS viewed,event_time_offset_us AS t
        FROM rf_log WHERE event_type IN ('view','favorite')""")
    con.execute('DROP TABLE rf_log')
    parts = 8 if test else 1
    for part in range(parts):
        insert = 'CREATE OR REPLACE TEMP TABLE rf_ui AS' if part==0 else 'INSERT INTO rf_ui'
        con.execute(f"""{insert}
            SELECT user_id,item_id,count(*) FILTER(WHERE viewed)::INTEGER AS candidate_user_views,
                count(*) FILTER(WHERE NOT viewed)::INTEGER AS candidate_user_favorites,
                count(DISTINCT floor(t/{DAY_US}.0))::INTEGER AS interaction_days,
                (({cutoff}-max(t) FILTER(WHERE viewed))/{HOUR_US}.0)::FLOAT AS candidate_user_age_hours,
                (({cutoff}-max(t) FILTER(WHERE NOT viewed))/{HOUR_US}.0)::FLOAT AS candidate_user_favorite_age_hours,
                count(*) FILTER(WHERE t>={day})::INTEGER AS events_1d,
                count(*) FILTER(WHERE t>={week})::INTEGER AS events_7d
            FROM rf_events WHERE hash(user_id)%{parts}={part} GROUP BY user_id,item_id""")
    con.execute('DROP TABLE rf_events')
    for index,batch in enumerate(batches):
        if not pending(index):
            continue
        target = output/f'part-{index:04d}.parquet'
        log(f'{name}: feature batch {index+1}/{len(batches)}')
        files_sql = ','.join(map(sql_path,batch))
        con.execute(f"""CREATE OR REPLACE TEMP VIEW rf_batch AS
            SELECT * FROM read_parquet([{files_sql}])""")
        con.execute("""CREATE OR REPLACE TEMP TABLE rf_personal AS
            SELECT ui.* FROM rf_ui ui SEMI JOIN (
                SELECT DISTINCT user_id FROM rf_context SEMI JOIN rf_batch USING(request_id)
            ) u USING(user_id)""")
        temp = target.with_suffix('.parquet.tmp')
        # All missing source ranks get zero. Real ranks start at one.
        con.execute(f"""COPY (SELECT c.request_id,c.item_id,c.rank,c.graph_score::FLOAT AS graph_score,
            c.co_users,c.co_views,c.co_favorites,c.favorite_users,c.contact_users,
            coalesce(c.graph_rank,0) AS graph_rank,coalesce(c.popularity_rank,0) AS popularity_rank,
            coalesce(c.recent_rank,0) AS recent_rank,c.recent_age_hours,c.source_mask,c.retrieval_source,
            bit_count(c.source_mask::INTEGER) AS source_count,i.* EXCLUDE(item_id,location_id),
            r.* EXCLUDE(request_id,user_id,anchor_location,events),
            (i.location_id=r.anchor_location)::INTEGER AS same_location,
            (coalesce(l.loc_events,0)/r.events)::FLOAT AS location_share,
            i.favorite_1d/(i.view_1d+5) AS candidate_favorite_rate,
            i.contact_1d/(i.view_1d+5) AS candidate_contact_rate,
            (i.view_all+i.favorite_all+i.contact_all=0)::INTEGER AS no_history,
            i.view_1d-(i.view_7d-i.view_1d)/6 AS views_trend,
            i.favorite_1d-(i.favorite_7d-i.favorite_1d)/6 AS favorites_trend,
            i.view_1d-r.anchor_view_1d AS view_delta,i.favorite_1d-r.anchor_favorite_1d AS favorite_delta,
            coalesce(p.candidate_user_views,0) AS candidate_user_views,
            coalesce(p.candidate_user_favorites,0) AS candidate_user_favorites,
            coalesce(p.candidate_user_views>0,false)::INTEGER AS seen,
            coalesce(p.candidate_user_favorites>0,false)::INTEGER AS favorited,
            coalesce(p.interaction_days,0) AS interaction_days,
            coalesce(p.candidate_user_age_hours,-1) AS candidate_user_age_hours,
            coalesce(p.candidate_user_favorite_age_hours,-1) AS candidate_user_favorite_age_hours,
            coalesce(p.events_1d,0) AS events_1d,coalesce(p.events_7d,0) AS events_7d
            FROM rf_batch c JOIN rf_context r USING(request_id) JOIN rf_items i USING(item_id)
            LEFT JOIN rf_personal p ON p.user_id=r.user_id AND p.item_id=c.item_id
            LEFT JOIN rf_loc l ON l.user_id=r.user_id AND l.location_id=i.location_id)
            TO {sql_path(temp)} (FORMAT PARQUET, COMPRESSION ZSTD)""")
        temp.replace(target)
        done[target.name] = fingerprint(target)
        write_json(metadata,{'key':key,'parts':done,'features':FEATURES})
    for table in ('rf_req','rf_context','rf_ui','rf_personal','rf_items','rf_loc'):
        con.execute(f'DROP TABLE {table}')
