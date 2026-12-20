"""Past-only, bounded item co-occurrence graph for candidate retrieval."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

from . import popularity
from .baseline import fingerprint, log, read_json, sha256, view
from .validation import DAY_US, rows, sql_path, write_json

BUCKETS = 16
WINDOW_DAYS = 7
USER_ITEM_CAP = 20
PAIR_WINDOW_US = DAY_US


def export(con, table: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.parquet.tmp')
    con.execute(f"COPY {table} TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    temporary.replace(path)


def build_recent(con, cutoff: int, cap: int = USER_ITEM_CAP) -> dict:
    """One latest interaction per user/item; cap independently within each segment.

    Contact time comes from earliest known contact, so repeats cannot revive it.
    Exact duplicate views/favorites never change the result.
    """
    if cap < 1:
        raise ValueError('cap must be positive')
    lower = cutoff - WINDOW_DAYS * DAY_US
    con.execute(f"""
        CREATE OR REPLACE TABLE cg_recent_raw AS
        SELECT user_id,item_id,max(t) AS last_time_us,
               bool_or(is_view) AS is_view, bool_or(is_favorite) AS is_favorite,
               bool_or(is_contact) AS is_contact
        FROM (
            SELECT user_id,item_id,event_time_offset_us AS t,
                   event_type='view' AS is_view,event_type='favorite' AS is_favorite,false AS is_contact
            FROM history WHERE event_type IN ('view','favorite')
              AND event_time_offset_us >= {lower} AND event_time_offset_us < {cutoff}
            UNION ALL
            SELECT user_id,item_id,first_contact_offset_us,false,false,true
            FROM blocked_pairs WHERE first_contact_offset_us >= {lower} AND first_contact_offset_us < {cutoff}
        ) h GROUP BY user_id,item_id
    """)
    con.execute("""
        CREATE OR REPLACE TABLE cg_recent_catalog AS
        SELECT h.*, c.microcat_id,c.region_id FROM cg_recent_raw h JOIN catalog c USING(item_id)
        SEMI JOIN (SELECT DISTINCT microcat_id,region_id FROM requests) r USING(microcat_id,region_id)
        WHERE c.region_id IS NOT NULL
    """)
    con.execute('DROP TABLE cg_recent_raw')
    con.execute("""CREATE OR REPLACE TABLE cg_recent AS
        SELECT *,0::BIGINT AS recent_rank FROM cg_recent_catalog WHERE false""")
    for batch in range(8):
        con.execute(f"""
            INSERT INTO cg_recent
            SELECT *, row_number() OVER (PARTITION BY user_id,microcat_id,region_id
                ORDER BY last_time_us DESC,item_id) AS recent_rank
            FROM cg_recent_catalog WHERE hash(user_id)%8={batch}
            QUALIFY recent_rank <= {cap}
        """)
    counts = rows(con, f"""
        SELECT count(*) AS user_item_pairs, count(DISTINCT user_id) AS users,
               min(last_time_us) AS min_time_us,max(last_time_us) AS max_time_us,
               max(recent_rank) AS max_items_per_user_segment,
               count(*) FILTER (WHERE last_time_us < {lower} OR last_time_us >= {cutoff}) AS invalid_times
        FROM cg_recent
    """)[0]
    if counts['invalid_times']:
        raise AssertionError('Future or out-of-window graph inputs')
    con.execute('DROP TABLE cg_recent_catalog')
    return counts


def graph_setup(con) -> None:
    con.execute("""CREATE OR REPLACE TABLE cg_degrees AS
        SELECT item_id,count(*)::INTEGER AS users FROM cg_recent GROUP BY item_id""")
    con.execute("""CREATE OR REPLACE TABLE cg_anchors AS
        SELECT DISTINCT anchor_item_id,microcat_id,region_id,
               (hash(anchor_item_id)%16)::INTEGER AS bucket FROM requests""")
    con.execute("""CREATE OR REPLACE TABLE cg_limits AS
        SELECT microcat_id,region_id,max(rank)::INTEGER AS pool_size
        FROM cg_pop GROUP BY microcat_id,region_id""")


def build_graph_bucket(con, bucket: int) -> dict:
    if not 0 <= bucket < BUCKETS:
        raise ValueError('Invalid graph bucket')
    con.execute(f"""
        CREATE OR REPLACE TABLE cg_pairs AS
        SELECT a.item_id AS anchor_item_id,b.item_id,
               count(*)::INTEGER AS co_users,
               count(*) FILTER (WHERE a.is_view AND b.is_view)::INTEGER AS co_views,
               count(*) FILTER (WHERE a.is_favorite AND b.is_favorite)::INTEGER AS co_favorites,
               count(*) FILTER (WHERE b.is_favorite)::INTEGER AS favorite_users,
               count(*) FILTER (WHERE b.is_contact)::INTEGER AS contact_users
        FROM (SELECT i.* FROM cg_recent i SEMI JOIN cg_anchors a ON i.item_id=a.anchor_item_id
              WHERE hash(i.item_id)%{BUCKETS}={bucket}) a
        JOIN cg_recent b USING(user_id,microcat_id,region_id)
        WHERE a.item_id<>b.item_id AND abs(a.last_time_us-b.last_time_us)<={PAIR_WINDOW_US}
        GROUP BY a.item_id,b.item_id
    """)
    # Smoothing prevents a single interaction between two rare ads from always
    # outranking repeatedly observed connections. Constants are fixed in advance.
    con.execute("""
        CREATE OR REPLACE TABLE cg_graph_part AS
        WITH scored AS (
            SELECT p.*,(co_users+2.0*favorite_users+4.0*contact_users)
                / sqrt((a.users+5.0)*(b.users+5.0)) AS graph_score,l.pool_size
            FROM cg_pairs p JOIN cg_degrees a ON a.item_id=p.anchor_item_id
            JOIN cg_degrees b ON b.item_id=p.item_id
            JOIN cg_anchors r USING(anchor_item_id)
            JOIN cg_limits l USING(microcat_id,region_id)
        )
        SELECT * EXCLUDE(pool_size),row_number() OVER(PARTITION BY anchor_item_id
            ORDER BY graph_score DESC,co_users DESC,item_id) AS graph_rank
        FROM scored QUALIFY graph_rank<=pool_size
    """)
    result = rows(con, """SELECT count(*) AS edges,count(DISTINCT anchor_item_id) AS anchors,
        max(graph_rank) AS max_neighbors FROM cg_graph_part""")[0]
    con.execute('DROP TABLE cg_pairs')
    return result


def ensure_sources(con, folder: Path, cutoff: int, inputs: dict, resume: bool) -> dict:
    """Cache independent source artifacts, including each graph partition."""
    key = {'inputs': inputs, 'cutoff_us': cutoff, 'code': sha256(Path(__file__)),
           'popularity_code': sha256(Path(popularity.__file__)), 'window_days': WINDOW_DAYS,
           'user_item_cap': USER_ITEM_CAP, 'pair_window_us': PAIR_WINDOW_US, 'buckets': BUCKETS}
    path = folder / 'sources.json'
    manifest = read_json(path) if resume and path.exists() else {}
    if manifest.get('key') != key:
        manifest = {'key': key, 'steps': {}}
    folder.mkdir(parents=True, exist_ok=True)

    def cached(name: str, artifact: Path) -> bool:
        saved = manifest['steps'].get(name, {})
        return resume and artifact.exists() and saved.get('artifact') == fingerprint(artifact)

    def save(name: str, artifact: Path, info: dict) -> None:
        manifest['steps'][name] = {'artifact': fingerprint(artifact), **info}
        write_json(path, manifest)

    request_path = folder / 'requests.parquet'
    if not cached('requests', request_path):
        con.execute(f"""CREATE OR REPLACE TABLE cg_request_export AS
            SELECT *, (hash(anchor_item_id)%{BUCKETS})::INTEGER AS bucket,
                row_number() OVER(ORDER BY hash(anchor_item_id)%{BUCKETS},request_id)::INTEGER AS query_index
            FROM requests""")
        export(con, 'cg_request_export', request_path)
        save('requests', request_path, {})
        con.execute('DROP TABLE cg_request_export')
    view(con, 'cg_requests', request_path)

    pop_path = folder / 'popularity.parquet'
    if not cached('popularity', pop_path):
        log(f'{folder.name}: prepare popularity fallback')
        info = popularity.prepare_ranking(con, k=100)
        popularity.build_pool(con, 'favorite_1d')
        export(con, 'b_pool', pop_path)
        save('popularity', pop_path, info)
    view(con, 'cg_pop', pop_path)

    recent_path = folder / 'recent.parquet'
    if not cached('recent', recent_path):
        log(f'{folder.name}: aggregate and cap recent user interactions')
        began = perf_counter()
        info = build_recent(con, cutoff)
        export(con, 'cg_recent', recent_path)
        save('recent', recent_path, {**info, 'seconds': round(perf_counter()-began, 3)})
        con.execute('DROP TABLE cg_recent')
    else:
        con.execute('DROP TABLE IF EXISTS cg_recent')
    # Materialize once; graph partitions repeatedly scan the capped interactions.
    con.execute(f'CREATE TABLE cg_recent AS SELECT * FROM read_parquet({sql_path(recent_path)})')
    graph_setup(con)
    for bucket in range(BUCKETS):
        graph_path = folder / 'graph' / f'part-{bucket:02d}.parquet'
        name = f'graph_{bucket:02d}'
        if not cached(name, graph_path):
            log(f'{folder.name}: graph partition {bucket+1}/{BUCKETS}')
            began = perf_counter()
            info = build_graph_bucket(con, bucket)
            export(con, 'cg_graph_part', graph_path)
            save(name, graph_path, {**info, 'seconds': round(perf_counter()-began, 3)})
        personal_path = folder / 'personal' / f'part-{bucket:02d}.parquet'
        name = f'personal_{bucket:02d}'
        if not cached(name, personal_path):
            con.execute(f"""CREATE OR REPLACE TABLE cg_personal_part AS
                SELECT r.query_index,i.item_id,i.recent_rank,i.last_time_us,i.is_view,i.is_favorite
                FROM cg_requests r JOIN cg_recent i USING(user_id,microcat_id,region_id)
                WHERE r.bucket={bucket} AND i.item_id<>r.anchor_item_id""")
            export(con, 'cg_personal_part', personal_path)
            save(name, personal_path, {})
    manifest['status'] = 'complete'
    write_json(path, manifest)
    con.execute('DROP TABLE cg_recent')
    con.execute('CHECKPOINT')
    return manifest
