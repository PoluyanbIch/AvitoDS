"""Merge bounded candidate sources without reading labels."""
from __future__ import annotations

from pathlib import Path

from .baseline import view
from .validation import HOUR_US, rows

# Fixed before evaluating either development fold: (personal quota, graph quota).
CONFIGS = {'pop100': (0, 0), 'graph50_pop': (0, 50), 'graph80_pop': (0, 80),
           'recent20_pop': (20, 0), 'recent20_graph60_pop': (20, 60)}


def prepare_chunk(con, folder: Path, bucket: int, first: int, last: int, cutoff: int) -> None:
    view(con, 'cg_graph', folder / 'graph' / f'part-{bucket:02d}.parquet')
    view(con, 'cg_personal', folder / 'personal' / f'part-{bucket:02d}.parquet')
    con.execute(f"""CREATE OR REPLACE TEMP TABLE cb_requests AS
        SELECT * FROM cg_requests WHERE bucket={bucket} AND query_index BETWEEN {first} AND {last}""")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cb_union AS
        WITH sources AS (
            SELECT r.query_index,g.item_id,g.graph_score,g.co_users,g.co_views,g.co_favorites,
                   g.favorite_users,g.contact_users,g.graph_rank,NULL::BIGINT AS popularity_rank,
                   NULL::BIGINT AS recent_rank,NULL::BIGINT AS last_time_us,1 AS source_mask
            FROM cb_requests r JOIN cg_graph g USING(anchor_item_id)
            UNION ALL
            SELECT r.query_index,p.item_id,NULL,NULL,NULL,NULL,NULL,NULL,NULL,p.rank,NULL,NULL,4
            FROM cb_requests r JOIN cg_pop p USING(microcat_id,region_id)
            UNION ALL
            SELECT p.query_index,p.item_id,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,p.recent_rank,p.last_time_us,2
            FROM cg_personal p SEMI JOIN cb_requests r USING(query_index)
        )
        SELECT s.query_index,s.item_id,coalesce(max(graph_score),0) AS graph_score,
               coalesce(max(co_users),0)::INTEGER AS co_users,
               coalesce(max(co_views),0)::INTEGER AS co_views,
               coalesce(max(co_favorites),0)::INTEGER AS co_favorites,
               coalesce(max(favorite_users),0)::INTEGER AS favorite_users,
               coalesce(max(contact_users),0)::INTEGER AS contact_users,
               min(graph_rank)::INTEGER AS graph_rank,min(popularity_rank)::INTEGER AS popularity_rank,
               min(recent_rank)::INTEGER AS recent_rank,
               coalesce(({cutoff}-max(last_time_us))/{HOUR_US}.0,-1)::FLOAT AS recent_age_hours,
               bit_or(source_mask)::UTINYINT AS source_mask
        FROM sources s JOIN cb_requests r USING(query_index)
        ANTI JOIN blocked_pairs b ON b.user_id=r.user_id AND b.item_id=s.item_id
        WHERE s.item_id<>r.anchor_item_id GROUP BY s.query_index,s.item_id
    """)


def select_candidates(con, config: str) -> None:
    if config not in CONFIGS:
        raise ValueError(f'Unknown candidate configuration: {config}')
    personal, graph = CONFIGS[config]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE cb_selected AS
        WITH recent AS (
            SELECT *,0 AS retrieval_source,recent_rank AS source_rank FROM cb_union
            WHERE recent_rank IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY query_index ORDER BY recent_rank,item_id)<={personal}
        ), neighbors AS (
            SELECT c.*,1 AS retrieval_source,c.graph_rank AS source_rank FROM cb_union c
            ANTI JOIN recent p USING(query_index,item_id) WHERE c.graph_rank IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY query_index ORDER BY c.graph_rank,c.item_id)<={graph}
        ), chosen AS (SELECT * FROM recent UNION ALL SELECT * FROM neighbors),
        used AS (SELECT query_index,count(*) AS n FROM chosen GROUP BY query_index),
        popular AS (
            SELECT c.*,2 AS retrieval_source,c.popularity_rank AS source_rank FROM cb_union c
            ANTI JOIN chosen p USING(query_index,item_id)
            LEFT JOIN used u USING(query_index) WHERE c.popularity_rank IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY c.query_index ORDER BY c.popularity_rank,c.item_id)<=100-coalesce(u.n,0)
        ), combined AS (SELECT * FROM chosen UNION ALL SELECT * FROM popular)
        SELECT r.request_id,c.item_id,row_number() OVER(PARTITION BY c.query_index
                   ORDER BY c.retrieval_source,c.source_rank,c.item_id)::INTEGER AS rank,
               c.* EXCLUDE(query_index,item_id,source_rank)
        FROM combined c JOIN cb_requests r USING(query_index)
    """)


def check_chunk(con) -> dict:
    result = rows(con, """
        SELECT
        (SELECT count(*)-count(DISTINCT (request_id,item_id)) FROM cb_selected) AS duplicate_items,
        (SELECT count(*) FROM cb_selected WHERE rank<1 OR rank>100) AS invalid_ranks,
        (SELECT count(*) FROM cb_selected p JOIN cb_requests r USING(request_id)
             WHERE p.item_id=r.anchor_item_id) AS anchors,
        (SELECT count(*) FROM cb_selected p JOIN cb_requests r USING(request_id)
             JOIN blocked_pairs b ON b.user_id=r.user_id AND b.item_id=p.item_id) AS prior_contacts
    """)[0]
    if any(result.values()):
        raise AssertionError(f'Invalid candidate chunk: {result}')
    return result
