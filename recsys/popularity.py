"""Popularity baseline primitives; ranking uses no target information."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

from .validation import DAY_US, rows, sql_path

EVENTS = {"view": 0, "favorite": 1, "contact": 2}
WINDOWS = ("1d", "7d", "all")
VARIANTS = tuple(f"{event}_{window}" for event in EVENTS for window in WINDOWS)


def build_item_stats(con, cutoff_us: int) -> dict:
    """Count distinct users by event and window using only history before cutoff.

    For views/favorites, the latest event determines whether a user is in a window.
    For messages, only the earliest observed contact counts. Both are duplicate-invariant.
    """
    began = perf_counter()
    cutoff = int(cutoff_us)
    con.execute(f"""
        CREATE OR REPLACE TABLE b_user_item_events AS
        SELECT user_id, item_id,
               CASE event_type WHEN 'view' THEN 0 WHEN 'favorite' THEN 1
                               WHEN 'first_text_message' THEN 2 END::TINYINT AS event_kind,
               min(event_time_offset_us) AS first_time_us,
               max(event_time_offset_us) AS last_time_us
        FROM history
        WHERE event_time_offset_us < {cutoff}
          AND event_type IN ('view', 'favorite', 'first_text_message')
        GROUP BY user_id, item_id, event_kind
    """)
    aggregates = []
    for event, kind in EVENTS.items():
        timestamp = "first_time_us" if event == "contact" else "last_time_us"
        for window in WINDOWS:
            condition = f"event_kind = {kind}"
            if window != "all":
                days = int(window[:-1])
                condition += f" AND {timestamp} >= {cutoff - days * DAY_US}"
            aggregates.append(f"count(*) FILTER (WHERE {condition})::INTEGER AS {event}_{window}")
    con.execute(f"""
        CREATE OR REPLACE TABLE b_item_stats AS
        SELECT item_id, {', '.join(aggregates)} FROM b_user_item_events GROUP BY item_id
    """)
    summary = rows(con, """
        SELECT count(*) AS user_item_event_pairs, min(first_time_us) AS min_event_time_us,
               max(last_time_us) AS max_event_time_us FROM b_user_item_events
    """)[0]
    if summary["max_event_time_us"] is not None and summary["max_event_time_us"] >= cutoff:
        raise AssertionError("Future event in baseline statistics")
    summary["items"] = con.execute("SELECT count(*) FROM b_item_stats").fetchone()[0]
    summary["seconds"] = round(perf_counter() - began, 3)
    return summary


def prepare_ranking(con, k: int = 100) -> dict:
    """Prepare item scores and exact-size safe prefixes for requested segments.

    A prefix of k + max(prior contacts) + 1 suffices for every query in a segment:
    filtering can remove at most its contacted items and one anchor.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    began = perf_counter()
    con.execute("""
        CREATE OR REPLACE TABLE b_user_segment_blocks AS
        SELECT b.user_id, c.microcat_id, c.region_id, count(*)::INTEGER AS contacts
        FROM blocked_pairs b JOIN catalog c USING (item_id)
        SEMI JOIN (SELECT DISTINCT user_id, microcat_id, region_id FROM requests) r
             USING (user_id, microcat_id, region_id)
        GROUP BY b.user_id, c.microcat_id, c.region_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE b_pool_limits AS
        SELECT r.microcat_id, r.region_id,
               ({int(k)} + 1 + coalesce(b.contacts, 0))::INTEGER AS pool_size
        FROM (SELECT DISTINCT microcat_id, region_id FROM requests) r
        LEFT JOIN (
            SELECT microcat_id, region_id, max(contacts) AS contacts
            FROM b_user_segment_blocks GROUP BY microcat_id, region_id
        ) b USING (microcat_id, region_id)
    """)
    features = ", ".join(f"coalesce(s.{name}, 0)::INTEGER AS {name}" for name in VARIANTS)
    con.execute(f"""
        CREATE OR REPLACE TABLE b_items AS
        SELECT c.item_id, c.microcat_id, c.region_id, {features}
        FROM catalog c LEFT JOIN item_stats s USING (item_id)
        SEMI JOIN b_pool_limits l USING (microcat_id, region_id)
        WHERE c.region_id IS NOT NULL
    """)
    # Sort narrow rows in disjoint segment batches. A single wide window over
    # the 18.7M-item submission catalog exceeds 1.5 GB even with disk spilling.
    con.execute("""
        CREATE OR REPLACE TABLE b_fallback AS
        SELECT i.*, l.pool_size, 0::BIGINT AS fallback_rank
        FROM b_items i JOIN b_pool_limits l USING (microcat_id, region_id)
        WHERE false
    """)
    for batch in range(8):
        con.execute(f"""
            INSERT INTO b_fallback
            WITH ranked AS (
                SELECT i.item_id, l.pool_size,
                       row_number() OVER (PARTITION BY i.microcat_id, i.region_id
                           ORDER BY i.view_7d DESC, i.view_all DESC, i.item_id ASC) AS fallback_rank
                FROM b_items i JOIN b_pool_limits l USING (microcat_id, region_id)
                WHERE hash(i.microcat_id, i.region_id) % 8 = {batch}
                QUALIFY fallback_rank <= pool_size
            )
            SELECT i.*, r.pool_size, r.fallback_rank
            FROM b_items i JOIN ranked r USING (item_id)
        """)
    stats = rows(con, """
        SELECT (SELECT count(*) FROM b_items) AS scored_catalog_items,
               (SELECT count(*) FROM b_fallback) AS fallback_pool_items,
               count(*) AS segments, min(pool_size) AS min_pool_size,
               max(pool_size) AS max_pool_size FROM b_pool_limits
    """)[0]
    stats["seconds"] = round(perf_counter() - began, 3)
    return stats


def build_pool(con, variant: str) -> dict[tuple[int, int], list[int]]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown popularity variant: {variant}")
    if variant == "view_7d":
        con.execute("""
            CREATE OR REPLACE TABLE b_pool AS
            SELECT microcat_id, region_id, item_id, fallback_rank AS rank FROM b_fallback
        """)
    else:
        # All positive-score items plus a sufficient zero-score fallback prefix.
        # This avoids sorting the full cold catalog separately for every variant.
        con.execute(f"""
            CREATE OR REPLACE TABLE b_pool AS
            WITH candidates AS (
                SELECT i.item_id, i.microcat_id, i.region_id, i.{variant} AS score,
                       i.view_7d AS tie_week, i.view_all AS tie_all, l.pool_size
                FROM b_items i JOIN b_pool_limits l USING (microcat_id, region_id)
                WHERE i.{variant} > 0
                UNION ALL
                SELECT item_id, microcat_id, region_id, {variant} AS score,
                       view_7d AS tie_week, view_all AS tie_all, pool_size
                FROM b_fallback WHERE {variant} = 0
            )
            SELECT microcat_id, region_id, item_id,
                   row_number() OVER (PARTITION BY microcat_id, region_id
                       ORDER BY score DESC, tie_week DESC, tie_all DESC, item_id ASC) AS rank
            FROM candidates QUALIFY rank <= pool_size
        """)
    pools = defaultdict(list)
    cursor = con.execute("SELECT microcat_id, region_id, item_id FROM b_pool ORDER BY microcat_id, region_id, rank")
    while batch := cursor.fetchmany(20_000):
        for microcat, region, item in batch:
            pools[microcat, region].append(item)
    return dict(pools)


def user_blocks(con) -> dict[int, set[int]]:
    blocked = defaultdict(set)
    cursor = con.execute("""
        SELECT b.user_id, b.item_id FROM blocked_pairs b
        SEMI JOIN (SELECT DISTINCT user_id FROM requests) r USING (user_id)
    """)
    while batch := cursor.fetchmany(20_000):
        for user, item in batch:
            blocked[user].add(item)
    return dict(blocked)


def recommend(con, pools: dict, blocked: dict, k: int = 100) -> Iterator[tuple[str, list[int]]]:
    """Yield all queries, including those with no allowed candidates; no labels accepted."""
    if k <= 0:
        raise ValueError("k must be positive")
    empty = frozenset()
    cursor = con.execute("""
        SELECT request_id, user_id, anchor_item_id, microcat_id, region_id
        FROM requests ORDER BY request_id
    """)
    while batch := cursor.fetchmany(10_000):
        for request_id, user, anchor, microcat, region in batch:
            rejected = blocked.get(user, empty)
            result = []
            for item in pools.get((microcat, region), ()):
                if item != anchor and item not in rejected:
                    result.append(item)
                    if len(result) == k:
                        break
            yield request_id, result


def export_item_stats(con, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    con.execute(f"COPY b_item_stats TO {sql_path(temporary)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    temporary.replace(path)
