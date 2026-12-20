"""Parameterized graph partitions for stage 12, isolated from V1 caches."""
from pathlib import Path
from time import perf_counter

from . import candidate_graph as legacy
from .baseline import view, fingerprint, read_json
from .validation import DAY_US, HOUR_US, sql_path, write_json


def build_variants(con, source: Path, output: Path, cutoff: int, variants, resume=True):
    """Build scores using all capped interactions, before any label-based evaluation."""
    for window, names in ((3, ("G1",)), (14, ("G2",)), (7, ("G3", "G4", "G5", "G6"))):
        names = [name for name in names if name in variants]
        if not names:
            continue
        recent_path = source / "recent.parquet" if window == 7 else output / f"recent_{window}.parquet"
        if not recent_path.exists():
            saved_window = legacy.WINDOW_DAYS
            try:
                legacy.WINDOW_DAYS = window
                legacy.build_recent(con, cutoff)
                legacy.export(con, "cg_recent", recent_path)
            finally:
                legacy.WINDOW_DAYS = saved_window
        con.execute(f"CREATE OR REPLACE TABLE cg_recent AS SELECT * FROM read_parquet({sql_path(recent_path)})")
        view(con, "cg_pop", source / "popularity.parquet")
        legacy.graph_setup(con)
        if "G6" in names:
            lower = cutoff - 7 * DAY_US
            con.execute(f"""CREATE OR REPLACE TABLE ug_views AS
                SELECT DISTINCT h.user_id,h.item_id,h.event_time_offset_us AS viewed
                FROM history h SEMI JOIN cg_recent c USING(user_id,item_id)
                SEMI JOIN cg_anchors a ON h.item_id=a.anchor_item_id
                WHERE event_type='view' AND event_time_offset_us >= {lower}
                    AND event_time_offset_us < {cutoff}""")
        for bucket in range(legacy.BUCKETS):
            pending = [name for name in names if not (resume and
                       (output / name / f"part-{bucket:02d}.parquet").exists())]
            if not pending:
                continue
            began = perf_counter()
            normal = [name for name in pending if name != "G6"]
            if normal:
                con.execute(f"""CREATE OR REPLACE TABLE ug_pairs AS
                    SELECT a.item_id AS anchor_item_id,b.item_id,
                        count(*) AS co_users,
                        count(*) FILTER(WHERE b.is_favorite) AS favorite_users,
                        count(*) FILTER(WHERE b.is_contact) AS contact_users,
                        count(*) FILTER(WHERE abs(a.last_time_us-b.last_time_us)<={6*HOUR_US}) AS short_users,
                        count(*) FILTER(WHERE abs(a.last_time_us-b.last_time_us)<={6*HOUR_US} AND b.is_favorite) AS short_fav,
                        count(*) FILTER(WHERE abs(a.last_time_us-b.last_time_us)<={6*HOUR_US} AND b.is_contact) AS short_contact,
                        sum((1+2*b.is_favorite::INTEGER+4*b.is_contact::INTEGER)
                           *pow(0.5,({cutoff}-greatest(a.last_time_us,b.last_time_us))/{3*DAY_US}.0)) AS weighted
                    FROM (SELECT i.* FROM cg_recent i SEMI JOIN cg_anchors a ON i.item_id=a.anchor_item_id
                          WHERE hash(i.item_id)%{legacy.BUCKETS}={bucket}) a
                    JOIN cg_recent b USING(user_id,microcat_id,region_id)
                    WHERE a.item_id<>b.item_id AND abs(a.last_time_us-b.last_time_us)<={DAY_US}
                    GROUP BY a.item_id,b.item_id""")
                for name in normal:
                    numerator = {
                        "G3": "short_users+2.0*short_fav+4.0*short_contact",
                        "G4": "co_users+2.0*favorite_users+8.0*contact_users",
                        "G5": "weighted",
                    }.get(name, "co_users+2.0*favorite_users+4.0*contact_users")
                    count = "short_users" if name == "G3" else "co_users"
                    export_ranked(con, output, name, bucket, numerator, count, "ug_pairs")
                con.execute("DROP TABLE ug_pairs")
            if "G6" in pending:
                con.execute(f"""CREATE OR REPLACE TABLE ug_direct AS
                    SELECT a.item_id AS anchor_item_id,b.item_id,count(DISTINCT a.user_id) AS co_users
                    FROM cg_recent a JOIN ug_views v USING(user_id,item_id)
                    JOIN cg_recent b USING(user_id,microcat_id,region_id)
                    JOIN blocked_pairs c ON c.user_id=b.user_id AND c.item_id=b.item_id
                    WHERE hash(a.item_id)%{legacy.BUCKETS}={bucket}
                        AND a.item_id<>b.item_id AND b.is_contact
                        AND c.first_contact_offset_us>v.viewed
                        AND c.first_contact_offset_us<=v.viewed+{DAY_US}
                        AND c.first_contact_offset_us<{cutoff}
                    GROUP BY a.item_id,b.item_id""")
                export_ranked(con, output, "G6", bucket, "co_users", "co_users", "ug_direct")
                con.execute("DROP TABLE ug_direct")
            print(f"graph {window}d bucket {bucket+1}/16 {pending}: {perf_counter()-began:.1f}s", flush=True)
        con.execute("DROP TABLE cg_recent")
        con.execute("DROP TABLE IF EXISTS ug_views")
        con.execute("CHECKPOINT")


def export_ranked(con, output, name, bucket, numerator, count, table):
    con.execute(f"""CREATE OR REPLACE TABLE ug_ranked AS
        WITH scored AS (
            SELECT p.anchor_item_id,p.item_id,({numerator})/
                sqrt((a.users+5.0)*(b.users+5.0)) AS graph_score,
                p.{count} AS co_users,l.pool_size
            FROM {table} p JOIN cg_degrees a ON a.item_id=p.anchor_item_id
            JOIN cg_degrees b ON b.item_id=p.item_id
            JOIN cg_anchors r USING(anchor_item_id)
            JOIN cg_limits l USING(microcat_id,region_id)
            WHERE p.{count}>0
        )
        SELECT * EXCLUDE(pool_size),row_number() OVER(PARTITION BY anchor_item_id
            ORDER BY graph_score DESC,co_users DESC,item_id) AS graph_rank
        FROM scored QUALIFY graph_rank<=pool_size""")
    legacy.export(con, "ug_ranked", output / name / f"part-{bucket:02d}.parquet")
    con.execute("DROP TABLE ug_ranked")
