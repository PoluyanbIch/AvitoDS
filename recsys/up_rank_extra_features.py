"""Past-only feature augmentation for ranker candidate parquet parts.

Run with ``python -m recsys.up_rank_extra_features --help``.  The input
candidate rows are preserved verbatim and keyed by request_id/item_id.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .validation import HOUR_US, sql_path

GROUPS = {
    "relative_ranks": ("rank_within_request", "rank_percentile", "graph_rank_ratio", "popularity_rank_ratio"),
    "seed_support": ("seed_support", "als_score", "als_rank", "graph_max_reciprocal_rank", "graph_mean_weighted_reciprocal_rank"),
    "time": ("first_interaction_age_hours", "last_interaction_age_hours", "mean_view_gap_hours"),
    "session": ("session_events_30m", "session_duration_minutes"),
    "popularity": tuple(f"{metric}_{window}h" for window in (6, 24, 72) for metric in ("views", "favorite_users", "contact_users", "favorite_rate", "contact_rate")),
    "geography": ("user_location_events", "user_location_share", "candidate_same_location"),
}


def build_extra_features(con, cutoff_us: int, history: Path, catalog: Path,
                         candidates: Path, requests: Path, output: Path,
                         groups: tuple[str, ...] | list[str] | None = None,
                         source_candidates: Path | None = None,
                         graph_candidates: Path | None = None) -> None:
    """Materialize selected feature groups. Every history read is strict pre-cutoff."""
    selected = tuple(GROUPS if groups is None else groups)
    unknown = set(selected) - GROUPS.keys()
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
    files = sorted(candidates.glob("part-*.parquet"))
    if not files:
        raise ValueError(f"No part-*.parquet files in {candidates}")
    output.mkdir(parents=True, exist_ok=True)
    con.execute(f"CREATE OR REPLACE TEMP VIEW x_c AS SELECT * FROM read_parquet({sql_path(candidates / 'part-*.parquet')})")
    con.execute(f"CREATE OR REPLACE TEMP VIEW x_h AS SELECT * FROM read_parquet({sql_path(history)}) WHERE event_time_offset_us < {int(cutoff_us)}")
    con.execute(f"CREATE OR REPLACE TEMP VIEW x_r AS SELECT * FROM read_parquet({sql_path(requests)})")
    con.execute(f"CREATE OR REPLACE TEMP VIEW x_cat AS SELECT * FROM read_parquet({sql_path(catalog)})")
    def execute_if(condition,sql):
        if condition:
            con.execute(sql)
    if "popularity" in selected:
        # Collapse repeated first-message records to the first observed contact.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE x_recent_events AS
            SELECT user_id,item_id,event_type,event_time_offset_us FROM x_h
            WHERE event_type IN ('view','favorite') AND event_time_offset_us>={cutoff_us-72*HOUR_US}
            UNION ALL
            SELECT user_id,item_id,'first_text_message',min(event_time_offset_us)
            FROM x_h WHERE event_type='first_text_message' GROUP BY user_id,item_id
            HAVING min(event_time_offset_us)>={cutoff_us-72*HOUR_US}""")
    # Aggregates touch only candidate items or candidate users except item popularity,
    # whose unique-user denominators deliberately span all users.
    execute_if(any(g in selected for g in ("time","session","geography")),"""CREATE OR REPLACE TEMP TABLE x_pairs AS
      SELECT DISTINCT r.user_id FROM x_r r SEMI JOIN (SELECT DISTINCT request_id FROM x_c) c USING(request_id)""")
    execute_if("time" in selected,"""CREATE OR REPLACE TEMP TABLE x_ui AS
      WITH past AS (SELECT DISTINCT h.* FROM x_h h SEMI JOIN x_pairs p USING(user_id)),
      spans AS (SELECT user_id,item_id,min(event_time_offset_us) first_t,max(event_time_offset_us) last_t
        FROM past GROUP BY user_id,item_id),
      gaps AS (SELECT user_id,item_id,avg(gap)/3600000000.0 mean_gap FROM (
        SELECT user_id,item_id,event_time_offset_us-lag(event_time_offset_us) OVER
        (PARTITION BY user_id,item_id ORDER BY event_time_offset_us) gap FROM past WHERE event_type='view'
      ) GROUP BY user_id,item_id)
      SELECT spans.*,gaps.mean_gap FROM spans LEFT JOIN gaps USING(user_id,item_id)""")
    execute_if("session" in selected,f"""CREATE OR REPLACE TEMP TABLE x_session AS
        WITH events AS (SELECT DISTINCT h.user_id,h.item_id,h.event_type,h.event_time_offset_us t
          FROM x_h h SEMI JOIN (SELECT DISTINCT user_id FROM x_pairs) p USING(user_id)),
        gaps AS (SELECT *,t-lag(t) OVER(PARTITION BY user_id ORDER BY t) gap FROM events),
        marked AS (SELECT *,max(CASE WHEN gap IS NULL OR gap>{30*60*1000000} THEN t END)
            OVER(PARTITION BY user_id) session_start FROM gaps)
        SELECT user_id,count(*) FILTER(WHERE t>=session_start AND {cutoff_us}-max_t<={30*60*1000000}) session_events,
            coalesce((max(t) FILTER(WHERE t>=session_start)-min(t) FILTER(WHERE t>=session_start))/60000000.0,0) session_minutes,
            {cutoff_us}-max(t) idle_us
        FROM (SELECT *,max(t) OVER(PARTITION BY user_id) max_t FROM marked)
        GROUP BY user_id""")
    execute_if("popularity" in selected,f"""CREATE OR REPLACE TEMP TABLE x_pop AS
      SELECT item_id,
        count(*) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-6*HOUR_US}) views_6h,
        count(DISTINCT user_id) FILTER(WHERE event_type='favorite' AND event_time_offset_us >= {cutoff_us-6*HOUR_US}) favorite_users_6h,
        count(DISTINCT user_id) FILTER(WHERE event_type='first_text_message' AND event_time_offset_us >= {cutoff_us-6*HOUR_US}) contact_users_6h,
        count(DISTINCT user_id) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-6*HOUR_US}) view_users_6h,
        count(*) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-24*HOUR_US}) views_24h,
        count(DISTINCT user_id) FILTER(WHERE event_type='favorite' AND event_time_offset_us >= {cutoff_us-24*HOUR_US}) favorite_users_24h,
        count(DISTINCT user_id) FILTER(WHERE event_type='first_text_message' AND event_time_offset_us >= {cutoff_us-24*HOUR_US}) contact_users_24h,
        count(DISTINCT user_id) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-24*HOUR_US}) view_users_24h,
        count(*) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-72*HOUR_US}) views_72h,
        count(DISTINCT user_id) FILTER(WHERE event_type='favorite' AND event_time_offset_us >= {cutoff_us-72*HOUR_US}) favorite_users_72h,
        count(DISTINCT user_id) FILTER(WHERE event_type='first_text_message' AND event_time_offset_us >= {cutoff_us-72*HOUR_US}) contact_users_72h,
        count(DISTINCT user_id) FILTER(WHERE event_type='view' AND event_time_offset_us >= {cutoff_us-72*HOUR_US}) view_users_72h
      FROM x_recent_events SEMI JOIN (SELECT DISTINCT item_id FROM x_c) c USING(item_id)
      WHERE event_time_offset_us>={cutoff_us-72*HOUR_US} GROUP BY item_id""")
    # Segment priors are calculated over all catalog items, using past user-item counts.
    expressions=[]
    for w in (6,24,72):
        bound=cutoff_us-w*HOUR_US
        for event,alias in (("view","view"),("favorite","favorite"),("first_text_message","contact")):
            expressions.append(f"count(DISTINCT (h.user_id,h.item_id)) FILTER(WHERE h.event_type='{event}' AND h.event_time_offset_us>={bound}) AS {alias}_{w}")
    execute_if("popularity" in selected,f"""CREATE OR REPLACE TEMP TABLE x_prior AS
        SELECT c.microcat_id,c.region_id,{','.join(expressions)}
        FROM x_recent_events h JOIN x_cat c USING(item_id)
        WHERE h.event_time_offset_us>={cutoff_us-72*HOUR_US}
        GROUP BY c.microcat_id,c.region_id""")
    execute_if("geography" in selected,"""CREATE OR REPLACE TEMP TABLE x_geo AS
      WITH by_loc AS (SELECT h.user_id,h.location_id,count(*) loc_events
        FROM x_h h SEMI JOIN (SELECT DISTINCT user_id FROM x_pairs) p USING(user_id)
        GROUP BY h.user_id,h.location_id), totals AS
        (SELECT user_id,sum(loc_events) total_events FROM by_loc GROUP BY user_id)
      SELECT by_loc.*,totals.total_events FROM by_loc JOIN totals USING(user_id)""")
    candidate_columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet({sql_path(candidates / 'part-*.parquet')})").fetchall()}
    if source_candidates:
        con.execute(f"CREATE OR REPLACE TEMP VIEW x_source AS SELECT * FROM read_parquet({sql_path(source_candidates/'part-*.parquet')})")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW x_source AS SELECT request_id,item_id,0::INTEGER seed_support,NULL::DOUBLE als_score,NULL::INTEGER als_rank FROM x_c WHERE false")
    if graph_candidates:
        con.execute(f"CREATE OR REPLACE TEMP VIEW x_graph AS SELECT request_id,item_id,best_seed_rank,seed_support,graph_score FROM read_parquet({sql_path(graph_candidates/'part-*.parquet')})")
    else:
        con.execute("CREATE OR REPLACE TEMP VIEW x_graph AS SELECT request_id,item_id,NULL::BIGINT best_seed_rank,0::INTEGER seed_support,0::DOUBLE graph_score FROM x_c WHERE false")
    cols = []
    if 'relative_ranks' in selected:
        cols.append("row_number() OVER(PARTITION BY c.request_id ORDER BY c.rank NULLS LAST,c.item_id)::INTEGER rank_within_request")
        cols.append("(count(*) OVER(PARTITION BY c.request_id)-row_number() OVER(PARTITION BY c.request_id ORDER BY c.rank NULLS LAST,c.item_id))::FLOAT/greatest(count(*) OVER(PARTITION BY c.request_id)-1,1) rank_percentile")
        cols += ["c.graph_rank::FLOAT/greatest(c.rank,1) graph_rank_ratio", "c.popularity_rank::FLOAT/greatest(c.rank,1) popularity_rank_ratio"]
    # Build projections only for requested groups; absent optional source fields become NULL.
    for group in selected:
        if group == 'seed_support': cols += ["coalesce(ss.seed_support,0)::INTEGER seed_support","coalesce(ss.als_score,0)::FLOAT als_score","coalesce(ss.als_rank,0)::INTEGER als_rank",
            "coalesce(1.0/gg.best_seed_rank,0)::FLOAT graph_max_reciprocal_rank",
            "coalesce(gg.graph_score/nullif(gg.seed_support,0),0)::FLOAT graph_mean_weighted_reciprocal_rank"]
        if group == 'time': cols += [f"coalesce(({cutoff_us}-u.first_t)/{HOUR_US}.0,-1)::FLOAT first_interaction_age_hours", f"coalesce(({cutoff_us}-u.last_t)/{HOUR_US}.0,-1)::FLOAT last_interaction_age_hours", "coalesce(u.mean_gap,-1)::FLOAT mean_view_gap_hours"]
        if group == 'session': cols += ["coalesce(se.session_events,0)::INTEGER session_events_30m", f"CASE WHEN se.idle_us<={30*60*1000000} THEN se.session_minutes ELSE 0 END::FLOAT session_duration_minutes"]
        if group == 'popularity':
            for w in (6,24,72):
                cols += [f"coalesce(p.view_users_{w}h,0)::INTEGER views_{w}h",f"coalesce(p.favorite_users_{w}h,0)::INTEGER favorite_users_{w}h",f"coalesce(p.contact_users_{w}h,0)::INTEGER contact_users_{w}h",f"(coalesce(p.favorite_users_{w}h,0)+20*coalesce(pr.favorite_{w},0)::FLOAT/greatest(coalesce(pr.view_{w},0),1))/(coalesce(p.view_users_{w}h,0)+20) favorite_rate_{w}h",f"(coalesce(p.contact_users_{w}h,0)+20*coalesce(pr.contact_{w},0)::FLOAT/greatest(coalesce(pr.view_{w},0),1))/(coalesce(p.view_users_{w}h,0)+20) contact_rate_{w}h"]
        if group == 'geography': cols += ["coalesce(g.loc_events,0)::INTEGER user_location_events", "coalesce(g.loc_events,0)::FLOAT/greatest(coalesce(g.total_events,0),1) user_location_share", "(cat.location_id=r.location_id)::INTEGER candidate_same_location"]
    projection = ',\n'.join(cols)
    joins=[]
    if "time" in selected: joins.append("LEFT JOIN x_ui u ON u.user_id=r.user_id AND u.item_id=c.item_id")
    if "popularity" in selected or "geography" in selected: joins.append("LEFT JOIN x_cat cat ON cat.item_id=c.item_id")
    if "popularity" in selected:
        joins.extend(["LEFT JOIN x_pop p ON p.item_id=c.item_id",
            "LEFT JOIN x_prior pr ON pr.microcat_id=cat.microcat_id AND pr.region_id=cat.region_id"])
    if "geography" in selected: joins.append("LEFT JOIN x_geo g ON g.user_id=r.user_id AND g.location_id=cat.location_id")
    if "session" in selected: joins.append("LEFT JOIN x_session se ON se.user_id=r.user_id")
    if "seed_support" in selected:
        joins.extend(["LEFT JOIN x_source ss ON ss.request_id=c.request_id AND ss.item_id=c.item_id",
                      "LEFT JOIN x_graph gg ON gg.request_id=c.request_id AND gg.item_id=c.item_id"])
    joins=" ".join(joins)
    # Grouped parquet output keeps candidate rows and ordering/keys intact.
    for f in files:
        dest = output / f.name
        if dest.exists():
            continue
        if "seed_support" in selected and source_candidates:
            source_files=sorted(source_candidates.glob("part-*.parquet"))
            batch_index=int(f.stem.split("-")[-1])
            matching=source_files[batch_index*6:batch_index*6+6]
            if matching:
                listing=",".join(sql_path(p) for p in matching)
                con.execute(f"CREATE OR REPLACE TEMP VIEW x_source AS SELECT * FROM read_parquet([{listing}])")
            if graph_candidates and len(source_files)>16:
                buckets={p.name.split("-")[1] for p in matching}
                listing=",".join(sql_path(graph_candidates/f"part-{bucket}.parquet") for bucket in sorted(buckets))
                if listing:
                    con.execute(f"CREATE OR REPLACE TEMP VIEW x_graph AS SELECT request_id,item_id,best_seed_rank,seed_support,graph_score FROM read_parquet([{listing}])")
        temp=dest.with_suffix(".tmp.parquet")
        con.execute(f"COPY (SELECT c.*{',' if projection else ''}{projection} FROM read_parquet({sql_path(f)}) c JOIN x_r r USING(request_id) {joins}) TO {sql_path(temp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
        temp.replace(dest)
        print(f"extra features {f.name}",flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cutoff-us', type=int, required=True)
    for name in ('history','catalog','candidates','requests','output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--groups', default=','.join(GROUPS), help='Comma-separated groups: '+','.join(GROUPS))
    parser.add_argument('--source-candidates',type=Path)
    parser.add_argument('--graph-candidates',type=Path)
    args = parser.parse_args()
    from .validation import connect
    con = connect(memory_limit="2500MB",threads=1)
    build_extra_features(con,args.cutoff_us,args.history,args.catalog,args.candidates,args.requests,args.output,tuple(filter(None,args.groups.split(','))),args.source_candidates,args.graph_candidates)


if __name__ == '__main__':
    main()
