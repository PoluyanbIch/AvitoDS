import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import duckdb

from recsys import favorite_candidates as fc
from recsys.validation import sql_path


class FavoriteCandidateTest(unittest.TestCase):
    def test_past_favorites_prioritize_and_exclude_anchor_contacts_and_wrong_region(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); data=root/'public_dataset'; val=root/'artifacts'/'validation'/'m72h'
            source=root/'artifacts'/'candidates'/'m72h'; chosen=source/'recent20_graph60_pop'; chosen.mkdir(parents=True)
            data.mkdir(parents=True); val.mkdir(parents=True)
            con=duckdb.connect(':memory:')
            try:
                con.execute("""COPY (SELECT * FROM (VALUES
                    (1,100,'favorite',-1),(1,101,'favorite',-2),(1,102,'favorite',-3),
                    (1,103,'favorite',-4),(1,104,'favorite',-5),(1,105,'favorite',-6),
                    (1,106,'favorite',-7),(1,107,'favorite',-8),(1,108,'favorite',-9),
                    (1,109,'favorite',-10),(1,110,'favorite',-11),
                    (1,111,'first_text_message',-2),(1,112,'favorite',-1),(1,113,'favorite',-1),(1,111,'favorite',-1),(1,110,'favorite',0)
                ) t(user_id,item_id,event_type,event_time_offset_us)) TO """+sql_path(data/'history.parquet')+" (FORMAT PARQUET)")
                con.execute("""COPY (SELECT i AS item_id,1 AS microcat_id,
                    CASE WHEN i=113 THEN 2 ELSE 1 END AS region_id,1 AS location_id
                    FROM range(100,241) t(i)) TO """+sql_path(val/'catalog.parquet')+" (FORMAT PARQUET)")
                con.execute("""COPY (SELECT 'q' AS request_id,1 AS user_id,112 AS anchor_item_id,
                    1 AS microcat_id,1 AS region_id,0 AS bucket,1 AS query_index)
                    TO """+sql_path(source/'requests.parquet')+" (FORMAT PARQUET)")
                con.execute("""COPY (SELECT 1 AS user_id,111 AS item_id,-1 AS first_contact_offset_us)
                    TO """+sql_path(val/'blocked_pairs.parquet')+" (FORMAT PARQUET)")
                con.execute("""COPY (SELECT 'q' AS request_id,i AS item_id,i-113 AS rank,
                    CASE WHEN i<174 THEN 1 ELSE 2 END AS retrieval_source,
                    0.1 AS graph_score,1 AS co_users,1 AS co_views,0 AS co_favorites,0 AS favorite_users,
                    0 AS contact_users,CASE WHEN i<174 THEN i-113 END AS graph_rank,i-113 AS popularity_rank,
                    NULL::INTEGER AS recent_rank,-1::FLOAT AS recent_age_hours,5::UTINYINT AS source_mask
                    FROM range(114,214) t(i))
                    TO """+sql_path(chosen/'part-0000.parquet')+" (FORMAT PARQUET)")
                con.execute("""COPY (SELECT 1 AS microcat_id,1 AS region_id,item_id,item_id AS rank
                    FROM range(114,241) t(item_id)) TO """+sql_path(source/'popularity.parquet')+" (FORMAT PARQUET)")
            finally: con.close()
            (val/'manifest.json').write_text(json.dumps({'fold':{'cutoff_us':0}}),encoding='utf-8')
            (chosen/'manifest.json').write_text('{}',encoding='utf-8')
            con=duckdb.connect(':memory:'); con.execute("SET threads=1"); con.execute("SET memory_limit='600MB'")
            try:
                with patch.object(fc,'ROOT',root),patch.object(fc,'DATA',data):
                    fc.generate(con,'m72h',source,root/'out',False)
                out=con.execute(f"SELECT item_id,retrieval_source,favorite_rank,source_mask FROM read_parquet({sql_path(root/'out'/'part-0000.parquet')}) ORDER BY rank").fetchall()
                self.assertEqual(len(set(x[0] for x in out)),100)
                self.assertEqual([x[1] for x in out],[3]*10+[1]*50+[2]*40)
                self.assertEqual([x[0] for x in out[:3]],[100,101,102])
                self.assertNotIn(111,[x[0] for x in out])
                self.assertEqual(out[0][1],3)
                self.assertEqual(out[0][3],8)
                self.assertNotIn(113,[x[0] for x in out])
            finally: con.close()


if __name__=='__main__': unittest.main()
