import json
from recsys.baseline import fingerprint
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recsys.rank_features import BASE_FEATURES, FEATURES, build_features
from recsys.validation import connect, sql_path


class RankFeatureTest(unittest.TestCase):
    def test_features_use_past_cached_aggregates_and_keep_ids_out_of_feature_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fold = root / "artifacts" / "validation" / "m72h"
            candidates = root / "input"
            requests = root / "requests.parquet"
            output = root / "features"
            fold.mkdir(parents=True)
            (root / "artifacts" / "candidates" / "m72h").mkdir(parents=True)
            (root / "artifacts" / "baseline" / "features" / "m72h").mkdir(parents=True)
            (root / "public_dataset").mkdir()
            candidates.mkdir()
            con = connect(threads=1)
            try:
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    ('q',1,10,1,1,100,-8)
                ) r(request_id,user_id,anchor_item_id,microcat_id,region_id,location_id,anchor_view_offset_us))
                    TO {sql_path(requests)} (FORMAT PARQUET)""")
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    (10,1,1,100,-100000,-100),(11,1,1,100,-100000000,-100)
                ) c(item_id,microcat_id,region_id,location_id,first_seen_offset_us,last_seen_offset_us))
                    TO {sql_path(fold/'catalog.parquet')} (FORMAT PARQUET)""")
                stats = root / "artifacts" / "baseline" / "features" / "m72h" / "item_stats.parquet"
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    (10,2,4,8,1,2,3,0,1,2),(11,1,2,3,2,4,6,0,1,2)
                ) s(item_id,view_1d,view_7d,view_all,favorite_1d,favorite_7d,favorite_all,
                    contact_1d,contact_7d,contact_all))
                    TO {sql_path(stats)} (FORMAT PARQUET)""")
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    (1,11,'view',-10,1,1,100),(1,11,'favorite',-9,1,1,100),
                    (1,10,'view',-8,1,1,100),(2,11,'view',-7,1,1,100),(1,11,'view',-10,1,1,100),(1,11,'view',200,1,1,100),(1,11,'favorite',201,1,1,100)
                ) h(user_id,item_id,event_type,event_time_offset_us,microcat_id,region_id,location_id))
                    TO {sql_path(root/'public_dataset'/'history.parquet')} (FORMAT PARQUET)""")
                recent = root / "artifacts" / "candidates" / "m72h" / "recent.parquet"
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    (1,11,190,true,true,false,1,1,1)
                ) p(user_id,item_id,last_time_us,is_view,is_favorite,is_contact,recent_rank,microcat_id,region_id))
                    TO {sql_path(recent)} (FORMAT PARQUET)""")
                con.execute(f"""COPY (SELECT * FROM (VALUES
                    ('q',11,1,0.5,2,1,1,1,0,1,1,1,1,2.0,7,0)
                ) c(request_id,item_id,rank,graph_score,co_users,co_views,co_favorites,favorite_users,
                    contact_users,graph_rank,popularity_rank,recent_rank,recent_age_hours,
                    source_mask,retrieval_source,dummy))
                    TO {sql_path(candidates/'part-0000.parquet')} (FORMAT PARQUET)""")
                (fold/'manifest.json').write_text('{"fold":{"cutoff_us":200},"history_path":"../../../public_dataset/history.parquet"}',encoding='utf-8')
            finally:
                con.close()
            stats.with_name('metadata.json').write_text(json.dumps({
                'key':{'cutoff_us':200,'source':fingerprint(root/'public_dataset'/'history.parquet')},
                'artifact':fingerprint(stats)}),encoding='utf-8')
            with patch('recsys.rank_features.ROOT',root):
                con=connect(threads=1)
                try:
                    build_features(con,'m72h',candidates,requests,output,resume=False)
                    row=con.execute(f"SELECT * FROM read_parquet({sql_path(output/'part-0000.parquet')})").fetchone()
                    columns=[x[0] for x in con.description]
                    row=dict(zip(columns,row))
                finally:
                    con.close()
            self.assertEqual(row['candidate_user_views'],1)
            self.assertEqual(row['candidate_user_favorites'],1)
            self.assertEqual(row['same_location'],1)
            self.assertEqual(row['anchor_favorite_1d'],1)
            self.assertEqual(row['user_week_items'],2)
            self.assertAlmostEqual(row['candidate_user_age_hours'],210/3600000000,places=12)
            self.assertEqual(len(FEATURES),len(set(FEATURES)))
            self.assertEqual(set(row), set(FEATURES)|{'request_id','item_id'})
            self.assertTrue(set(BASE_FEATURES).issubset(FEATURES))
            self.assertFalse({'request_id','user_id','anchor_item_id','item_id','target'} & set(FEATURES))


if __name__ == '__main__':
    unittest.main()
