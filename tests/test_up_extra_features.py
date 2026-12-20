import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recsys.up_rank_extra_features import build_extra_features, GROUPS
from recsys.validation import connect, sql_path, HOUR_US


class ExtraFeatureTest(unittest.TestCase):
    def test_strict_cutoff_and_keys(self):
        con=connect(threads=1)
        try:
            with TemporaryDirectory() as temp:
                root=Path(temp)
                base=root/"base"
                base.mkdir()
                def export(query,path):
                    con.execute(f"COPY ({query}) TO {sql_path(path)} (FORMAT PARQUET)")
                export(f"""SELECT * FROM (VALUES (1,2,'view',{-HOUR_US},1,1,1),
                    (1,2,'view',0,1,1,1),(1,3,'favorite',{-HOUR_US},1,1,1))
                    t(user_id,item_id,event_type,event_time_offset_us,microcat_id,region_id,location_id)""",root/"history.parquet")
                export("SELECT * FROM (VALUES (2,1,1,1),(3,1,1,1)) t(item_id,microcat_id,region_id,location_id)",root/"catalog.parquet")
                export("SELECT 1 request_id,1 user_id,1 location_id",root/"requests.parquet")
                export("SELECT * FROM (VALUES (1,2,1,1,2),(1,3,2,0,1)) t(request_id,item_id,rank,graph_rank,popularity_rank)",base/"part-0000.parquet")
                build_extra_features(con,0,root/"history.parquet",root/"catalog.parquet",base,root/"requests.parquet",root/"out")
                result=con.execute(f"SELECT item_id,views_6h,first_interaction_age_hours FROM read_parquet({sql_path(root/'out'/'part-0000.parquet')}) ORDER BY item_id").fetchall()
                self.assertEqual(result,[(2,1,1.0),(3,0,1.0)])
        finally:
            con.close()
