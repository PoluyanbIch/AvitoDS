import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recsys.up_personal13 import build_personal_graphs, materialize_request_rankings
from recsys.validation import connect,sql_path,HOUR_US


class PersonalizedGraphTest(unittest.TestCase):
    def test_seed_times_and_cross_partition_aggregation(self):
        con=connect(threads=1)
        try:
            with TemporaryDirectory() as folder:
                root=Path(folder)
                source=root/"source"
                source.mkdir()
                def export(query,path):
                    con.execute(f"COPY ({query}) TO {sql_path(path)} (FORMAT PARQUET)")
                con.execute(f"""CREATE TABLE history AS SELECT * FROM (VALUES
                    (1,10,'view',{-HOUR_US}),(1,20,'view',{-2*HOUR_US}),
                    (1,30,'favorite',{-3*HOUR_US}),(1,40,'view',0))
                    t(user_id,item_id,event_type,event_time_offset_us)""")
                con.execute("CREATE TABLE catalog AS SELECT item_id,1 microcat_id,1 region_id FROM (VALUES (10),(20),(30),(40),(50)) t(item_id)")
                export("SELECT 1 request_id,1 user_id,10 anchor_item_id,1 microcat_id,1 region_id,1 query_index,hash(10)%16 bucket",source/"requests.parquet")
                export("SELECT item_id,1 microcat_id,1 region_id,row_number() OVER(ORDER BY item_id) rank FROM catalog",source/"popularity.parquet")
                export(f"""SELECT * FROM (VALUES (2,10,{-HOUR_US}),(2,20,{-2*HOUR_US}),(2,50,{-3*HOUR_US}),
                    (3,30,{-HOUR_US}),(3,50,{-2*HOUR_US})) t(user_id,item_id,last_time_us)
                    CROSS JOIN (SELECT 1 microcat_id,1 region_id,true is_view,false is_favorite,false is_contact)""",source/"recent.parquet")
                build_personal_graphs(con,source,root/"graph",0,False)
                self.assertEqual(con.execute("SELECT seed_item_id FROM p13_seeds ORDER BY seed_item_id").fetchall(),[(10,),(20,),(30,)])
                materialize_request_rankings(con,source,root/"graph","P5F3",False)
                hits=con.execute(f"SELECT seed_support FROM read_parquet({sql_path(root/'graph'/'P5F3'/'part-*.parquet')}) WHERE item_id=50").fetchone()
                self.assertEqual(hits,(3,))
        finally:
            con.close()
