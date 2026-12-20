import tempfile
import unittest
from pathlib import Path

from recsys.up_graph_build import export_ranked
from recsys.validation import connect, sql_path


class GraphRankingTest(unittest.TestCase):
    def test_contact_weight_changes_best_neighbor(self):
        con = connect(threads=1)
        try:
            con.execute("CREATE TABLE cg_degrees AS SELECT * FROM (VALUES (1,10),(2,10),(3,10)) t(item_id,users)")
            con.execute("CREATE TABLE cg_anchors AS SELECT 1 anchor_item_id,1 microcat_id,1 region_id")
            con.execute("CREATE TABLE cg_limits AS SELECT 1 microcat_id,1 region_id,1 pool_size")
            con.execute("""CREATE TABLE ug_pairs AS SELECT * FROM
                (VALUES (1,2,6,0),(1,3,1,1)) t(anchor_item_id,item_id,co_users,contact_users)""")
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                export_ranked(con, root, "G0", 0, "co_users+4*contact_users", "co_users", "ug_pairs")
                export_ranked(con, root, "G4", 0, "co_users+8*contact_users", "co_users", "ug_pairs")
                for variant, expected in (("G0", 2), ("G4", 3)):
                    path = root / variant / "part-00.parquet"
                    self.assertEqual(con.execute(f"SELECT item_id,graph_rank FROM read_parquet({sql_path(path)})").fetchall(),
                                     [(expected, 1)])
        finally:
            con.close()
