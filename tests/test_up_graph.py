import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from recsys.up_graph_run import evaluate_variant
from recsys.validation import connect, sql_path


class UpGraphTest(unittest.TestCase):
    def test_merge_preserves_fixed_priority_and_filters_contacts(self):
        con = connect(threads=1)
        try:
            with TemporaryDirectory() as folder:
                root = Path(folder)
                fav, graph = root / "fav", root / "graph"
                fav.mkdir()
                graph.mkdir()

                def export(query, path):
                    con.execute(f"COPY ({query}) TO {sql_path(path)} (FORMAT PARQUET)")

                export("SELECT 1 request_id,11 user_id,10 anchor_item_id,1 microcat_id,1 region_id,0 bucket",
                       root / "requests.parquet")
                export("SELECT * FROM (VALUES (1,1,6,1),(1,1,7,2),(1,1,4,3)) t(microcat_id,region_id,item_id,rank)",
                       root / "popularity.parquet")
                export("""SELECT * FROM (VALUES (1,2,1,1,NULL::INTEGER),(1,3,2,NULL,1),
                         (1,5,3,NULL,NULL),(1,6,4,NULL,NULL),(1,7,5,NULL,NULL))
                         t(request_id,item_id,rank,favorite_rank,recent_rank)""", fav / "part-00.parquet")
                for bucket in range(16):
                    query = "SELECT * FROM (VALUES (10,2,1),(10,4,2),(10,5,3),(10,10,4)) t(anchor_item_id,item_id,graph_rank)"
                    if bucket:
                        query += " WHERE false"
                    export(query, graph / f"part-{bucket:02d}.parquet")
                con.execute("CREATE TABLE blocked_pairs AS SELECT 11 user_id,4 item_id")
                truth = pd.DataFrame({"request_id": [1,1], "item_id": [5,4], "seen": [False,False]})
                metrics = evaluate_variant(con, root, fav, graph, truth, 1, False, check=True)
                self.assertEqual(metrics["recall_at_100_nonempty"], .5)
        finally:
            con.close()
