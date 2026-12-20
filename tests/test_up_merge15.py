import unittest

from recsys.up_merge15 import select
from recsys.validation import connect


class MergeSelectionTest(unittest.TestCase):
    def test_quota_and_wide_prefix(self):
        con = connect(threads=1)
        try:
            con.execute("""CREATE TABLE m_union AS SELECT 1 request_id,i item_id,
                CASE WHEN i<=10 THEN i END favorite_rank,
                CASE WHEN i<=30 THEN i END recent_rank,
                CASE WHEN i<=150 THEN i END graph_rank,
                NULL::BIGINT als_rank,i popularity_rank
                FROM range(1,251) t(i)""")
            select(con, "C0", "quota")
            self.assertEqual(con.execute("SELECT count(*) FROM m_first").fetchone()[0],100)
            self.assertEqual(con.execute("SELECT count(*) FROM m_wide").fetchone()[0],200)
            self.assertEqual(con.execute("SELECT count(*) FROM (SELECT request_id,item_id,rank FROM m_first EXCEPT SELECT request_id,item_id,rank FROM m_wide WHERE rank<=100)").fetchone()[0],0)
            self.assertEqual(con.execute("SELECT count(*) FROM m_first WHERE retrieval_source=1").fetchone()[0],50)
        finally:
            con.close()
