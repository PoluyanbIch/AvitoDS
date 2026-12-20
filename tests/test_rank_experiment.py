import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recsys import rank_experiment as exp
from recsys.ranking import subset
from recsys.validation import connect, sql_path


class RankingTest(unittest.TestCase):
    def test_scoring_retains_unretrieved_targets_and_zero_contribution_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            con = connect(threads=1)
            try:
                requests = root/'requests.parquet'
                target = root/'targets.parquet'
                con.execute(f"""COPY (SELECT * FROM (VALUES ('a',1,1),('b',1,1),('c',2,1),('d',3,2))
                    r(request_id,user_id,microcat_id)) TO {sql_path(requests)} (FORMAT PARQUET)""")
                con.execute(f"""COPY (SELECT * FROM (VALUES ('a',-3),('a',100),('b',99),('d',-1))
                    r(request_id,item_id)) TO {sql_path(target)} (FORMAT PARQUET)""")
                con.execute(f"""COPY (SELECT * FROM (VALUES ('a',4,1),('a',-3,2),('b',8,1),('c',7,1))
                    r(request_id,item_id,rank)) TO {sql_path(root/'part-0.parquet')} (FORMAT PARQUET)""")
                sub = root/'retained'
                self.assertEqual(subset(con,root,target,sub,False)['rows'],3)
                f = exp.load_data(con,sub,requests,target,['rank'])
                np.testing.assert_array_equal(f.train_mask(),[True,True,False])
                ref = f.scores()
                result = f.scores(np.array([0.,1.,0.]))
                self.assertEqual(f.total,4)
                self.assertEqual(len(result),3)
                self.assertAlmostEqual(f.metrics(result)['recall_at_100_all'],.5/4)
                self.assertAlmostEqual(f.metrics(result)['ndcg_at_10_all'],1/(1+1/math.log2(3))/4)
                self.assertGreater(result.ndcg_at_10.sum(),ref.ndcg_at_10.sum())
                self.assertEqual(exp.bootstrap(f,ref,ref,10)['ci95_all'],[0.,0.])
                np.testing.assert_allclose(f.scores(np.zeros(3)),ref)
            finally:
                con.close()


if __name__=='__main__':
    unittest.main()
