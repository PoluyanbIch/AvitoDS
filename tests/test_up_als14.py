import unittest

import pandas as pd

from recsys.up_als14 import DAY_US, interaction_matrix, top_segments, _solve


class Als14Tests(unittest.TestCase):
    def test_interactions_are_past_only_and_event_weighted(self):
        h = pd.DataFrame([
            (1, 10, "view", -DAY_US), (1, 10, "view", -DAY_US),
            (1, 10, "favorite", -DAY_US), (1, 10, "contact", -DAY_US),
            (2, 11, "view", 0), (1, 12, "view", -15*DAY_US),
        ], columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
        matrix, users, items = interaction_matrix(h, 0)
        self.assertEqual(matrix[users.get_loc(1), items.get_loc(10)], 10)
        self.assertEqual(matrix.nnz, 1)

    def test_segments_and_factor_shapes(self):
        req = pd.DataFrame({"microcat_id":[1,1,2],"region_id":[1,1,2]})
        self.assertEqual(top_segments(req), [(1,1)])
        from scipy.sparse import csr_matrix
        x,y = _solve(csr_matrix([[1.,0.],[0.,2.]]), 32, iterations=1)
        self.assertEqual(x.shape, (2,32))
        self.assertEqual(y.shape, (2,32))


if __name__ == "__main__": unittest.main()
