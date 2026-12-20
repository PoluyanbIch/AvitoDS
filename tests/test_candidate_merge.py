import unittest

from recsys.candidate_merge import merge_request


def rows(prefix, n):
    return [{"item_id": f"{prefix}{i}", "rank": i + 1, "score": 1 / (i + 1)} for i in range(n)]


class CandidateMergeTests(unittest.TestCase):
 def test_fixed_quota_and_metadata(self):
    merged = merge_request({"favorite": rows("f", 20), "recent": rows("r", 30),
                             "graph": rows("g", 80), "popularity": rows("p", 120)})
    self.assertEqual(len(merged), 100)
    self.assertEqual([r["retrieval_sources"][0] for r in merged[:10]], ["favorite"] * 10)
    self.assertEqual(merged[0]["source_scores"]["favorite"], 1)
    self.assertEqual(merged[0]["source_mask"], 1)


 def test_widening_preserves_first_hundred_and_adds_to_two_hundred(self):
    sources = {"favorite": rows("f", 20), "recent": rows("r", 30),
               "graph": rows("g", 100), "popularity": rows("p", 200)}
    one = merge_request(sources)
    two = merge_request(sources, pool_size=200)
    self.assertEqual(len(one), 100)
    self.assertEqual(len(two), 200)
    self.assertEqual([x["item_id"] for x in two[:100]], [x["item_id"] for x in one])


 def test_als_requires_acceptance_and_rrf_deduplicates(self):
    with self.assertRaises(ValueError):
        merge_request({}, config="C2")
    merged = merge_request({"recent": [{"item_id": 1, "rank": 1}],
                            "graph": [{"item_id": 1, "rank": 2}, {"item_id": 2, "rank": 1}]},
                           method="rrf")
    self.assertEqual(len(merged), 2)
    self.assertEqual(merged[0]["item_id"], 1)
    self.assertEqual(merged[0]["source_mask"], 6)


if __name__ == "__main__":
    unittest.main()
