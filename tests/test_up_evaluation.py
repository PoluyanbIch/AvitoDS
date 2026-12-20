import unittest
import pandas as pd

from recsys.up_evaluation import comparison_report, evaluate_candidates


def test_full_truth_ndcg_and_seen_unseen_coverage():
    truth = pd.DataFrame({"request_id": [1, 1, 1, 2], "item_id": [10, 11, 12, 20],
                          "seen": [True, False, False, True]})
    candidates = pd.DataFrame({"request_id": [1, 1, 2], "item_id": [10, 99, 20],
                               "score": [2., 1., 1.]})
    result = evaluate_candidates(candidates, truth, total_requests=4)
    assert result["positive_requests"] == 2
    assert result["recall_at_100"] == 2 / 3
    assert result["ndcg_at_10"] < 1  # two of three relevant items for request 1 were never retrieved
    assert result["seen_targets"] == 2
    assert result["unseen_targets"] == 2
    assert result["seen_candidate_coverage"] == 1
    assert result["unseen_candidate_coverage"] == 0
    assert result["ndcg_at_10_all"] == result["ndcg_at_10_nonempty"] / 2
    assert result["oracle_ndcg_at_10"] >= result["ndcg_at_10"]


def test_comparison_report_deltas_and_resources():
    report = comparison_report([
        {"name": "V1", "metrics": {"recall_at_100": .4}, "resources": {"seconds": 3}},
        {"name": "V2", "metrics": {"recall_at_100": .5}, "resources": {"disk_bytes": 12}},
    ])
    assert abs(report["variants"][1]["delta_vs_baseline"]["recall_at_100"] - .1) < 1e-12
    assert report["variants"][1]["resources"]["disk_bytes"] == 12


class EvaluationTest(unittest.TestCase):
    def test_metrics(self):
        test_full_truth_ndcg_and_seen_unseen_coverage()

    def test_comparison(self):
        test_comparison_report_deltas_and_resources()

    def test_recall_with_wider_pool(self):
        truth = pd.DataFrame({"request_id": [1], "item_id": [2], "seen": [False]})
        candidates = pd.DataFrame({"request_id": [1, 1], "item_id": [3, 2], "score": [2., 1.]})
        result = evaluate_candidates(candidates, truth, ks=(1, 2))
        self.assertEqual(result["recall_at_1"], 0)
        self.assertEqual(result["recall_at_2"], 1)
        self.assertEqual(result["oracle_ndcg_at_1"], 1)
