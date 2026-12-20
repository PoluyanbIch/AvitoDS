import csv
import random
from math import log2
from pathlib import Path
import tempfile
import unittest

from recsys.evaluation import evaluate_tables, load_predictions
from recsys.metrics import ndcg_at_k, recall_at_k
from recsys.validation import connect


class MetricsTest(unittest.TestCase):
    def test_known_rank_discount_and_denominator(self):
        self.assertAlmostEqual(ndcg_at_k([99, 2], {2, 3}), (1 / log2(3)) / (1 + 1 / log2(3)))
        self.assertEqual(recall_at_k([99, 2], {2, 3}), 0.5)

    def test_perfect_short_empty_and_cutoffs(self):
        self.assertEqual(ndcg_at_k([2, 3], {2, 3}), 1.0)
        self.assertEqual(ndcg_at_k([], {2}), 0.0)
        self.assertEqual(ndcg_at_k([2], set()), 0.0)
        self.assertEqual(recall_at_k([], set()), 0.0)
        self.assertEqual(ndcg_at_k(list(range(11)), {10}), 0.0)
        self.assertEqual(recall_at_k(list(range(101)), {99, 100}), 0.5)

    def test_duplicate_and_invalid_k(self):
        for metric in (ndcg_at_k, recall_at_k):
            with self.assertRaises(ValueError):
                metric([1, 1], {1})
            with self.assertRaises(ValueError):
                metric([1], {1}, 0)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.con = connect()
        self.con.execute("""
            CREATE TABLE requests AS SELECT * FROM (VALUES
                ('a', 1, 10, 1, 1), ('b', 2, 10, 1, 1))
                t(request_id,user_id,anchor_item_id,microcat_id,region_id);
            CREATE TABLE catalog AS SELECT * FROM (VALUES
                (10,1,1), (20,1,1), (30,1,1), (-40,1,1), (50,2,1), (60,1,2), (70,1,1))
                t(item_id,microcat_id,region_id);
            CREATE TABLE targets AS SELECT * FROM (VALUES ('a',20),('a',30)) t(request_id,item_id);
            CREATE TABLE blocked_pairs AS SELECT 1 AS user_id, 70 AS item_id;
        """)
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "predictions.csv"

    def tearDown(self):
        self.con.close()
        self.directory.cleanup()

    def evaluate(self, records, max_items=100):
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["request_id", "item_ids"])
            writer.writerows(records)
        load_predictions(self.con, self.path, max_items)
        return evaluate_tables(self.con)

    def test_sql_matches_reference_and_empty_target_accounting(self):
        result = self.evaluate([("a", "-40  20"), ("b", "")])
        reference = ndcg_at_k([-40, 20], {20, 30})
        self.assertAlmostEqual(result["ndcg_at_10_nonempty"], reference)
        self.assertAlmostEqual(result["ndcg_at_10_all"], reference / 2)
        self.assertEqual(result["recall_at_100_nonempty"], 0.5)
        self.assertEqual(result["recall_at_100_all"], 0.25)
        self.assertEqual(result["empty_predictions"], 1)

    def test_coverage_rejections(self):
        for records in ([('a', '')], [('a', ''), ('a', ''), ('b', '')],
                        [('a', ''), ('b', ''), ('other', '')]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.evaluate(records)

    def test_invalid_item_rejections(self):
        for items in ("20 20", "10", "50", "60", "70", "999", "20.0", "NaN", "2147483648"):
            with self.subTest(items=items), self.assertRaises(ValueError):
                self.evaluate([('a', items), ('b', '')])
        with self.assertRaises(ValueError):
            self.evaluate([('a', '20 30'), ('b', '')], max_items=1)

    def test_zero_and_perfect_predictions(self):
        zero = self.evaluate([('a', ''), ('b', '')])
        self.assertEqual(zero['ndcg_at_10_all'], 0.0)
        perfect = self.evaluate([('a', '30 20'), ('b', '')])
        self.assertEqual(perfect['ndcg_at_10_nonempty'], 1.0)
        self.assertEqual(perfect['ndcg_at_10_all'], 0.5)

    def test_sql_matches_reference_on_varied_long_rankings(self):
        rng = random.Random(42)
        self.con.execute('DELETE FROM requests; DELETE FROM catalog; DELETE FROM targets; DELETE FROM blocked_pairs')
        self.con.executemany('INSERT INTO catalog VALUES (?, 1, 1)', [(i,) for i in range(-1, 151)])
        records, ndcgs, recalls, positive_ndcgs, positive_recalls = [], [], [], [], []
        for i in range(20):
            request_id = str(i)
            self.con.execute('INSERT INTO requests VALUES (?, ?, -1, 1, 1)', [request_id, i])
            relevant = set(rng.sample(range(151), [0, 1, 2, 11, 120][i % 5]))
            ranked = rng.sample(range(151), [0, 5, 10, 11, 100][i % 5])
            if relevant:
                self.con.executemany('INSERT INTO targets VALUES (?, ?)', [(request_id, x) for x in relevant])
            records.append((request_id, ' '.join(map(str, ranked))))
            ndcgs.append(ndcg_at_k(ranked, relevant))
            recalls.append(recall_at_k(ranked, relevant))
            if relevant:
                positive_ndcgs.append(ndcgs[-1])
                positive_recalls.append(recalls[-1])
        result = self.evaluate(records)
        self.assertAlmostEqual(result['ndcg_at_10_all'], sum(ndcgs) / len(ndcgs))
        self.assertAlmostEqual(result['recall_at_100_all'], sum(recalls) / len(recalls))
        self.assertAlmostEqual(result['ndcg_at_10_nonempty'], sum(positive_ndcgs) / len(positive_ndcgs))
        self.assertAlmostEqual(result['recall_at_100_nonempty'], sum(positive_recalls) / len(positive_recalls))


if __name__ == "__main__":
    unittest.main()
