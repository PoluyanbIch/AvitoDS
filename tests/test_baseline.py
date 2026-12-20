import csv
from pathlib import Path
import tempfile
import unittest

from recsys.baseline import check_csv, predict_and_measure, select_variant
from recsys.popularity import VARIANTS
from recsys.validation import connect, sql_path


class BaselineTest(unittest.TestCase):
    def test_streaming_top100_and_independent_top10_csv_check(self):
        con = connect()
        try:
            con.execute('''
                CREATE TABLE catalog AS SELECT i::INTEGER AS item_id, 1 AS microcat_id,
                    1 AS region_id FROM range(0, 102) t(i);
                CREATE TABLE requests AS SELECT * FROM (VALUES
                    ('positive', 1, 0, 1, 1), ('empty', 2, 0, 1, 1)
                ) r(request_id,user_id,anchor_item_id,microcat_id,region_id);
                CREATE TABLE blocked_pairs (user_id INTEGER,item_id INTEGER);
            ''')
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / 'targets.parquet'
                output = Path(folder) / 'answer.csv'
                con.execute(f"COPY (SELECT 'positive' AS request_id, 50 AS item_id) TO {sql_path(target)} (FORMAT PARQUET)")
                metrics = predict_and_measure(con, {(1, 1): list(range(102))}, {}, output, target)
                self.assertEqual(metrics['ndcg_at_10_all'], 0)
                self.assertEqual(metrics['recall_at_10_all'], 0)
                self.assertEqual(metrics['recall_at_100_all'], 0.5)
                self.assertEqual(metrics['recall_at_100_nonempty'], 1)
                checked = check_csv(con, output, target, metrics)
                self.assertTrue(checked['matches_reference_metrics'])
                self.assertEqual(checked['recall_at_100_all'], 0)
                self.assertEqual(checked['coverage']['max_items'], 10)
                with output.open(encoding='utf-8', newline='') as handle:
                    records = list(csv.DictReader(handle))
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]['item_ids'], '1 2 3 4 5 6 7 8 9 10')
        finally:
            con.close()

    def test_selection_weights_requests_and_does_not_need_holdout(self):
        development = {name: {} for name in ('m72h', 'm48h')}
        for variant in VARIANTS:
            for name, count in [('m72h', 100), ('m48h', 1)]:
                score = 0.2 if variant == 'view_1d' and name == 'm72h' else 0
                if variant == 'contact_all' and name == 'm48h':
                    score = 1
                development[name][variant] = {'metrics': {'requests': count,
                    'ndcg_at_10_all': score, 'recall_at_100_all': score}}
        selected = select_variant(development)
        self.assertEqual(selected['variant'], 'view_1d')
        self.assertFalse(selected['holdout_used_for_selection'])
        self.assertAlmostEqual(selected['scores'][0]['ndcg_at_10_all'], 20 / 101)


if __name__ == '__main__':
    unittest.main()
