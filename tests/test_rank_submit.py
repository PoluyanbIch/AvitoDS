import duckdb
import pandas as pd
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recsys import baseline, rank_submit


class RankSubmitTest(unittest.TestCase):
    def test_submit_top_ten_empty_and_subset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, outputs, features = root / 'data', root / 'published', root / 'features'
            data.mkdir()
            features.mkdir()
            request_main = pd.DataFrame({'request_id': [1], 'user_id': [10], 'anchor_item_id': [1]})
            request_extra = pd.DataFrame({'request_id': [1, 2], 'user_id': [10, 20], 'anchor_item_id': [1, 2]})
            self.write_parquet(request_main, data / 'requests.parquet')
            self.write_parquet(request_extra, data / 'requests_extra.parquet')
            self.write_parquet(pd.DataFrame({'item_id': [1, 2, *range(100, 112)], 'microcat_id': [5] * 14,
                                             'region_id': [7] * 14, 'location_id': [None] * 14}), data / 'catalog.parquet')
            self.write_parquet(pd.DataFrame({'user_id': pd.Series(dtype='int64'), 'item_id': pd.Series(dtype='int64'),
                                             'event_time_offset_us': pd.Series(dtype='int64'), 'event_type': pd.Series(dtype='str')}), data / 'history.parquet')
            self.write_parquet(pd.DataFrame({'request_id': [1] * 12, 'item_id': list(range(100, 112)),
                                             'rank': list(range(1, 13))}), features / 'part-0000.parquet')

            with patch.object(rank_submit, 'DATA', data), patch.object(baseline, 'DATA', data), \
                    patch.object(rank_submit, 'ROOT', outputs):
                con = duckdb.connect()
                try:
                    result = rank_submit.submit(con, features, data / 'requests_extra.parquet', None, [], outputs / 'work', False)
                finally:
                    con.close()

            answer = pd.read_csv(outputs / 'answer_extra.csv', dtype=str, keep_default_na=False).set_index('request_id')
            self.assertEqual(answer.loc['1', 'item_ids'].split(), [str(x) for x in range(100, 110)])
            self.assertEqual(answer.loc['2', 'item_ids'], '')
            main = pd.read_csv(outputs / 'answer.csv', dtype=str)
            self.assertEqual(main.request_id.tolist(), ['1'])
            self.assertTrue(result['main_is_subset_of_extra'])

    @staticmethod
    def write_parquet(frame, path):
        con = duckdb.connect()
        try:
            con.register('test_frame', frame)
            con.execute(f"COPY test_frame TO '{path.as_posix()}' (FORMAT PARQUET)")
        finally:
            con.close()


if __name__ == '__main__':
    unittest.main()
