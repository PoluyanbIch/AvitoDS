import contextlib
import io
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from recsys.validation import (DAY_US, HOUR_US, Fold, build_fold, connect,
                               export_fold, feature_connection, sql_path, write_json)


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.con = connect()
        self.con.execute("""CREATE TABLE history (
            user_id INTEGER, item_id INTEGER, event_type VARCHAR, event_time_offset_us BIGINT,
            microcat_id INTEGER, location_id INTEGER, region_id INTEGER)""")
        self.events = []

        def add(user, item, kind, time, cat=1, region=1):
            self.events.append((user, item, kind, time, cat, 100, region))

        # Previously known items; 90 is deliberately unknown until the future.
        for item in (10, 11, 20, 30, 40, 50, 60):
            add(99, item, 'view', -DAY_US)
        add(99, 70, 'view', -DAY_US, cat=2)
        add(99, 80, 'view', -DAY_US, region=None)
        add(1, 10, 'view', -HOUR_US)
        add(1, 10, 'view', -HOUR_US)  # Exact duplicate.
        add(1, 11, 'view', -HOUR_US)  # Tie: choose item 10.
        add(1, 70, 'view', -2 * HOUR_US, cat=2)  # Second segment, same user.
        add(2, 20, 'view', -6 * HOUR_US)  # Inclusive anchor-window start.
        add(3, 10, 'view', -6 * HOUR_US - 1)  # Outside anchor window.
        add(4, 10, 'view', 0)  # Cutoff is not a feature event.
        add(1, 30, 'first_text_message', -1)  # After anchor, still before cutoff.
        add(1, 20, 'view', -3 * HOUR_US)  # A previous view does not forbid a target.
        add(1, 20, 'first_text_message', 0)  # Inclusive target-window start.
        add(1, 20, 'first_text_message', 0)
        add(1, 20, 'first_text_message', 2)
        add(1, 30, 'first_text_message', 1)  # Repeated contact is excluded.
        add(1, 10, 'first_text_message', 1)  # Anchor is excluded.
        add(1, 40, 'first_text_message', DAY_US)  # Exclusive target-window end.
        add(1, 50, 'first_text_message', DAY_US - 1)
        add(1, 80, 'first_text_message', 1, region=None)  # Unknown region.
        add(1, 90, 'first_text_message', 1)  # Unobserved before cutoff.
        add(1, 20, 'view', 3, cat=9, region=9)  # Future metadata must not change catalog.
        self.con.executemany("INSERT INTO history VALUES (?, ?, ?, ?, ?, ?, ?)", self.events)
        self.fold = Fold('synthetic', 0, 'test')

    def tearDown(self):
        self.con.close()

    def build(self, sample_users=1):
        with contextlib.redirect_stdout(io.StringIO()):
            return build_fold(self.con, self.fold, sample_users, 42)

    def snapshot(self):
        return {name: self.con.execute(f"SELECT * FROM {name} ORDER BY ALL").fetchall()
                for name in ('v_catalog', 'v_requests', 'v_requests_sample', 'v_blocked_pairs', 'feature_history')}

    def test_time_boundaries_ties_targets_and_empty_requests(self):
        summary = self.build()
        requests = self.con.execute("SELECT user_id, anchor_item_id FROM v_requests ORDER BY ALL").fetchall()
        self.assertEqual(requests, [(1, 10), (1, 70), (2, 20)])
        self.assertEqual(self.con.execute('SELECT item_id FROM v_targets ORDER BY item_id').fetchall(), [(20,), (50,)])
        self.assertEqual(summary['populations']['full']['positive_requests'], 1)
        self.assertEqual(summary['populations']['full']['empty_target_requests'], 2)
        self.assertEqual(self.con.execute('SELECT first_contact_offset_us FROM v_targets WHERE item_id=20').fetchone()[0], 0)
        self.assertEqual(self.con.execute('SELECT microcat_id,region_id FROM v_catalog WHERE item_id=20').fetchone(), (1, 1))
        self.assertEqual(self.con.execute('SELECT count(*) FROM feature_history WHERE user_id=1 AND item_id=10').fetchone()[0], 1)

    def test_future_changes_do_not_change_any_model_input_or_sampling(self):
        self.build()
        original = self.snapshot()
        self.con.execute('DELETE FROM history WHERE event_time_offset_us >= 0')
        self.con.execute("INSERT INTO history VALUES (1, 999, 'view', 1, 9, 900, 9)")
        self.build()
        self.assertEqual(original, self.snapshot())
        self.assertEqual(self.con.execute('SELECT count(*) FROM v_targets').fetchone()[0], 0)

    def test_sampling_preserves_all_requests_of_each_selected_user(self):
        self.build(sample_users=1)
        self.assertEqual(self.con.execute('SELECT count(DISTINCT user_id) FROM v_requests_sample').fetchone()[0], 1)
        sampled_user = self.con.execute('SELECT user_id FROM v_requests_sample LIMIT 1').fetchone()[0]
        total = self.con.execute('SELECT count(*) FROM v_requests WHERE user_id=?', [sampled_user]).fetchone()[0]
        self.assertEqual(total, self.con.execute('SELECT count(*) FROM v_requests_sample').fetchone()[0])

    def test_export_and_feature_loader_do_not_expose_future_or_targets(self):
        self.build()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            history = folder / 'history.parquet'
            self.con.execute(f'COPY history TO {sql_path(history)} (FORMAT PARQUET)')
            export_fold(self.con, folder)
            write_json(folder / 'manifest.json', {
                'status': 'complete', 'history_path': 'history.parquet', 'fold': asdict(self.fold),
                'source': {'bytes': history.stat().st_size, 'mtime_ns': history.stat().st_mtime_ns},
            })
            loaded = feature_connection(folder, sample=True)
            try:
                self.assertEqual(loaded.execute('SELECT count(*) FROM feature_history WHERE event_time_offset_us >= 0').fetchone()[0], 0)
                tables = {row[0] for row in loaded.execute('SHOW TABLES').fetchall()}
                self.assertEqual(tables, {'feature_history', 'catalog', 'blocked_pairs', 'requests'})
            finally:
                loaded.close()
            with history.open('ab') as handle:
                handle.write(b'changed')
            with self.assertRaises(ValueError):
                feature_connection(folder)


if __name__ == '__main__':
    unittest.main()
