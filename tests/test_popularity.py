import unittest

from recsys.popularity import (VARIANTS, build_item_stats, build_pool,
                               prepare_ranking, recommend, user_blocks)
from recsys.validation import DAY_US, connect


class PopularityStatsTest(unittest.TestCase):
    def setUp(self):
        self.con = connect()
        self.con.execute('''CREATE TABLE history (
            user_id INTEGER, item_id INTEGER, event_type VARCHAR, event_time_offset_us BIGINT)''')
        events = [(1, 10, 'view', -1)] * 50 + [
            (2, 20, 'view', -DAY_US), (3, 20, 'view', -1),
            (4, 30, 'favorite', -7 * DAY_US), (4, 30, 'favorite', -2),
            (5, 40, 'first_text_message', -10 * DAY_US),
            (5, 40, 'first_text_message', -1),
            (6, 50, 'first_text_message', -DAY_US),
            (7, 60, 'view', 0), (8, 60, 'view', 1),
        ]
        self.con.executemany('INSERT INTO history VALUES (?, ?, ?, ?)', events)

    def tearDown(self):
        self.con.close()

    def test_unique_users_boundaries_and_first_contact(self):
        result = build_item_stats(self.con, 0)
        self.assertEqual(result['max_event_time_us'], -1)
        self.assertEqual(self.con.execute('SELECT view_1d FROM b_item_stats WHERE item_id=10').fetchone()[0], 1)
        self.assertEqual(self.con.execute('SELECT view_1d FROM b_item_stats WHERE item_id=20').fetchone()[0], 2)
        self.assertEqual(self.con.execute('SELECT favorite_1d,favorite_7d,favorite_all FROM b_item_stats WHERE item_id=30').fetchone(), (1, 1, 1))
        self.assertEqual(self.con.execute('SELECT contact_1d,contact_7d,contact_all FROM b_item_stats WHERE item_id=40').fetchone(), (0, 0, 1))
        self.assertEqual(self.con.execute('SELECT contact_1d FROM b_item_stats WHERE item_id=50').fetchone()[0], 1)
        self.assertEqual(self.con.execute('SELECT count(*) FROM b_item_stats WHERE item_id=60').fetchone()[0], 0)

    def test_future_changes_and_exact_duplicates_leave_stats_unchanged(self):
        build_item_stats(self.con, 0)
        original = self.con.execute('SELECT * FROM b_item_stats ORDER BY item_id').fetchall()
        self.con.execute("INSERT INTO history VALUES (1, 10, 'view', 0), (1, 10, 'view', -1), (9, 70, 'favorite', 10)")
        build_item_stats(self.con, 0)
        self.assertEqual(original, self.con.execute('SELECT * FROM b_item_stats ORDER BY item_id').fetchall())


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.con = connect()
        self.con.execute('CREATE TABLE catalog (item_id INTEGER, microcat_id INTEGER, region_id INTEGER)')
        self.con.executemany('INSERT INTO catalog VALUES (?, 1, 1)', [(i,) for i in range(-2, 12)])
        self.con.execute('INSERT INTO catalog VALUES (99, 2, 1), (100, 1, 2), (101, 3, 3)')
        self.con.execute('CREATE TABLE item_stats (item_id INTEGER, ' + ','.join(f'{v} INTEGER' for v in VARIANTS) + ')')
        for item in range(-2, 10):
            scores = [((item + 2) * (index + 1)) % 13 for index in range(len(VARIANTS))]
            # Some variants have many zero scores: exercise fallback correctness.
            scores[6] = 0 if item < 7 else 1
            self.con.execute('INSERT INTO item_stats VALUES (' + ','.join('?' for _ in range(10)) + ')', [item] + scores)
        self.con.execute('''
            CREATE TABLE requests AS SELECT * FROM (VALUES
                ('a', 1, 9, 1, 1), ('b', 2, 8, 1, 1), ('single', 3, 101, 3, 3)
            ) r(request_id,user_id,anchor_item_id,microcat_id,region_id);
            CREATE TABLE blocked_pairs (user_id INTEGER, item_id INTEGER);
        ''')
        self.con.executemany('INSERT INTO blocked_pairs VALUES (1, ?)', [(i,) for i in range(9)])
        self.con.execute('INSERT INTO blocked_pairs VALUES (2, 7)')

    def tearDown(self):
        self.con.close()

    def test_prefix_retrieval_matches_exhaustive_ranking_for_all_variants(self):
        prepare_ranking(self.con, k=3)
        blocked = user_blocks(self.con)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                pools = build_pool(self.con, variant)
                result = dict(recommend(self.con, pools, blocked, k=3))
                for rid, user, anchor, cat, region in self.con.execute('SELECT * FROM requests').fetchall():
                    ordered = self.con.execute(f'''
                        SELECT item_id FROM b_items WHERE microcat_id=? AND region_id=?
                        ORDER BY {variant} DESC, view_7d DESC, view_all DESC, item_id ASC
                    ''', [cat, region]).fetchall()
                    expected = [item for (item,) in ordered if item != anchor and item not in blocked.get(user, set())][:3]
                    self.assertEqual(result[rid], expected)
                self.assertEqual(result['single'], [])
                self.assertEqual(len(result['a']), 3)

    def test_zero_popularity_candidates_fill_short_lists(self):
        self.con.execute('DELETE FROM item_stats')
        prepare_ranking(self.con, k=100)
        result = dict(recommend(self.con, build_pool(self.con, 'contact_1d'), user_blocks(self.con), k=100))
        self.assertEqual(result['a'], [-2, -1, 10, 11])
        self.assertEqual(len(result['b']), 12)
        self.assertEqual(result['single'], [])

    def test_reject_unknown_variant(self):
        with self.assertRaises(ValueError):
            build_pool(self.con, 'unknown')


if __name__ == '__main__':
    unittest.main()
