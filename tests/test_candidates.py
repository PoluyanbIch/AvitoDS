from pathlib import Path
import math
import tempfile
import unittest

from recsys.candidate_graph import build_recent, graph_setup, build_graph_bucket, export
from recsys.candidate_retrieval import CONFIGS, prepare_chunk, select_candidates, check_chunk
from recsys.candidates import measure, finish_metrics, validate_output, choose
from recsys.validation import connect, DAY_US, HOUR_US, sql_path


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.con = connect(threads=1)
        self.con.execute('''
            CREATE TABLE history(user_id INTEGER,item_id INTEGER,event_type VARCHAR,event_time_offset_us BIGINT);
            CREATE TABLE blocked_pairs(user_id INTEGER,item_id INTEGER,first_contact_offset_us BIGINT);
            CREATE TABLE catalog AS SELECT i::INTEGER AS item_id,CASE WHEN i=14 THEN 2 ELSE 1 END AS microcat_id,
                1 AS region_id FROM range(10,22) t(i);
            CREATE TABLE requests AS SELECT * FROM (VALUES
                ('q',1,10,1,1),('other',4,20,1,1)) r(request_id,user_id,anchor_item_id,microcat_id,region_id);
            CREATE TABLE cg_pop AS SELECT *,row_number() OVER(PARTITION BY microcat_id,region_id ORDER BY item_id) AS rank FROM catalog;
        ''')
        events = [(1,10,'view',-HOUR_US),(1,11,'favorite',-2*HOUR_US),
                  (2,10,'view',-HOUR_US),(2,11,'view',-3*HOUR_US),
                  (3,10,'view',-HOUR_US),(1,13,'first_text_message',-HOUR_US),
                  (1,14,'view',-HOUR_US),(1,15,'view',0),
                  (4,20,'view',-3*DAY_US),(4,21,'view',-HOUR_US)]
        self.con.executemany('INSERT INTO history VALUES(?,?,?,?)',events)
        self.con.execute('INSERT INTO blocked_pairs VALUES(3,12,?),(1,13,?)',[-2*HOUR_US,-8*DAY_US])

    def tearDown(self):
        self.con.close()

    def test_graph_support_time_window_and_contact_direction(self):
        build_recent(self.con,0)
        self.assertEqual(self.con.execute('SELECT count(*) FROM cg_recent WHERE item_id IN (13,14,15)').fetchone()[0],0)
        graph_setup(self.con)
        bucket = self.con.execute('SELECT hash(10)%16').fetchone()[0]
        build_graph_bucket(self.con,bucket)
        result = self.con.execute('''SELECT co_users,co_views,favorite_users,contact_users,graph_score
            FROM cg_graph_part WHERE anchor_item_id=10 AND item_id=11''').fetchone()
        self.assertEqual(result[:4],(2,1,1,0))
        self.assertAlmostEqual(result[4],4/math.sqrt(8*7))
        self.assertEqual(self.con.execute('SELECT contact_users FROM cg_graph_part WHERE anchor_item_id=10 AND item_id=12').fetchone()[0],1)
        build_graph_bucket(self.con,self.con.execute('SELECT hash(20)%16').fetchone()[0])
        self.assertEqual(self.con.execute('SELECT count(*) FROM cg_graph_part WHERE anchor_item_id=20 AND item_id=21').fetchone()[0],0)

    def test_duplicates_future_and_per_user_cap(self):
        build_recent(self.con,0,cap=2)
        original = self.con.execute('SELECT * FROM cg_recent ORDER BY user_id,item_id').fetchall()
        self.con.execute("INSERT INTO history VALUES(1,10,'view',?),(1,15,'favorite',0),(9,21,'view',1)",[-HOUR_US])
        build_recent(self.con,0,cap=2)
        self.assertEqual(original,self.con.execute('SELECT * FROM cg_recent ORDER BY user_id,item_id').fetchall())
        self.assertLessEqual(self.con.execute('SELECT max(recent_rank) FROM cg_recent').fetchone()[0],2)


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.con = connect(threads=1)
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.con.execute('''
            CREATE TABLE catalog AS SELECT i::INTEGER AS item_id,1 AS microcat_id,1 AS region_id FROM range(140) t(i);
            INSERT INTO catalog VALUES(999,2,2);
            CREATE TABLE cg_requests AS SELECT * FROM (VALUES
                ('q',1,0,1,1,0,1),('empty',2,999,2,2,0,2)
            ) r(request_id,user_id,anchor_item_id,microcat_id,region_id,bucket,query_index);
            CREATE TABLE blocked_pairs AS SELECT 1 AS user_id,i::INTEGER AS item_id FROM range(1,3) t(i);
            CREATE TABLE cg_pop AS SELECT *,item_id+1 AS rank FROM catalog WHERE item_id<>999;
            CREATE TABLE graph_export AS SELECT 0 AS anchor_item_id,i::INTEGER AS item_id,
                1 AS co_users,1 AS co_views,0 AS co_favorites,0 AS favorite_users,0 AS contact_users,
                1.0 AS graph_score,81-i AS graph_rank FROM range(1,81) t(i);
            CREATE TABLE personal_export AS SELECT 1 AS query_index,i::INTEGER AS item_id,
                i AS recent_rank,-3::BIGINT AS last_time_us,true AS is_view,false AS is_favorite FROM range(1,21) t(i);
        ''')
        export(self.con,'graph_export',self.folder/'graph'/'part-00.parquet')
        export(self.con,'personal_export',self.folder/'personal'/'part-00.parquet')

    def tearDown(self):
        self.con.close()
        self.temp.cleanup()

    def test_all_quotas_match_reference_and_exported_metrics(self):
        prepare_chunk(self.con,self.folder,0,1,2,0)
        for config,(recent_count,graph_count) in CONFIGS.items():
            with self.subTest(config=config):
                select_candidates(self.con,config)
                self.assertFalse(any(check_chunk(self.con).values()))
                expected=[]
                for source,quota in [(list(range(1,21)),recent_count),(list(range(80,0,-1)),graph_count),(list(range(140)),100)]:
                    accepted=0
                    for item in source:
                        if item in (0,1,2) or item in expected:
                            continue
                        if accepted>=quota or len(expected)>=100:
                            break
                        expected.append(item)
                        accepted+=1
                actual=[row[0] for row in self.con.execute("SELECT item_id FROM cb_selected WHERE request_id='q' ORDER BY rank").fetchall()]
                self.assertEqual(actual,expected)
                self.assertEqual(len(actual),100)
                self.assertEqual(self.con.execute("SELECT count(*) FROM cb_selected WHERE request_id='empty'").fetchone()[0],0)
        metrics=finish_metrics(measure(self.con,{'q':{3,90}}),True)
        output=self.folder/'result'
        export(self.con,'cb_selected',output/'part-0000.parquet')
        targets=self.folder/'targets.parquet'
        self.con.execute(f"COPY (SELECT 'q' AS request_id,i AS item_id FROM (VALUES(3),(90)) t(i)) TO {sql_path(targets)} (FORMAT PARQUET)")
        checks=validate_output(self.con,output,targets,metrics)
        self.assertTrue(checks['matches_reference_metrics'])
        self.assertEqual(checks['coverage']['empty_predictions'],1)

    def test_unknown_config(self):
        with self.assertRaises(ValueError):
            select_candidates(self.con,'unknown')

    def test_selection_uses_recall_and_request_weights(self):
        development={name:{} for name in ('m72h','m48h')}
        for name,n in [('m72h',100),('m48h',1)]:
            for config in CONFIGS:
                recall=0.2 if config=='graph50_pop' and name=='m72h' else 0
                if config=='pop100' and name=='m48h':
                    recall=1
                development[name][config]={'metrics':{'requests':n,'recall_at_100_all':recall,'ndcg_at_10_all':1 if config=='pop100' else 0}}
        result=choose(development)
        self.assertEqual(result['config'],'graph50_pop')
        self.assertFalse(result['holdout_used_for_selection'])


if __name__=='__main__':
    unittest.main()
