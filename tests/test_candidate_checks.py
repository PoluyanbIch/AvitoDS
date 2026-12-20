from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import duckdb

from recsys import check_candidates
from recsys.validation import sql_path


class SubmissionCheckTest(unittest.TestCase):
    def test_request_path_and_main_request_without_candidates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "artifacts" / "candidates"
            folder = out / "submission" / "demo"
            folder.mkdir(parents=True)
            (root / "public_dataset").mkdir()
            con = duckdb.connect(":memory:")
            try:
                con.execute(f"COPY (SELECT * FROM (VALUES ('q1'),('q2')) t(request_id)) TO {sql_path(root / 'public_dataset' / 'requests.parquet')} (FORMAT PARQUET)")
                con.execute(f"COPY (SELECT * FROM (VALUES ('q1'),('q2')) t(request_id)) TO {sql_path(root / 'public_dataset' / 'requests_extra.parquet')} (FORMAT PARQUET)")
                con.execute(f"COPY (SELECT * FROM (VALUES ('q1'),('q2')) t(request_id)) TO {sql_path(out / 'submission' / 'requests.parquet')} (FORMAT PARQUET)")
                part = folder / "part-0000.parquet"
                con.execute(f"COPY (SELECT 'q1' AS request_id, 10 AS item_id, 1 AS rank) TO {sql_path(part)} (FORMAT PARQUET)")
            finally:
                con.close()

            manifest = {
                "status": "complete",
                "chunks": {"part-0000": {"artifact": {"bytes": part.stat().st_size}}},
                "result": {"metrics": {"requests": 2, "candidates": 1, "empty_predictions": 1}},
            }
            (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            con = duckdb.connect(":memory:")
            try:
                with patch.object(check_candidates, "OUT", out), patch.object(check_candidates, "ROOT", root):
                    result = check_candidates.check_submission(con, "demo")
            finally:
                con.close()

            self.assertEqual(result["main_requests"], 2)
            self.assertEqual(result["requests_missing_from_extra_file"], 0)
            self.assertEqual(result["empty_predictions"], 1)
            self.assertEqual(result["main_requests_without_candidates"], 1)


if __name__ == "__main__":
    unittest.main()
