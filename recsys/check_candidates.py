"""Read-only readiness checks for exported stage 4 candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from .validation import ROOT, sql_path, write_json

OUT = ROOT / "artifacts" / "candidates"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_files(folder: Path, label: str) -> tuple[dict, list[Path]]:
    manifest = read_json(folder / "manifest.json")
    if manifest.get("status") != "complete":
        raise ValueError(f"Incomplete candidate manifest: {label}")
    expected = manifest["chunks"]
    actual = sorted(folder.glob("part-*.parquet"))
    if {p.name for p in actual} != {name + ".parquet" for name in expected}:
        raise AssertionError(f"{label}: parquet filenames differ from manifest")
    for path in actual:
        if path.stat().st_size != expected[path.stem]["artifact"]["bytes"]:
            raise AssertionError(f"{label}: size mismatch for {path.name}")
    return manifest, actual


def check_fold(con, name: str, config: str) -> dict:
    folder = OUT / name / config
    manifest, actual = check_files(folder, name)
    requests = "requests_sample.parquet" if name in ("m72h", "m48h") else "requests.parquet"
    targets = "targets_sample.parquet" if name in ("m72h", "m48h") else "targets.parquet"
    base = ROOT / "artifacts" / "validation" / name
    con.execute(f"CREATE OR REPLACE VIEW req AS SELECT * FROM read_parquet({sql_path(base / requests)})")
    con.execute(f"CREATE OR REPLACE VIEW truth AS SELECT * FROM read_parquet({sql_path(base / targets)})")
    con.execute(f"CREATE OR REPLACE VIEW cand AS SELECT * FROM read_parquet({sql_path(folder / 'part-*.parquet')})")
    counts = con.execute("""SELECT (SELECT count(*) FROM req), (SELECT count(*) FROM cand),
        (SELECT count(DISTINCT request_id) FROM cand)""").fetchone()
    metrics = manifest["result"]["metrics"]
    if counts[0] != metrics["requests"] or counts[1] != metrics["candidates"] or counts[2] > counts[0]:
        raise AssertionError(f"{name}: requests/candidate totals mismatch: {counts}")
    hits = con.execute("""WITH h AS (
        SELECT c.request_id,c.item_id,c.retrieval_source FROM cand c INNER JOIN truth t USING(request_id,item_id)
        WHERE c.rank<=100
    ) SELECT count(*),count(DISTINCT request_id),
        count(*) FILTER(WHERE retrieval_source=0),count(*) FILTER(WHERE retrieval_source=1),
        count(*) FILTER(WHERE retrieval_source=2)
        FROM h""").fetchone()
    eligible = con.execute("""WITH per_request AS (
        SELECT request_id,count(*) AS n,count(label) AS positives
        FROM (SELECT c.request_id,c.item_id,t.item_id AS label
              FROM cand c LEFT JOIN truth t USING(request_id,item_id)) x
        GROUP BY request_id
    ) SELECT count(*) FILTER(WHERE positives>0 AND n>positives),
        count(*) FILTER(WHERE positives>0),count(*) FILTER(WHERE n>positives)
        FROM per_request""").fetchone()
    return {"status":"complete","part_files":len(actual),"requests":counts[0],"candidates":counts[1],
        "positive_pairs_top100":hits[0],"requests_with_hit":hits[1],
        "hit_pairs_by_retrieval_source":{"recent":hits[2],"graph":hits[3],"popularity":hits[4]},
        "rankable_requests":{"both_positive_and_negative":eligible[0],"with_positive":eligible[1],"with_negative":eligible[2]}}


def check_submission(con, config: str) -> dict:
    folder = OUT / "submission" / config
    manifest, actual = check_files(folder, "submission")
    data = ROOT / "public_dataset"
    requests_file = folder.parent / "requests.parquet"
    con.execute(f"CREATE OR REPLACE VIEW all_req AS SELECT * FROM read_parquet({sql_path(requests_file)})")
    con.execute(f"CREATE OR REPLACE VIEW main_req AS SELECT request_id FROM read_parquet({sql_path(data / 'requests.parquet')})")
    con.execute(f"CREATE OR REPLACE VIEW extra_req AS SELECT request_id FROM read_parquet({sql_path(data / 'requests_extra.parquet')})")
    con.execute(f"CREATE OR REPLACE VIEW cand AS SELECT * FROM read_parquet({sql_path(folder / 'part-*.parquet')})")
    row = con.execute("""WITH cand_counts AS (
        SELECT request_id,count(*) AS n FROM cand GROUP BY request_id
    ) SELECT (SELECT count(*) FROM main_req),
      (SELECT count(*) FROM extra_req),
      (SELECT count(*) FROM cand),
      (SELECT count(DISTINCT request_id) FROM cand),
      (SELECT count(*) FROM main_req r WHERE NOT EXISTS (SELECT 1 FROM all_req a WHERE a.request_id=r.request_id)),
      (SELECT count(*) FROM extra_req r WHERE NOT EXISTS (SELECT 1 FROM all_req a WHERE a.request_id=r.request_id)),
      (SELECT count(*) FROM all_req a WHERE NOT EXISTS (SELECT 1 FROM extra_req e WHERE e.request_id=a.request_id)),
      (SELECT count(*) FROM cand c WHERE NOT EXISTS (SELECT 1 FROM all_req a WHERE a.request_id=c.request_id)),
      (SELECT count(*) FROM all_req a LEFT JOIN cand_counts c USING(request_id) WHERE coalesce(c.n,0)=0),
      (SELECT count(*) FROM main_req r LEFT JOIN cand_counts c USING(request_id) WHERE coalesce(c.n,0)=0)""").fetchone()
    metrics = manifest["result"]["metrics"]
    if row[1] != metrics["requests"] or row[2] != metrics["candidates"] or row[4] or row[5] or row[6] or row[7] or row[8] != metrics["empty_predictions"]:
        raise AssertionError(f"submission request coverage/count mismatch: {row}")
    return {"status":"complete","part_files":len(actual),"main_requests":row[0],"extra_requests":row[1],
        "candidates":row[2],"requests_with_candidates":row[3],"main_requests_without_candidates":row[9],
        "requests_missing_from_extra_file":row[5],"extra_file_ids_missing_from_requests_file":row[6],
        "unknown_candidate_requests":row[7],"empty_predictions":row[8]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=["m72h", "m48h", "m24h", "submission"],
                        default=["m72h", "m48h", "m24h", "submission"])
    args = parser.parse_args()
    config = read_json(OUT / "selection.json")["config"]
    con = duckdb.connect(":memory:")
    con.execute("SET threads=1")
    con.execute("SET memory_limit='600MB'")
    result = {"config":config,"folds":{}}
    try:
        for name in args.folds:
            result["folds"][name] = check_submission(con, config) if name == "submission" else check_fold(con, name, config)
    finally:
        con.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if set(args.folds) == {"m72h", "m48h", "m24h", "submission"} and len(args.folds) == 4:
        write_json(ROOT / "reports" / "candidate_checks.json", result)


if __name__ == "__main__":
    main()
