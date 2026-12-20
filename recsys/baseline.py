"""Run stage 3: select popularity on development folds, holdout, and submissions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
from math import isclose
from pathlib import Path
import shutil
from time import perf_counter

import duckdb

from . import popularity
from .evaluation import evaluate_tables, load_predictions, validate_recommendations
from .metrics import ndcg_at_k, recall_at_k
from .validation import ROOT, connect, rows, sql_path, write_json

OUT = ROOT / "artifacts" / "baseline"
DATA = ROOT / "public_dataset"


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def fingerprint(path: Path) -> dict:
    info = path.stat()
    return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def view(con, name: str, path: Path) -> None:
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sql_path(path)})")


def bind_fold(con, name: str, sample: bool) -> tuple[Path, int, Path, dict]:
    folder = ROOT / "artifacts" / "validation" / name
    manifest = read_json(folder / "manifest.json")
    history = (folder / manifest["history_path"]).resolve()
    if manifest["status"] != "complete" or fingerprint(history) != manifest["source"]:
        raise ValueError(f"Incomplete or stale validation fold: {name}")
    for filename, info in manifest["files"].items():
        if (folder / filename).stat().st_size != info["bytes"]:
            raise ValueError(f"Changed fold artifact: {filename}")
    request_path = folder / ("requests_sample.parquet" if sample else "requests.parquet")
    target_path = folder / ("targets_sample.parquet" if sample else "targets.parquet")
    for relation, path in [("history", history), ("catalog", folder / "catalog.parquet"),
                           ("requests", request_path), ("blocked_pairs", folder / "blocked_pairs.parquet")]:
        view(con, relation, path)
    provenance = {str(p.relative_to(ROOT)): fingerprint(p) for p in
                  [history, folder / "manifest.json", folder / "catalog.parquet", request_path,
                   folder / "blocked_pairs.parquet", target_path]}
    return history, manifest["fold"]["cutoff_us"], target_path, provenance


def ensure_stats(con, name: str, history: Path, cutoff: int, resume: bool) -> dict:
    folder = OUT / "features" / name
    path = folder / "item_stats.parquet"
    meta = folder / "metadata.json"
    key = {"source": fingerprint(history), "cutoff_us": cutoff, "duckdb": duckdb.__version__,
           "feature_code_sha256": hashlib.sha256((inspect.getsource(popularity.build_item_stats)
               + repr(popularity.EVENTS) + repr(popularity.WINDOWS)).encode()).hexdigest()}
    if resume and path.exists() and meta.exists():
        stored = read_json(meta)
        if stored.get("key") == key and stored.get("artifact") == fingerprint(path):
            log(f"{name}: reuse item statistics")
            view(con, "item_stats", path)
            return stored
    log(f"{name}: aggregate past events into nine popularity scores")
    stats = popularity.build_item_stats(con, cutoff)
    popularity.export_item_stats(con, path)
    stored = {"key": key, "artifact": fingerprint(path), "statistics": stats}
    write_json(meta, stored)
    view(con, "item_stats", path)
    con.execute("DROP TABLE IF EXISTS b_user_item_events")
    con.execute("DROP TABLE IF EXISTS b_item_stats")
    con.execute("CHECKPOINT")
    log(f"{name}: statistics ready in {stats['seconds']:.1f}s")
    return stored


def predict_and_measure(con, pools: dict, blocked: dict, output: Path, targets: Path | None) -> dict:
    # Labels are loaded only after candidate scores and ranking are fixed. The
    # recommendation generator has no access to this dictionary or to targets.
    truth = defaultdict(set)
    if targets is not None:
        for request, item in con.execute(f"SELECT request_id,item_id FROM read_parquet({sql_path(targets)})").fetchall():
            truth[request].add(item)
    totals = {"ndcg_at_10": 0.0, "recall_at_10": 0.0, "recall_at_100": 0.0}
    count = positive = short = empty = total10 = total100 = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        for request, ranked in popularity.recommend(con, pools, blocked, k=100):
            top = ranked[:10]
            writer.writerow([request, " ".join(map(str, top))])
            count += 1
            total10 += len(top)
            total100 += len(ranked)
            short += len(top) < 10
            empty += not top
            relevant = truth.get(request)
            if relevant:
                positive += 1
                totals["ndcg_at_10"] += ndcg_at_k(top, relevant, k=10)
                totals["recall_at_10"] += recall_at_k(top, relevant, k=10)
                totals["recall_at_100"] += recall_at_k(ranked, relevant, k=100)
    if not count or positive != len(truth):
        raise ValueError("Empty requests or target requests missing from predictions")
    temporary.replace(output)
    result = {"requests": count, "short_predictions": short, "empty_predictions": empty,
              "mean_recommendations": total10 / count, "mean_candidates": total100 / count}
    if targets is not None:
        result.update(positive_requests=positive, empty_target_requests=count - positive)
        for metric, value in totals.items():
            result[metric + "_all"] = value / count
            result[metric + "_nonempty"] = value / positive if positive else None
    return result


def check_csv(con, path: Path, targets: Path | None, metrics: dict) -> dict:
    load_predictions(con, path, max_items=10)
    if targets is None:
        result = {"eligibility_checks": validate_recommendations(con)}
    else:
        view(con, "targets", targets)
        try:
            result = evaluate_tables(con)
            for suffix in ("all", "nonempty"):
                for actual, expected in [("ndcg_at_10", "ndcg_at_10"), ("recall_at_100", "recall_at_10")]:
                    a, b = result[actual + "_" + suffix], metrics[expected + "_" + suffix]
                    if a is None and b is None:
                        continue
                    if a is None or b is None or not isclose(a, b, rel_tol=1e-10, abs_tol=1e-12):
                        raise AssertionError(f"Independent metrics disagree: {actual}_{suffix}: {a} != {b}")
            result["matches_reference_metrics"] = True
            result["recall_note"] = "CSV contains top 10; SQL recall_at_100 here equals Recall@10. Actual Recall@100 is in metrics."
        finally:
            con.execute("DROP VIEW targets")
    result["coverage"] = rows(con, """
        SELECT count(*) AS requests, min(len(tokens)) AS min_items, max(len(tokens)) AS max_items,
               count(*) FILTER (WHERE len(tokens) < 10) AS short_predictions,
               count(*) FILTER (WHERE len(tokens) = 0) AS empty_predictions FROM prediction_requests
    """)[0]
    for key in ("requests", "short_predictions", "empty_predictions"):
        if key in metrics and result["coverage"][key] != metrics[key]:
            raise AssertionError(f"CSV coverage mismatch: {key}")
    for table in ("predictions", "prediction_requests", "per_request_metrics", "ideal_dcg"):
        con.execute(f"DROP TABLE IF EXISTS {table}")
    return result


def run_fold(con, name: str, sample: bool, variants: tuple[str, ...], resume: bool) -> dict:
    history, cutoff, target_path, provenance = bind_fold(con, name, sample)
    code = {p.name: sha256(p) for p in [Path(__file__), ROOT / "recsys" / "popularity.py",
                                      ROOT / "recsys" / "evaluation.py", ROOT / "recsys" / "metrics.py"]}
    key = {"inputs": provenance, "code": code, "sample": sample, "k": 100}
    folder = OUT / name
    completed = {}
    pending = []
    for variant in variants:
        meta, output = folder / f"{variant}.json", folder / f"{variant}.csv"
        if resume and meta.exists() and output.exists():
            saved = read_json(meta)
            if saved.get("key") == key and saved.get("csv_sha256") == sha256(output):
                completed[variant] = saved
                continue
        pending.append(variant)
    if not pending:
        log(f"{name}: reuse {len(completed)} checked evaluation(s)")
        return completed
    feature_info = ensure_stats(con, name, history, cutoff, resume)
    log(f"{name}: prepare segment rankings")
    ranking_info = popularity.prepare_ranking(con, k=100)
    blocked = popularity.user_blocks(con)
    for variant in pending:
        began = perf_counter()
        log(f"{name}: rank and evaluate {variant}")
        pools = popularity.build_pool(con, variant)
        output = folder / f"{variant}.csv"
        metrics = predict_and_measure(con, pools, blocked, output, target_path)
        del pools
        checks = check_csv(con, output, target_path, metrics)
        result = {"key": key, "variant": variant, "metrics": metrics, "validation": checks,
                  "features": feature_info, "ranking": ranking_info, "csv_sha256": sha256(output),
                  "seconds": round(perf_counter() - began, 3)}
        write_json(folder / f"{variant}.json", result)
        completed[variant] = result
        log(f"{name} {variant}: NDCG@10(all)={metrics['ndcg_at_10_all']:.8f}, Recall@100(nonempty)={metrics['recall_at_100_nonempty']:.6f}")
    return completed


def select_variant(development: dict) -> dict:
    scores = []
    for variant in popularity.VARIANTS:
        results = [fold[variant]["metrics"] for fold in development.values()]
        count = sum(r["requests"] for r in results)
        scores.append({"variant": variant, "requests": count,
                       "ndcg_at_10_all": sum(r["ndcg_at_10_all"] * r["requests"] for r in results) / count,
                       "recall_at_100_all": sum(r["recall_at_100_all"] * r["requests"] for r in results) / count})
    scores.sort(key=lambda r: (-r["ndcg_at_10_all"], -r["recall_at_100_all"], r["variant"]))
    return {"variant": scores[0]["variant"], "scores": scores, "development_folds": list(development),
            "rule": "Pooled macro NDCG@10 over all development sample requests; ties: pooled Recall@100, variant name.",
            "selected_at_utc": datetime.now(timezone.utc).isoformat(), "holdout_used_for_selection": False}


def bind_submission_requests(con, filename: str) -> None:
    view(con, "request_source", DATA / filename)
    con.execute("""
        CREATE OR REPLACE VIEW requests AS
        SELECT r.*, c.microcat_id, c.region_id, c.location_id
        FROM request_source r JOIN catalog c ON r.anchor_item_id = c.item_id
    """)
    invalid = con.execute("""
        SELECT (SELECT count(*) FROM request_source) - count(*) +
               count(*) FILTER (WHERE region_id IS NULL OR microcat_id IS NULL) +
               count(*) - count(DISTINCT request_id) FROM requests
    """).fetchone()[0]
    if invalid:
        raise ValueError("Missing/duplicate anchors, segments or requests")


def submissions(con, variant: str, resume: bool) -> dict:
    history = DATA / "history.parquet"
    view(con, "history", history)
    view(con, "catalog", DATA / "catalog.parquet")
    bind_submission_requests(con, "requests_extra.parquet")
    features = ensure_stats(con, "submission", history, 0, resume)
    log("submission: collect all prior user-item contacts")
    con.execute("""
        CREATE OR REPLACE TABLE b_submission_blocks AS
        SELECT user_id,item_id,min(event_time_offset_us) AS first_contact_offset_us
        FROM history WHERE event_type = 'first_text_message' AND event_time_offset_us < 0
        GROUP BY user_id,item_id
    """)
    con.execute("CREATE OR REPLACE VIEW blocked_pairs AS SELECT * FROM b_submission_blocks")
    ranking = popularity.prepare_ranking(con, k=100)
    pools = popularity.build_pool(con, variant)
    blocked = popularity.user_blocks(con)
    extra = OUT / "answer_extra.csv"
    log("submission: generate all extra requests")
    metrics = predict_and_measure(con, pools, blocked, extra, None)
    del pools, blocked
    log("submission: independently validate extra CSV")
    extra_checks = check_csv(con, extra, None, metrics)
    missing = con.execute(f"""
        SELECT count(*) FROM (SELECT * FROM read_parquet({sql_path(DATA / 'requests.parquet')})
        EXCEPT SELECT * FROM read_parquet({sql_path(DATA / 'requests_extra.parquet')}))
    """).fetchone()[0]
    if missing:
        raise ValueError("Main requests are not an exact subset of extra requests")
    bind_submission_requests(con, "requests.parquet")
    main = OUT / "answer.csv"
    con.execute(f"""
        COPY (SELECT p.request_id, coalesce(p.item_ids, '') AS item_ids
              FROM read_csv({sql_path(extra)}, header=true, all_varchar=true) p
              SEMI JOIN requests r USING (request_id) ORDER BY request_id)
        TO {sql_path(main)} (FORMAT CSV, HEADER true, DELIMITER ',')
    """)
    if main.stat().st_size > 5_000_000:
        raise ValueError(f"answer.csv exceeds 5 MB: {main.stat().st_size} bytes")
    main_checks = check_csv(con, main, None, {})
    # Publish local outputs only after both files pass all checks.
    files = {}
    for path, checks in [(main, main_checks), (extra, extra_checks)]:
        destination = ROOT / path.name
        temporary = destination.with_suffix(".csv.tmp")
        shutil.copyfile(path, temporary)
        temporary.replace(destination)
        files[path.name] = {"bytes": destination.stat().st_size, "sha256": sha256(destination), "checks": checks}
    return {"variant": variant, "cutoff_us": 0, "features": features, "ranking": ranking,
            "metrics": metrics, "main_is_subset_of_extra": True, "files": files,
            "catalog_assumption": "Provided catalog is the allowed active set; no explicit activity flag is available."}


def write_report(report: dict) -> None:
    write_json(ROOT / "reports" / "baseline.json", report)
    lines = ["# Этап 3: baseline по популярности", "",
             "Сравниваем девять заранее заданных вариантов на выборках m72h и m48h. "
             "Победителя выбираем по NDCG@10 на всех запросах двух выборок, с весом по числу запросов. "
             "Пустая цель даёт ноль. Полный m24h используется только для оценки выбранного варианта.", "",
             "| Вариант | m72h NDCG@10 | m48h NDCG@10 | Объединённый NDCG@10 |", "|---|---:|---:|---:|"]
    if "selection" in report:
        for score in report["selection"]["scores"]:
            v = score["variant"]
            a, b = [report["development"][fold][v]["metrics"]["ndcg_at_10_all"] for fold in ("m72h", "m48h")]
            lines.append(f"| {v} | {a:.8f} | {b:.8f} | {score['ndcg_at_10_all']:.8f} |")
        lines += ["", f"Выбран **{report['selection']['variant']}**. Выбор записан до запуска holdout."]
    if "holdout" in report:
        h = report["holdout"]["metrics"]
        lines += ["", "## Отложенный срез m24h", "",
                  f"Всего запросов: {h['requests']}; с непустой целью: {h['positive_requests']}.", "",
                  "| Метрика | Все запросы | Непустые цели |", "|---|---:|---:|"]
        for metric in ("ndcg_at_10", "recall_at_10", "recall_at_100"):
            lines.append(f"| {metric} | {h[metric + '_all']:.8f} | {h[metric + '_nonempty']:.8f} |")
        lines += ["", "Recall@100 посчитан по полным ста кандидатам после фильтров. "
                  "CSV содержит только первые десять. NDCG@10 и Recall@10 независимо сверены с SQL-оценщиком."]
    if "submission" in report:
        lines += ["", "## Файлы ответа", ""]
        for filename, info in report["submission"]["files"].items():
            coverage = info["checks"]["coverage"]
            lines.append(f"- `{filename}`: {coverage['requests']} запросов, {info['bytes']} байт; "
                         f"короче десяти: {coverage['short_predictions']}, пустых: {coverage['empty_predictions']}.")
        lines += ["", "Основной ответ — точное подмножество расширенного. Проверены покрытие запросов, "
                  "уникальность, каталог, микрокатегория, регион, исключение опорного объявления и прошлых контактов. "
                  "Нарушений нет. Файлы созданы локально, отправки на Stepik/GitHub не было."]
    lines += ["", "## Ограничения", "", "Признака активности в данных нет: для сабмита допустимым считаем предоставленный каталог. "
              "Для исторической валидации каталог восстановлен из прошлых событий и не гарантирует активность на дату среза. "
              "Это baseline по популярности внутри сегмента, без сходства объявлений и персонального ранжирования. "
              "Локальные метрики не являются оценкой скрытого теста.", ""]
    (ROOT / "reports" / "baseline.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse unchanged statistics and checked fold outputs")
    parser.add_argument("--submission-only", action="store_true", help="Finish submissions using an already selected and evaluated variant")
    parser.add_argument("--memory-limit", default="1500MB")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect(OUT / "work.duckdb", memory_limit=args.memory_limit, threads=1)
    began = perf_counter()
    report = {"status": "running", "development": {}, "duckdb": duckdb.__version__}
    try:
        if args.submission_only:
            report = read_json(ROOT / "reports" / "baseline.json")
            selected = read_json(OUT / "selection.json")
            if selected != report.get("selection") or report.get("holdout", {}).get("variant") != selected["variant"]:
                raise ValueError("A saved selection and completed holdout evaluation are required")
            # Ranking execution may have been optimized, but the model selection
            # and its original code fingerprints stay intact in the report.
            for fold in [*report["development"].values(), {"selected": report["holdout"]}]:
                for result in fold.values():
                    for filename, original in result["key"]["inputs"].items():
                        if fingerprint(ROOT / filename) != original:
                            raise ValueError(f"Changed evaluation input: {filename}")
            log(f"Continue submission only with saved variant {selected['variant']}")
            report["submission"] = submissions(con, selected["variant"], args.resume)
            report["submission_code_sha256"] = {p.name: sha256(p) for p in
                [Path(__file__), ROOT / "recsys" / "popularity.py", ROOT / "recsys" / "evaluation.py"]}
            report.update(status="complete", completion_run_seconds=round(perf_counter() - began, 3),
                          completed_at_utc=datetime.now(timezone.utc).isoformat())
            write_report(report)
            log("Stage 3 complete: answer.csv, answer_extra.csv, reports/baseline.md")
            return
        for name in ("m72h", "m48h"):
            report["development"][name] = run_fold(con, name, True, popularity.VARIANTS, args.resume)
            write_report(report)
        selection = select_variant(report["development"])
        # Preserve the original timestamp when resuming an identical selection.
        selection_path = OUT / "selection.json"
        if args.resume and selection_path.exists():
            old = read_json(selection_path)
            if old["scores"] == selection["scores"] and old["variant"] == selection["variant"]:
                selection = old
        write_json(selection_path, selection)
        report["selection"] = selection
        write_report(report)
        variant = selection["variant"]
        log(f"Selected {variant}; now evaluate full holdout without tuning")
        report["holdout"] = run_fold(con, "m24h", False, (variant,), args.resume)[variant]
        write_report(report)
        report["submission"] = submissions(con, variant, args.resume)
        report.update(status="complete", elapsed_seconds=round(perf_counter() - began, 3),
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_report(report)
        log("Stage 3 complete: answer.csv, answer_extra.csv, reports/baseline.md")
    finally:
        con.close()


if __name__ == "__main__":
    main()
