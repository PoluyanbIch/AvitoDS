"""Integration checks on real folds: empty and target-derived oracle lists.

These are scorer tests, never model-quality estimates or submission predictions.
"""
import argparse
import json
from math import isclose
from pathlib import Path

from .evaluation import evaluate_csv
from .validation import DEFAULT_FOLDS, ROOT, feature_connection, sql_path, write_json


def write_summary(path: Path, manifests: dict, checks: dict) -> None:
    number = lambda value: f'{value:,}'.replace(',', ' ')
    lines = [
        '# Временная валидация: результаты этапа 2', '',
        'Срезы построены по полным данным. Модель ещё не обучалась; значения качества',
        'появятся на следующем этапе. [Правила и команды запуска](../docs/validation.md).', '',
        '| Срез | Запросов | Пользователей | Запросов с целями | Доля с целями | Положительных пар |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, manifest in manifests.items():
        p = manifest['populations']['full']
        lines.append(f"| {name} | {number(p['requests'])} | {number(p['users'])} | "
                     f"{number(p['positive_requests'])} | {p['positive_request_fraction']:.2%} | {number(p['target_pairs'])} |")
    lines.extend(['', 'Для быстрых экспериментов сохранены воспроизводимые выборки пользователей:', '',
                  '| Срез | Пользователей | Запросов | Запросов с целями |', '|---|---:|---:|---:|'])
    for name, manifest in manifests.items():
        p = manifest['populations']['sample']
        lines.append(f"| {name} | {number(p['users'])} | {number(p['requests'])} | {number(p['positive_requests'])} |")
    lines.extend([
        '', 'Запросы без будущего контакта сохранены в обоих наборах. NDCG@10 и Recall@100',
        'выводятся по всем запросам и отдельно по непустым целям. При соглашении',
        '«пустая цель даёт ноль» верхняя граница NDCG по всем запросам равна доле',
        'запросов с целями из таблицы, а не единице.', '',
        '## Что проверено', '',
        '- Каталог, запросы и прежние контакты используют время строго до cutoff.',
        '- Цели лежат в следующих 24 часах, уникальны и проходят все фильтры среза.',
        '- Выборка сохраняет все запросы выбранного пользователя, включая пустые цели.',
        '- На каждом небольшом наборе оценщик проверен пустым и искусственно идеальным CSV.',
        '  Пустой CSV-список для каждого запроса даёт ноль; идеальный список даёт NDCG 1',
        '  на непустых целях. Это проверки оценщика, не качество рекомендательной модели.', '',
        '## Ограничение каталога', '',
        'Каталог восстановлен по последним событиям до cutoff. Текущий каталог при',
        'построении срезов не используется, чтобы не переносить будущие метаданные',
        'в прошлое. Однако историческая активность объявлений неизвестна: закрытые',
        'объявления могут остаться, а активные без событий — отсутствовать.',
        'Поэтому локальная оценка не является точной копией скрытого теста.', '',
        'Полные параметры и статистика: [validation.json](validation.json).',
        'Проверки оценщика: [validation_checks.json](validation_checks.json).',
        'Данные срезов: `artifacts/validation/{m72h,m48h,m24h}/`.', '',
    ])
    if any(entry['status'] != 'passed' for entry in checks['folds'].values()):
        raise AssertionError('Cannot publish a successful summary of failed checks')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'artifacts' / 'validation')
    parser.add_argument('--folds', nargs='+', default=[f.name for f in DEFAULT_FOLDS])
    parser.add_argument('--report', type=Path, default=ROOT / 'reports' / 'validation_checks.json')
    parser.add_argument('--summary', type=Path, default=ROOT / 'reports' / 'validation.md')
    args = parser.parse_args()
    report = {'purpose': 'scorer_integration_checks_not_model_quality', 'folds': {}}
    manifests = {}
    for name in args.folds:
        folder = args.root / name
        manifests[name] = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        check_dir = folder / 'checks'
        check_dir.mkdir(parents=True, exist_ok=True)
        con = feature_connection(folder, sample=True)
        try:
            con.execute(f'CREATE VIEW targets AS SELECT * FROM read_parquet({sql_path(folder / "targets_sample.parquet")})')
            empty_path = check_dir / 'empty.csv'
            oracle_path = check_dir / 'oracle_from_targets.csv'
            con.execute(f"""COPY (SELECT request_id, '' AS item_ids FROM requests ORDER BY request_id)
                            TO {sql_path(empty_path)} (HEADER, DELIMITER ',')""")
            con.execute(f"""
                COPY (
                    WITH top_targets AS (
                        SELECT request_id, item_id FROM targets
                        QUALIFY row_number() OVER (PARTITION BY request_id ORDER BY item_id) <= 100
                    )
                    SELECT r.request_id,
                           coalesce(string_agg(CAST(t.item_id AS VARCHAR), ' ' ORDER BY t.item_id), '') AS item_ids
                    FROM requests r LEFT JOIN top_targets t USING (request_id)
                    GROUP BY r.request_id ORDER BY r.request_id
                ) TO {sql_path(oracle_path)} (HEADER, DELIMITER ',')
            """)
            query_count = con.execute('SELECT count(*) FROM requests').fetchone()[0]
            target_counts = [r[0] for r in con.execute('SELECT count(*) FROM targets GROUP BY request_id').fetchall()]
        finally:
            con.close()
        empty = evaluate_csv(folder, empty_path, sample=True)
        oracle = evaluate_csv(folder, oracle_path, sample=True)
        if empty['ndcg_at_10_all'] != 0 or empty['recall_at_100_all'] != 0:
            raise AssertionError(f'Empty ranking did not score zero: {name}')
        expected_ndcg_all = len(target_counts) / query_count
        expected_recall_all = sum(min(n, 100) / n for n in target_counts) / query_count
        if not isclose(oracle['ndcg_at_10_all'], expected_ndcg_all, abs_tol=1e-12):
            raise AssertionError(f'Oracle NDCG mismatch: {name}')
        if target_counts and not isclose(oracle['ndcg_at_10_nonempty'], 1.0, abs_tol=1e-12):
            raise AssertionError(f'Oracle nonempty NDCG is not one: {name}')
        if not isclose(oracle['recall_at_100_all'], expected_recall_all, abs_tol=1e-12):
            raise AssertionError(f'Oracle recall mismatch: {name}')
        report['folds'][name] = {'status': 'passed', 'empty': empty, 'oracle_from_targets': oracle}
        write_json(args.report, report)
        print(json.dumps({'fold': name, 'status': 'passed', 'sample_requests': query_count}), flush=True)
    write_summary(args.summary, manifests, report)


if __name__ == '__main__':
    main()
