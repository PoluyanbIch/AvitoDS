# Воспроизведение экспериментов

Для запуска предикта на сохранённой модели достаточно инструкции из README. Этот документ содержит команды для повторения экспериментов. Полный цикл занимает несколько часов на CPU.

Команды выполняются из корня проекта в активированном окружении Python 3.12. Исходные данные размещаются в public_dataset. Артефакты создаются в artifacts, результаты сравнения в reports. При повторном запуске используйте предусмотренные параметры resume.

## Контрольная версия V1

```powershell
python -m recsys.pipeline --resume
python -m recsys.up_snapshot
python -m recsys.up_prepare --resume
python -m recsys.up_baseline_report
```

Первая команда формирует историческую валидацию, кандидатов, модели ранжирования и ответы V1. Она записывает оба CSV в корень проекта, поэтому перед её запуском в репозитории с готовой V2 сохраните текущие ответы.

## Граф и персонализация

```powershell
python -m recsys.up_graph_run --fold m72h --resume
python -m recsys.up_graph_run --fold m48h --resume
python -m recsys.up_graph_run --fold m48h --full --variants G1 G5 --resume
python -m recsys.up_personal13 --fold m72h --resume
python -m recsys.up_personal13 --fold m48h --resume
python -m recsys.up_personal13 --fold m48h --full --variants P5F3 --resume
```

В полном эксперименте персональный граф рассчитывается для непустых групп после фиксации конфигурации. Статистики похожести берутся из всей предшествующей истории. В оценке сохраняется знаменатель всех запросов.

## ALS и объединение источников

```powershell
python -m recsys.up_als14 --fold m48h --factors 32 64 --personal-graph artifacts/v2/personal13/m48h/graphs/P5F3 --resume
python -m recsys.up_als14 --fold m48h --full --segment-fraction 0.4 --factors 64 --baseline artifacts/v2/personal13/m48h_full/retained/P5F3 --output artifacts/v2/als14/m48h_full --resume
python -m recsys.up_merge15 --fold m48h --als artifacts/v2/als14/m48h/als_f64.parquet
python -m recsys.up_merge15 --fold m48h --full --als artifacts/v2/als14/m48h_full/als_f64.parquet
```

## Ранжирование и контрольное сравнение

```powershell
python -m recsys.up_stage16 --prepare m48h m72h m96h m120h m144h
python -m recsys.up_stage16 --train
python -m recsys.up_stage17
python -m recsys.up_stage18
python -m recsys.up_stage19
python -m recsys.up_stage20
```

Параметры фиксируются до подготовки m24h. В итоговом сравнении используется сохранённая модель V1 на тех же запросах.

## Предикт

Для срочного воспроизведения основного ответа можно использовать обученную модель из models/v2.cbm:

```powershell
python -m recsys.up_urgent_main
```

Чтобы повторить обучение финальной модели с включением ещё одной зрелой даты и расчёт полного расширенного набора запросов, существует отдельный сценарий:

```powershell
python -m recsys.up_stage21
```

Этот сценарий требует сохранённых экспериментальных артефактов и значительно больше времени. Фактически сданная версия описана в [отчёте о выпуске](../reports/up_delivery_status.md).

## Проверки

```powershell
python -m unittest discover -s tests
```

Ограничения допустимости, покрытие и уникальность проверяются при формировании ответов. Контрольные суммы файлов и параметры модели фиксируются в отчётах. Исходные данные и кэши не входят в Git.
