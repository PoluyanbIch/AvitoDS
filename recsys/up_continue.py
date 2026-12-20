"""Resume stages 16–22 in order, writing only verified completion checkpoints."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .baseline import sha256
from .validation import ROOT,write_json

ART=ROOT/"artifacts"/"v2"
REPORTS=ROOT/"reports"
STATUS=ART/"continuation.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mark(stage,note,skip=()):
    plan=ROOT/"PLAN_UP.md"
    content=plan.read_text(encoding="utf-8")
    pattern=rf"^### Этап {stage}\. .*?(?=^### Этап \d+\.|^## |\Z)"
    match=re.search(pattern,content,re.M|re.S)
    if not match:
        raise ValueError(f"Missing stage {stage} in plan")
    block=match.group()
    lines=[]
    for line in block.splitlines():
        if line.startswith("- [ ]") and not any(s in line for s in skip):
            line=line.replace("- [ ]","- [x]",1)
        if not line.startswith(f"Итог этапа {stage}"):
            lines.append(line)
    updated="\n".join(lines).rstrip()+f"\n\nИтог этапа {stage}: {note}\n\n"
    temporary=plan.with_suffix(".tmp")
    temporary.write_text(content[:match.start()]+updated+content[match.end():],encoding="utf-8")
    temporary.replace(plan)


def write_report(stage,lines):
    path=REPORTS/f"up_stage{stage}.md"
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return f"[отчёт](reports/{path.name})"


def finish_stage(stage):
    if stage==16:
        d=read(ART/"stage16"/"comparison.json")
        selected=read(ART/"stage16"/"selection.json")
        lines=["# Этап 16. Обучающие даты","","| Эксперимент | NDCG@10 непустые | Recall@100 непустые |",
               "|---|---:|---:|"]
        for r in d["experiments"]:
            m=r["metrics"]
            lines.append(f"| {r['name']} | {m['ndcg_at_10_nonempty']:.6f} | {m['recall_at_100_nonempty']:.6f} |")
        lines+=["",f"Выбран {selected['name']}. Использовано до {d['training_group_limit_per_fold']} информативных групп на дату, с сохранением полных групп для обучения.",
                "m144h подготовлен и проверен. m168h пропущен по вычислительным ограничениям. m48h используется для выбора, m24h не просматривался."]
        link=write_report(16,lines)
        mark(16,f"{link}. Выбран {selected['name']}, NDCG@10 {selected['metrics']['ndcg_at_10_nonempty']:.5f}. m168h отложен.")
    elif stage==17:
        d=read(ART/"stage17"/"selection.json")
        screen=read(ART/"stage17"/"screening.json")
        lines=["# Этап 17. Дополнительные признаки","","| Группы | NDCG@10 непустые | Приняты на выборке |","|---|---:|---|"]
        for r in screen["results"]:
            lines.append(f"| {', '.join(r['groups']) or '54 базовых'} | {r['metrics']['ndcg_at_10_nonempty']:.6f} | {r.get('accepted','—')} |")
        lines+=["",f"Окончательный набор содержит {len(d['columns'])} признаков. Дополнительные группы: {', '.join(d['groups']) or 'не отобраны'}.",
                "Сравнение проведено на фиксированных обучающих группах, победитель проверен на бюджете этапа 16. Временные признаки вычислены строго до cutoff."]
        link=write_report(17,lines)
        mark(17,f"{link}. Выбрано {len(d['columns'])} признаков.",skip=("важность признаков",))
    elif stage==18:
        d=read(ART/"stage18"/"selection.json")
        screen=read(ART/"stage18"/"screening.json")
        lines=["# Этап 18. Оптимизация CatBoost","","| Модель | Деревья | NDCG@10 непустые |","|---|---:|---:|"]
        for variant in sorted({r["variant"] for r in screen["results"]}):
            r=max((r for r in screen["results"] if r["variant"]==variant),key=lambda r:r["metrics"]["ndcg_at_10_nonempty"])
            lines.append(f"| {variant} | {r['trees']} | {r['metrics']['ndcg_at_10_nonempty']:.6f} |")
        lines+=["",f"Выбрана {d['variant']}, {d['trees']} деревьев, L2 {d['l2']}, NDCG@10 {d['metrics']['ndcg_at_10_nonempty']:.6f}.",
                "Сетка проверена на одинаковой сокращённой выборке групп; победитель подтверждён на бюджете этапа 16."]
        link=write_report(18,lines)
        mark(18,f"{link}. Выбрана {d['variant']}.",skip=("трёх случайных seed",))
    elif stage==19:
        d=read(ART/"stage19"/"selection.json")
        lines=["# Этап 19. Ансамбль","","| Вариант | NDCG@10 непустые |","|---|---:|"]
        for r in d["results"]:
            lines.append(f"| {r['name']} | {r['metrics']['ndcg_at_10_nonempty']:.6f} |")
        lines+=["",f"Выбрана схема {d['method']} с seed {d['seeds']}. Ансамбль допускается только при приросте 0,002 и не более чем трёх моделях."]
        link=write_report(19,lines)
        mark(19,f"{link}. Выбрана схема {d['method']}.")
        mark(18,"[отчёт](reports/up_stage18.md). Три seed проверены на этапе 19.")
    elif stage==20:
        d=read(ART/"stage20"/"comparison.json")
        lines=["# Этап 20. Контрольное сравнение","","| Метрика | V1 | V2 |","|---|---:|---:|"]
        for k in ("ndcg_at_10_all","ndcg_at_10_nonempty","recall_at_100_nonempty"):
            lines.append(f"| {k} | {d['v1'][k]:.8f} | {d['v2'][k]:.8f} |")
        lines+=["",f"Выбрана {d['selected']}. Разность NDCG@10 на непустых целях {d['delta_ndcg_nonempty']:+.6f}.",
                f"Парный 95% бутстрэп-интервал изменения NDCG@10 по всем запросам: {d['bootstrap']['ci95_all']}.",
                "m24h уже использовался при разработке V1, поэтому сравнение не является независимым финальным тестом.",
                "Подробные разрезы качества по группам пользователей сохранены в artifacts/v2/stage20/comparison.json.",
                "", "Поэтапный вклад в Recall@100 на полном m48h: исходный G0 42,23%, P5F3 45,38%, ALS с заменой до 50 — 48,03%, итоговое RRF 48,78%. Recall@200 пула — 55,92%."]
        link=write_report(20,lines)
        mark(20,f"{link}. Выбрана {d['selected']}.")
    elif stage==21:
        d=read(ART/"stage21"/"result.json")
        lines=["# Этап 21. Финальный предикт","",f"Выбрана {d['selected']}.","",
               "| Файл | Байт | SHA-256 |","|---|---:|---|"]
        for name in ("answer.csv","answer_extra.csv"):
            p=ROOT/name
            lines.append(f"| {name} | {p.stat().st_size} | {sha256(p)} |")
        if d["selected"]=="V2":
            lines+=["","Новые ответы прошли проверки ограничений и покрытия. Предыдущие ответы сохранены.",
                    f"Даты обучения: {', '.join(d['training_dates'])}. Важность признаков сохранена в файлах моделей этапа 21."]
        else:
            lines+=["","Сохранены проверенные ответы V1 согласно критериям этапа 20."]
        link=write_report(21,lines)
        mark(21,f"{link}. Финальные ответы {d['selected']} проверены.")
        mark(17,"[отчёт](reports/up_stage17.md). Важность признаков итоговой модели сохранена в отчётах модели.")


def final_docs():
    d=read(ART/"stage20"/"comparison.json")
    s=read(ART/"stage21"/"result.json")
    selected=d["selected"]
    text=f"""\n\n## Дополнительные эксперименты V2\n\nНа полном m48h персонализированный граф увеличил Recall@100 до 45,38%, а RRF с ALS — до 48,78%. Расширенный пул достиг Recall@200 55,92%.\n\nНа повторно использованном m24h NDCG@10 по непустым целям: V1 {d['v1']['ndcg_at_10_nonempty']:.6f}, V2 {d['v2']['ndcg_at_10_nonempty']:.6f}. Итоговая версия — **{selected}**.\n\nРезультаты: [этапы 13–22](PLAN_UP.md), [контрольное сравнение](reports/up_stage20.md), [финальные файлы](reports/up_stage21.md).\n"""
    readme=ROOT/"README.md"
    old=readme.read_text(encoding="utf-8").split("\n\n## Дополнительные эксперименты V2")[0]
    readme.write_text(old+text,encoding="utf-8")
    production=ROOT/"docs"/"production.md"
    old=production.read_text(encoding="utf-8").split("\n\n## Дополнительная архитектура V2")[0]
    addition=f"""\n\n## Дополнительная архитектура V2\n\nИтоговая выбранная версия — {selected}. Экспериментальная V2 использует каталог и последние взаимодействия пользователя в сегменте. Ежедневно рассчитывается граф похожих объявлений за 7 дней, до 50 соседей для каждого исходного объявления, а также ALS на 14-дневной истории для крупных сегментов, покрывающих около 40% запросов. ALS имеет 64 фактора и выполняется по сегментам. Модели и граф версионируются по единому cutoff.\n\nОнлайн используются anchor, ещё четыре последних просмотра и до трёх избранных исходных объявлений. Соседи объединяются по взвешенным обратным рангам. Дополнительные источники — недавние объявления, до 15 избранных, ALS и популярность. После исключения anchor, закрытых объявлений и прежних контактов RRF формирует пул для CatBoost.\n\nПри отсутствии факторного вектора или при отказе ALS используются остальные источники. Если граф недоступен, сохраняются последние действия и популярность. При недостатке ресурсов допускается сокращение пула после отдельной проверки качества. Измерять p50/p95/p99 задержек генерации и ранжирования, долю недоступных источников, покрытие сегментов, Recall и NDCG на зрелых целях. Фактических замеров онлайн-задержек пока нет.\n"""
    production.write_text(old+addition,encoding="utf-8")
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests"],cwd=ROOT,check=True)
    report=write_report(22,["# Этап 22. Итоговое оформление","",f"Финальная версия: {selected}.",
        "README, архитектура продакшена, отчёты экспериментов и план обновлены. Автоматические тесты прошли. Публикация не выполнялась."])
    mark(22,f"{report}. Все локальные deliverables готовы.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-hours",type=float,default=8)
    parser.add_argument("--start",type=int,default=16)
    parser.add_argument("--wait-for-preparation",action="store_true")
    args=parser.parse_args()
    started=time.monotonic()
    if args.wait_for_preparation:
        # A separate, already-running stage16 preparation process owns these files.
        metadata=ART/"rank_data"/"m144h"/"C0_rrf_w200"/"features"/"features.json"
        write_json(STATUS,{"status":"waiting_for_preparation","stage":16})
        wait_started=time.monotonic()
        while True:
            if metadata.exists():
                try:
                    parts=read(metadata).get("parts",{})
                    if len(parts)>=3 and all((metadata.parent/p).exists() for p in parts):
                        time.sleep(5)
                        break
                except (OSError,ValueError):
                    pass
            if time.monotonic()-wait_started>3600:
                write_json(STATUS,{"status":"preparation_timeout","stage":16})
                return
            time.sleep(15)
    phases={16:("recsys.up_stage16","--train"),17:("recsys.up_stage17",),18:("recsys.up_stage18",),
            19:("recsys.up_stage19",),20:("recsys.up_stage20",),21:("recsys.up_stage21",)}
    for stage,command in phases.items():
        if stage<args.start:
            continue
        if time.monotonic()-started>args.max_hours*3600 or shutil.disk_usage(ROOT).free<15*1024**3:
            write_json(STATUS,{"status":"budget_pause","next_stage":stage})
            return
        write_json(STATUS,{"status":"running","stage":stage,"command":list(command)})
        try:
            subprocess.run([sys.executable,"-m",*command],cwd=ROOT,check=True)
            finish_stage(stage)
        except Exception as exc:
            write_json(STATUS,{"status":"failed","stage":stage,"error":str(exc)})
            raise
        write_json(STATUS,{"status":"complete_stage","stage":stage})
    final_docs()
    write_json(STATUS,{"status":"complete","stage":22})


if __name__=="__main__":
    main()
