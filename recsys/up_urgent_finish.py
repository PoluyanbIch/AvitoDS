"""Verify an extra response using V1 as fallback outside the main requests."""
import json
import csv
import re
import shutil

from .baseline import bind_submission_requests,check_csv,sha256,view
from .validation import ROOT,connect,sql_path,write_json

ART=ROOT/"artifacts"
OUT=ART/"v2"/"urgent_main"


def main():
    result=json.loads((OUT/"result.json").read_text(encoding="utf-8"))
    main_path=OUT/"answer.csv"
    v1_extra=ART/"v2"/"v1"/"answer_extra.csv"
    manifest=json.loads((ART/"v2"/"v1"/"manifest.json").read_text(encoding="utf-8"))
    if sha256(v1_extra)!=manifest["files"]["answer_extra.csv"]["sha256"]:
        raise ValueError("V1 extra snapshot changed")
    if sha256(ROOT/"answer.csv")!=result["answer_sha256"]:
        raise ValueError("Main published answer changed")
    con=connect(OUT/"extra_check.duckdb",memory_limit="2500MB",threads=1)
    try:
        view(con,"catalog",ROOT/"public_dataset"/"catalog.parquet")
        view(con,"history",ROOT/"public_dataset"/"history.parquet")
        bind_submission_requests(con,"requests_extra.parquet")
        con.execute("""CREATE OR REPLACE VIEW blocked_pairs AS SELECT user_id,item_id,
            min(event_time_offset_us) first_contact_offset_us FROM history
            WHERE event_type='first_text_message' AND event_time_offset_us<0 GROUP BY user_id,item_id""")
        extra=OUT/"answer_extra.csv"
        temporary=extra.with_suffix(".tmp.csv")
        with main_path.open(encoding="utf-8",newline="") as stream:
            main_items={r["request_id"]:r["item_ids"] for r in csv.DictReader(stream)}
        with v1_extra.open(encoding="utf-8",newline="") as old, temporary.open("w",encoding="utf-8",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(["request_id","item_ids"])
            for row in csv.DictReader(old):
                writer.writerow([row["request_id"],main_items.get(row["request_id"],row["item_ids"])])
        temporary.replace(extra)
        checks=check_csv(con,extra,None,{"requests":539098})
        mismatch=con.execute(f"""SELECT count(*) FROM (
            SELECT request_id,coalesce(item_ids,'') FROM read_csv({sql_path(main_path)},header=true,all_varchar=true)
            EXCEPT SELECT request_id,coalesce(item_ids,'') FROM read_csv({sql_path(extra)},header=true,all_varchar=true))""").fetchone()[0]
        if mismatch:
            raise ValueError("Main is not an exact subset of extra")
        target=ROOT/"answer_extra.csv"
        backup=OUT/"previous_answer_extra.csv"
        if target.exists() and not backup.exists():
            shutil.copyfile(target,backup)
        temporary=target.with_suffix(".csv.tmp")
        shutil.copyfile(extra,temporary)
        temporary.replace(target)
    finally:
        con.close()
    result["extra_status"]="V2 for main requests; validated V1 fallback for other extra requests"
    result["extra_sha256"]=sha256(extra)
    result["extra_bytes"]=extra.stat().st_size
    result["extra_checks"]=checks
    result["main_is_subset_of_extra"]=True
    write_json(OUT/"result.json",result)
    report=ROOT/"reports"/"up_delivery_status.md"
    report.write_text(report.read_text(encoding="utf-8").split("\n\nПодготовка основного ответа")[0]+
        f"\n\n## Файлы для сдачи\n\nОсновной ответ полностью сформирован проверенной V2, обученной на пяти предыдущих датах. "
        f"Размер answer.csv — {result['answer_bytes']} байт, SHA-256 {result['answer_sha256']}. "
        "Из-за срока сдачи дополнительный файл использует V2 для основных запросов и проверенную V1 для остальных. "
        f"Размер answer_extra.csv — {result['extra_bytes']} байт, SHA-256 {result['extra_sha256']}. "
        "Оба файла прошли проверки ограничений и покрытия, основной ответ является точным подмножеством расширенного. "
        "Повторное обучение на шестой дате и полный расчёт V2 остаются незавершёнными.\n",encoding="utf-8")
    readme=ROOT/"README.md"
    content=readme.read_text(encoding="utf-8")
    note="Основной ответ полностью сформирован принятой V2. В расширенном файле для остальных запросов использована проверенная V1 как резервный вариант из-за срока сдачи. Оба файла проверены, основной ответ входит в расширенный."
    if note not in content:
        content=content.replace("\n## Как запустить\n","\n"+note+"\n\n## Как запустить\n",1)
        readme.write_text(content,encoding="utf-8")
    prod=ROOT/"docs"/"production.md"
    content=prod.read_text(encoding="utf-8").split("\n\n## Дополнительная архитектура V2")[0]
    prod.write_text(content+"\n\n## Дополнительная архитектура V2\n\n"
        "V2 рассчитывает 7-дневный граф по всем прошлым взаимодействиям и до 50 соседей для каждого исходного объявления. "
        "Онлайн берутся anchor, четыре последних просмотра и три избранных объявления в сегменте. "
        "ALS64 обучается на 14-дневной истории крупных сегментов, покрывающих около 40% запросов. "
        "Кандидаты объединяются по взвешенным обратным рангам в пул до 200 объявлений и ранжируются CatBoost QuerySoftMax "
        "с 500 деревьями. Перед ответом применяются актуальные фильтры активности, сегмента и прошлых контактов. "
        "При отсутствии персонального графа или ALS используются оставшиеся источники. "
        "Ежедневные расчёты и версии модели фиксируются по общему cutoff, задержки p50/p95/p99 и охват источников мониторятся. "
        "Онлайн-задержки требуют замера. В файле для расширенного набора запросов V1 применена как резервная система для запросов, "
        "не обработанных V2 к сроку сдачи.\n",encoding="utf-8")
    plan=ROOT/"PLAN_UP.md"
    text=plan.read_text(encoding="utf-8")
    match=re.search(r"^### Этап 21\. .*?(?=^### Этап 22\.)",text,re.M|re.S)
    block=match.group()
    for label in ("Сформировать","Проверить допустимость","Сохранить резервные","Зафиксировать параметры"):
        block=block.replace("- [ ] "+label,"- [x] "+label)
    block=block.rstrip()+"\n\nСрочная сдача: основной ответ V2 готов, расширенный использует V1 для остальных запросов. Повторное финальное обучение и полный расчёт V2 отложены. [Отчёт](reports/up_delivery_status.md).\n\n"
    text=text[:match.start()]+block+text[match.end():]
    plan.write_text(text,encoding="utf-8")
    print("Both deadline submission files verified",flush=True)


if __name__=="__main__":
    main()
