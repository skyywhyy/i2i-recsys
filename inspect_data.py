"""Profile the raw data without using future labels to create features."""

import json

from data import REPORT, connect


def profile():
    report = {}
    with connect() as db:
        for name in ("catalog", "requests", "history"):
            cols = db.table(name).columns
            q = ", ".join(f"count(*)-count({c})" for c in cols)
            n, *counts = db.execute(f"select count(*), {q} from {name}").fetchone()
            report[name] = {"rows": n, "nulls": dict(zip(cols, counts))}
        report["events"] = db.execute("""
            select event_type, count(*), min(event_time_offset_us), max(event_time_offset_us)
            from history group by 1 order by 1
        """).fetchall()
        report["anchors"] = db.execute("""
            select count(*), count(distinct request_id), count(distinct user_id),
                   count(*) filter(where region_id is null),
                   min(anchor_view_offset_us), max(anchor_view_offset_us)
            from requests left join catalog on item_id=anchor_item_id
        """).fetchone()
        report["catalog_group_size"] = db.execute("""
            with g as (select microcat_id,region_id,count(*) n from catalog
                       where region_id is not null group by 1,2)
            select count(*),quantile_disc(n,[0.25,0.5,0.75,0.95,0.99]),max(n)
            from requests join catalog on item_id=anchor_item_id join g using(microcat_id,region_id)
        """).fetchone()
    (REPORT / "inputs.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    profile()
