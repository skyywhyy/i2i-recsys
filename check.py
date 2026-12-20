"""Audit the submission against raw files, independent of feature extraction and ranking."""

import csv
import json
import re
from pathlib import Path

from data import REPORT, connect


def read_answer(path):
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, strict=True)
        if next(rows) != ["request_id", "item_ids"]:
            raise ValueError(f"{path}: wrong header")
        for req, raw in rows:
            if req in result or (raw and not re.fullmatch(r"-?\d+( -?\d+){0,9}", raw)):
                raise ValueError(f"{path}: duplicate request or malformed list at {req}")
            ids = [int(i) for i in raw.split()]
            if len(set(ids)) != len(ids):
                raise ValueError(f"{path}: repeated item at {req}")
            result[req] = raw
    return result


def require_zero(db, name, query):
    bad = db.execute(query).fetchone()[0]
    if bad:
        raise ValueError(f"{name}: {bad} violations")


def audit():
    path = Path("answer.csv")
    if path.stat().st_size > 5_000_000:
        raise ValueError("Stepik file exceeds 5 MB")
    rows = read_answer(path)
    with connect() as db:
        requests = db.execute("select request_id from requests").fetchnumpy()["request_id"]
        if len(requests) != len(rows) or set(requests) != rows.keys():
            raise ValueError("The CSV must cover every request exactly once")
        lengths = [len(ids.split()) for ids in rows.values()]
        summary = {
            path.name: {
                "rows": len(rows),
                "items": sum(lengths),
                "bytes": path.stat().st_size,
                "lengths": {k: lengths.count(k) for k in sorted(set(lengths))},
            }
        }
        db.execute(f"""
            create temp table req as
            select q.*,a.microcat_id,a.region_id,
                   coalesce(string_split(ans.item_ids, ' ')::integer[], []::integer[]) items
            from requests q
            join read_csv('{path.name}',header=true,all_varchar=true) ans using(request_id)
            left join catalog a on q.anchor_item_id=a.item_id
        """)
        require_zero(
            db, "missing anchor", "select count(*) from req where region_id is null or microcat_id is null"
        )
        db.execute("""
            create temp table rec as
            select user_id,anchor_item_id,microcat_id,region_id,unnest(items) item_id from req
        """)
        require_zero(
            db,
            "invalid catalog item, region, microcategory or anchor",
            """
            select count(*) from rec r left join catalog c using(item_id)
            where c.item_id is null or r.item_id=r.anchor_item_id
               or r.microcat_id is distinct from c.microcat_id or r.region_id is distinct from c.region_id
        """,
        )
        db.execute("""
            create temp table banned as select distinct user_id,item_id from history
            where event_type='first_text_message'
        """)
        require_zero(
            db, "contacted before cutoff", "select count(*) from rec join banned using(user_id,item_id)"
        )
        require_zero(
            db,
            "avoidable short list",
            """
            select count(*) from (
                select request_id,len(items) as given,count(*) as possible
                from (select * from req where len(items)<10) r
                join catalog c using(microcat_id,region_id)
                anti join banned using(user_id,item_id)
                where c.item_id<>r.anchor_item_id group by 1,2
            ) where given<possible
        """,
        )
    summary["violations"] = 0
    (REPORT / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)
    return summary


if __name__ == "__main__":
    audit()
