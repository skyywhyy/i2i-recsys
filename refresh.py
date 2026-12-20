"""Build the offline refresh queue for anchors. This queue never changes item scores."""

import json

from data import CACHE, REPORT, connect


def schedule():
    with connect() as db:
        db.execute("""
            create temp table refresh as
            with anchors as (
                select distinct anchor_item_id item_id from requests
            ), stats as (
                select item_id, min(event_time_offset_us) first_event,
                    count(*) filter(where event_type='view' and event_time_offset_us>=-86400000000) views_day,
                    count(*) filter(where event_type='view') views_all
                from history semi join anchors using(item_id)
                where event_time_offset_us<0 group by 1
            )
            select item_id, -first_event/86400000000.0 age_days, views_day, views_all,
                   1/greatest(1.0, age_days) + 0.3*ln(1+views_day) + 0.1*ln(1+views_all) priority
            from stats
        """)
        db.execute(f"""
            copy (from refresh order by priority desc,item_id)
            to '{(CACHE / "refresh.parquet").as_posix()}' (format parquet)
        """)
        total, top, share, allfresh, fresh = db.execute("""
            with q as (
                select *, row_number() over(order by priority desc,item_id)<=ceil(count(*) over()*0.1) head
                from refresh
            )
            select count(*),sum(head::int),sum(views_day*head::int)/sum(views_day),
                avg((age_days<=1)::int),avg((age_days<=1)::int) filter(where head) from q
        """).fetchone()
        result = {
            "unique_anchors": total,
            "first_batch": top,
            "share_of_past_day_views": share,
            "fresh_fraction_all": allfresh,
            "fresh_fraction_first_batch": fresh,
        }
        (REPORT / "refresh.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    schedule()
