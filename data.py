"""Inputs and disk partitioning. Event attributes, not the current catalog, define historical groups."""

import os
from pathlib import Path

import duckdb

DATA = Path(os.environ.get("I2I_DATA", "data"))
CACHE = Path(".cache")
INDEX = CACHE
REPORT = Path("reports")
DAY = 86400
SHARDS = 32


def connect():
    CACHE.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    db = duckdb.connect(
        config={
            "threads": 3,
            "memory_limit": "560MB",
            "temp_directory": ".cache/spill",
            "preserve_insertion_order": False,
        }
    )
    for name in ("history", "catalog", "requests"):
        db.read_parquet(str(DATA / f"{name}.parquet")).create_view(name)
    return db


def prepare(resume=False):
    ready = CACHE / "index.ready"
    if resume and ready.is_file():
        return
    ready.unlink(missing_ok=True)
    # A full (microcategory, region) group always stays in one file.
    with connect() as db:
        bad = db.execute("""
            select count(*) from history where event_time_offset_us % 1000000 <> 0
            or event_time_offset_us >= 0 or event_type not in ('view','favorite','first_text_message')
            or user_id is null or item_id is null or event_type is null or event_time_offset_us is null
            or microcat_id is null or location_id is null
        """).fetchone()[0]
        if bad:
            raise ValueError(f"{bad} invalid events")
        db.execute(f"""
            copy (select user_id as u,item_id as i,location_id as loc,
                      (event_time_offset_us // 1000000)::int as t,
                      case event_type when 'view' then 0 when 'favorite' then 1 else 2 end::tinyint as e,
                      microcat_id as mc, region_id as reg, hash(microcat_id,region_id)%{SHARDS} as shard
                  from history where region_id is not null)
            to '.cache/events' (format parquet, partition_by(shard), overwrite, compression lz4_raw)
        """)
        db.execute("""
            copy (select user_id as u, item_id as i, min(event_time_offset_us // 1000000)::int as t
                  from history where event_type='first_text_message' group by 1,2 order by 1,2)
            to '.cache/messages.parquet' (format parquet)
        """)
        db.execute(f"""
            copy (select item_id as i,location_id as loc,microcat_id as mc, region_id as reg,
                         hash(microcat_id,region_id)%{SHARDS} as shard
                  from catalog where region_id is not null) to '.cache/active' (format parquet,partition_by(shard),overwrite)
        """)
        db.execute(f"""
            copy (select r.request_id, user_id as u,anchor_item_id as i,
                         (anchor_view_offset_us // 1000000)::int as t,
                         microcat_id as mc, region_id as reg,hash(microcat_id,region_id)%{SHARDS} as shard
                  from requests r join catalog c on c.item_id=r.anchor_item_id)
            to '.cache/queries.parquet' (format parquet)
        """)
        n = db.execute("select count(*) from '.cache/events/*/*.parquet'").fetchone()[0]
        if n != db.execute("select count(*) from history where region_id is not null").fetchone()[0]:
            raise RuntimeError("Incomplete partitioning, rebuild the cache")
        ready.touch()
        print(f"Prepared {n:,} events")


def read_groups(db, shard, table):
    if table == "queries":
        source = f"'{INDEX.as_posix()}/queries.parquet' where shard={shard}"
    else:
        source = f"'{INDEX.as_posix()}/{table}/shard={shard}/*.parquet'"
    order = {"events": "u,t,i,e,loc", "active": "i", "queries": "u,i"}[table]
    arrays = db.execute(f"select * exclude(shard) from {source} order by mc,reg,{order}").fetchnumpy()
    import numpy as np

    mc, reg = arrays.pop("mc"), arrays.pop("reg")
    breaks = np.flatnonzero((mc[1:] != mc[:-1]) | (reg[1:] != reg[:-1])) + 1
    return {
        (mc[a], reg[a]): {k: v[a:b] for k, v in arrays.items()}
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(mc)])
        if b > a
    }


if __name__ == "__main__":
    prepare()
