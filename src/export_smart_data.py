"""
export_smart_data.py v4

Pulls only 60-day pre-failure windows per disk — not full history.
~1.4M records instead of 20M+. Should finish in 10-20 minutes.

Delete failed_disks.parquet before running if it exists.
"""

import warnings
warnings.filterwarnings("ignore")

from opensearchpy import OpenSearch
from opensearchpy.helpers import scan
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import os
from datetime import datetime, timedelta, timezone

OS_HOST     = "localhost"
OS_PORT     = 9200
OS_USER     = "admin"
OS_PASS     = "admin"
INDEX       = "combined-index"

OUT_DIR     = os.path.dirname(os.path.abspath(__file__))
FAILED_OUT  = os.path.join(OUT_DIR, "failed_disks.parquet")
HEALTHY_OUT = os.path.join(OUT_DIR, "healthy_disks.parquet")
HEALTHY_N   = 500_000   # enough to balance 1.4M failed records
BATCH_SIZE  = 50_000
WINDOW_DAYS = 60        # days before failure to include
SERIAL_CHUNK = 50      # serials per OpenSearch query

# ── Connect ───────────────────────────────────────────────────────────────────

client = OpenSearch(
    hosts=[{"host": OS_HOST, "port": OS_PORT}],
    http_auth=(OS_USER, OS_PASS),
    use_ssl=True,
    timeout=120,
    verify_certs=False,
    ssl_show_warn=False,
)
print(f"Connected: {client.info()['cluster_name']}", flush=True)

# ── Schema ────────────────────────────────────────────────────────────────────

mapping = client.indices.get_mapping(index=INDEX)
raw_fields = sorted([
    f for f in mapping[INDEX]["mappings"]["properties"].keys()
    if f.endswith("_raw")
])
META = ["date", "serial_number", "model", "capacity_bytes", "failure"]
SOURCE_FIELDS = META + raw_fields
print(f"Schema: {len(raw_fields)} raw SMART fields", flush=True)

pa_schema = pa.schema(
    [
        pa.field("date",           pa.string()),
        pa.field("serial_number",  pa.string()),
        pa.field("model",          pa.string()),
        pa.field("capacity_bytes", pa.string()),
        pa.field("failure",        pa.bool_()),
    ]
    + [pa.field(f, pa.float64()) for f in raw_fields]
)


def write_batch(batch, writer, out_file):
    df = pd.DataFrame(batch).reindex(columns=SOURCE_FIELDS)
    table = pa.Table.from_pandas(df, schema=pa_schema, preserve_index=False)
    if writer[0] is None:
        writer[0] = pq.ParquetWriter(out_file, pa_schema)
    writer[0].write_table(table)


def stream_to_parquet(query, out_file, limit=None):
    writer = [None]
    batch = []
    total = 0
    for hit in scan(client, index=INDEX, query=query, size=1000):
        batch.append(hit["_source"])
        if len(batch) >= BATCH_SIZE:
            write_batch(batch, writer, out_file)
            total += len(batch)
            print(f"  {total:,} records written...", flush=True)
            batch = []
        if limit and (total + len(batch)) >= limit:
            break
    if batch:
        write_batch(batch, writer, out_file)
        total += len(batch)
    if writer[0]:
        writer[0].close()
    return total


# ── Step 1: get failure date per serial ───────────────────────────────────────

print("\nStep 1: getting failure dates per disk...", flush=True)
resp = client.search(
    index=INDEX,
    body={
        "size": 0,
        "query": {"term": {"failure": True}},
        "aggs": {
            "by_serial": {
                "terms": {"field": "serial_number", "size": 100_000},
                "aggs": {
                    "failure_date": {"max": {"field": "date"}}
                }
            }
        }
    }
)
buckets = resp["aggregations"]["by_serial"]["buckets"]
serial_to_failure_date = {
    b["key"]: b["failure_date"]["value_as_string"]
    for b in buckets
    if b["failure_date"]["value_as_string"]
}
failed_serials = list(serial_to_failure_date.keys())
print(f"  Found {len(failed_serials)} disks with failure dates", flush=True)

# ── Step 2: 60-day windows in chunks ─────────────────────────────────────────

print(f"\nStep 2: exporting {WINDOW_DAYS}-day pre-failure windows → {FAILED_OUT}", flush=True)

writer = [None]
total_failed = 0
batch = []

chunks = [failed_serials[i:i+SERIAL_CHUNK] for i in range(0, len(failed_serials), SERIAL_CHUNK)]
print(f"  Processing {len(chunks)} chunks of {SERIAL_CHUNK} serials...", flush=True)

for chunk_i, chunk in enumerate(chunks):
    # build per-serial date range filters
    should_clauses = []
    for serial in chunk:
        fail_dt = datetime.fromisoformat(serial_to_failure_date[serial])
        window_start = (fail_dt - timedelta(days=WINDOW_DAYS)).isoformat()
        window_end = fail_dt.isoformat()
        should_clauses.append({
            "bool": {
                "filter": [
                    {"term":  {"serial_number": serial}},
                    {"range": {"date": {"gte": window_start, "lte": window_end}}}
                ]
            }
        })

    query = {
        "query": {
            "bool": {
                "filter": [{"term": {"source_type": "historical"}}],
                "should": should_clauses,
                "minimum_should_match": 1
            }
        },
        "_source": SOURCE_FIELDS
    }

    for hit in scan(client, index=INDEX, query=query, size=1000):
        batch.append(hit["_source"])
        if len(batch) >= BATCH_SIZE:
            write_batch(batch, writer, FAILED_OUT)
            total_failed += len(batch)
            print(f"  chunk {chunk_i+1}/{len(chunks)} | {total_failed:,} records written...", flush=True)
            batch = []

if batch:
    write_batch(batch, writer, FAILED_OUT)
    total_failed += len(batch)

if writer[0]:
    writer[0].close()

print(f"  Done: {total_failed:,} total records", flush=True)

# ── Step 3: healthy disks sample ─────────────────────────────────────────────

print(f"\nStep 3: exporting {HEALTHY_N:,} healthy records → {HEALTHY_OUT}", flush=True)

n = stream_to_parquet(
    query={
        "query": {
            "bool": {
                "must": [{"function_score": {"random_score": {}}}],
                "filter": [
                    {"term": {"failure": False}},
                    {"term": {"source_type": "historical"}},
                    {"bool": {"must_not": {"terms": {"serial_number": failed_serials}}}}
                ]
            }
        },
        "_source": SOURCE_FIELDS
    },
    out_file=HEALTHY_OUT,
    limit=HEALTHY_N
)
print(f"  Done: {n:,} total records", flush=True)

print(f"\nAll done!")
print(f"  {FAILED_OUT}")
print(f"  {HEALTHY_OUT}")