# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Change Data Capture: Lakebase → bronze
# MAGIC
# MAGIC **CDC happens here.** The app keeps writing to Postgres. The lakehouse needs a copy, but copying
# MAGIC 470,000 payments every few minutes would be wasteful. So we copy **only what changed**:
# MAGIC
# MAGIC 1. Every Postgres table has `updated_at`, stamped by a trigger on every insert and update.
# MAGIC 2. For each table we remember the newest `updated_at` we already copied: the **watermark**.
# MAGIC 3. Each run copies rows with `updated_at > watermark`, **appends** them to bronze, and moves the watermark.
# MAGIC
# MAGIC Because bronze is append-only, an update shows up as a *second row* (for example the attacker's new email).
# MAGIC The pipeline (notebook 03) turns those versions into clean tables and history.
# MAGIC
# MAGIC > Lakebase also has a built-in feed (Lakehouse Sync). On Free Edition we build CDC ourselves: same idea, ~40 lines.

# COMMAND ----------

# MAGIC %pip install -q "psycopg[binary]>=3.2" "databricks-sdk>=0.81.0"
# MAGIC %restart_python

# COMMAND ----------

from config import *
import time, uuid
from pyspark.sql import functions as F

dbutils.widgets.text("loop_minutes", "0")     # 0 = one pass (the Job). >0 = keep copying (live demo)
for schema in (BRONZE, SILVER, GOLD):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
WATERMARKS = f"{BRONZE}._watermarks"
spark.sql(f"CREATE TABLE IF NOT EXISTS {WATERMARKS} (table_name STRING, last_updated_at TIMESTAMP, rows_copied BIGINT, copied_at TIMESTAMP)")

# COMMAND ----------

def split(table):
    """'risk.case_reviews' -> ('risk', 'case_reviews');  'users' -> ('public', 'users')"""
    return tuple(table.split(".", 1)) if "." in table else ("public", table)


def read_changes(table, since, until):
    """Rows changed in Postgres between two moments."""
    schema, name = split(table)
    if CDC_SOURCE == "uc_catalog":                            # Lakebase registered in Unity Catalog: plain Spark read
        return (spark.table(f"{LAKEBASE_CATALOG}.{schema}.{name}")
                .where((F.col("updated_at") > F.lit(since)) & (F.col("updated_at") <= F.lit(until))))
    import pandas as pd                                       # fallback: ask Postgres directly
    with pg_connect() as conn:
        pdf = pd.read_sql(f"SELECT * FROM {schema}.{name} WHERE updated_at > %s AND updated_at <= %s", conn,
                          params=(since, until))
    for col in ("amount", "latency_ms"):                      # NUMERIC -> keep exact as text, cast below
        if col in pdf:
            pdf[col] = pdf[col].astype(str)
    df = spark.createDataFrame(pdf) if len(pdf) else None
    if df is not None and "amount" in df.columns:
        df = df.withColumn("amount", F.col("amount").cast("decimal(12,2)"))
    if df is not None and "latency_ms" in df.columns:
        df = df.withColumn("latency_ms", F.col("latency_ms").cast("double"))
    return df


def copy_changes():
    """One CDC pass over every table in config.CDC_TABLES."""
    batch = uuid.uuid4().hex[:8]
    until = spark.sql("SELECT current_timestamp() - INTERVAL 10 SECONDS").first()[0]   # skip rows still being written
    done = {}
    for table in CDC_TABLES:
        wm = spark.sql(f"SELECT max(last_updated_at) FROM {WATERMARKS} WHERE table_name = '{table}'").first()[0]
        df = read_changes(table, wm or "1970-01-01", until)
        target = f"{BRONZE}.{split(table)[1]}_changes"        # e.g. atliq_bronze.transactions_changes
        if df is None:
            done[table] = 0
            continue
        (df.withColumn("_ingested_at", F.current_timestamp()).withColumn("_batch", F.lit(batch))
           .write.mode("append").option("mergeSchema", "true").saveAsTable(target))
        stats = spark.sql(f"SELECT count(*) n, max(updated_at) mx FROM {target} WHERE _batch = '{batch}'").first()
        done[table] = stats.n
        if stats.n:                                           # move the watermark forward
            spark.sql(f"INSERT INTO {WATERMARKS} VALUES ('{table}', timestamp'{stats.mx}', {stats.n}, current_timestamp())")
    print(f"[{batch}] " + ", ".join(f"{k}: {v:,}" for k, v in done.items()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run it
# MAGIC The first run copies everything (~1 min). Run it again: only the last few seconds of changes.

# COMMAND ----------

copy_changes()
end = time.time() + float(dbutils.widgets.get("loop_minutes")) * 60
while time.time() < end:                                      # live demo: keep bronze a few seconds behind Postgres
    time.sleep(CDC_EVERY_SECONDS)
    copy_changes()

# COMMAND ----------

# MAGIC %md
# MAGIC ## See CDC working: one customer, every version
# MAGIC After the account takeover in notebook 01, Sneha has two rows in bronze: her real email, then the attacker's.

# COMMAND ----------

display(spark.sql(f"""SELECT user_id, email, updated_at, _ingested_at FROM {BRONZE}.users_changes
                      WHERE user_id = '{DEMO_VICTIM}' ORDER BY updated_at"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Why CDC beats a nightly dump
# MAGIC The old way: copy the whole database once a night (say 2 AM). The same fraud payments, seen both ways:

# COMMAND ----------

display(spark.sql(f"""
  WITH fraud AS (
    SELECT t.txn_id, t.amount, from_utc_timestamp(t.txn_ts, 'Asia/Kolkata') AS happened_ist,
           from_utc_timestamp(min(t._ingested_at), 'Asia/Kolkata') AS seen_with_cdc
    FROM {BRONZE}.transactions_changes t JOIN {BRONZE}.fraud_truth_changes f USING (txn_id)
    WHERE t.created_at > (SELECT min(_ingested_at) FROM {BRONZE}.transactions_changes)   -- live fraud only, not history
    GROUP BY 1, 2, 3)
  SELECT txn_id, amount, happened_ist, seen_with_cdc,
         date_trunc('day', happened_ist) + INTERVAL 26 HOURS AS seen_with_nightly_dump,
         round((unix_timestamp(seen_with_cdc) - unix_timestamp(happened_ist)) / 60, 1) AS cdc_minutes_late,
         round((unix_timestamp(date_trunc('day', happened_ist) + INTERVAL 26 HOURS) - unix_timestamp(happened_ist)) / 3600, 1)
           AS dump_hours_late
  FROM fraud ORDER BY happened_ist DESC LIMIT 5"""))
