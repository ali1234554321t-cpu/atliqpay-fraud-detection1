# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Fraud model (MLflow) → AI reasons (ai_query) → serve back to Lakebase
# MAGIC
# MAGIC | Step | What | Why |
# MAGIC |---|---|---|
# MAGIC | 1 | Training data = gold features + labels | Labels come from the answer key **and analysts' clicks** in the app |
# MAGIC | 2 | Train a **logistic regression**, track it with **MLflow**, register it in Unity Catalog | Simple, fast, and every weight is readable |
# MAGIC | 3 | Score payments with the registered model | Loaded by name and alias, exactly like production |
# MAGIC | 4 | `ai_query` writes **one plain-English reason** per flagged payment | Analysts read sentences, not numbers |
# MAGIC | 5 | Risk per receiving account | The guard needs a fast lookup by receiver |
# MAGIC | 6 | **Serve back to Lakebase** | Postgres can now check the model's opinion in ~1 ms on the *next* payment |

# COMMAND ----------

# MAGIC %pip install -q mlflow scikit-learn "psycopg[binary]>=3.2" "databricks-sdk>=0.81.0"
# MAGIC %restart_python

# COMMAND ----------

from config import *
import mlflow, numpy as np, pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")                               # models are registered in Unity Catalog
me = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{me}/{EXPERIMENT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Training data
# MAGIC Train on older payments, test on the **last 7 days** (like real life: learn from the past, predict the future).

# COMMAND ----------

data = (spark.table(f"{GOLD}.payment_features").join(spark.table(f"{GOLD}.fraud_labels"), "txn_id")
        .toPandas())
data["txn_ts"] = pd.to_datetime(data.txn_ts, utc=True)
data[FEATURES] = data[FEATURES].astype(float)   # Spark Decimal -> float, else MLflow input_example fails to serialize
cutoff = data.txn_ts.max() - pd.Timedelta(days=7)
train, test = data[data.txn_ts < cutoff], data[data.txn_ts >= cutoff]
print(f"train: {len(train):,} payments ({train.is_fraud.sum()} fraud) | test: {len(test):,} ({test.is_fraud.sum()} fraud)")
print("labels from analysts:", int((data.label_source == "analyst").sum()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Train, track, register
# MAGIC Everything inside `mlflow.start_run()` is recorded: settings (params), scores (metrics), the model file and its weights.

# COMMAND ----------

with mlflow.start_run(run_name="logistic_regression") as run:
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(train[FEATURES], train.is_fraud)

    p_test = model.predict_proba(test[FEATURES])[:, 1]
    # threshold: the lowest score where at least 70% of flagged payments are really fraud
    threshold = next((t for t in np.arange(0.50, 0.999, 0.005)
                      if precision_score(test.is_fraud, p_test >= t, zero_division=0) >= 0.7), 0.99)
    flagged = p_test >= threshold
    metrics = {"avg_precision": average_precision_score(test.is_fraud, p_test),
               "precision": precision_score(test.is_fraud, flagged), "recall": recall_score(test.is_fraud, flagged),
               "fraud_caught": int((flagged & (test.is_fraud == 1)).sum()), "fraud_in_test": int(test.is_fraud.sum()),
               "false_alarms": int((flagged & (test.is_fraud == 0)).sum())}
    mlflow.log_params({"model": "LogisticRegression", "class_weight": "balanced", "threshold": round(threshold, 3),
                       "features": len(FEATURES), "train_rows": len(train)})
    mlflow.log_metrics(metrics)

    weights = pd.DataFrame({"feature": FEATURES, "weight": model[-1].coef_[0].round(3)}).sort_values("weight", ascending=False)
    mlflow.log_text(weights.to_csv(index=False), "feature_weights.csv")
    mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME, serialization_format="cloudpickle",
                             signature=infer_signature(train[FEATURES], model.predict(train[FEATURES])),
                             input_example=train[FEATURES].head(3))

client = mlflow.MlflowClient()
latest = max(int(v.version) for v in client.search_model_versions(f"name = '{MODEL_NAME}'"))
client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, latest)
print(f"Registered {MODEL_NAME} version {latest} as @{MODEL_ALIAS}")
print({k: round(v, 3) for k, v in metrics.items()})
display(weights)            # positive weight = pushes towards fraud

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · Score payments with the registered model
# MAGIC For each flagged payment we also keep its **top 3 reasons**: the features that pushed the score up the most
# MAGIC (feature value × weight). That is what makes a simple model explainable.

# COMMAND ----------

champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
scaler, logreg = champion[0], champion[-1]

FACTS = {   # feature -> plain-English fact, filled with the payment's own values
    "amount_log": lambda r: f"large amount (Rs {r.amount:,.0f})",
    "times_usual_amount": lambda r: f"{r.times_usual_amount:.0f} times the sender's usual amount",
    "payments_last_10m": lambda r: f"{r.payments_last_10m:.0f} payments by the sender in the previous 10 minutes",
    "is_new_payee": lambda r: "first ever payment to this receiver",
    "is_new_phone": lambda r: "sent from a phone first used in the last 24 hours",
    "is_someone_elses_phone": lambda r: "sent from a phone registered to another customer",
    "is_night": lambda r: "sent between midnight and 5 AM",
    "is_to_person": lambda r: "a transfer to a person, not a shop",
    "receiver_senders_7d": lambda r: f"receiver got money from {r.receiver_senders_7d:.0f} different people this week",
    "receiver_account_age_days": lambda r: f"receiver's account is {r.receiver_account_age_days:.0f} days old",
    "receiver_on_shared_phone": lambda r: "receiver uses a phone shared by 3+ customers",
    "receiver_fraud_complaints": lambda r: f"receiver is named in {r.receiver_fraud_complaints:.0f} fraud complaints",
}

scored = data[["txn_id", "txn_ts", "payer_user_id", "payee_vpa", "amount", "status"] + FEATURES].copy()
scored["fraud_probability"] = champion.predict_proba(scored[FEATURES])[:, 1].round(4)
scored["is_flagged"] = scored.fraud_probability >= threshold
contrib = scaler.transform(scored[FEATURES]) * logreg.coef_[0]                     # how much each feature pushed
top3 = np.argsort(-contrib, axis=1)[:, :3]
scored["facts"] = [
    "; ".join(FACTS[FEATURES[j]](row) for j in top3[i] if contrib[i, j] > 0) if scored.is_flagged.iat[i] else None
    for i, row in enumerate(scored.itertuples())]
scored_sdf = spark.createDataFrame(scored.drop(columns=FEATURES)).withColumn("scored_at", F.current_timestamp())
scored_sdf.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.scored_payments")
print(f"flagged {int(scored.is_flagged.sum()):,} of {len(scored):,} payments")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · `ai_query`: one plain-English reason per flagged payment
# MAGIC `ai_query(endpoint, prompt)` calls an LLM **from SQL**, row by row. We give it only the facts, so it can't invent any.

# COMMAND ----------

recent = (spark.table(f"{GOLD}.scored_payments").where("is_flagged AND txn_ts >= current_timestamp() - INTERVAL 48 HOURS")
          .orderBy(F.desc("txn_ts")).limit(MAX_AI_REASONS))
recent.join(spark.table(f"{SILVER}.users").select(F.col("user_id").alias("payer_user_id"),
                                                  F.col("full_name").alias("payer_name")), "payer_user_id", "left") \
      .join(spark.table(f"{SILVER}.users").select(F.col("upi_id").alias("payee_vpa"),
                                                  F.col("full_name").alias("receiver_name")), "payee_vpa", "left") \
      .createOrReplaceTempView("to_explain")

flagged_payments = spark.sql(f"""
  SELECT txn_id, txn_ts, payer_user_id, payer_name, payee_vpa, coalesce(receiver_name, payee_vpa) AS receiver_name,
         amount, cast(round(fraud_probability * 100) AS INT) AS risk_score, facts,
         ai_query('{LLM_ENDPOINT}', concat(
           'You are a fraud analyst at AtliQ Pay, an Indian UPI payments app. In ONE short sentence (max 25 words), ',
           'in plain English for a non-technical reader, explain why this payment looks like fraud. Use only these facts. ',
           'Payment: Rs ', cast(amount AS INT), ' from ', coalesce(payer_name, 'a customer'), ' to ',
           coalesce(receiver_name, payee_vpa), '. Facts: ', facts)) AS ai_reason,
         current_timestamp() AS explained_at
  FROM to_explain""")
flagged_payments.write.mode("overwrite").option("overwriteSchema", "true") \
    .option("delta.enableChangeDataFeed", "true").saveAsTable(f"{GOLD}.flagged_payments")
display(spark.table(f"{GOLD}.flagged_payments").select("amount", "payer_name", "receiver_name", "risk_score", "ai_reason"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Risk per receiving account
# MAGIC The guard can't run the model on a payment that hasn't happened yet. But it can ask a much simpler question in 1 ms:
# MAGIC **"Has the model already seen this receiver taking fraud money?"** One row per account answers it.

# COMMAND ----------

account_risk = spark.sql(f"""
  WITH s AS (
    SELECT payee_vpa, max(fraud_probability) AS max_p, count_if(is_flagged) AS flagged_payments_7d
    FROM {GOLD}.scored_payments
    WHERE payee_vpa LIKE '%@atliq' AND txn_ts >= current_timestamp() - INTERVAL 7 DAYS
    GROUP BY payee_vpa),
  reason AS (SELECT payee_vpa, max_by(ai_reason, txn_ts) AS latest_ai_reason FROM {GOLD}.flagged_payments GROUP BY 1)
  SELECT s.payee_vpa, r.full_name, cast(round(s.max_p * 100) AS INT) AS risk_score,
         CASE WHEN s.max_p >= 0.95 AND s.flagged_payments_7d >= 2 THEN 'high' ELSE 'medium' END AS risk_level,
         s.flagged_payments_7d, r.senders_7d, cast(r.received_7d AS DOUBLE) AS received_7d,
         coalesce(x.latest_ai_reason, concat('Received money from ', r.senders_7d, ' people this week; ',
                  r.fraud_complaints, ' fraud complaints name this account')) AS reason,
         current_timestamp() AS scored_at
  FROM s JOIN {GOLD}.receiver_profile r USING (payee_vpa) LEFT JOIN reason x USING (payee_vpa)
  WHERE s.flagged_payments_7d >= 1 AND s.max_p >= {threshold}""")
account_risk.write.mode("overwrite").option("overwriteSchema", "true") \
    .option("delta.enableChangeDataFeed", "true").saveAsTable(f"{GOLD}.account_risk")
display(spark.table(f"{GOLD}.account_risk").groupBy("risk_level").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6 · Serve back to Lakebase
# MAGIC **Synced tables** (recommended): Lakebase keeps a Postgres copy of a Delta table for you.
# MAGIC First time only, for each table in `config.SERVE`: Catalog Explorer > the gold table > **Create > Synced table** >
# MAGIC catalog `atliq_pay_db`, schema `serving`, same table name, primary key from `config.SERVE_KEYS`, mode **Snapshot**.
# MAGIC After that, each run just refreshes them (the Job does it, or press **Sync now**).
# MAGIC
# MAGIC `SERVE_MODE = "direct_write"` (fallback) writes the same Postgres tables from here.

# COMMAND ----------

def push_to_postgres(delta_table, pg_table, key):
    """Fallback: replace the Postgres copy in ONE transaction, so the guard never sees an empty table."""
    pdf = spark.table(delta_table).toPandas()
    types = {"int32": "INT", "int64": "BIGINT", "float64": "DOUBLE PRECISION", "bool": "BOOLEAN"}
    cols = ", ".join(f'"{c}" {"TIMESTAMPTZ" if "datetime" in str(t) else types.get(str(t), "TEXT")}' for c, t in pdf.dtypes.items())
    with pg_connect(autocommit=False) as conn, conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {pg_table}")
        cur.execute(f"CREATE TABLE {pg_table} ({cols}, PRIMARY KEY ({key}))")
        with cur.copy(f"COPY {pg_table} ({', '.join(pdf.columns)}) FROM STDIN") as cp:
            for row in pdf.astype(object).where(pdf.notna(), None).itertuples(index=False, name=None):
                cp.write_row(row)
        conn.commit()
    print(f"{pg_table}: {len(pdf)} rows")


for delta_table, pg_table in SERVE.items():
    if SERVE_MODE == "direct_write":
        push_to_postgres(delta_table, pg_table, SERVE_KEYS[pg_table])
    else:
        print(f"Synced table: {delta_table} -> {LAKEBASE_CATALOG}.{pg_table}  (refresh: Sync now, or the Job)")
