"""
03 · The lakehouse pipeline (Lakeflow Spark Declarative Pipelines). ONE file, three steps:

  SILVER   clean the raw changes: drop bad rows (and keep them in quarantine), keep the latest version of each row,
           keep full history of customers (SCD Type 2)
  AI       an LLM reads every customer complaint ONCE and turns messy text into columns (category, amount, how)
  GOLD     FEATURES: simple numbers per payment that describe behaviour, the model's inputs
           ("first payment to this person?", "new phone?", "how many people paid this receiver this week?")

Pipeline settings: Source = this file, Root folder = the project folder (so `import config` works),
Default catalog = workspace, Default schema = atliq_silver, Serverless.
"""
from pyspark import pipelines as dp
from pyspark.sql import functions as F

from config import BRONZE, GOLD, SILVER


def changes(table, key):
    """Stream a bronze change table, dropping exact re-deliveries of the same version."""
    return (spark.readStream.table(f"{BRONZE}.{table}_changes")
            .withWatermark("_ingested_at", "1 hour")
            .dropDuplicatesWithinWatermark([key, "updated_at"])
            .drop("_batch"))


def latest_version(table, key, history_columns=None):
    """Keep one row per key, the newest by updated_at (AUTO CDC). With history_columns: keep every version (SCD 2)."""
    @dp.temporary_view(name=f"{table}_src")
    def src():
        return changes(table, key)
    dp.create_streaming_table(name=f"{SILVER}.{table}" + ("_history" if history_columns else ""))
    dp.create_auto_cdc_flow(
        target=f"{SILVER}.{table}" + ("_history" if history_columns else ""), source=f"{table}_src", keys=[key],
        sequence_by=F.col("updated_at"), except_column_list=["_ingested_at"],
        stored_as_scd_type=2 if history_columns else 1, track_history_column_list=history_columns)


# ======================================= SILVER =======================================
# 1. Payments: data quality rules. Good rows -> silver.transactions, bad rows -> quarantine (with the rule names).
RULES = {
    "has_txn_id":       "txn_id IS NOT NULL",
    "positive_amount":  "amount > 0",
    "not_in_future":    "txn_ts <= current_timestamp() + INTERVAL 10 MINUTES",
    "known_status":     "status IN ('SUCCESS', 'FAILED', 'DECLINED')",
}


@dp.temporary_view()
def transactions_typed():           # fix what we can: ' success ' -> 'SUCCESS'
    return changes("transactions", "txn_id").withColumn("status", F.upper(F.trim("status")))


@dp.temporary_view()
@dp.expect_all_or_drop(RULES)       # rows breaking any rule are dropped here (and counted in the pipeline UI)
def transactions_valid():
    return spark.readStream.table("transactions_typed")


@dp.table(name=f"{SILVER}.transactions_quarantine", comment="Payments that broke a quality rule")
def transactions_quarantine():
    broken = [F.when(~F.coalesce(F.expr(rule), F.lit(False)), F.lit(name)) for name, rule in RULES.items()]
    return (spark.readStream.table("transactions_typed")
            .withColumn("failed_rules", F.array_compact(F.array(*broken)))
            .where(F.size("failed_rules") > 0))


dp.create_streaming_table(name=f"{SILVER}.transactions", comment="One row per payment, latest version")
dp.create_auto_cdc_flow(target=f"{SILVER}.transactions", source="transactions_valid", keys=["txn_id"],
                        sequence_by=F.col("updated_at"), except_column_list=["_ingested_at"], stored_as_scd_type=1)

# 2. Customers with FULL HISTORY (SCD Type 2): the attacker's email change stays visible forever
latest_version("users", "user_id", history_columns=["email", "phone", "city", "kyc_level", "status"])


@dp.materialized_view(name=f"{SILVER}.users", comment="Current version of every customer")
def users():
    return spark.read.table(f"{SILVER}.users_history").where("__END_AT IS NULL").drop("__START_AT", "__END_AT")


# 3. Everything else: latest version only
latest_version("devices", "device_id")
latest_version("payment_decisions", "decision_id")      # what the Lakebase guard decided
latest_version("case_reviews", "txn_id")                # what analysts clicked in the app -> labels


@dp.table(name=f"{SILVER}.fraud_truth", comment="Simulator answer key (exists only because the data is fake)")
def fraud_truth():
    return changes("fraud_truth", "txn_id").select("txn_id", "pattern", "incident_id")


# ======================================= AI IN THE PIPELINE =======================================
# A streaming table reads each new complaint exactly once, so the LLM is called once per complaint, never again.
@dp.table(name=f"{SILVER}.complaints_ai", comment="Customer complaints, labelled and parsed by AI functions")
def complaints_ai():
    return (changes("complaints", "complaint_id").where("updated_at = created_at")
            .select("complaint_id", "txn_id", "user_id", "raised_at", "channel", "message")
            # ai_classify: pick ONE label for the text
            .withColumn("ai_category", F.expr(
                "ai_classify(message, array('account_takeover', 'phishing', 'service_issue', 'other'))"))
            # ai_extract: pull named facts out of the text
            .withColumn("facts", F.expr("ai_extract(message, array('amount', 'how_contacted', 'what_was_shared'))"))
            .select("*", F.col("facts.amount").alias("amount_mentioned"), F.col("facts.how_contacted").alias("how_contacted"),
                    F.col("facts.what_was_shared").alias("what_was_shared"))
            .drop("facts"))


# ======================================= GOLD FEATURES =======================================
# Plain SQL, so it reads well on screen. {SILVER}/{GOLD} are filled from config.

RECEIVER_PROFILE_SQL = """
-- one row per customer, describing them as a RECEIVER of money. Mule accounts look very different here.
WITH received AS (
  SELECT payee_vpa, count(DISTINCT payer_user_id) AS senders_7d, sum(amount) AS received_7d
  FROM {SILVER}.transactions
  WHERE payee_type = 'P2P' AND status = 'SUCCESS' AND txn_ts >= current_timestamp() - INTERVAL 7 DAYS
  GROUP BY payee_vpa),
shared_phones AS (                    -- phones used by 3 or more different customers ("device farms")
  SELECT device_id FROM {SILVER}.transactions
  WHERE txn_ts >= current_timestamp() - INTERVAL 30 DAYS
  GROUP BY device_id HAVING count(DISTINCT payer_user_id) >= 3),
on_shared_phone AS (
  SELECT DISTINCT payer_user_id AS user_id FROM {SILVER}.transactions JOIN shared_phones USING (device_id)),
fraud_complaints AS (                 -- AI output becomes a feature: complaints the AI labelled as fraud
  SELECT t.payee_vpa, count(*) AS fraud_complaints
  FROM {SILVER}.complaints_ai c JOIN {SILVER}.transactions t USING (txn_id)
  WHERE c.ai_category IN ('account_takeover', 'phishing')
  GROUP BY t.payee_vpa)
SELECT u.upi_id AS payee_vpa, u.user_id, u.full_name,
       datediff(current_date(), to_date(u.signup_ts)) AS account_age_days,
       coalesce(r.senders_7d, 0) AS senders_7d, coalesce(r.received_7d, 0) AS received_7d,
       s.user_id IS NOT NULL AS on_shared_phone,
       coalesce(c.fraud_complaints, 0) AS fraud_complaints
FROM {SILVER}.users u
LEFT JOIN received r ON r.payee_vpa = u.upi_id
LEFT JOIN on_shared_phone s ON s.user_id = u.user_id
LEFT JOIN fraud_complaints c ON c.payee_vpa = u.upi_id
"""

PAYMENT_FEATURES_SQL = """
-- one row per payment (last 30 days): the model's inputs. Each one is a simple, explainable number.
WITH p AS (
  SELECT txn_id, txn_ts, payer_user_id, payee_vpa, payee_type, amount, device_id, status,
         unix_timestamp(txn_ts) AS ts
  FROM {SILVER}.transactions WHERE txn_ts >= current_timestamp() - INTERVAL 30 DAYS),
w AS (
  SELECT p.*,
    count(*) OVER (PARTITION BY payer_user_id ORDER BY ts RANGE BETWEEN 600 PRECEDING AND 1 PRECEDING) AS payments_last_10m,
    avg(amount) OVER (PARTITION BY payer_user_id ORDER BY ts RANGE BETWEEN 2592000 PRECEDING AND 1 PRECEDING) AS usual_amount,
    row_number() OVER (PARTITION BY payer_user_id, payee_vpa ORDER BY ts) AS nth_payment_to_receiver
  FROM p)
SELECT w.txn_id, w.txn_ts, w.payer_user_id, w.payee_vpa, w.amount, w.status,
  round(ln(1 + w.amount), 3)                                                 AS amount_log,
  round(least(w.amount / coalesce(w.usual_amount, w.amount), 50), 2)         AS times_usual_amount,
  w.payments_last_10m,
  int(w.nth_payment_to_receiver = 1)                                         AS is_new_payee,
  int(d.first_seen_at IS NULL OR w.txn_ts < d.first_seen_at + INTERVAL 24 HOURS) AS is_new_phone,
  int(d.user_id IS NOT NULL AND d.user_id <> w.payer_user_id)                AS is_someone_elses_phone,
  int(hour(from_utc_timestamp(w.txn_ts, 'Asia/Kolkata')) < 5)                AS is_night,
  int(w.payee_type = 'P2P')                                                  AS is_to_person,
  coalesce(r.senders_7d, 0)                                                  AS receiver_senders_7d,
  coalesce(least(r.account_age_days, 365), 365)                             AS receiver_account_age_days,
  coalesce(int(r.on_shared_phone), 0)                                        AS receiver_on_shared_phone,
  coalesce(r.fraud_complaints, 0)                                            AS receiver_fraud_complaints
FROM w
LEFT JOIN {SILVER}.devices d ON d.device_id = w.device_id
LEFT JOIN {GOLD}.receiver_profile r ON r.payee_vpa = w.payee_vpa
"""

FRAUD_LABELS_SQL = """
-- the answer the model learns from. An analyst's click in the app WINS over everything else.
SELECT p.txn_id,
  CASE WHEN r.verdict = 'fraud' THEN 1 WHEN r.verdict = 'genuine' THEN 0
       WHEN f.txn_id IS NOT NULL THEN 1 ELSE 0 END AS is_fraud,
  CASE WHEN r.verdict IS NOT NULL THEN 'analyst' WHEN f.txn_id IS NOT NULL THEN 'answer_key' ELSE 'none' END AS label_source
FROM {GOLD}.payment_features p
LEFT JOIN {SILVER}.case_reviews r ON r.txn_id = p.txn_id
LEFT JOIN {SILVER}.fraud_truth f ON f.txn_id = p.txn_id
"""

DAILY_SUMMARY_SQL = """
-- one row per day (IST) for Genie and the dashboard
WITH p AS (
  SELECT to_date(from_utc_timestamp(txn_ts, 'Asia/Kolkata')) AS day, count(*) AS payments,
         round(sum(amount)) AS payment_value_inr,
         count_if(status = 'DECLINED') AS payments_declined,
         round(coalesce(sum(CASE WHEN status = 'DECLINED' THEN amount END), 0)) AS money_stopped_inr
  FROM {SILVER}.transactions GROUP BY 1),
d AS (
  SELECT to_date(from_utc_timestamp(decided_at, 'Asia/Kolkata')) AS day,
         count_if(decision = 'STEP_UP') AS face_checks_asked, round(percentile(latency_ms, 0.95), 2) AS guard_p95_ms
  FROM {SILVER}.payment_decisions GROUP BY 1),
f AS (
  SELECT to_date(from_utc_timestamp(t.txn_ts, 'Asia/Kolkata')) AS day, count(*) AS fraud_payments,
         round(sum(t.amount)) AS fraud_value_inr,
         round(coalesce(sum(CASE WHEN t.status <> 'SUCCESS' THEN t.amount END), 0)) AS fraud_value_stopped_inr
  FROM {SILVER}.transactions t JOIN {SILVER}.fraud_truth USING (txn_id) GROUP BY 1),
c AS (
  SELECT to_date(from_utc_timestamp(raised_at, 'Asia/Kolkata')) AS day, count(*) AS complaints,
         count_if(ai_category = 'phishing') AS phishing_complaints,
         count_if(ai_category = 'account_takeover') AS account_takeover_complaints
  FROM {SILVER}.complaints_ai GROUP BY 1)
SELECT p.*, coalesce(d.face_checks_asked, 0) AS face_checks_asked, d.guard_p95_ms,
       coalesce(f.fraud_payments, 0) AS fraud_payments, coalesce(f.fraud_value_inr, 0) AS fraud_value_inr,
       coalesce(f.fraud_value_stopped_inr, 0) AS fraud_value_stopped_inr,
       coalesce(c.complaints, 0) AS complaints, coalesce(c.phishing_complaints, 0) AS phishing_complaints,
       coalesce(c.account_takeover_complaints, 0) AS account_takeover_complaints
FROM p LEFT JOIN d USING (day) LEFT JOIN f USING (day) LEFT JOIN c USING (day)
"""


def gold(name, query, comment):
    @dp.materialized_view(name=f"{GOLD}.{name}", comment=comment)
    def _mv():
        return spark.sql(query.format(SILVER=SILVER, GOLD=GOLD))


gold("receiver_profile", RECEIVER_PROFILE_SQL, "Each customer as a receiver of money (mule signals)")
gold("payment_features", PAYMENT_FEATURES_SQL, "Model inputs: one row per payment, last 30 days")
gold("fraud_labels", FRAUD_LABELS_SQL, "is_fraud per payment: analyst verdicts first, then the answer key")
gold("daily_summary", DAILY_SUMMARY_SQL, "One row per day: payments, money stopped, fraud, complaints")
