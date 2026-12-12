# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Lakebase: the app's live database
# MAGIC
# MAGIC **AtliQ Pay** is a UPI payments app. Like every app, it needs a database to save each payment *as it happens*.
# MAGIC That database is **Lakebase**: fully managed Postgres, inside Databricks.
# MAGIC
# MAGIC | | **Lakebase** (this notebook) | **Lakehouse** (notebooks 02 to 05) |
# MAGIC |---|---|---|
# MAGIC | What it is | Postgres (rows) | Delta tables (columns) |
# MAGIC | Job | Run the app: save payments, check fraud **in ~1 ms** | Learn from all history: clean, AI, features, model |
# MAGIC | Typical query | "Read this one customer's last 10 minutes" | "Scan 30 days of payments for every account" |
# MAGIC | Kind of work | OLTP (many tiny reads and writes) | OLAP (big scans) |
# MAGIC
# MAGIC **In this notebook:** create the app tables and the fraud guard, load 30 days of history, then watch the guard decide.

# COMMAND ----------

# MAGIC %pip install -q "psycopg[binary]>=3.2" "databricks-sdk>=0.81.0"
# MAGIC %restart_python

# COMMAND ----------

from config import *          # every name and setting comes from config.py
import simulator, pandas as pd

def sql(query, params=None):
    """Run SQL on Lakebase Postgres and show the result."""
    with pg_connect() as conn:
        return pd.read_sql(query, conn, params=params)

print("Lakebase host:", PGHOST)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1 · Create the app tables and the fraud guard
# MAGIC `lakebase.sql` holds everything that lives in Postgres:
# MAGIC * **App tables:** `users`, `devices`, `transactions`, `complaints`
# MAGIC * **Fraud guard:** `risk.authorize_payment()`, a function that checks a payment *before* money moves
# MAGIC * **Review tables:** what analysts click in the Fraud Ops app (they become training labels later)

# COMMAND ----------

with pg_connect() as conn:
    conn.execute(open("lakebase.sql").read())
sql("SELECT table_schema, table_name FROM information_schema.tables "
    "WHERE table_schema IN ('public','risk','sim') ORDER BY 1, 2")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2 · Load 30 days of history
# MAGIC The simulator plays the AtliQ Pay app: 30,000 customers, ~470,000 payments, fraud mixed in.
# MAGIC It writes with Postgres `COPY` (bulk load). Open **Lakebase > Monitoring** while it runs: the compute scales up by itself.

# COMMAND ----------

simulator.seed_database(pg_connect, n_users=N_USERS, n_shops=N_SHOPS, days=HISTORY_DAYS,
                        target_txns=HISTORY_PAYMENTS, seed=SEED)
sql("SELECT status, count(*) AS payments, round(sum(amount)) AS rupees FROM transactions GROUP BY 1")

# COMMAND ----------

sql("SELECT user_id, full_name, email, upi_id, city FROM users WHERE user_id IN (%s, %s)",
    (DEMO_VICTIM, DEMO_VICTIM_2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3 · The fraud guard, live
# MAGIC The payments backend calls `risk.authorize_payment(customer, amount, receiver, phone)` **before** sending money.
# MAGIC It reads the customer's recent payments, phones, the blocklist and (later) the model's risk list, then answers:
# MAGIC
# MAGIC | Answer | Customer sees | Money |
# MAGIC |---|---|---|
# MAGIC | APPROVE | "Payment successful" | moves now |
# MAGIC | STEP_UP | "Please verify it's you" (face check) | moves if they pass |
# MAGIC | DECLINE | "Payment declined" | never leaves |

# COMMAND ----------

# a normal ₹250 shop payment from Sneha, on her own phone -> APPROVE in about a millisecond
sql("SELECT * FROM risk.authorize_payment(%s::text, 250, 'test.0001@apbiz', 'D0001234')", (DEMO_VICTIM,))

# COMMAND ----------

# ₹25,000 to a stranger from a phone nobody has seen before -> STEP_UP, with the reason in plain English
sql("SELECT * FROM risk.authorize_payment(%s::text, 25000, 'stranger.9999@atliq', 'BRAND-NEW-PHONE')", (DEMO_VICTIM,))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4 · Live payments and fraud (demo scenes)
# MAGIC You can also do all of this from the app's **Demo** page.

# COMMAND ----------

s = simulator.Streamer(pg_connect, tps=LIVE_PAYMENTS_PER_SEC, incidents_per_min=LIVE_FRAUD_PER_MIN)
s.load_world()
MULE = str(s.w.upi[s.w.mules[0]])            # a mule account (the simulator knows; the guard has to find out)

# COMMAND ----------

# Scene: account takeover on Sneha. New phone, email changed, big transfers to mules. Watch the reasons.
ids = s.inject("account_takeover", user_id=DEMO_VICTIM, with_complaint=True)
sql("""SELECT t.amount, t.payee_vpa, t.status, d.decision, d.reasons, d.latency_ms
       FROM transactions t JOIN risk.payment_decisions d ON d.txn_id = t.txn_id
       WHERE t.txn_id = ANY(%s) ORDER BY t.txn_ts""", (ids,))

# COMMAND ----------

# Scene: a phishing victim writes a messy complaint. The lakehouse AI will label it (notebook 03).
s.inject("phishing", user_id=DEMO_VICTIM_2, amount=9999, with_complaint=True,
         message="got call saying KYC expire today, they sent link and i entered OTP. 9999 rs gone to unknown person pls help")

# COMMAND ----------

# Scene: pay a mule. Today: APPROVE. After notebook 04 syncs the model's risk list: DECLINE.
s.pay(DEMO_VICTIM_2, MULE, 4500)

# COMMAND ----------

# Background traffic for the recording (or press Start on the app's Demo page). Interrupt to stop.
s.run(minutes=30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5 · Let the Fraud Ops app use Lakebase (run after you create the app, README step 9)
# MAGIC The app logs in to Postgres as its own **service principal**, not as you. This creates its Postgres role and grants it access.
# MAGIC Run it again after the first sync, so the app can also read the `serving` tables.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
app_id = WorkspaceClient().apps.get(APP_NAME).service_principal_client_id
with pg_connect() as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS databricks_auth")
    try:
        conn.execute("SELECT databricks_create_role(%s, 'SERVICE_PRINCIPAL')", (app_id,))
    except Exception as e:                                   # already exists (e.g. added as an app resource)
        print("role exists:", str(e).splitlines()[0])
    for stmt in [
        'GRANT CONNECT ON DATABASE {db} TO "{r}"',
        'GRANT USAGE ON SCHEMA public, risk, sim, serving TO "{r}"',
        'GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public, sim TO "{r}"',          # simulator on the Demo page
        'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA risk TO "{r}"',         # reviews, blocklist, rules
        'GRANT USAGE ON ALL SEQUENCES IN SCHEMA risk TO "{r}"',
        'GRANT SELECT ON ALL TABLES IN SCHEMA serving TO "{r}"',                              # model results from the lakehouse
    ]:
        conn.execute(stmt.format(db=PGDATABASE, r=app_id))
print("App role ready:", app_id)
