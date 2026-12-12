"""
config.py: EVERY name and setting for the project lives here, and only here.

The notebooks (`from config import *`), the pipeline and the app all import this file,
so you never hunt for a catalog, table, endpoint or model name anywhere else.

Fill in the 2 values marked  <-- PASTE  after you create the Lakebase project (README step 3).
"""
import os

# =====================================================================================
# 1. LAKEHOUSE (Unity Catalog + Delta tables): history, analytics, AI, the model
# =====================================================================================
CATALOG = "workspace"                       # Free Edition gives you this catalog
BRONZE = f"{CATALOG}.atliq_bronze"          # raw copies of every change from Postgres (CDC lands here)
SILVER = f"{CATALOG}.atliq_silver"          # cleaned tables + AI-labelled complaints
GOLD = f"{CATALOG}.atliq_gold"              # features, model scores, insights for Genie

# =====================================================================================
# 2. LAKEBASE (managed Postgres): the live app database + real-time fraud checks
# =====================================================================================
LAKEBASE_PROJECT = "atliq-pay"
PGHOST = "<paste-host>"                     # <-- PASTE  Lakebase > atliq-pay > Connect > Host
ENDPOINT_NAME = "<paste-endpoint-name>"     # <-- PASTE  Branch production > Computes > ... > copy resource name
PGDATABASE = "databricks_postgres"
LAKEBASE_CATALOG = "atliq_pay_db"           # the same Postgres database, registered in Unity Catalog (read-only mirror)

# =====================================================================================
# 3. CDC: which Postgres tables are copied to bronze, and how
# =====================================================================================
CDC_TABLES = [                              # "schema.table"; no schema = public
    "users", "devices", "transactions", "complaints",
    "risk.payment_decisions",               # every APPROVE / STEP_UP / DECLINE from the fraud guard
    "risk.case_reviews",                    # analyst Approve / Reject clicks -> new training labels
    "sim.fraud_truth",                      # the simulator's answer key (only exists because the data is fake)
]
CDC_SOURCE = "uc_catalog"                   # "uc_catalog" = read via Unity Catalog | "psycopg" = connect directly
CDC_EVERY_SECONDS = 30                      # how often the live CDC loop runs in the demo

# =====================================================================================
# 4. AI + MODEL
# =====================================================================================
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"   # any chat model listed under Serving works
MAX_AI_REASONS = 100                        # ai_query explains at most this many flagged payments per run
MODEL_NAME = f"{GOLD}.fraud_model"          # registered in Unity Catalog
MODEL_ALIAS = "champion"
EXPERIMENT_NAME = "atliq-fraud-model"       # created in your user folder
FEATURES = [                                # model inputs, all built in the pipeline (gold.payment_features)
    "amount_log", "times_usual_amount", "payments_last_10m", "is_new_payee", "is_new_phone",
    "is_someone_elses_phone", "is_night", "is_to_person",
    "receiver_senders_7d", "receiver_account_age_days", "receiver_on_shared_phone", "receiver_fraud_complaints",
]

# =====================================================================================
# 5. SERVE BACK: lakehouse results copied into Postgres for millisecond lookups
# =====================================================================================
SERVE = {                                   # lakehouse table -> Postgres table
    f"{GOLD}.account_risk": "serving.account_risk",          # read by the fraud guard on every payment
    f"{GOLD}.flagged_payments": "serving.flagged_payments",  # read by the Fraud Ops app (AI reasons)
}
SERVE_KEYS = {"serving.account_risk": "payee_vpa", "serving.flagged_payments": "txn_id"}
SERVE_MODE = "direct_write"                # "synced_tables" (Lakebase feature) | "direct_write" (fallback)

# =====================================================================================
# 6. APP + SIMULATOR
# =====================================================================================
APP_NAME = "atliq-fraud-ops"
PIPELINE_NAME = "atliq-fraud-pipeline"
JOB_NAME = "atliq-fraud-refresh"
N_USERS, N_SHOPS, HISTORY_DAYS, HISTORY_PAYMENTS, SEED = 30_000, 1_500, 30, 500_000, 42
LIVE_PAYMENTS_PER_SEC, LIVE_FRAUD_PER_MIN = 5, 0.5
DEMO_VICTIM, DEMO_VICTIM_2 = "U0001234", "U0002222"        # Sneha Shetty, Krishna Tiwari (with SEED = 42)


# =====================================================================================
# Connection helper (the only code in this file): opens Postgres with a fresh OAuth token
# =====================================================================================
def pg_connect(host: str = None, endpoint: str = None, autocommit: bool = True):
    """Connect to Lakebase. Notebooks log in as you; the app logs in as its service principal."""
    import psycopg
    if os.environ.get("PG_DSN"):                                    # local testing only
        return psycopg.connect(os.environ["PG_DSN"], autocommit=autocommit)
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    token = w.postgres.generate_database_credential(endpoint=endpoint or ENDPOINT_NAME).token
    user = os.environ.get("DATABRICKS_CLIENT_ID") or w.current_user.me().user_name
    return psycopg.connect(host=host or PGHOST, dbname=PGDATABASE, user=user, password=token,
                           sslmode="require", autocommit=autocommit)
