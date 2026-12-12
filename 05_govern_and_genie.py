# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Run, govern, ask
# MAGIC
# MAGIC | Part | What | Databricks feature |
# MAGIC |---|---|---|
# MAGIC | Govern | Hide phone numbers and UPI IDs from people who shouldn't see them | Unity Catalog functions + views |
# MAGIC | Trace | See where every table comes from, Postgres to Genie | Unity Catalog lineage (automatic) |
# MAGIC | Run | Refresh everything on a schedule: CDC → pipeline → model, AI and serving | Lakeflow Jobs |
# MAGIC | Ask | The Head of Risk asks questions in plain English | AI/BI Genie |

# COMMAND ----------

from config import *

# COMMAND ----------

# MAGIC %md
# MAGIC ## Govern · mask personal data
# MAGIC Members of the `pii_readers` group see real values. Everyone else (and Genie answers they read) sees masked values.

# COMMAND ----------

spark.sql(f"""CREATE OR REPLACE FUNCTION {GOLD}.mask_upi(upi STRING) RETURNS STRING
  RETURN CASE WHEN is_account_group_member('pii_readers') THEN upi
              ELSE concat(left(upi, 3), '*****@', split(upi, '@')[1]) END""")
spark.sql(f"""CREATE OR REPLACE FUNCTION {GOLD}.mask_phone(phone STRING) RETURNS STRING
  RETURN CASE WHEN is_account_group_member('pii_readers') THEN phone ELSE concat('+91******', right(phone, 4)) END""")

# Genie reads these views: business-friendly names, masked personal data
spark.sql(f"""CREATE OR REPLACE VIEW {GOLD}.fraud_cases
  COMMENT 'Payments the model flagged in the last 48 hours, with the AI-written reason'
  AS SELECT txn_id, txn_ts, payer_name, receiver_name, {GOLD}.mask_upi(payee_vpa) AS receiver_upi,
            amount AS amount_inr, risk_score, ai_reason
     FROM {GOLD}.flagged_payments""")
spark.sql(f"""CREATE OR REPLACE VIEW {GOLD}.risky_accounts
  COMMENT 'Accounts the model believes collect stolen money (mule accounts). high = payments to them are declined'
  AS SELECT full_name, {GOLD}.mask_upi(payee_vpa) AS upi, risk_score, risk_level, senders_7d,
            received_7d AS received_7d_inr, reason
     FROM {GOLD}.account_risk""")
spark.sql(f"COMMENT ON TABLE {GOLD}.daily_summary IS 'One row per day (India time): payments, money stopped by the fraud guard, fraud, complaints'")
display(spark.table(f"{GOLD}.risky_accounts").limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Trace · lineage
# MAGIC Catalog Explorer > `atliq_gold.account_risk` > **Lineage**. You'll see the whole chain with no extra work:
# MAGIC Lakebase tables → bronze → silver → gold features → scored payments → account risk → synced back to Lakebase.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run · one scheduled Job
# MAGIC Creates (or updates) the Job: **CDC → pipeline → model, AI and serving**. It starts **paused**. Press *Run now* to test it.
# MAGIC Every run retrains the model on the newest labels, including analysts' clicks.
# MAGIC If you use synced tables, add one more task after `model_ai_serve` in the Job UI: **Database table sync** for each synced table.

# COMMAND ----------

import os
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()
folder = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
pipeline_id = next(p.pipeline_id for p in w.pipelines.list_pipelines() if p.name == PIPELINE_NAME)

settings = jobs.JobSettings(
    name=JOB_NAME,
    tasks=[
        jobs.Task(task_key="cdc", notebook_task=jobs.NotebookTask(
            notebook_path=f"{folder}/02_cdc_to_bronze", base_parameters={"loop_minutes": "0"})),
        jobs.Task(task_key="pipeline", depends_on=[jobs.TaskDependency("cdc")],
                  pipeline_task=jobs.PipelineTask(pipeline_id=pipeline_id)),
        jobs.Task(task_key="model_ai_serve", depends_on=[jobs.TaskDependency("pipeline")],
                  notebook_task=jobs.NotebookTask(notebook_path=f"{folder}/04_model_ai_and_serving")),
    ],
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 * * * ?", timezone_id="Asia/Kolkata",
                               pause_status=jobs.PauseStatus.PAUSED),       # hourly, paused (Free Edition quota)
)
existing = list(w.jobs.list(name=JOB_NAME))
if existing:
    w.jobs.reset(existing[0].job_id, settings); job_id = existing[0].job_id
else:
    job_id = w.jobs.create(name=settings.name, tasks=settings.tasks, schedule=settings.schedule).job_id
print(f"Job '{JOB_NAME}' ready: {w.config.host}/jobs/{job_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ask · AI/BI Genie
# MAGIC 1. **New > Genie space**. Name: `AtliQ Pay fraud insights`.
# MAGIC 2. Add data: `atliq_gold.daily_summary`, `atliq_gold.fraud_cases`, `atliq_gold.risky_accounts`.
# MAGIC 3. Paste the instructions printed below into **Instructions**.
# MAGIC 4. Add the sample questions. Then ask the CFO question: *"How much fraud did we stop this week?"*
# MAGIC
# MAGIC Optional dashboard: **New > Dashboard**, same 3 tables: a counter for money stopped this week, a line of fraud per day.

# COMMAND ----------

print("""You answer questions for the Head of Risk at AtliQ Pay, an Indian UPI payments app.
- Money is in Indian rupees (INR). Show amounts like Rs 1,23,456.
- "Fraud stopped" or "money stopped" = daily_summary.fraud_value_stopped_inr (fraud the guard declined or blocked).
- "Money declined" = daily_summary.money_stopped_inr (all declined payments, including false alarms).
- "This week" = the last 7 days up to and including the latest day in daily_summary. Days are in India time (Asia/Kolkata), so today's date is to_date(from_utc_timestamp(current_timestamp(), 'Asia/Kolkata')), not current_date().
- A mule account = an account that collects stolen money. See risky_accounts.
- Use fraud_cases for questions about individual flagged payments and why they were flagged.

Sample questions:
- How much fraud did we stop this week?
- Show fraud payments per day for the last 30 days.
- Which accounts have the highest risk score, and why?
- How many complaints were phishing this week?
- What were the 5 biggest flagged payments in the last 2 days?""")

# COMMAND ----------

# the answer Genie should give to the CFO question, to check it
display(spark.sql(f"""SELECT sum(fraud_value_stopped_inr) AS fraud_stopped_inr, sum(fraud_value_inr) AS fraud_attempted_inr,
                             sum(money_stopped_inr) AS all_declined_inr
                      FROM {GOLD}.daily_summary WHERE day >= current_date() - INTERVAL 6 DAYS"""))
