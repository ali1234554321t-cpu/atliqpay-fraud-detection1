# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Lakebase superpowers: branch, time travel, undo
# MAGIC
# MAGIC A normal Postgres server can't do these three things in seconds. Lakebase can, because its storage
# MAGIC is copy-on-write: a **branch** is a full copy of the database that costs nothing until you change it.
# MAGIC
# MAGIC | Scene | Real problem | Lakebase feature |
# MAGIC |---|---|---|
# MAGIC | A | "Will this stricter rule block genuine customers?" | **Branch** production, replay the last 24 hours on the copy |
# MAGIC | B | "What did Sneha's account look like before the hacker changed her email?" | **Branch from a past time** |
# MAGIC | C | Someone ran `UPDATE users SET status = 'blocked'` without a `WHERE` | Branch from 1 minute ago, copy the right values back |
# MAGIC
# MAGIC Branches are created in the UI (**Lakebase > atliq-pay > Branches > Create branch**). For each branch, paste its
# MAGIC **Host** (Connect) and **endpoint name** (Computes > copy resource name) into the widgets above. You can also paste the
# MAGIC SQL into the Lakebase SQL Editor with the branch picked.

# COMMAND ----------

# MAGIC %pip install -q "psycopg[binary]>=3.2" "databricks-sdk>=0.81.0"
# MAGIC %restart_python

# COMMAND ----------

from config import *
import pandas as pd

dbutils.widgets.text("branch_host", "")
dbutils.widgets.text("branch_endpoint", "")


def prod(query, params=None):
    """Run SQL on PRODUCTION."""
    with pg_connect() as conn:
        return pd.read_sql(query, conn, params=params) if query.lstrip().upper().startswith(("SELECT", "WITH")) \
            else conn.execute(query, params)


def branch(query, params=None):
    """Run SQL on the BRANCH in the widgets."""
    with pg_connect(dbutils.widgets.get("branch_host"), dbutils.widgets.get("branch_endpoint")) as conn:
        return pd.read_sql(query, conn, params=params) if query.lstrip().upper().startswith(("SELECT", "WITH")) \
            else conn.execute(query, params)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scene A · Test a rule on a branch
# MAGIC UI: create branch **dev-rules** from production (current data, expires in 1 day). Paste its host and endpoint above.

# COMMAND ----------

branch("SELECT count(*) AS payments, max(created_at) AS newest FROM transactions")        # same as production

# COMMAND ----------

branch("SELECT * FROM risk.replay_rules(24)")        # today's rules over the last 24 hours, graded with the answer key

# COMMAND ----------

# the Risk team's draft: "face check anything 3x the usual amount, shops included" (on the BRANCH only)
branch("UPDATE risk.rules SET value = CASE rule_key WHEN 'amount_spike_x' THEN 3 WHEN 'amount_spike_min' THEN 0 "
       "WHEN 'new_payee_rules_p2p_only' THEN 0 END WHERE rule_key IN ('amount_spike_x','amount_spike_min','new_payee_rules_p2p_only')")
display(branch("SELECT * FROM risk.replay_rules(24)"))      # watch genuine_customers_bothered jump
display(prod("SELECT rule_key, value FROM risk.rules WHERE rule_key LIKE 'amount_spike%'"))   # production untouched

# COMMAND ----------

# MAGIC %md
# MAGIC Too many genuine customers bothered, so the draft is rejected. Production never saw it. Delete the branch (or let it expire).
# MAGIC
# MAGIC ## Scene B · Time travel
# MAGIC First run the account takeover on Sneha (notebook 01, or the app's Demo page). Then:

# COMMAND ----------

prod("SELECT user_id, full_name, email, updated_at AS changed_at FROM users WHERE user_id = %s", (DEMO_VICTIM,))
# email now ends in .recover...@mail.example (the attacker's). Note changed_at.

# COMMAND ----------

# MAGIC %md
# MAGIC UI: create branch **forensics** from a **past point in time**: 2 minutes before `changed_at`. Paste its host and endpoint.

# COMMAND ----------

display(branch("SELECT user_id, full_name, email FROM users WHERE user_id = %s", (DEMO_VICTIM,)))     # her real email
display(branch("SELECT device_id, device_model, first_seen_at FROM devices WHERE user_id = %s ORDER BY first_seen_at",
               (DEMO_VICTIM,)))                                                                       # no attacker phone yet

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scene C · Undo the 2 AM mistake
# MAGIC Keep live traffic running (app Demo page), so you can watch every payment get declined.

# COMMAND ----------

safe_point = prod("SELECT now() AS t").t[0]
print("safe point:", safe_point)        # wait ~10 seconds before the next cell

# COMMAND ----------

prod("UPDATE users SET status = 'blocked'")      # meant: ... WHERE user_id = 'U0024481'. Every customer is now frozen.
prod("SELECT decision, reasons[1] AS reason, count(*) FROM risk.payment_decisions "
     "WHERE decided_at > now() - interval '1 minute' GROUP BY 1, 2")

# COMMAND ----------

# MAGIC %md
# MAGIC UI: create branch **before-mistake** from the **past point in time** printed above. Paste its host and endpoint. Then:

# COMMAND ----------

def restore_status():
    """Copy users.status from the branch back to production, only where it differs. One COPY + one UPDATE."""
    good = branch("SELECT user_id, status FROM users")
    with pg_connect(autocommit=False) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE good (user_id TEXT, status TEXT) ON COMMIT DROP")
        with cur.copy("COPY good (user_id, status) FROM STDIN") as cp:
            for row in good.itertuples(index=False, name=None):
                cp.write_row(row)
        cur.execute("UPDATE users u SET status = g.status FROM good g WHERE u.user_id = g.user_id AND u.status <> g.status")
        print(f"restored {cur.rowcount:,} customers")
        conn.commit()


restore_status()
prod("SELECT status, count(*) FROM users GROUP BY 1")      # every new payment kept, every customer active again
