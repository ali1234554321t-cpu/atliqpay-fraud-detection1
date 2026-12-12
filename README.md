# AtliQ Pay: Real-Time UPI Fraud Detection on Databricks

An end-to-end data engineering project that stops payment fraud **before the money moves**. A fast rule-based guard decides in about 2 ms inside Postgres (Databricks Lakebase), while a Lakehouse pipeline and an ML model learn from history and teach the guard.

> **Credit:** This project follows the Databricks Lakebase/Lakehouse tutorial by [Codebasics](https://www.youtube.com/watch?v=2BkUARkg85Q), built for an imaginary company, AtliQ Pay. I built and ran it myself on Databricks Free Edition. See [What I changed and learned](#what-i-changed-and-learned) for my own fixes. The original tutorial README is kept in `docs/original-tutorial-README.md`.

> **Data note:** All data is **simulated** (`simulator.py`). Model metrics below describe performance on synthetic data and say nothing about real-world fraud detection.

## The problem

Nightly batch jobs catch UPI fraud (account takeover, phishing, mule accounts) hours too late. By then the money has already left. The system has to decide while the payment is happening.

## Architecture

```
 Payment ──► LAKEBASE (Postgres, OLTP)
              risk.authorize_payment()  ──► APPROVE / STEP_UP / DECLINE  (~2 ms)
                   │                                   ▲
                   │ CDC (watermarks)                  │ risk tables synced back
                   ▼                                   │
            LAKEHOUSE (Delta, OLAP)                    │
     bronze ──► silver ──► gold (features)             │
                              │                        │
                              ▼                        │
                 Logistic regression (MLflow,          │
                 Unity Catalog, @champion) ────────────┘
                 + ai_query: plain-English reasons
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
     Fraud Ops app (Streamlit,         Genie space for the
     Databricks Apps) for analysts     Head of Risk / CFO
```

| Layer | What it does | Files |
|---|---|---|
| Lakebase | App database + the fraud guard (a Postgres function) | `lakebase.sql`, `01_lakebase_app_database.py` |
| Simulator | Generates 30,000 users, ~473k payments, and injected fraud | `simulator.py` |
| CDC | Pulls only changed rows into bronze using a watermark | `02_cdc_to_bronze.py` |
| Pipeline | Bronze → silver (with quarantine for bad rows) → gold features, plus AI classification of complaints | `03_pipeline.py` |
| Model | Trains, tracks (MLflow), registers, and scores; `ai_query` writes the reasons; results go back to Lakebase | `04_model_ai_and_serving.py` |
| Governance + Genie | Masking functions, business views, Genie instructions | `05_govern_and_genie.py` |
| App | Fraud Ops: overview, review queue, risky accounts, editable rules | `app.py`, `app.yaml` |

## Results (on simulated data)

- Guard decision latency: **~2.3 ms** per payment.
- Data: 30,000 users, 473,014 payments, 20 mule accounts found by the model.
- Logistic regression on 12 features: average precision **0.998**, precision **0.916**, recall **1.0** (250 of 250 fraud cases in the test set, 23 false alarms).
- Before/after demo: a Rs 4,500 payment to a mule account was **approved** before the lakehouse results were synced back and **declined** afterwards (`AI model: receiver looks like a mule account`).
- Genie answers "How much fraud did we stop this week?" with Rs 48,239, matching a manual SQL check.

Screenshots: add yours to `images/` (pipeline graph, Fraud Ops app, MLflow run, Genie answer).

## How to run

1. Create a Databricks Free Edition workspace.
2. Import this folder into your workspace (Git folder or zip import).
3. Create a Lakebase project named `atliq-pay`. Put its host and compute resource name in `config.py` (`PGHOST`, `ENDPOINT_NAME`). Do not commit your real values.
4. Run the notebooks in order: `01` → register the Lakebase database in Unity Catalog as `atliq_pay_db` → `02` → create the pipeline from `03_pipeline.py` (root folder = this folder) → `04` → `05`.
5. Create the `atliq-fraud-ops` app, deploy from this folder, and grant its service principal access to Postgres (the last cell of notebook 01).
6. Create a Genie space on `daily_summary`, `fraud_cases`, `risky_accounts` and paste the instructions printed by notebook 05.

## What I changed and learned

- **MLflow serialization error.** Spark returns `Decimal` columns; MLflow could not JSON-serialize the `input_example`, so the model was logged but never got its `champion` alias. Fix: cast the feature columns to `float` before training.
- **Serving back to Lakebase.** I used the notebook's built-in `direct_write` mode instead of Lakebase Synced Tables to keep the setup simple. It copies the risk tables into Postgres in a single transaction so the guard never sees an empty table. Synced tables remain the production-style option (`SERVE_MODE = "synced_tables"`), which I did not try.
- **Genie returned Rs 0.** `daily_summary` buckets days in India time, while Genie treated "today" as the UTC date and dropped the latest day. I verified this with a direct SQL query, then fixed the Genie instructions to use the India-time date. Lesson: time zones are a classic source of wrong dashboard numbers, and an LLM will confidently explain a wrong number, so verify against SQL.
- **Operational details.** Pipeline root folder must be the project folder or `import config` fails; the Lakebase compute scales to zero; Free Edition has daily compute quotas.

## Limitations

- Simulated data and a simple, interpretable model. Real fraud systems face concept drift, label delay, and adversaries.
- The scheduled refresh job in `05_govern_and_genie.py` failed to create in my workspace (it could not find the pipeline by name), so I skipped it and ran each stage manually.
- No automated tests.
- ### Screenshots

**Pipeline (bronze → silver → gold)**

![Pipeline graph](images/pipline.png)

**Model metrics and feature weights (MLflow)**

![Model weights and metrics](images/MLFLOW.png)

**Fraud Ops app: overview**

![Fraud Ops overview](images/overview.png)

**Review queue**

![Review queue](images/review%20qeueu.png)

**Risky accounts**

![Risky accounts](images/Risk%20acount.png)

**Editable guard rules**

![Rules](images/Rules.png)

**Demo page**

![Demo](images/Demo.png)

**Genie answering the CFO question**

![Genie answer](images/genie%201.png)
![Architecture](images/architecture.png)

## Skills demonstrated

OLTP vs OLAP design, Postgres functions, CDC with watermarks, medallion architecture with data-quality quarantine, declarative pipelines, MLflow and Unity Catalog model registry, reverse ETL back to an operational database, Databricks Apps, Unity Catalog governance (masking), and natural-language analytics with Genie.
