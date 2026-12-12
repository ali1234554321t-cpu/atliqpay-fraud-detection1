-- =====================================================================================
-- lakebase.sql: EVERYTHING that lives inside Lakebase Postgres (the app's live database)
--
--   Part A  app tables      users, devices, transactions, complaints    (what any payments app has)
--   Part B  fraud guard     risk.* tables + risk.authorize_payment()    (checks a payment in ~1 ms)
--   Part C  review tables   what analysts click in the Fraud Ops app     (becomes training labels)
--   Part D  replay          "what would these rules have done yesterday?" (for branch testing)
--
-- Notebook 01 runs this whole file for you. Safe to run again.
-- WHY POSTGRES AND NOT DELTA? A payment needs one small read + one small write, thousands of times a
-- second, answered in milliseconds. That is OLTP, and it is what Postgres is built for.
-- =====================================================================================

-- Every table has updated_at. This trigger bumps it on every UPDATE.
-- CDC (notebook 02) asks "which rows have updated_at newer than last time?" That is the whole trick.
CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN NEW.updated_at := now(); RETURN NEW; END; $$ LANGUAGE plpgsql;

-- ================================== PART A: APP TABLES ===============================
CREATE TABLE IF NOT EXISTS users (
  user_id     TEXT PRIMARY KEY,               -- U0001234
  full_name   TEXT NOT NULL,
  phone       TEXT NOT NULL,
  email       TEXT NOT NULL,
  upi_id      TEXT NOT NULL UNIQUE,           -- sneha.shetty1234@atliq
  city        TEXT NOT NULL,
  kyc_level   TEXT NOT NULL DEFAULT 'min',    -- min | full
  status      TEXT NOT NULL DEFAULT 'active', -- active | blocked
  signup_ts   TIMESTAMPTZ NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS devices (
  device_id     TEXT PRIMARY KEY,
  user_id       TEXT NOT NULL,                -- the phone's owner
  device_model  TEXT NOT NULL,
  first_seen_at TIMESTAMPTZ NOT NULL,
  last_seen_at  TIMESTAMPTZ NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS transactions (
  txn_id         TEXT PRIMARY KEY,
  txn_ts         TIMESTAMPTZ NOT NULL,
  payer_user_id  TEXT NOT NULL,
  payee_vpa      TEXT NOT NULL,               -- people end with @atliq, shops with @apbiz
  payee_type     TEXT NOT NULL,               -- P2P (to a person) | P2M (to a shop)
  payee_name     TEXT,
  amount         NUMERIC(12,2) NOT NULL,
  device_id      TEXT NOT NULL,
  city           TEXT,
  status         TEXT NOT NULL,               -- SUCCESS | FAILED | DECLINED
  created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_txn_payer ON transactions(payer_user_id, txn_ts);
CREATE INDEX IF NOT EXISTS ix_txn_pair  ON transactions(payer_user_id, payee_vpa);
CREATE INDEX IF NOT EXISTS ix_txn_payee ON transactions(payee_vpa, txn_ts);
CREATE TABLE IF NOT EXISTS complaints (
  complaint_id TEXT PRIMARY KEY,
  txn_id       TEXT NOT NULL,
  user_id      TEXT NOT NULL,
  raised_at    TIMESTAMPTZ NOT NULL,
  channel      TEXT NOT NULL,                 -- app_chat | email | call_note
  message      TEXT NOT NULL,                 -- messy free text, written by the customer
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- the simulator's answer key. NOT part of a real app, never used by the guard. Used only to grade.
CREATE SCHEMA IF NOT EXISTS sim;
CREATE TABLE IF NOT EXISTS sim.fraud_truth (
  txn_id      TEXT PRIMARY KEY,
  pattern     TEXT NOT NULL,                  -- account_takeover | phishing | mule_cashout
  incident_id TEXT NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS sim.actors   (actor_id TEXT PRIMARY KEY, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sim.settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);

-- ================================== PART B: FRAUD GUARD ==============================
CREATE SCHEMA IF NOT EXISTS risk;
CREATE SCHEMA IF NOT EXISTS serving;          -- filled from the lakehouse (synced tables), read by the guard

-- the limits the Risk team can change from the app. The next payment uses the new value.
CREATE TABLE IF NOT EXISTS risk.rules (
  rule_key    TEXT PRIMARY KEY,
  value       NUMERIC NOT NULL,
  description TEXT NOT NULL,
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
INSERT INTO risk.rules (rule_key, value, description) VALUES
  ('max_txn_10m',              5,     'Face check if the customer made this many payments in 10 minutes'),
  ('new_device_hours',         24,    'A phone first seen within this many hours counts as new'),
  ('new_device_amount_limit',  10000, 'Face check above this amount from a new phone'),
  ('night_new_payee_limit',    5000,  'Face check above this amount at night (12 to 5 AM) to someone never paid'),
  ('amount_spike_x',           10,    'Face check if the amount is this many times the usual, to someone new'),
  ('amount_spike_min',         10000, 'The unusual-amount check only applies above this amount'),
  ('new_payee_rules_p2p_only', 1,     '1 = night and unusual-amount checks only for payments to people'),
  ('min_history_payments',     3,     'The unusual-amount check needs this many past payments')
ON CONFLICT (rule_key) DO NOTHING;

CREATE TABLE IF NOT EXISTS risk.payee_blocklist (     -- Block / Reject in the app
  payee_vpa TEXT PRIMARY KEY,
  reason    TEXT NOT NULL,
  added_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS risk.payment_decisions (   -- every decision the guard makes (audit + lakehouse)
  decision_id BIGSERIAL PRIMARY KEY,
  decided_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  user_id     TEXT NOT NULL,
  payee_vpa   TEXT NOT NULL,
  amount      NUMERIC(12,2) NOT NULL,
  device_id   TEXT,
  decision    TEXT NOT NULL,                  -- APPROVE | STEP_UP | DECLINE
  reasons     TEXT[] NOT NULL,
  latency_ms  NUMERIC(8,3),
  txn_id      TEXT,                           -- filled in once the payment row is written
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_decisions_time ON risk.payment_decisions(decided_at);
CREATE INDEX IF NOT EXISTS ix_decisions_txn  ON risk.payment_decisions(txn_id);

-- ================================== PART C: REVIEW TABLES ============================
CREATE TABLE IF NOT EXISTS risk.case_reviews (        -- Approve / Reject on a flagged payment
  txn_id      TEXT PRIMARY KEY,
  verdict     TEXT NOT NULL CHECK (verdict IN ('genuine', 'fraud')),
  reviewed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS risk.account_reviews (     -- Dismiss on a risky account: the guard stops using the model for it
  payee_vpa   TEXT PRIMARY KEY,
  verdict     TEXT NOT NULL CHECK (verdict = 'cleared'),
  reviewed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- updated_at trigger + index on every table that CDC reads
DO $$
DECLARE t TEXT;
BEGIN
  FOREACH t IN ARRAY ARRAY['users','devices','transactions','complaints','risk.payment_decisions',
                           'risk.case_reviews','sim.fraud_truth'] LOOP
    EXECUTE format('DROP TRIGGER IF EXISTS trg_updated ON %s', t);
    EXECUTE format('CREATE TRIGGER trg_updated BEFORE UPDATE ON %s FOR EACH ROW EXECUTE FUNCTION set_updated_at()', t);
    EXECUTE format('CREATE INDEX IF NOT EXISTS %s ON %s(updated_at)', 'ix_upd_' || replace(t, '.', '_'), t);
  END LOOP;
END $$;

-- -------------------------------------------------------------------------------------
-- evaluate_payment: the decision logic. Reads only, writes nothing.
-- p_at lets us REPLAY old payments with today's rules (Part D).
-- -------------------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION risk.evaluate_payment(
  p_user TEXT, p_amount NUMERIC, p_payee TEXT, p_device TEXT, p_at TIMESTAMPTZ DEFAULT now()
) RETURNS TABLE (decision TEXT, reasons TEXT[])
LANGUAGE plpgsql STABLE AS $$
DECLARE
  r JSONB;                                        -- all rules in one read
  v_status TEXT; v_level TEXT; v_score INT;
  v_cnt_10m INT; v_avg NUMERIC; v_hist INT;
  v_dev_first TIMESTAMPTZ; v_dev_owner TEXT;
  v_new_payee BOOLEAN; v_hour INT; v_to_person BOOLEAN; v_mins INT;
  v_decision TEXT := 'APPROVE';
  v_reasons TEXT[] := ARRAY[]::TEXT[];
  rupees TEXT := '₹' || to_char(p_amount, 'FM99,99,99,999');
BEGIN
  SELECT jsonb_object_agg(rule_key, value) INTO r FROM risk.rules;

  -- 1. HARD STOPS: the fraud team's own decisions ------------------------------------
  SELECT u.status INTO v_status FROM users u WHERE u.user_id = p_user;
  IF v_status = 'blocked' THEN
    RETURN QUERY SELECT 'DECLINE'::TEXT, ARRAY['Customer account is frozen'::TEXT]; RETURN;
  END IF;
  IF EXISTS (SELECT 1 FROM risk.payee_blocklist b WHERE b.payee_vpa = p_payee) THEN
    RETURN QUERY SELECT 'DECLINE'::TEXT, ARRAY['Receiver is blocked by the fraud team'::TEXT]; RETURN;
  END IF;

  -- 2. THE LAKEHOUSE'S OPINION: model risk score, synced into serving.account_risk ---------
  --    (skipped until the first sync, and for accounts an analyst cleared)
  IF to_regclass('serving.account_risk') IS NOT NULL
     AND NOT EXISTS (SELECT 1 FROM risk.account_reviews a WHERE a.payee_vpa = p_payee) THEN
    EXECUTE 'SELECT risk_level, risk_score FROM serving.account_risk WHERE payee_vpa = $1'
      INTO v_level, v_score USING p_payee;
    IF v_level = 'high' THEN
      RETURN QUERY SELECT 'DECLINE'::TEXT,
        ARRAY[format('AI model: receiver looks like a mule account (risk %s/100)', v_score)]; RETURN;
    ELSIF v_level = 'medium' THEN
      v_decision := 'STEP_UP';
      v_reasons := v_reasons || format('AI model: receiver is on the watch list (risk %s/100)', v_score);
    END IF;
  END IF;

  -- 3. FRESH SIGNALS: read from the live tables, right now ----------------------------
  SELECT count(*) INTO v_cnt_10m FROM transactions t
   WHERE t.payer_user_id = p_user AND t.txn_ts >= p_at - interval '10 minutes' AND t.txn_ts < p_at;
  SELECT avg(t.amount), count(*) INTO v_avg, v_hist FROM transactions t
   WHERE t.payer_user_id = p_user AND t.status = 'SUCCESS'
     AND t.txn_ts >= p_at - interval '30 days' AND t.txn_ts < p_at;
  SELECT d.first_seen_at, d.user_id INTO v_dev_first, v_dev_owner FROM devices d WHERE d.device_id = p_device;
  v_new_payee := NOT EXISTS (SELECT 1 FROM transactions t
                             WHERE t.payer_user_id = p_user AND t.payee_vpa = p_payee AND t.txn_ts < p_at);
  v_hour := extract(hour FROM p_at AT TIME ZONE 'Asia/Kolkata');
  v_to_person := p_payee NOT LIKE '%@apbiz' OR (r->>'new_payee_rules_p2p_only')::NUMERIC = 0;

  IF v_cnt_10m >= (r->>'max_txn_10m')::NUMERIC THEN
    v_decision := 'STEP_UP';
    v_reasons := v_reasons || format('%s payments in the last 10 minutes', v_cnt_10m);
  END IF;
  IF (v_dev_first IS NULL OR v_dev_first > p_at - make_interval(hours => (r->>'new_device_hours')::INT))
     AND p_amount > (r->>'new_device_amount_limit')::NUMERIC THEN
    v_decision := 'STEP_UP';
    v_mins := round(extract(epoch FROM p_at - coalesce(v_dev_first, p_at)) / 60);
    v_reasons := v_reasons || format('New phone (first used %s) sending %s',
                   CASE WHEN v_mins < 1 THEN 'just now' WHEN v_mins < 120 THEN v_mins || ' min ago'
                        ELSE round(v_mins / 60.0) || ' hours ago' END, rupees);
  END IF;
  IF v_dev_owner IS NOT NULL AND v_dev_owner <> p_user THEN
    v_decision := CASE WHEN v_new_payee THEN 'DECLINE' ELSE 'STEP_UP' END;
    v_reasons := v_reasons || 'Paying from a phone that belongs to another customer'::TEXT;
  END IF;
  IF v_to_person AND v_new_payee AND v_hour BETWEEN 0 AND 4 AND p_amount > (r->>'night_new_payee_limit')::NUMERIC THEN
    v_decision := CASE WHEN v_decision = 'DECLINE' THEN 'DECLINE' ELSE 'STEP_UP' END;
    v_reasons := v_reasons || format('Late-night payment (%s AM) of %s to someone never paid before',
                                     CASE WHEN v_hour = 0 THEN 12 ELSE v_hour END, rupees);
  END IF;
  IF v_to_person AND v_new_payee AND v_hist >= (r->>'min_history_payments')::NUMERIC AND v_avg > 0
     AND p_amount > (r->>'amount_spike_x')::NUMERIC * v_avg AND p_amount >= (r->>'amount_spike_min')::NUMERIC THEN
    v_decision := CASE WHEN v_decision = 'DECLINE' THEN 'DECLINE' ELSE 'STEP_UP' END;
    v_reasons := v_reasons || format('%s is %s times the usual amount, to someone new', rupees, round(p_amount / v_avg));
  END IF;

  RETURN QUERY SELECT v_decision, v_reasons;
END $$;

-- -------------------------------------------------------------------------------------
-- authorize_payment: what the payments backend calls BEFORE moving money.
-- Decides, logs the decision with its speed, returns it.
-- -------------------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION risk.authorize_payment(p_user TEXT, p_amount NUMERIC, p_payee TEXT, p_device TEXT)
RETURNS TABLE (decision TEXT, reasons TEXT[], decision_id BIGINT, latency_ms NUMERIC)
LANGUAGE plpgsql VOLATILE AS $$
DECLARE t0 TIMESTAMPTZ := clock_timestamp(); v_d TEXT; v_r TEXT[]; v_id BIGINT; v_ms NUMERIC;
BEGIN
  SELECT e.decision, e.reasons INTO v_d, v_r FROM risk.evaluate_payment(p_user, p_amount, p_payee, p_device) e;
  v_ms := round((extract(epoch FROM clock_timestamp() - t0) * 1000)::NUMERIC, 3);
  INSERT INTO risk.payment_decisions (user_id, payee_vpa, amount, device_id, decision, reasons, latency_ms)
  VALUES (p_user, p_payee, p_amount, p_device, v_d, v_r, v_ms)
  RETURNING payment_decisions.decision_id INTO v_id;
  RETURN QUERY SELECT v_d, v_r, v_id, v_ms;
END $$;

-- ================================== PART D: REPLAY ===================================
-- Run today's rules over the last N hours of real payments and grade them with the answer key.
-- Use it on a BRANCH (notebook 06) before you change a rule in production.
CREATE OR REPLACE FUNCTION risk.replay_rules(p_hours INT DEFAULT 24)
RETURNS TABLE (decision TEXT, payments BIGINT, fraud_caught BIGINT, genuine_customers_bothered BIGINT)
LANGUAGE sql STABLE AS $$
  WITH e AS (
    SELECT t.txn_id, t.payer_user_id, x.decision
    FROM transactions t
    CROSS JOIN LATERAL risk.evaluate_payment(t.payer_user_id, t.amount, t.payee_vpa, t.device_id, t.txn_ts) x
    WHERE t.created_at > (SELECT max(created_at) FROM transactions) - make_interval(hours => p_hours)
      AND t.txn_ts <= now())
  SELECT e.decision, count(*), count(f.txn_id),
         count(DISTINCT e.payer_user_id) FILTER (WHERE f.txn_id IS NULL AND e.decision <> 'APPROVE')
  FROM e LEFT JOIN sim.fraud_truth f ON f.txn_id = e.txn_id
  GROUP BY 1 ORDER BY 1;
$$;

CREATE OR REPLACE FUNCTION risk.replay_reasons(p_hours INT DEFAULT 24)
RETURNS TABLE (reason TEXT, hits BIGINT, fraud BIGINT)
LANGUAGE sql STABLE AS $$
  WITH e AS (
    SELECT t.txn_id, x.reasons
    FROM transactions t
    CROSS JOIN LATERAL risk.evaluate_payment(t.payer_user_id, t.amount, t.payee_vpa, t.device_id, t.txn_ts) x
    WHERE t.created_at > (SELECT max(created_at) FROM transactions) - make_interval(hours => p_hours)
      AND t.txn_ts <= now())
  SELECT regexp_replace(r, '(₹)?[0-9][0-9,.]*', 'N', 'g'), count(*), count(f.txn_id)
  FROM e CROSS JOIN LATERAL unnest(e.reasons) r LEFT JOIN sim.fraud_truth f ON f.txn_id = e.txn_id
  GROUP BY 1 ORDER BY 2 DESC;
$$;
