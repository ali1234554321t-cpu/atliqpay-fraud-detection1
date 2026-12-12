"""
app.py · AtliQ Pay Fraud Ops (Databricks App). Every screen reads and writes LAKEBASE Postgres directly:
the same database the payments run on, so a click here changes the very next payment.

  Overview        live numbers from the guard's decision log (risk.payment_decisions)
  Review queue    flagged payments + the AI's reason. Approve (genuine) / Reject (fraud: block the receiver)
  Risky accounts  the model's risk list, served back from the lakehouse. Block / Dismiss / Unblock
  Rules           the guard's limits. Saved values apply to the next payment, no deploy
  Demo            plays the phone app: live traffic, start a fraud, try a payment (not part of a real ops tool)
"""
import threading
import time

import altair as alt
import pandas as pd
import streamlit as st

import config
import simulator

st.set_page_config(page_title="AtliQ Pay · Fraud Ops", page_icon="🛡️", layout="wide")
st.markdown("""<style>
  .block-container {padding-top: 3rem; max-width: 1180px;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
  .amount {font-size: 1.2rem; font-weight: 700;}
  .muted {color: #94A3B8; font-size: 0.85rem;}
  .why {color: #334155; font-style: italic;}
</style>""", unsafe_allow_html=True)


# ============================== Lakebase: one shared connection ==============================
@st.cache_resource
def _db():
    return {"conn": None, "since": 0.0, "lock": threading.Lock()}


def q(sql, params=None):
    """Run SQL on Lakebase. Returns a DataFrame for SELECTs. Reconnects with a fresh OAuth token when needed."""
    db = _db()
    with db["lock"]:
        for attempt in (1, 2):
            try:
                if db["conn"] is None or db["conn"].closed or time.time() - db["since"] > 40 * 60:
                    db["conn"], db["since"] = config.pg_connect(), time.time()
                with db["conn"].cursor() as cur:
                    cur.execute(sql, params)
                    if cur.description:
                        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
                    return None
            except Exception:
                db["conn"] = None
                if attempt == 2:
                    raise


def exists(table):
    return bool(q("SELECT to_regclass(%s) IS NOT NULL AS ok", (table,)).ok[0])


def lakebase(reads, writes=None):
    """Small footer: what this screen does with Lakebase (handy when teaching)."""
    st.caption(f":material/database: **Lakebase** · reads `{reads}`" + (f" · writes `{writes}`" if writes else ""))


# ============================== formatting ==============================
def rupees(x):
    s = f"{abs(int(round(float(x or 0))))}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        s = ",".join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1]) + "," + tail
    return "₹" + s


def ago(ts):
    secs = time.time() - pd.Timestamp(ts).timestamp()
    return "just now" if secs < 60 else f"{int(secs // 60)} min ago" if secs < 3600 else \
        f"{int(secs // 3600)} h ago" if secs < 86400 else f"{int(secs // 86400)} d ago"


CHIPS = [("AI model", "AI: mule account"), ("watch list", "AI: watch list"), ("payments in the last", "Too many payments"),
         ("New phone", "New phone"), ("another customer", "Someone else's phone"), ("Late-night", "Late night"),
         ("usual amount", "Unusual amount")]


def chips(reasons):
    found = [label for key, label in CHIPS if any(key in r for r in (reasons or []))]
    return " ".join(f":gray-badge[{c}]" for c in found)


def header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)


OPEN_GUARD_FLAGS = """
  SELECT d.txn_id, d.decided_at AS at, d.decision AS source, d.amount, d.user_id, d.payee_vpa, d.reasons
  FROM risk.payment_decisions d
  WHERE d.decision <> 'APPROVE' AND d.txn_id IS NOT NULL AND d.decided_at > now() - interval '24 hours'
    AND d.reasons[1] NOT IN ('Customer account is frozen', 'Receiver is blocked by the fraud team')"""
OPEN_MODEL_FLAGS = """
  SELECT f.txn_id, f.txn_ts, 'MODEL', f.amount::numeric, f.payer_user_id, f.payee_vpa, ARRAY[]::text[]
  FROM serving.flagged_payments f"""


def open_cases_sql():
    union = OPEN_GUARD_FLAGS + (" UNION ALL " + OPEN_MODEL_FLAGS if exists("serving.flagged_payments") else "")
    return f"""WITH c AS ({union}),
               one AS (SELECT DISTINCT ON (txn_id) * FROM c ORDER BY txn_id, source <> 'MODEL')
               SELECT * FROM one WHERE NOT EXISTS (SELECT 1 FROM risk.case_reviews r WHERE r.txn_id = one.txn_id)"""


# ============================== pages ==============================
def overview():
    header("Overview", "Every payment is checked inside Lakebase before the money moves. The lakehouse learns and sends risk back.")
    k = q("""SELECT count(*) AS n, count(*) FILTER (WHERE decision = 'DECLINE') AS blocked,
                    count(*) FILTER (WHERE decision = 'STEP_UP') AS face,
                    coalesce(sum(amount) FILTER (WHERE decision = 'DECLINE'), 0) AS protected,
                    coalesce(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95
             FROM risk.payment_decisions WHERE decided_at > now() - interval '1 hour'""").iloc[0]
    risk = q("SELECT count(*) AS n, max(scored_at) AS at FROM serving.account_risk").iloc[0] \
        if exists("serving.account_risk") else None

    # the whole system in one row
    a, b, c = st.columns(3)
    with a.container(border=True):
        st.markdown("**① Payment arrives**")
        st.caption(f"{int(k.n):,} in the last hour")
    with b.container(border=True):
        st.markdown("**② Lakebase decides**")
        st.caption(f"in {float(k.p95):.1f} ms · approve, face check or block")
    with c.container(border=True):
        st.markdown("**③ Lakehouse learns**")
        st.caption(f"{int(risk.n)} risky accounts sent back · {ago(risk['at'])}" if risk is not None and risk.n
                   else "risk list not synced yet")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Payments checked (1 h)", f"{int(k.n):,}", border=True)
    m2.metric("Blocked", f"{int(k.blocked):,}", border=True)
    m3.metric("Sent for face check", f"{int(k.face):,}", border=True)
    m4.metric("Money protected", rupees(k.protected), border=True)

    raw = q("""SELECT decided_at, decision FROM risk.payment_decisions
               WHERE decided_at > now() - interval '1 hour' AND decision <> 'APPROVE'""")
    slots = pd.date_range(end=pd.Timestamp.now(tz="Asia/Kolkata").floor("5min"), periods=12, freq="5min")
    counts = pd.DataFrame()
    if raw is not None and len(raw):
        raw["slot"] = pd.to_datetime(raw.decided_at, utc=True).dt.tz_convert("Asia/Kolkata").dt.floor("5min")
        raw["type"] = raw.decision.map({"STEP_UP": "Face check", "DECLINE": "Blocked"})
        counts = raw.groupby(["slot", "type"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=slots, columns=["Face check", "Blocked"], fill_value=0)
    counts.index = counts.index.strftime("%H:%M")
    long = counts.reset_index(names="time").melt("time", var_name="type", value_name="payments")
    with st.container(border=True):
        st.markdown("**Flagged payments, last hour**")
        st.altair_chart(alt.Chart(long).mark_bar(size=26, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("time:O", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("payments:Q", title=None, axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("type:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Face check", "Blocked"], range=["#F59E0B", "#EF4444"])),
            tooltip=["time", "type", "payments"]).properties(height=230), width="stretch")

    waiting = int(q(f"SELECT count(*) AS n FROM ({open_cases_sql()}) x").n[0])
    with st.container(border=True):
        l, r = st.columns([4, 1.4], vertical_alignment="center")
        l.markdown(f"**{waiting:,} payments** are waiting for review" if waiting else ":material/task_alt: Nothing to review")
        if waiting:
            r.page_link(PAGES["review"], label="Open review queue", icon=":material/arrow_forward:")
    lakebase("risk.payment_decisions, serving.account_risk")


def review():
    header("Review queue", "Payments the guard or the AI model flagged. Approve if genuine, reject if fraud.")
    cases = q(f"""SELECT c.*, p.full_name AS payer, coalesce(u.full_name, t.payee_name, c.payee_vpa) AS receiver,
                         t.status {', f.ai_reason' if exists('serving.flagged_payments') else ', NULL AS ai_reason'}
                  FROM ({open_cases_sql()}) c
                  JOIN users p ON p.user_id = c.user_id
                  LEFT JOIN users u ON u.upi_id = c.payee_vpa
                  LEFT JOIN transactions t ON t.txn_id = c.txn_id
                  {'LEFT JOIN serving.flagged_payments f ON f.txn_id = c.txn_id' if exists('serving.flagged_payments') else ''}
                  ORDER BY c.at DESC LIMIT 15""")

    def approve(txn_id, who):
        q("INSERT INTO risk.case_reviews (txn_id, verdict) VALUES (%s, 'genuine') ON CONFLICT (txn_id) DO NOTHING", (txn_id,))
        st.toast(f"Approved. {who}'s payment marked genuine.", icon=":material/check_circle:")

    def reject(txn_id, payee_vpa, receiver):
        q("INSERT INTO risk.payee_blocklist (payee_vpa, reason) VALUES (%s, 'Confirmed fraud in review') "
          "ON CONFLICT DO NOTHING", (payee_vpa,))
        q(f"""INSERT INTO risk.case_reviews (txn_id, verdict)
              SELECT txn_id, 'fraud' FROM ({open_cases_sql()}) c WHERE c.payee_vpa = %s OR c.txn_id = %s
              ON CONFLICT (txn_id) DO NOTHING""", (payee_vpa, txn_id))
        st.toast(f"Rejected. {receiver} is blocked.", icon=":material/block:")

    if cases is None or not len(cases):
        with st.container(border=True):
            st.markdown("#### :material/task_alt: All clear")
            st.caption("Nothing waiting for review.")
    for r in (cases.itertuples() if cases is not None else []):
        with st.container(border=True):
            a, b, c, d = st.columns([1.7, 4, 1.6, 2.2], vertical_alignment="center")
            a.markdown(f"<div class='amount'>{rupees(r.amount)}</div><div class='muted'>{ago(r.at)}</div>",
                       unsafe_allow_html=True)
            b.markdown(f"**{r.payer}** → {r.receiver}")
            if isinstance(r.ai_reason, str) and r.ai_reason:       # the LLM's sentence, when the model flagged it
                b.markdown(f"<div class='why'>{r.ai_reason}</div>", unsafe_allow_html=True)
            else:
                b.markdown(chips(r.reasons) or ":gray-badge[Flagged]")
            c.markdown({"DECLINE": ":red-badge[:material/block: Blocked]", "STEP_UP": ":orange-badge[:material/face: Face check]"}
                       .get(r.source, ":violet-badge[:material/auto_awesome: AI model]"))
            ok, no = d.columns(2)
            ok.button("Approve", key=f"a{r.txn_id}", icon=":material/check:", width="stretch",
                      on_click=approve, args=(r.txn_id, r.payer), help="Genuine. Close the case.")
            no.button("Reject", key=f"r{r.txn_id}", icon=":material/close:", type="primary", width="stretch",
                      on_click=reject, args=(r.txn_id, r.payee_vpa, r.receiver), help="Fraud. Block the receiver.")
    lakebase("risk.payment_decisions, serving.flagged_payments", "risk.case_reviews, risk.payee_blocklist")
    st.caption("Every Approve / Reject is copied to the lakehouse by CDC and becomes a training label for the next model.")


def accounts():
    header("Risky accounts", "Accounts the AI model believes collect stolen money (mule accounts), sent back from the lakehouse.")
    view = st.segmented_control("View", ["To review", "Blocked"], default="To review", label_visibility="collapsed",
                                key="acc_view") or "To review"

    def block(vpa, name):
        q("INSERT INTO risk.payee_blocklist (payee_vpa, reason) VALUES (%s, 'Mule account (AI model)') "
          "ON CONFLICT DO NOTHING", (vpa,))
        st.toast(f"{name} is blocked.", icon=":material/block:")

    def dismiss(vpa, name):
        q("INSERT INTO risk.account_reviews (payee_vpa, verdict) VALUES (%s, 'cleared') ON CONFLICT DO NOTHING", (vpa,))
        st.toast(f"{name} dismissed. The guard will stop using the model for this account.", icon=":material/check_circle:")

    def unblock(vpa, name):
        q("DELETE FROM risk.payee_blocklist WHERE payee_vpa = %s", (vpa,))
        st.toast(f"{name} unblocked.", icon=":material/lock_open:")

    if view == "To review":
        if not exists("serving.account_risk"):
            st.info("The risk list appears here after notebook 04 serves it to Lakebase.")
            rows = None
        else:
            rows = q("""SELECT a.* FROM serving.account_risk a
                        WHERE NOT EXISTS (SELECT 1 FROM risk.payee_blocklist b WHERE b.payee_vpa = a.payee_vpa)
                          AND NOT EXISTS (SELECT 1 FROM risk.account_reviews r WHERE r.payee_vpa = a.payee_vpa)
                        ORDER BY a.risk_score DESC, a.payee_vpa LIMIT 25""")
            if not len(rows):
                st.success("No risky accounts waiting.")
        for r in (rows.itertuples() if rows is not None else []):
            with st.container(border=True):
                a, b, c = st.columns([2.4, 4.6, 2.2], vertical_alignment="center")
                a.markdown(f"**{r.full_name}**")
                a.caption(r.payee_vpa)
                level = ":red-badge[High risk" if r.risk_level == "high" else ":orange-badge[Medium risk"
                b.markdown(f"{level} · {r.risk_score}/100]  <span class='muted'>received {rupees(r.received_7d)} "
                           f"from {int(r.senders_7d)} people this week</span>", unsafe_allow_html=True)
                b.markdown(f"<div class='why'>{r.reason}</div>", unsafe_allow_html=True)
                x, y = c.columns(2)
                x.button("Block", key=f"b{r.payee_vpa}", icon=":material/block:", type="primary", width="stretch",
                         on_click=block, args=(r.payee_vpa, r.full_name))
                y.button("Dismiss", key=f"d{r.payee_vpa}", width="stretch", on_click=dismiss, args=(r.payee_vpa, r.full_name),
                         help="Genuine account. Stop flagging it.")
    else:
        rows = q("""SELECT b.payee_vpa, coalesce(u.full_name, b.payee_vpa) AS name, b.reason, b.added_at
                    FROM risk.payee_blocklist b LEFT JOIN users u ON u.upi_id = b.payee_vpa ORDER BY b.added_at DESC""")
        if not len(rows):
            st.info("Nobody is blocked.")
        for r in rows.itertuples():
            with st.container(border=True):
                a, b, c = st.columns([2.4, 4.6, 2.2], vertical_alignment="center")
                a.markdown(f"**{r.name}**")
                a.caption(r.payee_vpa)
                b.markdown(f":red-badge[:material/block: Blocked] <span class='muted'>{r.reason} · {ago(r.added_at)}</span>",
                           unsafe_allow_html=True)
                c.button("Unblock", key=f"u{r.payee_vpa}", icon=":material/lock_open:", width="stretch",
                         on_click=unblock, args=(r.payee_vpa, r.name))
    lakebase("serving.account_risk (synced from the lakehouse)", "risk.payee_blocklist, risk.account_reviews")


def rules():
    header("Rules", "The limits the guard uses. Saved changes apply to the very next payment.")
    v = dict(q("SELECT rule_key, value FROM risk.rules").itertuples(index=False))
    groups = [("Speed", [("max_txn_10m", "Max payments in 10 minutes", 1)]),
              ("New phone", [("new_device_hours", "A phone is new for (hours)", 1),
                             ("new_device_amount_limit", "Face check above (₹)", 1000)]),
              ("New receiver", [("night_new_payee_limit", "Late-night limit, 12 to 5 AM (₹)", 1000),
                                ("amount_spike_x", "Unusual amount: times the usual", 1),
                                ("amount_spike_min", "Unusual amount: only above (₹)", 1000)])]
    with st.form("rules", border=False):
        new = {}
        for col, (title, items) in zip(st.columns(3), groups):
            with col.container(border=True):
                st.markdown(f"**{title}**")
                for key, label, step in items:
                    new[key] = st.number_input(label, min_value=0, step=step, value=int(v[key]), key=f"r_{key}")
        shops = st.toggle("Also check payments to shops", value=float(v["new_payee_rules_p2p_only"]) == 0)
        new["new_payee_rules_p2p_only"] = 0 if shops else 1
        saved = st.form_submit_button("Save changes", type="primary", icon=":material/save:")
    if saved:
        changed = {k: x for k, x in new.items() if float(x) != float(v[k])}
        for k, x in changed.items():
            q("UPDATE risk.rules SET value = %s, updated_at = now() WHERE rule_key = %s", (float(x), k))
        st.toast(f"Saved {len(changed)} change(s). Live now." if changed else "No changes.", icon=":material/check_circle:")
    lakebase("risk.rules", "risk.rules")


@st.cache_resource
def simulation():
    """The fake phone app (one per app process). Its own Lakebase connection, its own thread."""
    s = simulator.Streamer(config.pg_connect, tps=config.LIVE_PAYMENTS_PER_SEC, incidents_per_min=config.LIVE_FRAUD_PER_MIN)
    s.load_world()
    return {"sim": s, "busy": False}


def demo():
    header("Demo", "Plays the AtliQ Pay phone app so you can watch the system react. Not part of a real ops tool.")
    box = simulation()
    s = box["sim"]
    mule = str(s.w.upi[s.w.mules[0]])

    def background(fn, *args, **kwargs):
        def go():
            box["busy"] = True
            try:
                fn(*args, **kwargs)
            finally:
                box["busy"] = False
        threading.Thread(target=go, daemon=True).start()

    def start_fraud(pattern, user):
        if s.running:
            s.request_incident(pattern, user)
        else:
            background(s.inject, pattern, user_id=user, with_complaint=True)

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Live traffic**")
        st.caption(f":green-badge[Running] {s.stats['payments']:,} payments sent" if s.running else ":gray-badge[Stopped]")
        minutes = st.select_slider("Run for", [10, 30, 60], value=30, format_func=lambda m: f"{m} min")
        x, y = st.columns(2)
        if x.button("Start", icon=":material/play_arrow:", type="primary", width="stretch", disabled=s.running or box["busy"]):
            background(s.run, minutes=minutes)
            time.sleep(1); st.rerun()
        if y.button("Stop", icon=":material/stop:", width="stretch", disabled=not s.running):
            s.stop(); time.sleep(1); st.rerun()
    with right.container(border=True):
        st.markdown("**Start a fraud**")
        st.caption("Takes about 20 seconds. Then open the Review queue.")
        if st.button("Account takeover on Sneha", icon=":material/phonelink_lock:", width="stretch"):
            start_fraud("account_takeover", config.DEMO_VICTIM)
            st.toast("Attacker is in Sneha's account...", icon=":material/warning:")
        if st.button("Phishing scam on Krishna", icon=":material/phishing:", width="stretch"):
            start_fraud("phishing", config.DEMO_VICTIM_2)
            st.toast("Krishna got a fake KYC call...", icon=":material/warning:")

    with st.container(border=True):
        st.markdown("**Try a payment** · ask the Lakebase guard directly (nothing is paid)")
        with st.form("try", border=False):
            a, b, c, d = st.columns([1.3, 2, 1, 1.3])
            who = a.selectbox("From", [config.DEMO_VICTIM, config.DEMO_VICTIM_2],
                              format_func={config.DEMO_VICTIM: "Sneha Shetty", config.DEMO_VICTIM_2: "Krishna Tiwari"}.get)
            to = b.text_input("To (UPI ID)", value=mule)
            amount = c.number_input("Amount (₹)", min_value=1, value=4500, step=500)
            phone = d.selectbox("Phone", ["Their own phone", "A brand-new phone"])
            go = st.form_submit_button("Check payment", type="primary", icon=":material/bolt:")
        if go:
            device = "D" + who[1:] if phone == "Their own phone" else f"NEW-{int(time.time())}"
            res = q("SELECT * FROM risk.authorize_payment(%s::text, %s::numeric, %s::text, %s::text)",
                    (who, amount, to.strip(), device)).iloc[0]
            badge = {"APPROVE": ":green-badge[:material/check: APPROVE]", "STEP_UP": ":orange-badge[:material/face: FACE CHECK]",
                     "DECLINE": ":red-badge[:material/block: DECLINE]"}[res.decision]
            st.markdown(f"### {badge}")
            st.markdown("  \n".join(res.reasons) if len(res.reasons) else "No risk signals.")
            st.caption(f"Decided in **{float(res.latency_ms):.2f} ms** inside Lakebase by `risk.authorize_payment()`")
    lakebase("users, devices, transactions, serving.account_risk", "transactions, risk.payment_decisions")


PAGES = {
    "overview": st.Page(overview, title="Overview", icon=":material/space_dashboard:", default=True),
    "review": st.Page(review, title="Review queue", icon=":material/fact_check:", url_path="review"),
    "accounts": st.Page(accounts, title="Risky accounts", icon=":material/gpp_maybe:", url_path="accounts"),
    "rules": st.Page(rules, title="Rules", icon=":material/tune:", url_path="rules"),
    "demo": st.Page(demo, title="Demo", icon=":material/play_circle:", url_path="demo"),
}

if not exists("risk.case_reviews"):
    st.warning("Lakebase isn't set up yet. Run notebook 01 first.")
    st.stop()
st.navigation(list(PAGES.values()), position="top").run()
