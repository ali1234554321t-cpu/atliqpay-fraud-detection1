"""
simulator.py: a fake AtliQ Pay, so the project has realistic data. Learners don't need to read this file.

  seed_database(...)   30 days of history: users, phones, payments, complaints, with fraud mixed in
  Streamer(...)        live payments. Each one asks the Lakebase fraud guard first (if it exists)
    .run(minutes)        background traffic, with a fraud incident every couple of minutes
    .inject(pattern)     one fraud incident right now: "account_takeover" or "phishing"
    .pay(user, payee, amount)   one payment through the guard
    .stop()              stop .run() (used by the app's Demo page)

Fraud patterns: account takeover (new phone, email changed, big transfers to mules),
phishing (victim tricked into paying a mule), mule cash-out (mules move money on from shared phones).
"""
from __future__ import annotations

import datetime as dt
import heapq
import itertools
import math
import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import psycopg

# ============================== names, cities, templates ==============================
FIRST_NAMES = [
    "Aarav", "Vihaan", "Aditya", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan", "Kabir",
    "Harsh", "Manish", "Rahul", "Vikram", "Siddharth", "Karthik", "Naveen", "Imran", "Faizan", "Gurpreet",
    "Aanya", "Diya", "Ananya", "Saanvi", "Priya", "Riya", "Kavya", "Meera", "Pooja", "Sneha",
    "Neha", "Divya", "Lakshmi", "Fatima", "Zoya", "Simran", "Harini", "Shreya", "Nisha", "Tanvi",
]
LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Shah", "Reddy", "Rao", "Iyer", "Nair", "Menon", "Pillai",
    "Gupta", "Agarwal", "Jain", "Mehta", "Desai", "Joshi", "Kulkarni", "Patil", "Chopra", "Kapoor",
    "Singh", "Gill", "Khan", "Sheikh", "Ansari", "Das", "Bose", "Banerjee", "Mukherjee", "Ghosh",
    "Yadav", "Mishra", "Pandey", "Tiwari", "Chauhan", "Naidu", "Gowda", "Hegde", "Shetty", "Bhat",
]

# city, state, weight
CITIES = [
    ("Mumbai", "Maharashtra", 12), ("Delhi", "Delhi", 12), ("Bengaluru", "Karnataka", 11),
    ("Hyderabad", "Telangana", 8), ("Chennai", "Tamil Nadu", 7), ("Pune", "Maharashtra", 6),
    ("Kolkata", "West Bengal", 6), ("Ahmedabad", "Gujarat", 5), ("Jaipur", "Rajasthan", 4),
    ("Lucknow", "Uttar Pradesh", 4), ("Surat", "Gujarat", 3), ("Indore", "Madhya Pradesh", 3),
    ("Kochi", "Kerala", 3), ("Chandigarh", "Punjab", 2), ("Bhubaneswar", "Odisha", 2),
    ("Nagpur", "Maharashtra", 2), ("Patna", "Bihar", 2), ("Coimbatore", "Tamil Nadu", 2),
    ("Visakhapatnam", "Andhra Pradesh", 2), ("Guwahati", "Assam", 2),
]

DEVICE_MODELS = [
    ("Redmi Note 13", "android", 14), ("Samsung Galaxy M34", "android", 12),
    ("Vivo Y56", "android", 9), ("Realme Narzo 60", "android", 8), ("OnePlus Nord CE4", "android", 8),
    ("Samsung Galaxy A15", "android", 9), ("Oppo A79", "android", 6), ("Poco X6", "android", 6),
    ("iPhone 13", "ios", 6), ("iPhone 15", "ios", 5), ("Moto G64", "android", 5),
    ("iQOO Z9", "android", 4), ("Nothing Phone 2a", "android", 3), ("Lava Agni 2", "android", 2),
]
# category: (median amount INR, sigma, popularity weight, card share)
MERCHANT_CATEGORIES = {
    "grocery":       (420,   0.7, 20, 0.05),
    "food_delivery": (360,   0.5, 16, 0.10),
    "recharge_bills":(299,   0.5, 12, 0.08),
    "fuel":          (1400,  0.5, 8,  0.15),
    "pharmacy":      (520,   0.7, 7,  0.08),
    "fashion":       (1800,  0.7, 7,  0.20),
    "electronics":   (6500,  0.9, 5,  0.30),
    "travel":        (4200,  0.8, 5,  0.30),
    "education":     (5200,  0.7, 3,  0.20),
    "gaming":        (250,   0.8, 4,  0.25),
    "jewellery":     (16000, 0.8, 2,  0.20),
    "restaurants":   (900,   0.6, 11, 0.20),
}
MERCHANT_WORDS = ["Fresh", "Daily", "Royal", "Shree", "New", "City", "Star", "Lucky", "Green",
                  "Sai", "Om", "Galaxy", "Smart", "Prime", "Metro", "Happy", "Golden", "Classic"]
MERCHANT_SUFFIX = {
    "grocery": ["Kirana", "Supermart", "General Store", "Provisions"],
    "food_delivery": ["Bites", "Kitchen", "Tiffins", "Foods"],
    "recharge_bills": ["Recharge Point", "Bill Desk", "Mobile Hub"],
    "fuel": ["Fuels", "Petro Point", "Filling Station"],
    "pharmacy": ["Medicals", "Pharma", "Chemists"],
    "fashion": ["Fashions", "Boutique", "Collections", "Trends"],
    "electronics": ["Electronics", "Mobiles", "Digital World", "Gadgets"],
    "travel": ["Travels", "Tours", "Holidays"],
    "education": ["Academy", "Classes", "Learning Centre"],
    "gaming": ["Gaming Zone", "Play Credits", "eSports"],
    "jewellery": ["Jewellers", "Gold House", "Ornaments"],
    "restaurants": ["Dhaba", "Cafe", "Restaurant", "Biryani House"],
}

# hour-of-day weights for normal behaviour (0..23)
HOUR_WEIGHTS = [0.4, 0.25, 0.15, 0.1, 0.1, 0.25, 0.8, 1.6, 2.6, 3.4, 4.0, 4.4,
                4.8, 4.6, 4.2, 4.0, 4.2, 4.6, 5.2, 5.8, 6.0, 5.2, 3.4, 1.4]

# Complaint templates. Slots: {amt} {n} {payee} {total} {when} {shop}
COMPLAINT_TEMPLATES = {
    'account_takeover': ['My phone stopped getting network last night and today morning I see {n} payments I never did. Total Rs {total}. Please block my account!!', 'someone logged into my atliq pay from another phone. i got sms of new device login at {when} and then money gone to {payee}. i did not do this', 'Sir my sim was not working from 1am. Now {n} debits are showing, total {total}. I am in shock please help urgently', 'I was sleeping and Rs {amt} was transferred to {payee}. I never shared OTP. Account hacked, kindly reverse', 'Bhai mera account hack ho gaya hai, raat ko {n} transactions hue jo maine nahi kiye. Total {total} rupees. Please jaldi block karo', 'New device login alert came at {when} which was not me. After that {total} gone from my account in {n} transfers. Requesting immediate freeze.', 'My SIM card got deactivated suddenly and the telecom shop says a duplicate SIM was issued. Same night money sent to {payee}. Please investigate.', 'Unauthorised transfers of {total} INR from my account at night. I have my phone with me but my number was not working. Is this sim swap??'],
    'phishing': ['I got a call from someone saying my KYC will expire and I need to pay Rs {amt} to update it. I paid to {payee}. Now the number is switched off.', 'A person on whatsapp said he is from atliq pay support and asked me to approve a collect request for refund. Instead {amt} got debited!', 'Got SMS that electricity will be cut tonight, called the number and they told me to pay {amt} via UPI to {payee}. It was fake please help', 'Some caller said I won cashback and I should enter my PIN to receive it. I entered and Rs {amt} went to {payee}. I was fooled', 'Mujhe ek call aaya bank se bol ke, unhone OTP maanga aur maine de diya. {amt} rupees kat gaye. Please paise wapas dilao', 'I clicked a link in SMS for parcel delivery fee and paid {amt}. Later realised it is a scam. Payee was {payee}.', 'Fake customer care number from google. They made me scan a QR code and {amt} got debited instead of refund. Kindly help.', 'Received a call that my account is blocked and I must pay {amt} to unblock. I paid to {payee}. Now I know it is fraud.'],
    'service_issue': ['Payment of Rs {amt} failed but money got debited from my bank. It is 3 days now.', 'I paid {amt} to {merchant} but the app showed error. Merchant says not received. Please check.', 'Refund of {amt} from {merchant} not credited yet. They said it was processed last week.', 'Double debit! I paid {amt} once but it got cut twice from my account.', 'transaction pending since yesterday amount {amt}, neither success nor refund. what is this', 'Wrong amount debited. Bill was less but {amt} got deducted at {merchant}.'],
    'not_me': ["I don't recognise this payment of {amt} to {merchant}. Please reverse it.", 'This {amt} transaction was not done by me. I want a chargeback.', 'Unauthorized payment of Rs {amt} at {merchant}. I never authorised this.', 'Somebody did a {amt} payment from my account at {merchant}. Not me. Refund please.']}


# ============================== the world and the fraud patterns ==============================
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DAY = 86400
CITY = np.array([c[0] for c in CITIES])


@dataclass
class World:
    user_id: np.ndarray; first: np.ndarray; last: np.ndarray; phone: np.ndarray; email: np.ndarray
    upi: np.ndarray; city_idx: np.ndarray; kyc: np.ndarray; signup: np.ndarray
    lam: np.ndarray; spend: np.ndarray; dev1: np.ndarray; dev2: np.ndarray
    device_id: np.ndarray; dev_user: np.ndarray; dev_model: np.ndarray; dev_first: np.ndarray
    shop_vpa: np.ndarray; shop_name: np.ndarray; shop_cat: np.ndarray; shop_city: np.ndarray; shop_p: np.ndarray
    contacts: np.ndarray; n_contacts: np.ndarray; mules: np.ndarray; farm_devices: np.ndarray

    @property
    def n_users(self):
        return len(self.user_id)


def build_world(n_users: int, n_shops: int, start: dt.datetime, end: dt.datetime, seed: int = 42) -> World:
    rng = np.random.default_rng(seed)
    t0, t1 = start.timestamp(), end.timestamp()
    cw = np.array([c[2] for c in CITIES], float); cw /= cw.sum()

    first = rng.choice(FIRST_NAMES, n_users)
    last = rng.choice(LAST_NAMES, n_users)
    ids = np.arange(1, n_users + 1)
    user_id = np.array([f"U{i:07d}" for i in ids])
    email = np.array([f"{f.lower()}.{l.lower()}{i}@mail.example" for f, l, i in zip(first, last, ids)])
    upi = np.array([f"{f.lower()}.{l.lower()}{i}@atliq" for f, l, i in zip(first, last, ids)])
    phone = np.array([f"+91{d}{n:09d}" for d, n in zip(rng.choice([6, 7, 8, 9], n_users), rng.integers(0, 10**9, n_users))])
    city_idx = rng.choice(len(CITIES), n_users, p=cw)
    kyc = np.where(rng.random(n_users) < 0.72, "full", "min")
    signup = t0 - rng.uniform(5 * DAY, 700 * DAY, n_users)
    late = rng.random(n_users) < 0.05
    signup[late] = rng.uniform(t0, t1 - 2 * DAY, late.sum())
    lam = np.clip(rng.lognormal(np.log(0.5), 0.9, n_users), 0.02, 8.0)
    spend = np.clip(rng.lognormal(0, 0.45, n_users), 0.3, 6.0)

    # mule ring: young min-KYC accounts that receive stolen money
    n_mules = max(12, n_users // 1500)
    mules = rng.choice(n_users, n_mules, replace=False)
    signup[mules] = rng.uniform(t0 - 40 * DAY, t0, n_mules)
    kyc[mules] = "min"
    lam[mules] = rng.uniform(0.05, 0.2, n_mules)

    # devices: one phone each, 15% have a second
    has2 = rng.random(n_users) < 0.15
    dev_user = np.concatenate([np.arange(n_users), np.where(has2)[0]])
    dev1 = np.arange(n_users)
    dev2 = np.full(n_users, -1); dev2[has2] = n_users + np.arange(has2.sum())
    dw = np.array([m[2] for m in DEVICE_MODELS], float); dw /= dw.sum()
    dev_model = np.array([DEVICE_MODELS[i][0] for i in rng.choice(len(DEVICE_MODELS), len(dev_user), p=dw)])
    dev_first = signup[dev_user].copy()
    sec = np.arange(n_users, len(dev_user))
    dev_first[sec] = np.minimum(dev_first[sec] + rng.uniform(10 * DAY, 300 * DAY, len(sec)), t1 - 3 * DAY)
    device_id = np.array([f"D{i + 1:07d}" for i in range(len(dev_user))])
    farm_devices = dev1[mules[: max(4, n_mules // 5)]]          # phones the whole ring logs in from

    # shops (not a table: shops are just payees whose UPI ID ends with @apbiz)
    cats = list(MERCHANT_CATEGORIES)
    cpop = np.array([MERCHANT_CATEGORIES[c][2] for c in cats], float)
    shop_cat = rng.choice(cats, n_shops, p=cpop / cpop.sum())
    shop_city = rng.choice(len(CITIES), n_shops, p=cw)
    shop_name = np.array([f"{rng.choice(MERCHANT_WORDS)} {rng.choice(MERCHANT_SUFFIX[c])}" for c in shop_cat])
    shop_vpa = np.array([f"{n.lower().replace(' ', '')[:14]}.{i + 1:04d}@apbiz" for i, n in enumerate(shop_name)])
    pop = rng.lognormal(0, 1.1, n_shops)
    shop_p = pop / pop.sum()

    # friends graph for person-to-person payments (70% same city)
    n_contacts = rng.integers(4, 13, n_users)
    contacts = rng.integers(0, n_users, (n_users, 12))
    for c in range(len(CITIES)):
        members = np.where(city_idx == c)[0]
        if len(members):
            same = members[rng.integers(0, len(members), (len(members), 12))]
            contacts[members] = np.where(rng.random((len(members), 12)) < 0.7, same, contacts[members])
    clash = contacts == np.arange(n_users)[:, None]
    contacts[clash] = (contacts[clash] + 1) % n_users

    return World(user_id, first, last, phone, email, upi, city_idx, kyc, signup, lam, spend, dev1, dev2,
                 device_id, dev_user, dev_model, dev_first, shop_vpa, shop_name, shop_cat, shop_city, shop_p,
                 contacts, n_contacts, mules, farm_devices)


TXN_COLS = ["txn_ts", "payer_user_id", "payee_vpa", "payee_type", "payee_name", "amount", "device_id", "city", "status"]


def normal_payments(w: World, rng, users: np.ndarray, ts: np.ndarray) -> pd.DataFrame:
    n = len(users)
    to_shop = rng.random(n) < 0.6
    shop = rng.choice(len(w.shop_vpa), n, p=w.shop_p)
    friend = w.contacts[users, (rng.random(n) * w.n_contacts[users]).astype(int)]
    med = np.array([MERCHANT_CATEGORIES[c][0] for c in w.shop_cat[shop]])
    sig = np.array([MERCHANT_CATEGORIES[c][1] for c in w.shop_cat[shop]])
    shop_amt = med * np.exp(sig * rng.standard_normal(n))
    p2p_amt = 700 * np.exp(0.9 * rng.standard_normal(n))
    p2p_amt = np.where(rng.random(n) < 0.6, np.round(p2p_amt, -1), p2p_amt)
    amount = np.round(np.clip(np.where(to_shop, shop_amt, p2p_amt) * w.spend[users], 1, 150000), 2)
    d2 = w.dev2[users]
    use2 = (d2 >= 0) & (rng.random(n) < 0.3) & (ts >= w.dev_first[np.maximum(d2, 0)])
    dev = np.where(use2, d2, w.dev1[users])
    city = np.where(rng.random(n) < 0.96, CITY[w.city_idx[users]], CITY[rng.integers(0, len(CITY), n)])
    return pd.DataFrame({
        "txn_ts": ts, "payer_user_id": w.user_id[users],
        "payee_vpa": np.where(to_shop, w.shop_vpa[shop], w.upi[friend]),
        "payee_type": np.where(to_shop, "P2M", "P2P"),
        "payee_name": np.where(to_shop, w.shop_name[shop], [f"{a} {b}" for a, b in zip(w.first[friend], w.last[friend])]),
        "amount": amount, "device_id": w.device_id[dev], "city": city,
        "status": rng.choice(["SUCCESS", "FAILED"], n, p=[0.97, 0.03]),
    })


class FraudFactory:
    def __init__(self, w: World, rng, prefix: str = ""):
        self.w, self.rng, self.prefix = w, rng, prefix
        self.n_inc, self.n_dev = 0, 0
        self.mule_set = set(int(m) for m in w.mules)

    def _inc(self, p):
        self.n_inc += 1
        return f"{self.prefix}{p}-{self.n_inc:05d}"

    def _victim(self, ts):
        while True:
            u = int(self.rng.integers(0, self.w.n_users))
            if u not in self.mule_set and self.w.signup[u] < ts - 3 * DAY:
                return u

    def _mule(self):
        m = int(self.rng.choice(self.w.mules))
        return m, self.w.upi[m], f"{self.w.first[m]} {self.w.last[m]}"

    def _row(self, ts, payer, vpa, name, amount, device, city, ptype="P2P", status="SUCCESS"):
        return {"txn_ts": ts, "payer_user_id": self.w.user_id[payer], "payee_vpa": vpa, "payee_type": ptype,
                "payee_name": name, "amount": round(float(amount), 2), "device_id": device, "city": city,
                "status": status}

    def account_takeover(self, day_start, gap=(60, 480), victim=None, at=None, amount=None):
        rng, w = self.rng, self.w
        ts = at if at is not None else day_start + rng.uniform(1, 4) * 3600
        u = victim if victim is not None else self._victim(ts)
        inc = self._inc("ATO")
        self.n_dev += 1
        dev = f"DX{self.prefix.replace('-', '')}{self.n_dev:06d}"
        dev_row = {"device_id": dev, "user_id": w.user_id[u], "device_model": str(rng.choice([m[0] for m in DEVICE_MODELS])),
                   "first_seen_at": ts - rng.uniform(120, 600), "last_seen_at": ts}
        city = CITY[(w.city_idx[u] + rng.integers(1, len(CITY))) % len(CITY)]
        rows, truth, mule_in = [], [], []
        for i in range(int(rng.integers(2, 5))):
            m, vpa, name = self._mule()
            amt = amount if amount is not None else round(rng.uniform(5000, 22000) * (1 + 0.5 * i), -1)
            rows.append(self._row(ts, u, vpa, name, amt, dev, city))
            truth.append(("account_takeover", inc)); mule_in.append((m, amt, ts))
            ts += rng.uniform(*gap)
        return rows, [dev_row], truth, [("account_takeover", len(rows) - 1, 0.85)], mule_in

    def phishing(self, day_start, gap=(120, 900), victim=None, at=None, amount=None):
        rng, w = self.rng, self.w
        ts = at if at is not None else day_start + rng.uniform(10, 20) * 3600
        u = victim if victim is not None else self._victim(ts)
        inc = self._inc("PHI")
        m, vpa, name = self._mule()
        rows, truth, mule_in = [], [], []
        for _ in range(1 if amount is not None else int(rng.integers(1, 3))):
            amt = amount if amount is not None else float(rng.choice([1999, 4999, 9999, 14999, 24999]))
            rows.append(self._row(ts, u, vpa, name, amt, w.device_id[w.dev1[u]], CITY[w.city_idx[u]]))
            truth.append(("phishing", inc)); mule_in.append((m, amt, ts))
            ts += rng.uniform(*gap)
        return rows, [], truth, [("phishing", 0, 0.75)], mule_in

    def mule_cashout(self, mule, amount_in, ts_in, gap=(600, 5400)):
        rng, w = self.rng, self.w
        inc = self._inc("MUL")
        m2, vpa, name = self._mule()
        if m2 == mule:
            shop = int(rng.integers(0, len(w.shop_vpa)))
            vpa, name, ptype = w.shop_vpa[shop], w.shop_name[shop], "P2M"
        else:
            ptype = "P2P"
        dev = w.device_id[int(rng.choice(w.farm_devices))]
        row = self._row(ts_in + rng.uniform(*gap), mule, vpa, name, round(amount_in * rng.uniform(0.85, 0.97), -1),
                        dev, "Mumbai", ptype)
        return [row], [], [("mule_cashout", inc)], [], []


def _typo(s, rng):
    words = s.split(" ")
    i = int(rng.integers(0, len(words)))
    if len(words[i]) > 4:
        j = int(rng.integers(1, len(words[i]) - 2))
        wd = words[i]; words[i] = wd[:j] + wd[j + 1] + wd[j] + wd[j + 2:]
    return " ".join(words)


def complaint_text(kind, rng, amt, n, total, payee, when_ts, first_name):
    tpl = str(rng.choice(COMPLAINT_TEMPLATES[kind]))
    when = dt.datetime.fromtimestamp(when_ts, IST).strftime("%I:%M %p").lstrip("0").lower()
    msg = tpl.format(amt=rng.choice([f"{amt:,.0f}", f"{amt:.0f}", f"{amt:.0f}/-"]), n=n, total=f"{total:,.0f}",
                     payee=payee, merchant=payee, when=when)
    if rng.random() < 0.2:
        msg = _typo(msg, rng)
    if rng.random() < 0.25:
        msg = msg.lower()
    channel = str(rng.choice(["app_chat", "email", "call_note"], p=[0.6, 0.25, 0.15]))
    if channel == "email":
        msg = f"Dear AtliQ Pay team,\n\n{msg}\n\nRegards,\n{first_name}"
    elif channel == "call_note":
        msg = f"[Call note] Customer says: {msg}"
    return msg, channel


def inject_quality_issues(tx: pd.DataFrame, rng, rate: float = 1.0) -> None:
    """A few broken rows on purpose (non-fraud rows only). txn_ts must be epoch seconds."""
    clean = np.where(tx["_pattern"].isna().values)[0]
    pick = lambda f: rng.choice(clean, int(len(clean) * f * rate), replace=False) if int(len(clean) * f * rate) else np.array([], int)
    neg = pick(0.0003); tx.loc[tx.index[neg], "amount"] = -tx.loc[tx.index[neg], "amount"]
    fut = pick(0.0001); tx.loc[tx.index[fut], "txn_ts"] = tx.loc[tx.index[fut], "txn_ts"] + rng.uniform(2, 20, len(fut)) * DAY
    low = pick(0.001); tx.loc[tx.index[low], "status"] = tx.loc[tx.index[low], "status"].str.lower() + " "


def generate_history(w: World, start: dt.datetime, end: dt.datetime, target_txns: int, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    t0, t1 = start.timestamp(), end.timestamp()
    day0 = start.astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    n_days = int(np.ceil((t1 - day0) / DAY))
    scale = w.n_users / 30000

    users = rng.choice(w.n_users, target_txns, p=w.lam / w.lam.sum())
    hw = np.array(HOUR_WEIGHTS, float); hw /= hw.sum()
    ts = day0 + rng.integers(0, n_days, target_txns) * DAY + rng.choice(24, target_txns, p=hw) * 3600 + rng.uniform(0, 3600, target_txns)
    keep = (ts >= t0) & (ts < t1) & (ts > w.signup[users] + 600)
    normal = normal_payments(w, rng, users[keep], ts[keep])
    normal["_pattern"] = None; normal["_incident"] = None

    ff = FraudFactory(w, rng)
    f_rows, f_devs, f_disp = [], [], []

    def add(res):
        rows, devs, truth, disputes, mule_in = res
        base = len(f_rows)
        for r, (p, inc) in zip(rows, truth):
            r["_pattern"], r["_incident"] = p, inc
        f_rows.extend(rows); f_devs.extend(devs)
        f_disp.extend((k, base + i, pr) for k, i, pr in disputes)
        return mule_in

    for d in range(1, n_days):                      # includes today (rows after "now" are dropped below)
        ds = day0 + d * DAY
        mule_in = []
        for _ in range(rng.poisson(3 * scale)):
            mule_in += add(ff.account_takeover(ds))
        for _ in range(rng.poisson(6 * scale)):
            mule_in += add(ff.phishing(ds))
        for m, amt, tin in mule_in:
            if rng.random() < 0.7:
                add(ff.mule_cashout(m, amt, tin))

    n_norm = len(normal)
    normal["_tmp"] = np.arange(n_norm)
    fraud = pd.DataFrame(f_rows, columns=TXN_COLS + ["_pattern", "_incident"])
    fraud["_tmp"] = n_norm + np.arange(len(fraud))
    fraud = fraud[(fraud.txn_ts >= t0) & (fraud.txn_ts < t1)]
    tx = pd.concat([normal, fraud], ignore_index=True).sort_values("txn_ts").reset_index(drop=True)
    tx["txn_id"] = [f"T{100000000000 + i}" for i in range(len(tx))]
    tmp2id = dict(zip(tx["_tmp"], tx["txn_id"]))

    # complaints
    complaints, cid = [], 0
    by_inc = {}
    for r in f_rows:
        by_inc.setdefault(r["_incident"], []).append(r)

    def push(tmp, kind, raised, row, n, total):
        nonlocal cid
        if raised >= t1 or tmp not in tmp2id:
            return
        cid += 1
        u = int(np.where(w.user_id == row["payer_user_id"])[0][0])
        msg, ch = complaint_text(kind, rng, row["amount"], n, total, row["payee_vpa"], row["txn_ts"], w.first[u])
        complaints.append({"complaint_id": f"C{cid:07d}", "txn_id": tmp2id[tmp], "user_id": row["payer_user_id"],
                           "raised_at": raised, "channel": ch, "message": msg})

    for kind, i, prob in f_disp:
        if rng.random() < prob:
            row = f_rows[i]; inc = by_inc[row["_incident"]]
            push(n_norm + i, kind, row["txn_ts"] + rng.uniform(3 * 3600, 30 * 3600), row, len(inc), sum(r["amount"] for r in inc))
    for i in rng.choice(n_norm, int(n_norm * 0.0004), replace=False):
        row = normal.iloc[int(i)]
        kind = "service_issue" if rng.random() < 0.7 else "not_me"
        push(int(i), kind, row["txn_ts"] + rng.uniform(0.5 * DAY, 4 * DAY), row, 1, row["amount"])

    # tables
    to_ts = lambda x: pd.to_datetime(np.asarray(x, float), unit="s", utc=True)
    tx["created_at"] = to_ts(tx["txn_ts"]); tx["updated_at"] = tx["created_at"]
    inject_quality_issues(tx, rng)
    tx["txn_ts"] = to_ts(tx["txn_ts"])
    truth = tx.loc[tx._pattern.notna(), ["txn_id", "_pattern", "_incident"]].rename(columns={"_pattern": "pattern", "_incident": "incident_id"})

    users_df = pd.DataFrame({"user_id": w.user_id, "full_name": [f"{a} {b}" for a, b in zip(w.first, w.last)],
                             "phone": w.phone, "email": w.email, "upi_id": w.upi, "city": CITY[w.city_idx],
                             "kyc_level": w.kyc, "status": "active", "signup_ts": to_ts(w.signup)})
    users_df["created_at"] = users_df["updated_at"] = users_df["signup_ts"]
    users_df = users_df[users_df.signup_ts < to_ts([t1])[0]]

    dev_df = pd.DataFrame({"device_id": w.device_id, "user_id": w.user_id[w.dev_user], "device_model": w.dev_model,
                           "first_seen_at": w.dev_first})
    if f_devs:
        dev_df = pd.concat([dev_df, pd.DataFrame(f_devs).drop(columns="last_seen_at")], ignore_index=True)
    last = tx.groupby("device_id")["created_at"].max()
    dev_df["first_seen_at"] = to_ts(dev_df["first_seen_at"])
    dev_df["last_seen_at"] = dev_df["device_id"].map(last).fillna(dev_df["first_seen_at"])
    dev_df["last_seen_at"] = dev_df[["first_seen_at", "last_seen_at"]].max(axis=1)
    dev_df["created_at"] = dev_df["first_seen_at"]; dev_df["updated_at"] = dev_df["last_seen_at"]
    dev_df = dev_df[dev_df.first_seen_at < to_ts([t1])[0]]

    comp = pd.DataFrame(complaints, columns=["complaint_id", "txn_id", "user_id", "raised_at", "channel", "message"])
    comp["raised_at"] = to_ts(comp["raised_at"]); comp["created_at"] = comp["updated_at"] = comp["raised_at"]

    actors = pd.DataFrame({"actor_id": np.concatenate([w.user_id[w.mules], w.device_id[w.farm_devices]]),
                           "role": ["mule"] * len(w.mules) + ["farm_device"] * len(w.farm_devices)})
    return {"users": users_df, "devices": dev_df,
            "transactions": tx[["txn_id"] + TXN_COLS + ["created_at", "updated_at"]],
            "complaints": comp, "sim.fraud_truth": truth, "sim.actors": actors}


# ============================== Postgres helpers ==============================
TABLE_COLS = {
    "users": ["user_id", "full_name", "phone", "email", "upi_id", "city", "kyc_level", "status", "signup_ts",
              "created_at", "updated_at"],
    "devices": ["device_id", "user_id", "device_model", "first_seen_at", "last_seen_at", "created_at", "updated_at"],
    "transactions": ["txn_id", "txn_ts", "payer_user_id", "payee_vpa", "payee_type", "payee_name", "amount",
                     "device_id", "city", "status", "created_at", "updated_at"],
    "complaints": ["complaint_id", "txn_id", "user_id", "raised_at", "channel", "message", "created_at", "updated_at"],
    "sim.fraud_truth": ["txn_id", "pattern", "incident_id"],
    "sim.actors": ["actor_id", "role"],
    "sim.settings": ["key", "value"],
}


def _clean(v):
    if v is None or v is pd.NaT or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def copy_df(conn, table: str, df: pd.DataFrame, chunk: int = 200_000, log=print) -> None:
    cols = TABLE_COLS[table]
    df = df[cols]
    with conn.cursor() as cur:
        for i in range(0, len(df), chunk):
            part = df.iloc[i:i + chunk]
            with cur.copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
                for row in part.itertuples(index=False, name=None):
                    cp.write_row(tuple(_clean(v) for v in row))
    log(f"  {table}: {len(df):,} rows")


def insert_rows(conn, table: str, rows: list[dict]) -> None:
    if not rows:
        return
    cols = [c for c in TABLE_COLS[table] if c in rows[0]]
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) ON CONFLICT DO NOTHING"
    with conn.cursor() as cur:
        cur.executemany(sql, [tuple(_clean(r.get(c)) for c in cols) for r in rows])


# ============================== load history ==============================
ORDER = ["users", "devices", "transactions", "complaints", "sim.fraud_truth", "sim.actors"]


def seed_database(conn_factory, n_users=30_000, n_shops=1_500, days=30, target_txns=500_000, seed=42, log=print) -> dict:
    t = time.time()
    end = dt.datetime.now(IST)
    start = end - dt.timedelta(days=days)
    log(f"Generating {days} days: {n_users:,} users, {n_shops:,} shops, ~{target_txns:,} payments ...")
    w = build_world(n_users, n_shops, start, end, seed=seed)
    h = generate_history(w, start, end, target_txns, seed=seed + 1)
    conn = conn_factory()
    with conn.cursor() as cur:
        cur.execute("TRUNCATE users, devices, transactions, complaints, sim.fraud_truth, sim.actors, sim.settings")
        if cur.execute("SELECT to_regclass('risk.payment_decisions')").fetchone()[0]:   # fresh start for the guard too
            cur.execute("TRUNCATE risk.payment_decisions, risk.payee_blocklist, risk.case_reviews, risk.account_reviews")
    log("Writing to Postgres with COPY ...")
    for name in ORDER:
        copy_df(conn, name, h[name], log=log)
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO sim.settings VALUES (%s, %s)",
                        [("n_users", str(n_users)), ("n_shops", str(n_shops)), ("seed", str(seed)),
                         ("seeded_at", end.isoformat())])
    conn.execute("ANALYZE")
    conn.close()
    log(f"Done in {time.time() - t:.0f}s")
    return {k: len(v) for k, v in h.items()}


# ============================== live payments ==============================
UTC = dt.timezone.utc


def _dt(epoch: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(float(epoch), UTC)


class Streamer:
    def __init__(self, conn_factory, tps: float = 5, incidents_per_min: float = 0.5, seed: int | None = None,
                 log=print, use_guard: bool = True):
        self.conn_factory, self.tps, self.incidents_per_min, self.log = conn_factory, tps, incidents_per_min, log
        self.use_guard = use_guard
        self.rng = np.random.default_rng(seed)
        self.conn, self.conn_at = None, 0.0
        self.queue, self.seq = [], itertools.count()
        self.stats = {"payments": 0, "fraud_payments": 0, "complaints": 0}
        self._stop, self.running = False, False
        self.requests = []                     # fraud incidents asked for while run() is busy

    # ---------------------------------------------------------------- db
    def db(self):
        if self.conn is None or self.conn.closed or time.time() - self.conn_at > 40 * 60:
            if self.conn is not None and not self.conn.closed:
                self.conn.close()
            self.conn, self.conn_at = self.conn_factory(), time.time()
        return self.conn

    def q(self, sql, params=None):
        with self.db().cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else None

    # ---------------------------------------------------------------- world
    def load_world(self):
        settings = dict(self.q("SELECT key, value FROM sim.settings"))
        n_users, n_shops, seed = int(settings["n_users"]), int(settings["n_shops"]), int(settings["seed"])
        now = dt.datetime.now(IST)
        self.w = build_world(n_users, n_shops, now - dt.timedelta(days=30), now, seed=seed)   # same IDs as the seed
        counts = dict(self.q("SELECT payer_user_id, count(*) FROM transactions "
                             "WHERE txn_ts > now() - interval '30 days' GROUP BY 1"))
        self.w.lam = np.array([counts.get(u, 0) / 30 + 0.02 for u in self.w.user_id])
        self.ff = FraudFactory(self.w, self.rng, prefix=f"L{int(time.time()) % 100000}-")
        mx = self.q("SELECT coalesce(max(substr(txn_id, 2)::bigint), 100000000000) FROM transactions")[0][0]
        self.txn_seq = itertools.count(int(mx) + 1)
        mc = self.q("SELECT coalesce(max(substr(complaint_id, 2)::bigint), 0) FROM complaints")[0][0]
        self.complaint_seq = itertools.count(int(mc) + 1)
        self.log(f"World ready: {n_users:,} users, {n_shops:,} shops, {len(self.w.mules)} mule accounts")
        return self.w

    # ---------------------------------------------------------------- the guard
    def guard_ready(self) -> bool:
        """Re-checks every 30 s while missing, so a stream started before the guard picks it up live."""
        if not self.use_guard:
            return False
        if getattr(self, "_guard", False) is False and time.time() - getattr(self, "_guard_checked", 0) > 30:
            first = not hasattr(self, "_guard")
            self._guard = bool(self.q("SELECT to_regclass('risk.rules') IS NOT NULL")[0][0])
            self._guard_checked = time.time()
            if self._guard:
                self.log("Fraud guard found: every payment now calls risk.authorize_payment()")
            elif first:
                self.log("No fraud guard yet. Payments go straight through. Checking every 30 s.")
        return bool(getattr(self, "_guard", False))

    # ---------------------------------------------------------------- writing payments
    def write_payments(self, rows, truth=None):
        out, links, tr = [], [], []
        guard = self.guard_ready()
        now = _dt(time.time())
        for i, r in enumerate(rows):
            r = dict(r)
            r["txn_id"] = f"T{next(self.txn_seq)}"
            r["txn_ts"] = r["txn_ts"] if isinstance(r["txn_ts"], dt.datetime) else _dt(r["txn_ts"])
            r["created_at"] = r["updated_at"] = now
            if guard and r["status"] == "SUCCESS":
                decision, reasons, decision_id, _ = self.q(
                    "SELECT * FROM risk.authorize_payment(%s::text, %s::numeric, %s::text, %s::text)",
                    (r["payer_user_id"], r["amount"], r["payee_vpa"], r["device_id"]))[0]
                links.append((r["txn_id"], decision_id))
                if decision == "DECLINE":
                    r["status"] = "DECLINED"
                elif decision == "STEP_UP":            # extra check (face match). Fraudsters mostly fail it.
                    passed = self.rng.random() < (0.15 if truth else 0.95)
                    r["status"] = "SUCCESS" if passed else "FAILED"
                self.stats[decision.lower()] = self.stats.get(decision.lower(), 0) + 1
            out.append(r)
            if truth:
                tr.append({"txn_id": r["txn_id"], "pattern": truth[i][0], "incident_id": truth[i][1]})
        insert_rows(self.db(), "transactions", out)
        if links:
            with self.db().cursor() as cur:
                cur.executemany("UPDATE risk.payment_decisions SET txn_id = %s WHERE decision_id = %s", links)
        if tr:
            insert_rows(self.db(), "sim.fraud_truth", tr)
            self.stats["fraud_payments"] += len(tr)
        self.stats["payments"] += len(out)
        return [r["txn_id"] for r in out]

    def _normal_batch(self, now):
        n = int(self.rng.poisson(self.tps))
        if n == 0:
            return
        users = self.rng.choice(self.w.n_users, n, p=self.w.lam / self.w.lam.sum())
        df = normal_payments(self.w, self.rng, users, now + self.rng.uniform(0, 0.9, n))
        if self.rng.random() < 0.03:                           # now and then one broken row, for the quality rules
            i, kind = df.index[0], int(self.rng.integers(0, 3))
            if kind == 0:
                df.loc[i, "amount"] = -df.loc[i, "amount"]
            elif kind == 1:
                df.loc[i, "txn_ts"] += self.rng.uniform(2, 20) * DAY
            else:
                df.loc[i, "status"] = df.loc[i, "status"].lower() + " "
        late = self.rng.random(n) < 0.01                       # phone was offline, payment syncs late
        df.loc[late, "txn_ts"] -= self.rng.uniform(300, 3600, late.sum())
        self.write_payments(df.to_dict("records"))

    # ---------------------------------------------------------------- fraud
    def _schedule(self, due, kind, payload):
        heapq.heappush(self.queue, (due, next(self.seq), kind, payload))

    def start_incident(self, pattern, at, victim=None, amount=None, demo=False, complaint=None, message=None):
        gaps = {"account_takeover": (4, 8) if demo else (20, 70), "phishing": (5, 10) if demo else (30, 120)}
        rows, devs, truth, disputes, mule_in = getattr(self.ff, pattern)(0, gap=gaps[pattern], victim=victim,
                                                                         at=at, amount=amount)
        if pattern == "account_takeover":
            uid = rows[0]["payer_user_id"]
            # the attacker's first move: change the email so alerts and resets go to them
            self.q("UPDATE users SET email = split_part(email, '@', 1) || '.recover' || %s || '@mail.example' "
                   "WHERE user_id = %s", (str(int(self.rng.integers(100, 999))), uid))
            self.log(f"[fraud] attacker changed the email on {uid}")
        for d in devs:
            d.update(first_seen_at=_dt(d["first_seen_at"]), last_seen_at=_dt(d["last_seen_at"]))
            d["created_at"] = d["updated_at"] = d["first_seen_at"]
        insert_rows(self.db(), "devices", devs)
        inc = {"rows": rows, "truth": truth, "ids": {}, "disputes": disputes, "mule_in": mule_in,
               "complaint": complaint, "message": message}
        for i, r in enumerate(rows):
            self._schedule(r["txn_ts"], "fraud", (inc, i))
        return inc

    def _fraud_payment(self, inc, i, now):
        r = dict(inc["rows"][i]); r["txn_ts"] = now
        inc["ids"][i] = self.write_payments([r], [inc["truth"][i]])[0]
        if len(inc["ids"]) < len(inc["rows"]):
            return
        for kind, j, prob in inc["disputes"]:
            go = inc["complaint"] if inc["complaint"] is not None else self.rng.random() < prob
            if go:
                self._schedule(now + (5 if inc["complaint"] else self.rng.uniform(60, 240)), "complaint", (inc, kind, j))
        for m, amt, _ in inc["mule_in"]:
            if self.rng.random() < 0.7:
                rows, _, truth, _, _ = self.ff.mule_cashout(m, amt, now, gap=(60, 180))
                self._schedule(rows[0]["txn_ts"], "mule", (rows[0], truth[0]))

    def _complaint(self, inc, kind, j, now):
        r = inc["rows"][j]
        u = int(np.where(self.w.user_id == r["payer_user_id"])[0][0])
        msg, ch = (inc["message"], "app_chat") if inc["message"] else complaint_text(
            kind, self.rng, r["amount"], len(inc["rows"]), sum(x["amount"] for x in inc["rows"]), r["payee_vpa"],
            r["txn_ts"], self.w.first[u])
        cid = f"C{next(self.complaint_seq):07d}"
        t = _dt(now)
        insert_rows(self.db(), "complaints", [{"complaint_id": cid, "txn_id": inc["ids"][j], "user_id": r["payer_user_id"],
                                               "raised_at": t, "channel": ch, "message": msg, "created_at": t, "updated_at": t}])
        self.stats["complaints"] += 1
        self.log(f"[complaint] {cid}: {msg[:70]}...")

    def _profile_update(self):
        u = self.w.user_id[int(self.rng.integers(0, self.w.n_users))]
        if self.rng.random() < 0.5:
            self.q("UPDATE users SET kyc_level = 'full' WHERE user_id = %s AND kyc_level = 'min'", (u,))
        else:
            self.q("UPDATE users SET city = %s WHERE user_id = %s", (str(self.rng.choice(CITY)), u))

    def _drain(self, now):
        while self.queue and self.queue[0][0] <= now:
            _, _, kind, p = heapq.heappop(self.queue)
            if kind == "fraud":
                self._fraud_payment(p[0], p[1], now)
            elif kind == "mule":
                r = dict(p[0]); r["txn_ts"] = now
                self.write_payments([r], [p[1]])
            elif kind == "complaint":
                self._complaint(*p, now)

    def run(self, minutes=30, flush_minutes=3):
        if not hasattr(self, "w"):
            self.load_world()
        self.log(f"Streaming ~{self.tps}/s for {minutes} min, {self.incidents_per_min} fraud incidents/min")
        end, last_log = time.time() + minutes * 60, 0
        self._stop, self.running = False, True
        while time.time() < end and not self._stop:
            tick = time.time()
            self._normal_batch(tick)
            while self.requests:                                # e.g. the app's "Account takeover" button
                pattern, user_id = self.requests.pop(0)
                victim = int(np.where(self.w.user_id == user_id)[0][0]) if user_id else None
                self.start_incident(pattern, tick + 1, victim=victim, demo=True, complaint=True)
                self.log(f"[fraud] {pattern} on {user_id} (requested)")
            if self.rng.random() < self.incidents_per_min / 60:
                pattern = str(self.rng.choice(["account_takeover", "phishing"], p=[0.4, 0.6]))
                self.start_incident(pattern, tick + 2)
                self.log(f"[fraud] {pattern} started")
            if self.rng.random() < 0.05:
                self._profile_update()
            self._drain(time.time())
            if tick - last_log > 30:
                self.log(f"{dt.datetime.now(IST):%H:%M:%S} {self.stats}")
                last_log = tick
            time.sleep(max(0.0, 1 - (time.time() - tick)))
        stop = time.time() + flush_minutes * 60
        while self.queue and time.time() < stop and not self._stop:
            self._drain(time.time()); time.sleep(1)
        self.running = False
        return self.stats

    def request_incident(self, pattern="account_takeover", user_id=None):
        """Queue a demo-speed fraud incident for the running run() loop (no second writer needed)."""
        self.requests.append((pattern, user_id))

    def stop(self):
        """Ask run() to finish after the current second."""
        self._stop = True

    # ---------------------------------------------------------------- demo helpers
    def inject(self, pattern="account_takeover", user_id=None, amount=None, with_complaint=False, message=None):
        """Fire one fraud incident right now at demo speed. Returns the txn_ids."""
        if not hasattr(self, "w"):
            self.load_world()
        victim = int(np.where(self.w.user_id == user_id)[0][0]) if user_id else None
        inc = self.start_incident(pattern, time.time() + 1, victim=victim, amount=amount, demo=True,
                                  complaint=with_complaint, message=message)
        while len(inc["ids"]) < len(inc["rows"]):
            self._drain(time.time()); time.sleep(0.5)
        if with_complaint:
            t = time.time() + 8
            while time.time() < t:
                self._drain(time.time()); time.sleep(0.5)
        ids = [inc["ids"][i] for i in sorted(inc["ids"])]
        self.log(f"Injected {pattern} on {inc['rows'][0]['payer_user_id']}: {len(ids)} payments {ids[0]}..{ids[-1]}")
        return ids

    def pay(self, user_id, payee_vpa, amount, device_id=None):
        """Send ONE payment through the guard, e.g. to a payee that was just blocked."""
        if not hasattr(self, "w"):
            self.load_world()
        u = int(np.where(self.w.user_id == user_id)[0][0])
        shop = payee_vpa.endswith("@apbiz")
        row = {"txn_ts": time.time(), "payer_user_id": user_id, "payee_vpa": payee_vpa,
               "payee_type": "P2M" if shop else "P2P", "payee_name": None, "amount": float(amount),
               "device_id": device_id or self.w.device_id[self.w.dev1[u]], "city": CITY[self.w.city_idx[u]],
               "status": "SUCCESS"}
        tid = self.write_payments([row])[0]
        cols = ["txn_id", "amount", "status", "decision", "reasons", "latency_ms"]
        res = self.q("""SELECT t.txn_id, t.amount, t.status, d.decision, d.reasons, d.latency_ms
                        FROM transactions t LEFT JOIN risk.payment_decisions d ON d.txn_id = t.txn_id
                        WHERE t.txn_id = %s""", (tid,)) if self.guard_ready() else \
            [self.q("SELECT txn_id, amount, status FROM transactions WHERE txn_id = %s", (tid,))[0] + (None, None, None)]
        out = dict(zip(cols, res[0]))
        self.log(f"Rs {float(amount):,.0f} {user_id} -> {payee_vpa}: {out['status']} {out['decision'] or ''} {out['reasons'] or ''}")
        return out
