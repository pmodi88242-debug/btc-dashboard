import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone

st.set_page_config(page_title="Delta India BTC 1DTE", layout="centered")

# Full Delta Exchange India API URL (built safely)
HOST = "api.india.delta.exchange"
BASE = "https://" + HOST + "/v2"
HEADERS = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}

def add_indicators(df):
    df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)

    pdm = np.where((h.diff() > l.diff().abs()) & (h.diff() > 0), h.diff(), 0.0)
    mdm = np.where((l.diff().abs() > h.diff()) & (l.diff() < 0), l.diff().abs(), 0.0)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100 * (pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    mdi = 100 * (pd.Series(mdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    df["ADX"] = ((abs(pdi - mdi) / (pdi + mdi)) * 100).ewm(alpha=1/14, adjust=False).mean()

    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    hl2 = (h + l) / 2.0
    up, dn = (hl2 + 3 * atr10).copy(), (hl2 - 3 * atr10).copy()
    stb = [True] * len(df)
    for i in range(1, len(df)):
        if c.iloc[i] > up.iloc[i - 1]:
            stb[i] = True
        elif c.iloc[i] < dn.iloc[i - 1]:
            stb[i] = False
        else:
            stb[i] = stb[i - 1]
            if stb[i] and dn.iloc[i] < dn.iloc[i - 1]:
                dn.iloc[i] = dn.iloc[i - 1]
            if not stb[i] and up.iloc[i] > up.iloc[i - 1]:
                up.iloc[i] = up.iloc[i - 1]
    df["ST"] = stb
    return df

@st.cache_data(ttl=60)
def get_live_data():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (150 * 14400)
    c_url = BASE + "/history/candles"
    c_res = requests.get(c_url, params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts}, headers=HEADERS, timeout=15).json()
    df = pd.DataFrame(c_res["result"]).sort_values("time").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    t_url = BASE + "/tickers"
    opt_res = requests.get(t_url, params={"contract_types": "call_options,put_options", "underlying_asset_symbols": "BTC"}, headers=HEADERS, timeout=15).json()
    return df, opt_res.get("result", [])

def run_2yr_backtest():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (730 * 86400)
    rows, cur_end = [], end_ts
    c_url = BASE + "/history/candles"

    while cur_end > start_ts:
        cur_start = max(start_ts, cur_end - (300 * 14400))
        res = requests.get(c_url, params={"resolution": "4h", "symbol": "BTCUSD", "start": cur_start, "end": cur_end}, headers=HEADERS, timeout=15).json()
        batch = res.get("result", [])
        if not batch:
            break
        rows.extend(batch)
        cur_end = cur_start - 1
        time.sleep(0.2)

    df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    df = add_indicators(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(11.25) * 0.80

    trades = []
    for i in range(60, len(df) - 11):
        r = df.iloc[i]
        if r["ist"].hour != 17 or pd.isna(r["straddle"]):
            continue
        spot, buf = r["close"], r["straddle"] * 2.0
        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[i - 1]["close"] else -1
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        bull = (sc > 0) or (sc == 0 and r["ST"])
        win_df = df.iloc[i + 1 : i + 12]
        if bull:
            strike = round((spot - buf) / 200) * 200
            loss = win_df["low"].min() <= strike
            side = "PUT SELL"
        else:
            strike = round((spot + buf) / 200) * 200
            loss = win_df["high"].max() >= strike
            side = "CALL SELL"
        trades.append({"Date": r["ist"].strftime("%Y-%m-%d"), "Side": side, "Spot": spot, "Strike": strike, "Result": "LOSS" if loss else "WIN"})

    return pd.DataFrame(trades)

# --- UI ---
st.title("📊 Delta India: BTC 1DTE (45H) Signal & Backtest")
tab1, tab2 = st.tabs(["🎯 Live Signal & Strike", "📈 2-Year Backtest"])

with tab1:
    if st.button("🔄 Refresh Live Signal"):
        st.cache_data.clear()
    try:
        df, options = get_live_data()
        df = add_indicators(df)
        spot = df["close"].iloc[-1]

        put_oi, call_oi, expiries = 0.0, 0.0, {}
        for o in options:
            parts = o.get("symbol", "").split("-")
            if len(parts) != 4:
                continue
            otype, strike, exp_s = parts[0], float(parts[2]), parts[3]
            oi = float(o.get("oi_value_usd", 0) or 0)
            mark = float(o.get("mark_price", 0) or 0)
            if otype == "P":
                put_oi += oi
            elif otype == "C":
                call_oi += oi
            try:
                exp_dt = datetime.strptime(exp_s, "%d%m%y").replace(hour=12, tzinfo=timezone.utc)
                hrs = (exp_dt - datetime.now(timezone.utc)).total_seconds() / 3600.0
                if 20 <= hrs <= 60:
                    expiries.setdefault(exp_s, {"hrs": hrs, "strikes": {}})
                    expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = mark
            except Exception:
                continue

        pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
        exp_s = min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 45))
        smap = expiries[exp_s]["strikes"]
        atm = min(smap.keys(), key=lambda s: abs(s - spot))
        straddle = smap[atm].get("C", 0.0) + smap[atm].get("P", 0.0)
        buf = straddle * 2.0

        otm_put = min(smap.keys(), key=lambda s: abs(s - (spot - buf)))
        otm_call = min(smap.keys(), key=lambda s: abs(s - (spot + buf)))

        r = df.iloc[-1]
        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[-2]["close"] else -1
        sc += 1 if pcr >= 0.85 else (-1 if pcr <= 0.65 else 0)
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Delta BTC Spot", f"${spot:,.1f}")
        c2.metric("1x ATM Straddle", f"${straddle:,.0f}")
        c3.metric("2x Strike Buffer", f"±${buf:,.0f}")
        st.divider()

        if (sc > 0) or (sc == 0 and r["ST"]):
            st.success(f"## 🟢 SIDEWAYS TO BULLISH\n### 👉 SELL PUT: **`P-BTC-{int(otm_put)}-{exp_s}`**")
        else:
            st.error(f"## 🔴 SIDEWAYS TO BEARISH\n### 👉 SELL CALL: **`C-BTC-{int(otm_call)}-{exp_s}`**")

        st.caption(f"Score: {sc}/5 | 4H Supertrend: {'GREEN' if r['ST'] else 'RED'} | ADX: {r['ADX']:.1f} | PCR: {pcr:.2f}")
    except Exception as e:
        st.error(f"Error: {e}")

with tab2:
    if st.button("🚀 Run 2-Year Backtest Now"):
        with st.spinner("Downloading 2 years of Delta India data..."):
            res = run_2yr_backtest()
            wins = (res["Result"] == "WIN").sum()
            total = len(res)
            st.metric("2-Year Overall Win Rate", f"{wins/total*100:.2f}%", f"{wins} Wins / {total - wins} Losses ({total} Days)")
            st.dataframe(res, use_container_width=True)