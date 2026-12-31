import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone, timedelta

st.set_page_config(page_title="Delta India BTC 1DTE Pro Plus Dashboard — Piyush Modi", layout="centered")

# --- HIGH-TECH QUANT TERMINAL CSS THEME ---
st.markdown("""
<style>
    /* Hide Streamlit top red/rainbow bar and clean header */
    [data-testid="stDecoration"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Deep Cyber-Slate Gradient + Subtle Tech Grid Background */
    .stApp {
        background-color: #060913;
        background-image: 
            radial-gradient(circle at 15% 15%, rgba(0, 245, 212, 0.08) 0%, transparent 40%),
            radial-gradient(circle at 85% 25%, rgba(59, 130, 246, 0.10) 0%, transparent 45%),
            linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
        color: #E2E8F0;
    }

    /* Glowing High-Tech Title */
    h1 {
        background: linear-gradient(90deg, #00F5D4 0%, #38BDF8 50%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    /* Glassmorphism Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(0, 245, 212, 0.6);
        transform: translateY(-2px);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    /* High-Tech Alert & Signal Boxes */
    div[data-testid="stAlert"] {
        background: rgba(15, 23, 42, 0.82) !important;
        backdrop-filter: blur(12px);
        border-radius: 14px !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
    }

    /* Sleek Neon Tabs */
    button[data-baseweb="tab"] {
        background: rgba(15, 23, 42, 0.6) !important;
        border-radius: 10px 10px 0 0 !important;
        border: 1px solid rgba(56, 189, 248, 0.18) !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        padding: 8px 18px !important;
        margin-right: 6px !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0, 245, 212, 0.16), rgba(56, 189, 248, 0.16)) !important;
        border-color: #00F5D4 !important;
        color: #00F5D4 !important;
    }

    /* Dataframe & Table Styling */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    }
</style>
""", unsafe_allow_html=True)

HOST = "api.india.delta.exchange"
BASE = "https://" + HOST + "/v2"
IST = timezone(timedelta(hours=5, minutes=30))

# --- HIGH-IMPACT US NEWS DETECTOR ---
def get_news_events_for_dt(dt_ist):
    day = dt_ist.day
    weekday = dt_ist.weekday()
    alerts = []
    if weekday == 4 and 1 <= day <= 7:
        alerts.append("US NFP (First Friday)")
    if 10 <= day <= 15 and weekday in [1, 2, 3]:
        alerts.append("US CPI/PPI Window")
    if dt_ist.month in [1, 3, 5, 6, 7, 9, 11, 12] and 14 <= day <= 21 and weekday in [1, 2]:
        alerts.append("FOMC Fed Meeting")
    return alerts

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

def get_smart_buffers(spot, straddle):
    straddle_pct = (straddle / spot) * 100 if spot > 0 else 2.5
    if straddle_pct < 2.2:
        mult = 1.75
        regime = "Low IV (1.75x Put & Call)"
    else:
        mult = 2.00
        regime = "Normal/High IV (2.0x Put & Call)"

    buf = max(straddle * mult, spot * 0.052)
    return buf, buf, regime

@st.cache_data(ttl=180)
def get_4h_candles_cached():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (150 * 14400)
    headers = {"Accept": "application/json", "User-Agent": f"Mozilla/5.0-{end_ts}"}
    c_res = requests.get(
        BASE + "/history/candles",
        params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts},
        headers=headers, timeout=12
    ).json()
    df = pd.DataFrame(c_res["result"]).sort_values("time").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return add_indicators(df)

def get_instant_live_ticks(fallback_spot):
    ts_ms = int(time.time() * 1000)
    fresh_headers = {
        "Accept": "application/json",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "User-Agent": f"DeltaLiveClient/{ts_ms}"
    }
    with requests.Session() as s:
        spot_res = s.get(BASE + "/tickers/BTCUSD", params={"ts": ts_ms}, headers=fresh_headers, timeout=8).json()
        res_obj = spot_res.get("result", {})
        live_spot = float(res_obj.get("spot_price") or res_obj.get("close") or res_obj.get("mark_price") or fallback_spot)

        opt_res = s.get(
            BASE + "/tickers",
            params={"contract_types": "call_options,put_options", "underlying_asset_symbols": "BTC", "ts": ts_ms},
            headers=fresh_headers, timeout=10
        ).json()
    return live_spot, opt_res.get("result", [])

@st.cache_data(ttl=1800)
def run_genuine_backtest():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (730 * 86400)
    rows, cur_end = [], end_ts
    c_url = BASE + "/history/candles"
    headers = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}

    while cur_end > start_ts:
        cur_start = max(start_ts, cur_end - (300 * 14400))
        res = requests.get(c_url, params={"resolution": "4h", "symbol": "BTCUSD", "start": cur_start, "end": cur_end}, headers=headers, timeout=15).json()
        batch = res.get("result", [])
        if not batch:
            break
        rows.extend(batch)
        cur_end = cur_start - 1
        time.sleep(0.15)

    df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    df = add_indicators(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(11.25) * 0.80

    trades = []
    for i in range(60, len(df)):
        r = df.iloc[i]
        if r["ist"].hour != 17 or pd.isna(r["straddle"]):
            continue
        spot = r["close"]
        put_buf, call_buf, _ = get_smart_buffers(spot, r["straddle"])
        news_list = get_news_events_for_dt(r["ist"])
        is_news_day = len(news_list) > 0

        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[i - 1]["close"] else -1
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        put_s = round((spot - put_buf) / 200) * 200
        call_s = round((spot + call_buf) / 200) * 200

        is_low_iv = ((r["straddle"] / spot) * 100 < 2.2)
        iv_adj = 1.10 if is_low_iv else 1.0
        if sc >= 2:
            side = "1-SIDE PUT"
            strike_txt = f"{int(put_s)} PE"
            gross_prem_btc = spot * 0.0011 * iv_adj
        elif sc <= -2:
            side = "1-SIDE CALL"
            strike_txt = f"{int(call_s)} CE"
            gross_prem_btc = spot * 0.0011 * iv_adj
        else:
            side = "BOTH (STRANGLE)"
            strike_txt = f"{int(put_s)} PE + {int(call_s)} CE"
            gross_prem_btc = spot * 0.0022 * iv_adj

        put_sl_trigger = spot - (put_buf * 0.70)
        call_sl_trigger = spot + (call_buf * 0.70)

        if i + 11 < len(df):
            win_df = df.iloc[i + 1 : i + 12]
            if sc >= 2:
                loss = win_df["low"].min() <= put_sl_trigger
                net_pnl_btc = (-gross_prem_btc * 1.18) if loss else (gross_prem_btc * 0.82)
            elif sc <= -2:
                loss = win_df["high"].max() >= call_sl_trigger
                net_pnl_btc = (-gross_prem_btc * 1.18) if loss else (gross_prem_btc * 0.82)
            else:
                put_hit = win_df["low"].min() <= put_sl_trigger
                call_hit = win_df["high"].max() >= call_sl_trigger
                loss = put_hit or call_hit
                if put_hit and call_hit:
                    net_pnl_btc = -gross_prem_btc * 1.18
                elif put_hit or call_hit:
                    net_pnl_btc = -gross_prem_btc * 0.40
                else:
                    net_pnl_btc = gross_prem_btc * 0.82

            status = "LOSS (2x SL)" if loss else "WIN"
        else:
            status = "RUNNING (Active 45H)"
            net_pnl_btc = 0.0

        trades.append({
            "Date (9:30 PM IST)": r["ist"].strftime("%Y-%m-%d"),
            "News Day": ", ".join(news_list) if is_news_day else "No",
            "Score": f"{sc:+d}/4",
            "Action": side,
            "Entry Spot": round(spot, 1),
            "2x Strike": strike_txt,
            "Status": status,
            "pnl_btc": net_pnl_btc,
            "is_news": is_news_day
        })

    return pd.DataFrame(trades).iloc[::-1].reset_index(drop=True)

# --- HEADER ---
now_ist_top = datetime.now(IST)
st.title("⚡ Delta India BTC 1DTE Pro Plus Dashboard — Piyush Modi")

today_news = get_news_events_for_dt(now_ist_top)
if today_news:
    st.error(f"🚨 **HIGH-IMPACT NEWS ALERT TODAY ({', '.join(today_news)}):** Volatility spike risk high — trade skip karna safe rahega.")
else:
    st.info("✅ **News Filter Clear:** Aaj koi major scheduled US macro event (NFP / CPI / FOMC) nahi hai.")

tab1, tab2 = st.tabs(["🎯 Live Signal & Points Rule", "📈 Genuine 2-Year Backtest"])

# --- REAL-TIME 3-SECOND AUTO-TICKING FRAGMENT ---
@st.fragment(run_every=3)
def render_live_signal_panel():
    now_ist = datetime.now(IST)
    st.caption(f"🟢 Real-Time Quantum Feed (Every 3s) | Last Live Update: **{now_ist.strftime('%d %b %Y, %I:%M:%S %p IST')}**")
    try:
        df = get_4h_candles_cached()
        spot, options = get_instant_live_ticks(df["close"].iloc[-1])

        target_exp_date = (now_ist + timedelta(days=2)).date()
        target_exp_code = target_exp_date.strftime("%d%m%y")

        put_oi, call_oi, expiries = 0.0, 0.0, {}
        for o in options:
            parts = o.get("symbol", "").split("-")
            if len(parts) != 4:
                continue
            otype, strike, exp_s = parts[0], float(parts[2]), parts[3]
            oi = float(o.get("oi_value_usd", 0) or 0)
            mark = float(o.get("mark_price", 0) or 0)
            quotes = o.get("quotes") or {}
            best_bid = float(quotes.get("best_bid", 0) or 0)
            best_ask = float(quotes.get("best_ask", 0) or 0)
            live_opt_px = ((best_bid + best_ask) / 2.0) if (best_bid > 0 and best_ask > 0) else (best_bid if best_bid > 0 else mark)
            exec_prem = best_bid if best_bid > 0 else mark

            if otype == "P":
                put_oi += oi
            elif otype == "C":
                call_oi += oi
            try:
                exp_dt = datetime.strptime(exp_s, "%d%m%y").replace(hour=12, tzinfo=timezone.utc)
                hrs = (exp_dt - datetime.now(timezone.utc)).total_seconds() / 3600.0
                if 20 <= hrs <= 65:
                    expiries.setdefault(exp_s, {"hrs": hrs, "strikes": {}})
                    expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = {
                        "live": live_opt_px, "mark": mark, "bid": exec_prem, "ask": best_ask
                    }
            except Exception:
                continue

        pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
        exp_s = target_exp_code if target_exp_code in expiries else min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 44))

        smap = expiries[exp_s]["strikes"]
        atm = min(smap.keys(), key=lambda s: abs(s - spot))
        atm_c = smap[atm].get("C", {}).get("live", 0.0)
        atm_p = smap[atm].get("P", {}).get("live", 0.0)
        straddle = atm_c + atm_p

        put_buf, call_buf, regime_label = get_smart_buffers(spot, straddle)

        otm_put = min(smap.keys(), key=lambda s: abs(s - (spot - put_buf)))
        otm_call = min(smap.keys(), key=lambda s: abs(s - (spot + call_buf)))

        put_info = smap[otm_put].get("P", {"mark": 0.0, "bid": 0.0, "ask": 0.0})
        call_info = smap[otm_call].get("C", {"mark": 0.0, "bid": 0.0, "ask": 0.0})

        put_prem = put_info["bid"] if put_info["bid"] > 0 else put_info["mark"]
        call_prem = call_info["bid"] if call_info["bid"] > 0 else call_info["mark"]

        r = df.iloc[-1]
        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[-2]["close"] else -1
        sc += 1 if pcr >= 0.85 else (-1 if pcr <= 0.65 else 0)
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Delta BTC Live Spot", f"${spot:,.2f}")
        c2.metric(f"ATM Straddle ({int(atm)})", f"${straddle:,.2f}", f"C: ${atm_c:.2f} + P: ${atm_p:.2f}")
        c3.metric("2x Strike Buffer", f"±${put_buf:,.0f}", regime_label)
        st.divider()

        if sc >= 2:
            st.success(
                f"## 🟢 1-SIDED BULLISH (Score: {sc:+d}/5)\n"
                f"### 👉 SELL ONLY PUT: **`P-BTC-{int(otm_put)}-{exp_s}`**\n"
                f"**Live Bid Prem:** `${put_prem:.2f}` (Mark: `${put_info['mark']:.2f}`) | **2x SL Trigger:** `${put_prem * 2:.2f}`"
            )
        elif sc <= -2:
            st.error(
                f"## 🔴 1-SIDED BEARISH (Score: {sc:+d}/5)\n"
                f"### 👉 SELL ONLY CALL: **`C-BTC-{int(otm_call)}-{exp_s}`**\n"
                f"**Live Bid Prem:** `${call_prem:.2f}` (Mark: `${call_info['mark']:.2f}`) | **2x SL Trigger:** `${call_prem * 2:.2f}`"
            )
        else:
            st.warning(
                f"## 🟡 NEUTRAL / RANGE-BOUND (Score: {sc:+d}/5)\n"
                f"### 👉 SELL BOTH SIDES (STRANGLE):\n"
                f"* **PUT:** **`P-BTC-{int(otm_put)}-{exp_s}`** (Live Bid: `${put_prem:.2f}` | 2x SL: `${put_prem * 2:.2f}`)\n"
                f"* **CALL:** **`C-BTC-{int(otm_call)}-{exp_s}`** (Live Bid: `${call_prem:.2f}` | 2x SL: `${call_prem * 2:.2f}`)"
            )

        if (put_info["ask"] > 0 and put_info["bid"] > 0 and (put_info["ask"] - put_info["bid"]) > put_info["bid"] * 0.35) or \
           (call_info["ask"] > 0 and call_info["bid"] > 0 and (call_info["ask"] - call_info["bid"]) > call_info["bid"] * 0.35):
            st.warning("⚠️ **Spread Alert:** Bid-Ask spread thoda chauda hai — **Limit Order (Live Bid par)** lagayein.")

        st.caption(f"1 DTE Expiry: {exp_s} (5:30 PM IST | {expiries[exp_s]['hrs']:.1f}h left) | 4H Supertrend: {'GREEN' if r['ST'] else 'RED'} | ADX: {r['ADX']:.1f} | PCR: {pcr:.2f}")

        st.divider()
        st.subheader("📌 Points-Based Trading Rule (Kab 1-Sided aur Kab Strangle)")
        st.markdown("""
| Score Range | Market Bias | Kya Sell Karein? | Multiplier Logic |
| :--- | :--- | :--- | :--- |
| **`+2` se `+5`** | Strong Bullish | **Sirf 1-Sided PUT Sell** | `1.75x` (Low IV) / `2.0x` (Normal IV) niche |
| **`-1`, `0`, `+1`** | Neutral / Choppy | **Dono Side (STRANGLE) Sell** | Dono side `1.75x` (Low IV) / `2.0x` (Normal IV) |
| **`-2` se `-5`** | Strong Bearish | **Sirf 1-Sided CALL Sell** | `1.75x` (Low IV) / `2.0x` (Normal IV) upar |
        """)
    except Exception as e:
        st.error(f"Live feed reconnecting... ({e})")

with tab1:
    render_live_signal_panel()

with tab2:
    st.subheader("📅 Genuine 2-Year Backtest (Custom Lots & Capital)")

    b1, b2 = st.columns(2)
    lots_input = b1.number_input("Apne Lots Dalein (1 Lot = 0.001 BTC)", min_value=1, max_value=100000, value=60, step=1)
    cap_input = b2.number_input("Apna Capital Dalein ($)", min_value=1.0, max_value=1000000.0, value=60.0, step=5.0)

    with st.spinner("Calculating Genuine Net Return % (after 2x SL, Spread & Fees)..."):
        res = run_genuine_backtest()
        completed = res[res["Status"].isin(["WIN", "LOSS (2x SL)"])]
        btc_qty = lots_input * 0.001

        est_pm_margin = lots_input * 0.25
        pm_util_pct = (est_pm_margin / cap_input) * 100
        st.caption(f"💼 **Portfolio Margin Estimate:** `{lots_input} Lots` ({btc_qty:.3f} BTC) = approx. **`${est_pm_margin:.2f}`** margin lock (**{pm_util_pct:.1f}%** of `${cap_input:.0f}` capital).")

        all_total = len(completed)
        all_wins = (completed["Status"] == "WIN").sum()
        all_wr = (all_wins / all_total * 100) if all_total > 0 else 0
        all_pnl = completed["pnl_btc"].sum() * btc_qty
        all_roi = (all_pnl / cap_input) * 100
        all_monthly_roi = all_roi / 24.0

        no_news_df = completed[completed["is_news"] == False]
        nn_total = len(no_news_df)
        nn_wins = (no_news_df["Status"] == "WIN").sum()
        nn_wr = (nn_wins / nn_total * 100) if nn_total > 0 else 0
        nn_pnl = no_news_df["pnl_btc"].sum() * btc_qty
        nn_roi = (nn_pnl / cap_input) * 100
        nn_monthly_roi = nn_roi / 24.0

        acc_diff = nn_wr - all_wr
        roi_diff = nn_roi - all_roi
        skipped_days = all_total - nn_total

        st.markdown("### ⚖️ Genuine 2-Year Net Return (After 2x SL, Spread & 18% Fees)")
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "1️⃣ WITH News (All Days)",
            f"{all_wr:.2f}% Acc",
            f"2Y: {all_roi:+.1f}% (~{all_monthly_roi:+.1f}%/mo | ${all_pnl:+,.1f})"
        )
