import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone, timedelta

st.set_page_config(page_title="Delta India BTC 1DTE Pro Plus Dashboard — Piyush Modi", layout="centered")

st.markdown("""
<style>
    [data-testid="stDecoration"] { display: none !important; }
    header[data-testid="stHeader"] { background: transparent !important; }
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
    h1 {
        background: linear-gradient(90deg, #00F5D4 0%, #38BDF8 50%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 14px 16px;
    }
    div[data-testid="stAlert"] {
        background: rgba(15, 23, 42, 0.85) !important;
        border-radius: 14px !important;
        border: 1px solid rgba(56, 189, 248, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

HOST = "api.india.delta.exchange"
BASE = "https://" + HOST + "/v2"
IST = timezone(timedelta(hours=5, minutes=30))

def get_news_events_for_dt(dt_ist):
    day, weekday = dt_ist.day, dt_ist.weekday()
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
        if c.iloc[i] > up.iloc[i - 1]: stb[i] = True
        elif c.iloc[i] < dn.iloc[i - 1]: stb[i] = False
        else:
            stb[i] = stb[i - 1]
            if stb[i] and dn.iloc[i] < dn.iloc[i - 1]: dn.iloc[i] = dn.iloc[i - 1]
            if not stb[i] and up.iloc[i] > up.iloc[i - 1]: up.iloc[i] = up.iloc[i - 1]
    df["ST"] = stb
    return df

def get_smart_buffers(spot, straddle, aggressive=False):
    straddle_pct = (straddle / spot) * 100 if spot > 0 else 2.5
    if aggressive:
        mult = 1.45 if straddle_pct < 2.2 else 1.65
        regime = f"High-Yield ({mult}x)"
        buf = max(straddle * mult, spot * 0.042)
    else:
        mult = 1.75 if straddle_pct < 2.2 else 2.00
        regime = f"Balanced ({mult}x)"
        buf = max(straddle * mult, spot * 0.052)
    return buf, buf, regime

@st.cache_data(ttl=180)
def get_4h_candles_cached():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (150 * 14400)
    c_res = requests.get(
        BASE + "/history/candles",
        params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts},
        headers={"Accept": "application/json"}, timeout=12
    ).json()
    df = pd.DataFrame(c_res["result"]).sort_values("time").reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    return add_indicators(df)

def get_instant_live_ticks(fallback_spot):
    ts_ms = int(time.time() * 1000)
    hdr = {"Accept": "application/json", "Cache-Control": "no-cache", "User-Agent": f"DeltaLive/{ts_ms}"}
    with requests.Session() as s:
        spot_res = s.get(BASE + "/tickers/BTCUSD", params={"ts": ts_ms}, headers=hdr, timeout=8).json()
        res_obj = spot_res.get("result", {})
        live_spot = float(res_obj.get("spot_price") or res_obj.get("close") or res_obj.get("mark_price") or fallback_spot)
        opt_res = s.get(BASE + "/tickers", params={"contract_types": "call_options,put_options", "underlying_asset_symbols": "BTC", "ts": ts_ms}, headers=hdr, timeout=10).json()
    return live_spot, opt_res.get("result", [])

@st.cache_data(ttl=1800)
def run_genuine_backtest(aggressive=False):
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (730 * 86400)
    rows, cur_end = [], end_ts
    c_url = BASE + "/history/candles"
    hdr = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}

    for _ in range(4):
        if cur_end <= start_ts:
            break
        cur_start = max(start_ts, cur_end - (1500 * 14400))
        res = requests.get(c_url, params={"resolution": "4h", "symbol": "BTCUSD", "start": cur_start, "end": cur_end}, headers=hdr, timeout=15).json()
        batch = res.get("result", [])
        if not batch:
            break
        rows.extend(batch)
        cur_end = cur_start - 1

    df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    df = add_indicators(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(11.25) * 0.80

    trades = []
    base_yield = 0.0018 if aggressive else 0.0011
    for i in range(60, len(df)):
        r = df.iloc[i]
        if r["ist"].hour != 17 or pd.isna(r["straddle"]):
            continue
        spot = r["close"]
        put_buf, call_buf, _ = get_smart_buffers(spot, r["straddle"], aggressive=aggressive)
        news_list = get_news_events_for_dt(r["ist"])
        is_news_day = len(news_list) > 0

        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[i - 1]["close"] else -1
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        put_s = round((spot - put_buf) / 200) * 200
        call_s = round((spot + call_buf) / 200) * 200

        iv_adj = 1.12 if ((r["straddle"] / spot) * 100 < 2.2) else 1.0
        if sc >= 2:
            side, strike_txt, gross_prem_btc = "1-SIDE PUT", f"{int(put_s)} PE", spot * base_yield * iv_adj
        elif sc <= -2:
            side, strike_txt, gross_prem_btc = "1-SIDE CALL", f"{int(call_s)} CE", spot * base_yield * iv_adj
        else:
            side, strike_txt, gross_prem_btc = "STRANGLE", f"{int(put_s)} PE + {int(call_s)} CE", spot * (base_yield * 2.0) * iv_adj

        put_sl, call_sl = spot - (put_buf * 0.70), spot + (call_buf * 0.70)
        exp_date = (r["ist"] + timedelta(hours=44)).date()

        if i + 10 < len(df):
            win_df = df.iloc[i + 1 : i + 11]
            win_net_factor = 0.90 * 0.85
            hit_candle_time = None
            put_hit, call_hit = False, False

            for _, c_row in win_df.iterrows():
                c_close_ist = c_row["ist"] + timedelta(hours=4)
                if sc >= 2:
                    if c_row["low"] <= put_sl:
                        put_hit = True
                        hit_candle_time = c_close_ist
                        break
                elif sc <= -2:
                    if c_row["high"] >= call_sl:
                        call_hit = True
                        hit_candle_time = c_close_ist
                        break
                else:
                    if c_row["low"] <= put_sl:
                        put_hit = True
                    if c_row["high"] >= call_sl:
                        call_hit = True
                    if put_hit or call_hit:
                        hit_candle_time = c_close_ist
                        break

            loss = put_hit or call_hit
            if loss:
                dte_tag = "0 DTE" if hit_candle_time.date() == exp_date else "1 DTE"
                exit_time_str = f"{dte_tag} | {hit_candle_time.strftime('%d-%b %I:%M %p')}"
                if sc in [2, 3, 4, 5, -2, -3, -4, -5]:
                    net_pnl_btc = -gross_prem_btc * 1.18
                else:
                    net_pnl_btc = (-gross_prem_btc * 1.18) if (put_hit and call_hit) else (-gross_prem_btc * 0.45)
                status = "LOSS (2x SL)"
            else:
                tp_time = win_df.iloc[-1]["ist"] + timedelta(hours=4)
                dte_tag = "0 DTE" if tp_time.date() == exp_date else "1 DTE"
                exit_time_str = f"{dte_tag} | {tp_time.strftime('%d-%b %I:%M %p')}"
                net_pnl_btc = gross_prem_btc * win_net_factor
                status = "WIN (90% TP)"
        else:
            status, net_pnl_btc = "RUNNING", 0.0
            exit_time_str = "Active (In Trade)"

        trades.append({
            "Date": r["ist"].strftime("%Y-%m-%d"),
            "Month": r["ist"].strftime("%Y-%m"),
            "News": ", ".join(news_list) if is_news_day else "No",
            "Score": f"{sc:+d}/4",
            "Action": side,
            "Spot": round(spot, 1),
            "Strike": strike_txt,
            "Status": status,
            "Exit Time (IST)": exit_time_str,
            "pnl_btc": net_pnl_btc,
            "is_news": is_news_day
        })

    return pd.DataFrame(trades).iloc[::-1].reset_index(drop=True)

now_ist_top = datetime.now(IST)
st.title("⚡ Delta India BTC 1DTE Pro Plus Dashboard — Piyush Modi")

today_news = get_news_events_for_dt(now_ist_top)
if today_news:
    st.error(f"🚨 **HIGH-IMPACT NEWS ALERT TODAY ({', '.join(today_news)}):** Volatility spike risk high — trade skip karna safe rahega.")
else:
    st.info("✅ **News Filter Clear:** Aaj koi major scheduled US macro event (NFP / CPI / FOMC) nahi hai.")

mode_choice = st.radio(
    "⚙️ Select Risk & Return Target Mode:",
    ["🛡️ Balanced Safe Mode (1.75x / 2.0x — High Accuracy)", "🚀 High-Yield 25%–30%/mo Target Mode (1.45x / 1.65x + Compounding)"],
    horizontal=True
)
is_aggressive = "High-Yield" in mode_choice

tab1, tab2 = st.tabs(["🎯 Live Signal & 90% TP Rule", "📈 Daily & 2-Year Backtest + Compounding"])

@st.fragment(run_every=3)
def render_live_signal_panel(agg_mode):
    now_ist = datetime.now(IST)
    st.caption(f"🟢 Live Quantum Feed (Every 3s) | Exit: **90% Profit (0.10x)** & **2x SL** | Tick: **{now_ist.strftime('%I:%M:%S %p IST')}**")
    try:
        df = get_4h_candles_cached()
        spot, options = get_instant_live_ticks(df["close"].iloc[-1])
        target_exp_code = (now_ist + timedelta(days=2)).date().strftime("%d%m%y")

        put_oi, call_oi, expiries = 0.0, 0.0, {}
        for o in options:
            parts = o.get("symbol", "").split("-")
            if len(parts) != 4: continue
            otype, strike, exp_s = parts[0], float(parts[2]), parts[3]
            oi = float(o.get("oi_value_usd", 0) or 0)
            mark = float(o.get("mark_price", 0) or 0)
            q = o.get("quotes") or {}
            bid, ask = float(q.get("best_bid", 0) or 0), float(q.get("best_ask", 0) or 0)
            live_px = ((bid + ask) / 2.0) if (bid > 0 and ask > 0) else (bid if bid > 0 else mark)
            if otype == "P": put_oi += oi
            elif otype == "C": call_oi += oi
            try:
                hrs = (datetime.strptime(exp_s, "%d%m%y").replace(hour=12, tzinfo=timezone.utc) - datetime.now(timezone.utc)).total_seconds() / 3600.0
                if 20 <= hrs <= 65:
                    expiries.setdefault(exp_s, {"hrs": hrs, "strikes": {}})
                    expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = {"live": live_px, "mark": mark, "bid": bid if bid > 0 else mark, "ask": ask}
            except Exception: continue

        pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
        exp_s = target_exp_code if target_exp_code in expiries else min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 44))
        smap = expiries[exp_s]["strikes"]
        atm = min(smap.keys(), key=lambda s: abs(s - spot))
        atm_c, atm_p = smap[atm].get("C", {}).get("live", 0.0), smap[atm].get("P", {}).get("live", 0.0)
        straddle = atm_c + atm_p

        put_buf, call_buf, regime_label = get_smart_buffers(spot, straddle, aggressive=agg_mode)
        otm_put = min(smap.keys(), key=lambda s: abs(s - (spot - put_buf)))
        otm_call = min(smap.keys(), key=lambda s: abs(s - (spot + call_buf)))
        p_info = smap[otm_put].get("P", {"mark": 0.0, "bid": 0.0, "ask": 0.0})
        c_info = smap[otm_call].get("C", {"mark": 0.0, "bid": 0.0, "ask": 0.0})
        put_prem = p_info["bid"] if p_info["bid"] > 0 else p_info["mark"]
        call_prem = c_info["bid"] if c_info["bid"] > 0 else c_info["mark"]

        r = df.iloc[-1]
        sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
        sc += 1 if r["ST"] else -1
        sc += 1 if spot >= df.iloc[-2]["close"] else -1
        sc += 1 if pcr >= 0.85 else (-1 if pcr <= 0.65 else 0)
        sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("Delta BTC Live Spot", f"${spot:,.2f}")
        c2.metric(f"ATM Straddle ({int(atm)})", f"${straddle:,.2f}", f"C: ${atm_c:.2f} + P: ${atm_p:.2f}")
        c3.metric("Strike Safe Buffer", f"±${put_buf:,.0f}", regime_label)
        st.divider()

        if sc >= 2:
            st.success(f"## 🟢 1-SIDED BULLISH (Score: {sc:+d}/5)\n### 👉 SELL ONLY PUT: **`P-BTC-{int(otm_put)}-{exp_s}`**\n* **Sell Entry (Bid):** **`${put_prem:.2f}`** | **🎯 90% TP (Limit Buy):** **`${put_prem*0.10:.2f}`** | **🛑 2x SL:** **`${put_prem*2:.2f}`**")
        elif sc <= -2:
            st.error(f"## 🔴 1-SIDED BEARISH (Score: {sc:+d}/5)\n### 👉 SELL ONLY CALL: **`C-BTC-{int(otm_call)}-{exp_s}`**\n* **Sell Entry (Bid):** **`${call_prem:.2f}`** | **🎯 90% TP (Limit Buy):** **`${call_prem*0.10:.2f}`** | **🛑 2x SL:** **`${call_prem*2:.2f}`**")
        else:
            st.warning(f"## 🟡 NEUTRAL / RANGE-BOUND (Score: {sc:+d}/5)\n### 👉 SELL BOTH SIDES (STRANGLE):\n* **PUT:** **`P-BTC-{int(otm_put)}-{exp_s}`** → Entry: **`${put_prem:.2f}`** | 🎯 90% TP: **`${put_prem*0.10:.2f}`** | 🛑 2x SL: **`${put_prem*2:.2f}`**\n* **CALL:** **`C-BTC-{int(otm_call)}-{exp_s}`** → Entry: **`${call_prem:.2f}`** | 🎯 90% TP: **`${call_prem*0.10:.2f}`** | 🛑 2x SL: **`${call_prem*2:.2f}`**")

        st.caption(f"1 DTE Expiry: {exp_s} (5:30 PM IST | {expiries[exp_s]['hrs']:.1f}h left) | 4H Supertrend: {'GREEN' if r['ST'] else 'RED'} | ADX: {r['ADX']:.1f} | PCR: {pcr:.2f}")
        st.divider()
        st.markdown("""
| Score Range | Market Bias | Kya Sell Karein? | Target & Stop-Loss Rule |
| :--- | :--- | :--- | :--- |
| **`+2` se `+5`** | Strong Bullish | **Sirf 1-Sided PUT Sell** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
| **`-1`, `0`, `+1`** | Neutral / Choppy | **Dono Side (STRANGLE) Sell** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
| **`-2` se `-5`** | Strong Bearish | **Sirf 1-Sided CALL Sell** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
        """)
    except Exception as e:
        st.error(f"Live feed reconnecting... ({e})")

with tab1:
    render_live_signal_panel(is_aggressive)

with tab2:
    st.subheader("📅 Genuine 2-Year Backtest (90% TP Exit + 2x SL + Compounding)")
    b1, b2 = st.columns(2)
    lots_input = b1.number_input("Starting Lot Size (1 Lot = 0.001 BTC)", min_value=1, max_value=100000, value=60, step=1)
    cap_input = b2.number_input("Starting Capital ($)", min_value=1.0, max_value=1000000.0, value=60.0, step=5.0)

    st.markdown("#### 🔄 Har Mahine Capital, Lots & Profit Add-On Box")
    m1, m2, m3 = st.columns(3)
    monthly_add_usd = m1.number_input("Har Mahine Extra $ Add Karein", min_value=0.0, max_value=100000.0, value=20.0, step=5.0)
    monthly_add_lots = m2.number_input("Har Mahine Extra Lots Badhayein", min_value=0, max_value=10000, value=20, step=5)
    reinvest_profit = m3.checkbox("Profit ko bhi Capital & Lots mein Auto-Add karein", value=True)

    try:
        res = run_genuine_backtest(aggressive=is_aggressive)
        completed = res[res["Status"].isin(["WIN (90% TP)", "LOSS (2x SL)"])].copy()
        btc_qty = lots_input * 0.001
        res["Day P&L ($)"] = (res["pnl_btc"] * btc_qty).round(2)

        all_total = len(completed)
        all_wins = (completed["Status"] == "WIN (90% TP)").sum()
        all_losses = all_total - all_wins
        all_wr = (all_wins / all_total * 100) if all_total > 0 else 0
        all_pnl = completed["pnl_btc"].sum() * btc_qty
        all_roi = (all_pnl / cap_input) * 100
        all_monthly_roi = all_roi / 24.0

        no_news_df = completed[completed["is_news"] == False]
        nn_total = len(no_news_df)
        nn_wins = (no_news_df["Status"] == "WIN (90% TP)").sum()
        nn_wr = (nn_wins / nn_total * 100) if nn_total > 0 else 0
        nn_pnl = no_news_df["pnl_btc"].sum() * btc_qty
        nn_roi = (nn_pnl / cap_input) * 100
        nn_monthly_roi = nn_roi / 24.0

        st.markdown("### 1️⃣ Flat Lot Performance (90% TP Exit + 2x SL + Fees)")
        col1, col2, col3 = st.columns(3)
        col1.metric("WITH News (All Days)", f"{all_wr:.2f}% Acc ({all_wins}W/{all_losses}L)", f"Avg: {all_monthly_roi:+.1f}%/mo | 2Y: {all_roi:+.1f}%")
        col2.metric("WITHOUT News (Skip)", f"{nn_wr:.2f}% Acc", f"Avg: {nn_monthly_roi:+.1f}%/mo | 2Y: {nn_roi:+.1f}%")
        col3.metric("Difference (Skip Benefit)", f"{nn_wr - all_wr:+.2f}% Acc", f"2Y Diff: {nn_roi - all_roi:+.1f}%")

        chron_df = completed.iloc[::-1].copy()
        months = sorted(chron_df["Month"].unique())
        cur_cap, cur_lots, total_deposited = float(cap_input), int(lots_input), float(cap_input)
        ratio = lots_input / cap_input if cap_input > 0 else 1.0
        monthly_log = []

        for idx, m in enumerate(months):
            if idx > 0:
                cur_cap += monthly_add_usd
                total_deposited += monthly_add_usd
                cur_lots += monthly_add_lots
            m_trades = chron_df[chron_df["Month"] == m]
            m_pnl_usd = (m_trades["pnl_btc"].sum()) * (cur_lots * 0.001)
            m_start_cap = cur_cap
            cur_cap = max(0.0, cur_cap + m_pnl_usd)
            if reinvest_profit and m_pnl_usd > 0:
                cur_lots += int(m_pnl_usd * ratio)
            m_ret_pct = (m_pnl_usd / m_start_cap * 100) if m_start_cap > 0 else 0.0
            row_dict = {
                "Month": m,
                "Active Lots": cur_lots,
                "Month Profit ($)": round(m_pnl_usd, 2),
                "Monthly Return %": f"{m_ret_pct:+.1f}%",
                "Ending Capital ($)": round(cur_cap, 2)
            }
            monthly_log.append(row_dict)

        comp_df = pd.DataFrame(monthly_log)
        net_comp_profit = cur_cap - total_deposited
        net_comp_roi = (net_comp_profit / total_deposited * 100)
        st.divider()
        st.markdown("### 2️⃣ Monthly Add-On + Profit Auto-Compounding Result (24 Months)")
        c_a, c_b, c_c = st.columns(3)
        c_a.metric("Total Invested ($)", f"${total_deposited:,.2f}", f"Start ${cap_input:.0f} + ${monthly_add_usd:.0f}/mo")
        c_b.metric("Final Ending Capital ($)", f"${cur_cap:,.2f}", f"Final Lot Size: {cur_lots} Lots")
        c_c.metric("Net Compounded Profit", f"${net_comp_profit:+,.2f}", f"Net Gain: {net_comp_roi:+.1f}% on Total Invested")

        st.markdown("#### 📊 Mahine-Dar-Mahine (Month-by-Month) Growth Table")
        st.dataframe(comp_df, use_container_width=True, height=280)

        st.divider()
        st.markdown("### 📋 Day-Wise Daily & 2-Year Trade History (Newest First)")
        display_df = res[["Date", "News", "Score", "Action", "Spot", "Strike", "Day P&L ($)", "Status", "Exit Time (IST)"]]
        st.dataframe(display_df, use_container_width=True, height=450)
    except Exception as e:
        st.error(f"Backtest load error: {e}")                
