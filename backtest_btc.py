import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone, timedelta
import json
import base64

GITHUB_REPO = "pmodi88242-debug/btc-dashboard"
GH_API_BASE = "https://" + "api." + "github.com" + "/repos/"

def load_saved_settings():
    default_cfg = {"margin_usd": 75.0, "total_lots": 50, "aggressive": False}
    try:
        r = requests.get(GH_API_BASE + GITHUB_REPO + "/contents/user_config.json", timeout=6)
        if r.status_code == 200:
            raw = base64.b64decode(r.json()["content"]).decode("utf-8")
            default_cfg.update(json.loads(raw))
    except Exception:
        pass
    return default_cfg

def save_settings_to_github(margin_val, lots_val, agg_val):
    gh_pat = st.secrets.get("GH_PAT", "").strip()
    if not gh_pat:
        return False, "Streamlit Secrets mein GH_PAT add karein."
    api_url = GH_API_BASE + GITHUB_REPO + "/contents/user_config.json"
    hdr = {"Authorization": f"token {gh_pat}", "Accept": "application/vnd.github.v3+json"}
    try:
        sha = None
        get_r = requests.get(api_url, headers=hdr, timeout=8)
        if get_r.status_code == 200:
            sha = get_r.json().get("sha")
        payload_str = json.dumps({"margin_usd": float(margin_val), "total_lots": int(lots_val), "aggressive": bool(agg_val)}, indent=2)
        b64_content = base64.b64encode(payload_str.encode("utf-8")).decode("utf-8")
        body = {"message": f"Update trading lots to {lots_val}L", "content": b64_content}
        if sha:
            body["sha"] = sha
        put_r = requests.put(api_url, headers=hdr, json=body, timeout=10)
        if put_r.status_code in [200, 201]:
            return True, f"✅ Saved! Ab Dashboard aur 10:30 PM Telegram Bot dono {lots_val} Lots (${margin_val:.0f}) par chalenge."
        return False, f"Save Error ({put_r.status_code}): {put_r.text}"
    except Exception as e:
        return False, f"Network Error: {e}"


    
   
    


    
    
        
    

st.set_page_config(page_title="Delta India BTC 1DTE 10:30 PM Pro Dashboard — Piyush Modi", layout="centered")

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

def send_telegram_alert(bot_token, chat_id, message_text):
    if not bot_token or not chat_id:
        return False, "Bot Token ya Chat ID khali hai."
    url = "https://" + "api.telegram.org/bot" + bot_token.strip() + "/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": str(chat_id).strip(), "text": message_text, "parse_mode": "HTML"},
            timeout=10
        )
        if resp.status_code == 200:
            return True, "Alert Sent!"
        return False, f"Telegram Error ({resp.status_code}): {resp.text}"
    except Exception as e:
        return False, str(e)

def get_news_events_for_dt(dt_ist):
    day, weekday = dt_ist.day, dt_ist.weekday()
    alerts = []
    if weekday == 4 and 1 <= day <= 7:
        alerts.append("US NFP (First Friday)")
    if 10 <= day <= 15 and weekday in [1, 2, 3]:
        alerts.append("US CPI/PPI Window")
    if dt_ist.month in [1, 3, 5, 6, 7, 9, 11, 12] and 14 <= day <= 21 and weekday in [1, 2]:
        alerts.append("FOMC Fed Meeting")
    if dt_ist.month == 1 and day in [1, 2]:
        alerts.append("New Year Low-Liquidity Spike Risk")
    return alerts

def add_indicators(df):
    df = df.copy()
    df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)

    pdm = np.where((h.diff() > l.diff().abs()) & (h.diff() > 0), h.diff(), 0.0)
    mdm = np.where((l.diff().abs() > h.diff()) & (l.diff() < 0), l.diff().abs(), 0.0)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * (pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    mdi = 100 * (pd.Series(mdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    denom = (pdi + mdi).replace(0, np.nan)
    df["ADX"] = ((abs(pdi - mdi) / denom) * 100).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)

    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    hl2 = (h + l) / 2.0
    up = (hl2 + 3 * atr10).to_numpy(copy=True)
    dn = (hl2 - 3 * atr10).to_numpy(copy=True)
    close_arr = c.to_numpy()
    stb = np.ones(len(df), dtype=bool)

    for i in range(1, len(df)):
        if close_arr[i] > up[i - 1]:
            stb[i] = True
        elif close_arr[i] < dn[i - 1]:
            stb[i] = False
        else:
            stb[i] = stb[i - 1]
            if stb[i] and dn[i] < dn[i - 1]:
                dn[i] = dn[i - 1]
            if not stb[i] and up[i] > up[i - 1]:
                up[i] = up[i - 1]
    df["ST"] = stb
    return df

def get_smart_buffers(spot, straddle, aggressive=False):
    straddle_pct = (straddle / spot) * 100.0 if spot > 0 else 1.8
    if aggressive:
        mult = 1.45 if straddle_pct < 1.8 else 1.65
        regime = f"High-Yield ({mult}x)"
        buf = max(straddle * mult, spot * 0.032)
    else:
        mult = 1.75 if straddle_pct < 1.8 else 2.00
        regime = f"Balanced ({mult}x)"
        buf = max(straddle * mult, spot * 0.040)
    return buf, buf, regime

def calc_max_drawdown(pnl_series, initial_capital):
    if len(pnl_series) == 0:
        return 0.0, 0.0
    equity = initial_capital + pnl_series.cumsum()
    equity_with_start = pd.concat([pd.Series([initial_capital]), equity], ignore_index=True)
    peak = equity_with_start.cummax()
    dd_usd = peak - equity_with_start
    dd_pct = np.where(peak > 0, (dd_usd / peak) * 100.0, 0.0)
    return float(dd_usd.max()), float(np.max(dd_pct))

@st.cache_data(ttl=120)
def get_4h_candles_cached():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (150 * 14400)
    hdr = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
    try:
        c_res = requests.get(
            BASE + "/history/candles",
            params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts},
            headers=hdr, timeout=10
        ).json()
        res_data = c_res.get("result") or []
        if len(res_data) >= 60:
            df = pd.DataFrame(res_data).sort_values("time").reset_index(drop=True)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].astype(float)
            return add_indicators(df)
    except Exception:
        pass

    b_res = requests.get(
        "https://binance.com",
        params={"symbol": "BTCUSDT", "interval": "4h", "limit": 150},
        headers=hdr, timeout=10
    ).json()
    b_rows = [{"time": int(k[0]//1000), "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4])} for k in b_res]
    df = pd.DataFrame(b_rows).sort_values("time").reset_index(drop=True)
    return add_indicators(df)

def get_instant_live_ticks(fallback_spot):
    ts_ms = int(time.time() * 1000)
    hdr = {"Accept": "application/json", "Cache-Control": "no-cache", "User-Agent": f"DeltaLive/{ts_ms}"}
    with requests.Session() as s:
        spot_res = s.get(BASE + "/tickers/BTCUSD", params={"ts": ts_ms}, headers=hdr, timeout=8).json()
        res_obj = spot_res.get("result") or {}
        live_spot = float(res_obj.get("spot_price") or res_obj.get("close") or res_obj.get("mark_price") or fallback_spot)
        opt_res = s.get(BASE + "/tickers", params={"contract_types": "call_options,put_options", "underlying_asset_symbols": "BTC", "ts": ts_ms}, headers=hdr, timeout=10).json()
    return live_spot, (opt_res.get("result") or [])

@st.cache_data(ttl=1800)
def run_genuine_backtest_2yr_1030pm(aggressive=False, days=730):
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - ((days + 25) * 86400)
    hdr = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
    rows, cur_end = [], end_ts

    for _ in range(14):
        if cur_end <= start_ts:
            break
        cur_start = max(start_ts, cur_end - (500 * 14400))
        try:
            r = requests.get(BASE + "/history/candles", params={"resolution": "4h", "symbol": "BTCUSD", "start": cur_start, "end": cur_end}, headers=hdr, timeout=12)
            if r.status_code == 200:
                batch = r.json().get("result") or []
                if batch:
                    rows.extend(batch)
                    cur_end = cur_start - 1
                    continue
        except Exception:
            pass
        break

    if len(rows) >= 400:
        df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)
        source_used = "Delta Exchange India (Real 2-Year 4H Data)"
    else:
        b_rows = []
        cur_ms, end_ms = start_ts * 1000, end_ts * 1000
        for _ in range(8):
            if cur_ms >= end_ms:
                break
            r = requests.get("https://binance.com", params={"symbol": "BTCUSDT", "interval": "4h", "startTime": cur_ms, "endTime": end_ms, "limit": 1000}, headers=hdr, timeout=12)
            data = r.json() if r.status_code == 200 else []
            if not data:
                break
            for k in data:
                b_rows.append({"time": int(k[0]//1000), "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4])})
            cur_ms = int(data[-1][0]) + 14400000
        df = pd.DataFrame(b_rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        source_used = "Binance Spot Backup (Real 2-Year 4H Data)"

    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    df = add_indicators(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(4.75) * 0.80

    cutoff_ts = end_ts - (days * 86400)
    trades = []
    base_yield = 0.0012 if aggressive else 0.00075

    for i in range(60, len(df)):
        r = df.iloc[i]
        if r["time"] < cutoff_ts or r["ist"].hour != 21 or pd.isna(r["straddle"]):
            continue
        spot = float(r["open"])
        put_buf, call_buf, _ = get_smart_buffers(spot, float(r["straddle"]), aggressive=aggressive)
        news_list = get_news_events_for_dt(r["ist"])
        is_news_day = len(news_list) > 0

        prev_r = df.iloc[i - 1]
        sc = (1 if (spot > prev_r["EMA21"] and spot > prev_r["EMA50"]) else (-1 if (spot < prev_r["EMA21"] and spot < prev_r["EMA50"]) else 0))
        sc += 1 if prev_r["ST"] else -1
        sc += 1 if spot >= prev_r["close"] else -1
        sc += 1 if prev_r["ADX"] < 20 else (-1 if (prev_r["ADX"] >= 25 and spot < prev_r["EMA21"]) else 0)

        put_s = round((spot - put_buf) / 200.0) * 200
        call_s = round((spot + call_buf) / 200.0) * 200

        iv_adj = 1.12 if ((r["straddle"] / spot) * 100.0 < 1.8) else 1.0
        if sc >= 2:
            side, strike_txt, gross_prem_btc = "1-SIDE PUT", f"{int(put_s)} PE", spot * base_yield * iv_adj
        elif sc <= -1:
            side, strike_txt, gross_prem_btc = "1-SIDE CALL", f"{int(call_s)} CE", spot * base_yield * iv_adj
        else:
            side, strike_txt, gross_prem_btc = "STRANGLE (50/50)", f"{int(put_s)} PE + {int(call_s)} CE", spot * base_yield * iv_adj

        put_sl, call_sl = spot - (put_buf * 0.70), spot + (call_buf * 0.70)
        exp_date = (r["ist"] + timedelta(hours=20)).date()

                exp_date = (r["ist"] + timedelta(hours=20)).date()

        if i + 5 <= len(df):
            win_df = df.iloc[i : i + 5]
            win_net_factor = 0.90 * 0.85
            hit_candle_time = None
            put_hit, call_hit = False, False

            for step_idx, (_, c_row) in enumerate(win_df.iterrows()):
                c_close_ist = c_row["ist"] + timedelta(hours=4)
                sl_ratio = 0.40 if step_idx < 3 else 0.50
                put_sl = spot - min(put_buf * sl_ratio, 1200.0)
                call_sl = spot + min(call_buf * sl_ratio, 1200.0)

            
            
            
            

            
                
                if sc >= 2:
                    if c_row["low"] <= put_sl:
                        put_hit = True
                        hit_candle_time = c_close_ist
                        break
                elif sc <= -1:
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
                if sc >= 2 or sc <= -1:
                    net_pnl_btc = -gross_prem_btc * 1.18
                else:
                    net_pnl_btc = (-gross_prem_btc * 1.18) if (put_hit and call_hit) else (-gross_prem_btc * 0.45)
                status = "LOSS (2x SL)"
            else:
                tp_time = win_df.iloc[-1]["ist"] + timedelta(hours=4)
                exit_time_str = f"0 DTE | {tp_time.strftime('%d-%b %I:%M %p')}"
                net_pnl_btc = gross_prem_btc * win_net_factor
                status = "WIN (90% TP)"
        else:
            status, net_pnl_btc = "RUNNING", 0.0
            exit_time_str = "Active (In Trade)"

        trades.append({
            "Entry (10:30 PM)": r["ist"].strftime("%Y-%m-%d"),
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

    return pd.DataFrame(trades).iloc[::-1].reset_index(drop=True), source_used

now_ist_top = datetime.now(IST)
st.title("⚡ Delta India BTC 1DTE (10:30 PM IST) Pro Dashboard — Piyush Modi")

with st.expander("📲 Telegram Alert Setup (Auto 10:30 PM IST & Instant Signal)", expanded=False):
    tg_c1, tg_c2 = st.columns(2)
    tg_token = tg_c1.text_input("Telegram Bot Token (@BotFather)", value=st.secrets.get("TG_BOT_TOKEN", ""), type="password")
    tg_chat_id = tg_c2.text_input("Telegram Chat ID (@userinfobot)", value=str(st.secrets.get("TG_CHAT_ID", "")))
    
    tg_auto_1030 = st.checkbox("⏰ Roz Raat 10:30 PM IST par Telegram par Auto-Alert bhejein (Jab Dashboard khula ho)", value=True)
    send_now_btn = False
    
    

today_news = get_news_events_for_dt(now_ist_top)
if today_news:
    st.error(f"🚨 **HIGH-IMPACT NEWS ALERT TODAY ({', '.join(today_news)}):** Volatility spike risk high — trade skip karna safe rahega.")
else:
    st.info("✅ **News Filter Clear:** Aaj koi major scheduled US macro event (NFP / CPI / FOMC) nahi hai.")

mode_choice = st.radio(
    "⚙️ Select Risk & Return Target Mode:",
    ["🛡️ Balanced Safe Mode (1.75x / 2.0x — High Accuracy)", "🚀 High-Yield Mode (1.45x / 1.65x — Higher Premium)"],
    horizontal=True
)
is_aggressive = "High-Yield" in mode_choice

tab1, tab2 = st.tabs(["🎯 Live 10:30 PM Signal & Daily Accuracy", "📈 2-Year (730 Days) Backtest & Step-Up"])

def _render_live_body(agg_mode, live_margin, live_total_lots, bot_token, chat_id, auto_1030, manual_trigger):
    now_ist = datetime.now(IST)
    st.caption(f"🟢 Live Delta India Option Chain (Auto-Updates Every 3s) | Daily Entry: **10:30 PM IST (1 DTE)** | Tick: **{now_ist.strftime('%I:%M:%S %p IST')}**")
    try:
        df = get_4h_candles_cached()
        spot, options = get_instant_live_ticks(df["close"].iloc[-1])

        target_exp_dt = (now_ist + timedelta(days=1)).date()
        target_exp_code = target_exp_dt.strftime("%d%m%y")

        put_oi, call_oi, expiries = 0.0, 0.0, {}
        for o in options:
            parts = o.get("symbol", "").split("-")
            if len(parts) != 4:
                continue
            otype, strike, exp_s = parts[0], float(parts[2]), parts[3]
            oi = float(o.get("oi_value_usd", 0) or 0)
            mark = float(o.get("mark_price", 0) or 0)
            q = o.get("quotes") or {}
            bid, ask = float(q.get("best_bid", 0) or 0), float(q.get("best_ask", 0) or 0)
            live_px = ((bid + ask) / 2.0) if (bid > 0 and ask > 0) else (bid if bid > 0 else mark)
            if otype == "P":
                put_oi += oi
            elif otype == "C":
                call_oi += oi
            try:
                hrs = (datetime.strptime(exp_s, "%d%m%y").replace(hour=12, tzinfo=timezone.utc) - datetime.now(timezone.utc)).total_seconds() / 3600.0
                if 12 <= hrs <= 45:
                    expiries.setdefault(exp_s, {"hrs": hrs, "strikes": {}})
                    expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = {"live": live_px, "mark": mark, "bid": bid if bid > 0 else mark, "ask": ask}
            except Exception:
                continue

        pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
        exp_s = target_exp_code if target_exp_code in expiries else min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 19))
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

        bt_res, _ = run_genuine_backtest_2yr_1030pm(aggressive=agg_mode, days=730)
        bt_done = bt_res[(bt_res["Status"].isin(["WIN (90% TP)", "LOSS (2x SL)"])) & (bt_res["is_news"] == False)]
        acc_2yr = ((bt_done["Status"] == "WIN (90% TP)").sum() / len(bt_done) * 100.0) if len(bt_done) > 0 else 0.0
        recent_30 = bt_done.head(30)
        acc_daily_30 = ((recent_30["Status"] == "WIN (90% TP)").sum() / len(recent_30) * 100.0) if len(recent_30) > 0 else 0.0

        r1_c1, r1_c2 = st.columns(2)
        r1_c1.metric("Delta BTC Live Spot", f"${spot:,.2f}")
        r1_c2.metric(f"ATM Straddle ({int(atm)})", f"${straddle:,.2f}", f"C: ${atm_c:.2f} + P: ${atm_p:.2f}")
        r2_c1, r2_c2 = st.columns(2)
        r2_c1.metric("Daily Accuracy (30D)", f"{acc_daily_30:.1f}%", f"2-Yr Acc: {acc_2yr:.1f}%")
        r2_c2.metric("Strike Safe Buffer", f"±${put_buf:,.0f}", regime_label)
       

        one_side_btc = live_total_lots * 0.001
        half_lots = live_total_lots // 2
        half_btc = half_lots * 0.001
        news_today = get_news_events_for_dt(now_ist)
        news_tag = f"🚨 NEWS ALERT: {', '.join(news_today)} (Skip Recommended)" if news_today else "✅ News Filter: Clear"

        if sc >= 2:
            est_tp_usd = put_prem * 0.90 * one_side_btc
            est_roi_pct = (est_tp_usd / live_margin) * 100.0
            st.success(f"## 🟢 1-SIDED BULLISH (Score: {sc:+d}/5) — SELL {live_total_lots} LOTS PUT\n### 👉 Contract: **`P-BTC-{int(otm_put)}-{exp_s}`** (**{live_total_lots} Lots**)\n* **Sell Entry (Real Bid):** **`${put_prem:.2f}`** | **🎯 90% TP (Limit Buy):** **`${put_prem*0.10:.2f}`** | **🛑 2x SL:** **`${put_prem*2:.2f}`**\n* **💰 Est. 90% TP Profit ({live_total_lots}L):** **`+${est_tp_usd:.2f}`** (**`+{est_roi_pct:.2f}%`** on ${live_margin:,.0f} Margin)")
            tg_msg = (
                f"⚡ <b>DELTA INDIA 1DTE SIGNAL (10:30 PM)</b>\n"
                f"🕒 Time: {now_ist.strftime('%d-%b %I:%M %p IST')}\n"
                f"📊 BTC Spot: <b>${spot:,.2f}</b> | Score: <b>{sc:+d}/5</b>\n\n"
                f"🟢 <b>ACTION: 1-SIDED PUT SELL ({live_total_lots} Lots)</b>\n"
                f"👉 Contract: <code>P-BTC-{int(otm_put)}-{exp_s}</code>\n"
                f"• Sell Entry (Bid): <b>${put_prem:.2f}</b>\n"
                f"• 🎯 90% TP (Limit Buy): <b>${put_prem*0.10:.2f}</b>\n"
                f"• 🛑 2x Stop-Loss: <b>${put_prem*2:.2f}</b>\n"
                f"💰 Est. Profit: <b>+${est_tp_usd:.2f} (+{est_roi_pct:.1f}%)</b>\n\n"
                f"{news_tag}"
            )
        elif sc <= -1:
            est_tp_usd = call_prem * 0.90 * one_side_btc
            est_roi_pct = (est_tp_usd / live_margin) * 100.0
            st.error(f"## 🔴 BEARISH PROTECTION (Score: {sc:+d}/5) — SELL {live_total_lots} LOTS CALL ONLY\n### 👉 Contract: **`C-BTC-{int(otm_call)}-{exp_s}`** (**{live_total_lots} Lots** — Put Side Blocked for Safety)\n* **Sell Entry (Real Bid):** **`${call_prem:.2f}`** | **🎯 90% TP (Limit Buy):** **`${call_prem*0.10:.2f}`** | **🛑 2x SL:** **`${call_prem*2:.2f}`**\n* **💰 Est. 90% TP Profit ({live_total_lots}L):** **`+${est_tp_usd:.2f}`** (**`+{est_roi_pct:.2f}%`** on ${live_margin:,.0f} Margin)")
            tg_msg = (
                f"⚡ <b>DELTA INDIA 1DTE SIGNAL (10:30 PM)</b>\n"
                f"🕒 Time: {now_ist.strftime('%d-%b %I:%M %p IST')}\n"
                f"📊 BTC Spot: <b>${spot:,.2f}</b> | Score: <b>{sc:+d}/5</b>\n\n"
                f"🔴 <b>ACTION: 1-SIDED CALL SELL ({live_total_lots} Lots)</b>\n"
                f"👉 Contract: <code>C-BTC-{int(otm_call)}-{exp_s}</code>\n"
                f"• Sell Entry (Bid): <b>${call_prem:.2f}</b>\n"
                f"• 🎯 90% TP (Limit Buy): <b>${call_prem*0.10:.2f}</b>\n"
                f"• 🛑 2x Stop-Loss: <b>${call_prem*2:.2f}</b>\n"
                f"💰 Est. Profit: <b>+${est_tp_usd:.2f} (+{est_roi_pct:.1f}%)</b>\n\n"
                f"{news_tag}"
            )
        else:
            est_tp_usd = (put_prem + call_prem) * 0.90 * half_btc
            est_roi_pct = (est_tp_usd / live_margin) * 100.0
            st.warning(f"## 🟡 NEUTRAL / RANGE-BOUND (Score: {sc:+d}/5) — STRANGLE ({half_lots} + {half_lots} LOTS)\n### 👉 Sell Both Sides (**{half_lots} Lots PE + {half_lots} Lots CE** = {live_total_lots} Total Lots):\n* **PUT ({half_lots}L):** **`P-BTC-{int(otm_put)}-{exp_s}`** → Bid: **`${put_prem:.2f}`** | 🎯 90% TP: **`${put_prem*0.10:.2f}`** | 🛑 2x SL: **`${put_prem*2:.2f}`**\n* **CALL ({half_lots}L):** **`C-BTC-{int(otm_call)}-{exp_s}`** → Bid: **`${call_prem:.2f}`** | 🎯 90% TP: **`${call_prem*0.10:.2f}`** | 🛑 2x SL: **`${call_prem*2:.2f}`**\n* **💰 Est. 90% TP Profit ({half_lots}+{half_lots}L):** **`+${est_tp_usd:.2f}`** (**`+{est_roi_pct:.2f}%`** on ${live_margin:,.0f} Margin)")
            tg_msg = (
                f"⚡ <b>DELTA INDIA 1DTE SIGNAL (10:30 PM)</b>\n"
                f"🕒 Time: {now_ist.strftime('%d-%b %I:%M %p IST')}\n"
                f"📊 BTC Spot: <b>${spot:,.2f}</b> | Score: <b>{sc:+d}/5</b>\n\n"
                f"🟡 <b>ACTION: STRANGLE ({half_lots} PE + {half_lots} CE)</b>\n"
                f"1️⃣ <b>PUT ({half_lots}L):</b> <code>P-BTC-{int(otm_put)}-{exp_s}</code>\n"
                f"   Bid: <b>${put_prem:.2f}</b> | 🎯 TP: <b>${put_prem*0.10:.2f}</b> | 🛑 SL: <b>${put_prem*2:.2f}</b>\n"
                f"2️⃣ <b>CALL ({half_lots}L):</b> <code>C-BTC-{int(otm_call)}-{exp_s}</code>\n"
                f"   Bid: <b>${call_prem:.2f}</b> | 🎯 TP: <b>${call_prem*0.10:.2f}</b> | 🛑 SL: <b>${call_prem*2:.2f}</b>\n"
                f"💰 Est. Total Profit: <b>+${est_tp_usd:.2f} (+{est_roi_pct:.1f}%)</b>\n\n"
                f"{news_tag}"
            )

        if st.button("🚀 Send Current Live Signal to Telegram Now", key="tg_direct_btn"):
            ok, status_msg = send_telegram_alert(bot_token, chat_id, tg_msg)
            if ok:
                st.success("✅ Telegram par Live Signal bhej diya gaya hai! Apna phone check karein.")
            else:
                st.error(f"❌ Telegram Alert Failed: {status_msg}")
            
            
            
                
            
    
            
            
                
            
    

        today_key = now_ist.strftime("%Y-%m-%d")
        if auto_1030 and bot_token and chat_id:
            if now_ist.hour == 22 and now_ist.minute == 30:
                if st.session_state.get("last_tg_sent_date") != today_key:
                    ok, _ = send_telegram_alert(bot_token, chat_id, tg_msg)
                    if ok:
                        st.session_state["last_tg_sent_date"] = today_key
                        st.toast("⏰ 10:30 PM IST Auto-Signal Telegram par bhej diya gaya!", icon="📲")

        st.caption(f"1 DTE Expiry: {exp_s} (Tomorrow 5:30 PM IST | {expiries[exp_s]['hrs']:.1f}h left) | 4H Supertrend: {'GREEN' if r['ST'] else 'RED'} | ADX: {r['ADX']:.1f} | PCR: {pcr:.2f}")
        st.divider()
        st.markdown(f"""
| Score Range | Market Bias | Position Sizing (${live_margin:,.0f} Margin) | Target & Stop-Loss Rule |
| :--- | :--- | :--- | :--- |
| **`+2` se `+5`** | Strong Bullish | **Sirf PUT Sell ({live_total_lots} Lots)** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
| **`0`, `+1`** | Calm / Range-Bound | **STRANGLE ({half_lots} PE + {half_lots} CE)** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
| **`-1` se `-5`** | Bearish Protection | **Sirf CALL Sell ({live_total_lots} Lots)** | 🎯 **90% Profit (`0.10x`)** | 🛑 **2x Prem** SL |
        """)
    except Exception as e:
        st.warning(f"Live feed reconnecting... ({e})")

if hasattr(st, "fragment"):
    live_panel_fn = st.fragment(run_every=3)(_render_live_body)
else:
    live_panel_fn = _render_live_body

with tab1:
    saved_cfg = load_saved_settings()
    c_m1, c_m2, c_m3 = st.columns([1, 1, 1.1])
    live_margin = c_m1.number_input("My Active Margin ($)", min_value=15.0, max_value=100000.0, value=float(saved_cfg["margin_usd"]), step=15.0)
    live_total_lots = c_m2.number_input("My Trading Lots (1-Side / Str)", min_value=2, max_value=100000, value=int(saved_cfg["total_lots"]), step=2)
    c_m3.write("")
    c_m3.write("")
    if c_m3.button("💾 Save My Lots & Margin"):
        ok_save, msg_save = save_settings_to_github(live_margin, live_total_lots, is_aggressive)
        if ok_save:
            st.success(msg_save)
        else:
            st.error(msg_save)
    live_panel_fn(is_aggressive, live_margin, live_total_lots, tg_token, tg_chat_id, tg_auto_1030, send_now_btn)
    
    
    

with tab2:
    st.subheader("📅 2-Year (730 Days) 10:30 PM Backtest + Step-Up ($75 → $150 → $225)")
    b1, b2 = st.columns(2)
    start_cap = b1.number_input("Starting Margin ($)", min_value=15.0, max_value=1000000.0, value=75.0, step=15.0)
    start_lots = b2.number_input("Starting Total Lots (1-Side / 50-50 Strangle)", min_value=2, max_value=100000, value=50, step=2)

    s1, s2, s3 = st.columns(3)
    step_usd = s1.number_input("Har Mahine Extra Margin Add ($)", min_value=0.0, max_value=100000.0, value=75.0, step=15.0)
    step_lots = s2.number_input("Har Mahine Extra Lots Add", min_value=0, max_value=100000, value=50, step=10)
    skip_news_in_bt = s3.checkbox("🛡️ News Days Skip karein", value=True)

    try:
        res, src_name = run_genuine_backtest_2yr_1030pm(aggressive=is_aggressive, days=730)
        st.caption(f"Data Source: **{src_name}** | Daily Entry: **10:30 PM IST** (19h to 1DTE Expiry)")
        completed = res[res["Status"].isin(["WIN (90% TP)", "LOSS (2x SL)"])].copy()
        res["Base 50L P&L ($)"] = (res["pnl_btc"] * (start_lots * 0.001)).round(2)

        chron_all = completed.iloc[::-1].copy()
        chron_nn = chron_all[chron_all["is_news"] == False].copy()
        active_chron = chron_nn if skip_news_in_bt else chron_all

        total_trades = len(active_chron)
        total_wins = int((active_chron["Status"] == "WIN (90% TP)").sum())
        total_losses = total_trades - total_wins
        accuracy_2yr = (total_wins / total_trades * 100.0) if total_trades > 0 else 0.0

        recent_30_df = active_chron.tail(30)
        daily_acc_30 = ((recent_30_df["Status"] == "WIN (90% TP)").sum() / len(recent_30_df) * 100.0) if len(recent_30_df) > 0 else 0.0

        gross_wins_btc = active_chron[active_chron["pnl_btc"] > 0]["pnl_btc"].sum()
        gross_losses_btc = abs(active_chron[active_chron["pnl_btc"] < 0]["pnl_btc"].sum())
        profit_factor = (gross_wins_btc / gross_losses_btc) if gross_losses_btc > 0 else 0.0

        active_margin = float(start_cap)
        cur_lots = int(start_lots)
        total_margin_allocated = float(start_cap)
        cumulative_profit = 0.0

        months = sorted(active_chron["Month"].unique())
        monthly_log = []
        peak_equity = active_margin
        max_dd_usd = 0.0
        max_dd_pct = 0.0

        for idx, m in enumerate(months):
            if idx > 0:
                active_margin += step_usd
                cur_lots += step_lots
                total_margin_allocated += step_usd
                if total_margin_allocated + cumulative_profit > peak_equity:
                    peak_equity = total_margin_allocated + cumulative_profit

            cur_btc_qty = cur_lots * 0.001
            m_trades = active_chron[active_chron["Month"] == m]
            m_wins = int((m_trades["Status"] == "WIN (90% TP)").sum())
            m_acc = (m_wins / len(m_trades) * 100.0) if len(m_trades) > 0 else 0.0

            m_profit_usd = 0.0
            for _, t_row in m_trades.iterrows():
                t_pnl = float(t_row["pnl_btc"]) * cur_btc_qty
                m_profit_usd += t_pnl
                cumulative_profit += t_pnl
                cur_equity = total_margin_allocated + cumulative_profit
                if cur_equity > peak_equity:
                    peak_equity = cur_equity
                dd_u = peak_equity - cur_equity
                dd_p = (dd_u / peak_equity * 100.0) if peak_equity > 0 else 0.0
                if dd_u > max_dd_usd:
                    max_dd_usd = dd_u
                if dd_p > max_dd_pct:
                    max_dd_pct = dd_p

            m_ret_pct = (m_profit_usd / active_margin) * 100.0 if active_margin > 0 else 0.0

            monthly_log.append({
                "Month": m,
                "Active Margin ($)": round(active_margin, 2),
                "Lots (1-Side / Str)": f"{cur_lots}L ({cur_lots//2}+{cur_lots//2})",
                "Daily Acc %": f"{m_acc:.1f}%",
                "Monthly Profit ($)": round(m_profit_usd, 2),
                "Monthly Return (%)": f"{m_ret_pct:+.1f}%",
                "ret_num": m_ret_pct
            })

        comp_df = pd.DataFrame(monthly_log)
        avg_monthly_profit = float(comp_df["Monthly Profit ($)"].mean()) if len(comp_df) > 0 else 0.0
        avg_monthly_ret_pct = float(comp_df["ret_num"].mean()) if len(comp_df) > 0 else 0.0

        st.markdown("### 📊 2-Year (730 Days) & Daily 10:30 PM Performance Summary")
        row1_a, row1_b, row1_c = st.columns(3)
        row1_a.metric("2-Year Accuracy", f"{accuracy_2yr:.2f}%", f"{total_wins}W / {total_losses}L")
        row1_b.metric("Daily Acc (Last 30D)", f"{daily_acc_30:.1f}%", f"Profit Factor: {profit_factor:.2f}")
        row1_c.metric("Max Drawdown", f"-${max_dd_usd:.2f}", f"-{max_dd_pct:.1f}% from Peak")
        row2_a, row2_b = st.columns(2)
        row2_a.metric("Avg Monthly Profit", f"${avg_monthly_profit:+,.2f} / mo", f"2-Yr Total: ${cumulative_profit:+,.2f}")
        row2_b.metric("Avg Monthly Return", f"{avg_monthly_ret_pct:+.1f}% / mo", f"Final Margin: ${active_margin:,.0f}")

        st.markdown("#### 📈 2-Year Month-by-Month Profit ($) Chart")
        st.bar_chart(comp_df.set_index("Month")[["Monthly Profit ($)"]])

        st.markdown("#### 📋 2-Year Month-by-Month Step-Up Table")
        st.dataframe(comp_df.drop(columns=["ret_num"]), use_container_width=True)

        st.markdown("#### 📜 Daily 10:30 PM Trade Log (All 730 Days)")
        display_res = res[res["is_news"] == False] if skip_news_in_bt else res
        st.dataframe(display_res.drop(columns=["pnl_btc", "is_news"]), use_container_width=True)

    except Exception as e:
        st.error(f"Backtest error: {e}")
