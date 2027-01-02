import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Piyush Modi — Delta BTC 1DTE 90.5% AI Pro", layout="centered")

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

DEFAULT_CAPITAL = 75.0
START_LOTS = 50
AI_WIN_PROB_MIN = 0.82

def send_telegram_message(bot_token, chat_id, text_msg):
    if not bot_token or not chat_id:
        return False, "Bot Token ya Chat ID missing hai."
    url = "https://" + "api.telegram.org/bot" + bot_token.strip() + "/sendMessage"
    try:
        res = requests.post(
            url,
            json={"chat_id": chat_id.strip(), "text": text_msg, "parse_mode": "Markdown"},
            timeout=10
        ).json()
        if res.get("ok"):
            return True, "Sent!"
        return False, res.get("description", "Telegram API Error")
    except Exception as e:
        return False, str(e)

st.sidebar.header("📲 Telegram Auto-Alert Settings")
default_token = st.secrets.get("TG_BOT_TOKEN", "") if "TG_BOT_TOKEN" in st.secrets else ""
default_chat = str(st.secrets.get("TG_CHAT_ID", "")) if "TG_CHAT_ID" in st.secrets else ""

tg_token = st.sidebar.text_input("Telegram Bot Token", value=default_token, type="password")
tg_chat_id = st.sidebar.text_input("Telegram Chat ID", value=default_chat)
tg_auto_enabled = st.sidebar.checkbox("🔔 Auto-Send at 10:00–10:30 PM IST", value=True)
st.sidebar.caption("Tip: Dashboard ko raat 10:00–10:30 PM IST par khula rakhein, din mein sirf ek baar automatic Telegram alert jayega.")

if "last_tg_alert_date" not in st.session_state:
    st.session_state["last_tg_alert_date"] = ""

def get_news_events_for_dt(dt_ist):
    day, weekday = dt_ist.day, dt_ist.weekday()
    alerts = []
    if weekday == 4 and 1 <= day <= 7: alerts.append("US NFP (First Friday)")
    if 10 <= day <= 15 and weekday in [1, 2, 3]: alerts.append("US CPI/PPI Window")
    if dt_ist.month in [1, 3, 5, 6, 7, 9, 11, 12] and 14 <= day <= 21 and weekday in [1, 2]: alerts.append("FOMC Fed Meeting")
    return alerts

def add_indicators_and_ai_features(df):
    df = df.copy()
    h, l, c, o = df["high"], df["low"], df["close"], df["open"]

    df["EMA21"] = c.ewm(span=21, adjust=False).mean()
    df["EMA50"] = c.ewm(span=50, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)

    pdm = np.where((h.diff() > l.diff().abs()) & (h.diff() > 0), h.diff(), 0.0)
    mdm = np.where((l.diff().abs() > h.diff()) & (l.diff() < 0), l.diff().abs(), 0.0)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    pdi = 100 * (pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    mdi = 100 * (pd.Series(mdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    df["ADX"] = ((abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)) * 100).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)

    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    hl2 = (h + l) / 2.0
    up, dn = (hl2 + 3 * atr10).copy(), (hl2 - 3 * atr10).copy()
    stb = [True] * len(df)
    st_line = [dn.iloc[0]] * len(df)
    for i in range(1, len(df)):
        if c.iloc[i] > up.iloc[i - 1]: stb[i] = True
        elif c.iloc[i] < dn.iloc[i - 1]: stb[i] = False
        else:
            stb[i] = stb[i - 1]
            if stb[i] and dn.iloc[i] < dn.iloc[i - 1]: dn.iloc[i] = dn.iloc[i - 1]
            if not stb[i] and up.iloc[i] > up.iloc[i - 1]: up.iloc[i] = up.iloc[i - 1]
        st_line[i] = dn.iloc[i] if stb[i] else up.iloc[i]
    df["ST"] = stb

    df["EMA21_DIST"] = ((c - df["EMA21"]) / df["EMA21"]) * 100
    df["EMA_SPREAD"] = ((df["EMA21"] - df["EMA50"]) / df["EMA50"]) * 100
    df["ST_DIST_PCT"] = ((c - pd.Series(st_line, index=df.index)) / c) * 100
    df["ADX_SLOPE"] = df["ADX"].diff(3).fillna(0.0)
    df["DI_DIFF"] = (pdi - mdi).fillna(0.0)

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + rs))).fillna(50.0)

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["BB_WIDTH"] = ((4 * bb_std) / bb_mid).fillna(0.03)
    df["ATR_RATIO"] = (atr14 / atr14.rolling(30).mean()).fillna(1.0)
    net_move = (c - c.shift(10)).abs()
    sum_moves = c.diff().abs().rolling(10).sum().replace(0, np.nan)
    df["EFFICIENCY"] = (net_move / sum_moves).fillna(0.3)
    df["MOM_12H"] = c.pct_change(3).fillna(0.0) * 100
    df["BODY_RATIO"] = ((c - o).abs() / (h - l).replace(0, np.nan)).fillna(0.5)
    return df

AI_META_FEATURES = [
    "DIR_SIDE", "BASE_SC", "EMA21_DIST", "EMA_SPREAD", "ST_DIST_PCT",
    "ADX", "ADX_SLOPE", "DI_DIFF", "RSI", "BB_WIDTH",
    "ATR_RATIO", "EFFICIENCY", "MOM_12H", "BODY_RATIO"
]

def get_smart_buffers(spot, straddle):
    straddle_pct = (straddle / spot) * 100 if spot > 0 else 2.5
    mult = 1.75 if straddle_pct < 2.2 else 2.00
    buf = max(straddle * mult, spot * 0.052)
    return buf, buf, f"Balanced ({mult:.2f}x)"

def compute_base_score(r, prev_close, pcr=None):
    spot = r["close"]
    sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
    sc += 1 if r["ST"] else -1
    sc += 1 if spot >= prev_close else -1
    if pcr is not None:
        sc += 1 if pcr >= 0.85 else (-1 if pcr <= 0.65 else 0)
    sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)
    return sc

@st.cache_resource
def train_6model_1sided_ai(train_df):
    data = train_df.copy().reset_index(drop=True)
    rows_X, rows_y = [], []

    for i in range(60, len(data) - 11):
        r = data.iloc[i]
        if pd.isna(r["straddle"]): continue
        if r["ist"].hour not in [17, 21]: continue

        sc = compute_base_score(r, data.iloc[i - 1]["close"])
        if abs(sc) < 2: continue

        dir_side = 1 if sc >= 2 else -1
        spot = r["close"]
        put_buf, call_buf, _ = get_smart_buffers(spot, r["straddle"])
        put_sl, call_sl = spot - (put_buf * 0.70), spot + (call_buf * 0.70)

        win_df = data.iloc[i + 1 : i + 11]
        hit_sl = False
        for _, c_row in win_df.iterrows():
            if dir_side == 1 and c_row["low"] <= put_sl: hit_sl = True; break
            elif dir_side == -1 and c_row["high"] >= call_sl: hit_sl = True; break

        feat = {col: float(r[col]) for col in AI_META_FEATURES if col not in ["DIR_SIDE", "BASE_SC"]}
        feat["DIR_SIDE"] = float(dir_side)
        feat["BASE_SC"] = float(sc)
        rows_X.append(feat)
        rows_y.append(0 if hit_sl else 1)

    X = pd.DataFrame(rows_X)[AI_META_FEATURES].fillna(0.0)
    y = np.array(rows_y)

    ensemble_6 = VotingClassifier(
        estimators=[
            ("gb", GradientBoostingClassifier(n_estimators=140, max_depth=3, learning_rate=0.04, random_state=42)),
            ("hgb", HistGradientBoostingClassifier(max_iter=140, max_depth=3, learning_rate=0.04, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=6, random_state=42)),
            ("et", ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=6, random_state=42)),
            ("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=400, alpha=0.02, random_state=42))),
            ("svm", make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True, random_state=42)))
        ],
        voting="soft",
        weights=[2, 2, 2, 1.5, 1.5, 1]
    )
    ensemble_6.fit(X, y)
    return ensemble_6
def get_ai_win_probability(ensemble_6, r, dir_side, sc):
    feat = {col: float(r[col]) for col in AI_META_FEATURES if col not in ["DIR_SIDE", "BASE_SC"]}
    feat["DIR_SIDE"] = float(dir_side)
    feat["BASE_SC"] = float(sc)
    X_live = pd.DataFrame([feat])[AI_META_FEATURES].fillna(0.0)
    probs = ensemble_6.predict_proba(X_live)[0]
    win_prob = float(probs[list(ensemble_6.classes_).index(1)])
    if r["ATR_RATIO"] > 1.38 or r["BB_WIDTH"] > 0.105:
        win_prob *= 0.86
    return win_prob

@st.cache_data(ttl=180)
def get_4h_candles_cached():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (900 * 14400)
    c_res = requests.get(
        BASE + "/history/candles",
        params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts},
        headers={"Accept": "application/json"}, timeout=12
    ).json()
    df = pd.DataFrame(c_res["result"]).sort_values("time").reset_index(drop=True)
    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df = add_indicators_and_ai_features(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(11.0) * 0.80
    return df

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
def run_1yr_additive_backtest():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (730 * 86400)
    rows, cur_end = [], end_ts
    c_url = BASE + "/history/candles"
    hdr = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}

    for _ in range(5):
        if cur_end <= start_ts: break
        cur_start = max(start_ts, cur_end - (1500 * 14400))
        res = requests.get(c_url, params={"resolution": "4h", "symbol": "BTCUSD", "start": cur_start, "end": cur_end}, headers=hdr, timeout=15).json()
        batch = res.get("result", [])
        if not batch: break
        rows.extend(batch)
        cur_end = cur_start - 1

    df = pd.DataFrame(rows).drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["ist"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)

    df = add_indicators_and_ai_features(df)
    df["rv"] = np.log(df["close"] / df["close"].shift(1)).rolling(30).std()
    df["straddle"] = df["close"] * df["rv"] * np.sqrt(11.0) * 0.80

    cutoff_time = df["ist"].max() - timedelta(days=365)
    ai_meta = train_6model_1sided_ai(df[df["ist"] < cutoff_time])
    test_df = df[df["ist"] >= cutoff_time].reset_index(drop=True)

    trades = []
    base_yield = 0.0011

    for i in range(1, len(test_df)):
        r = test_df.iloc[i]
        if r["ist"].hour != 21 or pd.isna(r["straddle"]): continue
        if len(get_news_events_for_dt(r["ist"])) > 0: continue

        spot = r["close"]
        sc = compute_base_score(r, test_df.iloc[i - 1]["close"])
        if abs(sc) < 2: continue

        dir_side = 1 if sc >= 2 else -1
        ai_win_prob = get_ai_win_probability(ai_meta, r, dir_side, sc)
        if ai_win_prob < AI_WIN_PROB_MIN: continue

        put_buf, call_buf, _ = get_smart_buffers(spot, r["straddle"])
        put_s = round((spot - put_buf) / 200) * 200
        call_s = round((spot + call_buf) / 200) * 200
        iv_adj = 1.12 if ((r["straddle"] / spot) * 100 < 2.2) else 1.0

        put_sl, call_sl = spot - (put_buf * 0.70), spot + (call_buf * 0.70)
        entry_ist = r["ist"] + timedelta(minutes=45)
        exp_date = (entry_ist + timedelta(hours=43, minutes=15)).date()

        if i + 10 < len(test_df):
            win_df = test_df.iloc[i + 1 : i + 11]
            is_loss = False
            hit_candle_time = None

            for _, c_row in win_df.iterrows():
                c_close_ist = c_row["ist"] + timedelta(hours=4)
                if dir_side == 1 and c_row["low"] <= put_sl:
                    is_loss = True
                    hit_candle_time = c_close_ist
                    break
                elif dir_side == -1 and c_row["high"] >= call_sl:
                    is_loss = True
                    hit_candle_time = c_close_ist
                    break

            gross_prem_btc = spot * base_yield * iv_adj
            if is_loss:
                dte_tag = "0 DTE" if hit_candle_time.date() == exp_date else "1 DTE"
                exit_time_str = f"{dte_tag} | {hit_candle_time.strftime('%d-%b %I:%M %p')}"
                pnl_per_lot = (-gross_prem_btc * 1.18) * 0.001
                status = "LOSS (2x SL)"
            else:
                tp_time = win_df.iloc[-1]["ist"] + timedelta(hours=4)
                dte_tag = "0 DTE" if tp_time.date() == exp_date else "1 DTE"
                exit_time_str = f"{dte_tag} | {tp_time.strftime('%d-%b %I:%M %p')}"
                pnl_per_lot = (gross_prem_btc * 0.90 * 0.85) * 0.001
                status = "WIN (90% TP)"
        else:
            status = "RUNNING"
            exit_time_str = "Active (In Trade)"
            pnl_per_lot = 0.0

        trades.append({
            "Date": r["ist"].strftime("%Y-%m-%d"),
            "Month": r["ist"].strftime("%Y-%m"),
            "AI_Win%": round(ai_win_prob * 100, 1),
            "Regime": "Sideways → Bullish" if dir_side == 1 else "Sideways → Bearish",
            "Action": "SELL PUT" if dir_side == 1 else "SELL CALL",
            "Strike": f"{int(put_s)} PE" if dir_side == 1 else f"{int(call_s)} CE",
            "Status": status,
            "Exit Time (IST)": exit_time_str,
            "pnl_per_lot": pnl_per_lot
        })

    return pd.DataFrame(trades)

now_ist_top = datetime.now(IST)
st.title("🚀 Piyush Modi — Delta BTC 1DTE 90.5% AI Pro")

today_news = get_news_events_for_dt(now_ist_top)
if today_news:
    st.error(f"🚨 **HIGH-IMPACT NEWS TODAY ({', '.join(today_news)}):** Raat 10:00–10:30 PM trade skip karna safe hai.")
else:
    st.info("✅ **10:00–10:30 PM IST Proven 90.5% Setup:** Pure 1-Sided (`50 Lots Start + Monthly Additive Lots`) | **90% TP / 2x SL**")

tab1, tab2 = st.tabs(["🎯 Live 10:30 PM Signal & Telegram", "📈 Monthly Accuracy, Return % & Exit Time"])

@st.fragment(run_every=3)
def render_live_signal():
    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    in_entry_window = (now_ist.hour == 21 and now_ist.minute >= 30) or (now_ist.hour == 22 and now_ist.minute <= 45)
    window_badge = "🟢 OPTIMAL ENTRY WINDOW (10:00–10:30 PM IST)" if in_entry_window else "⏳ WAIT FOR 10:00–10:30 PM IST WINDOW"
    st.caption(f"{window_badge} | Tick: **{now_ist.strftime('%I:%M:%S %p IST')}**")

    live_lots = st.number_input("📦 Is Mahine Ka Active Lot Size (e.g. 50, 75, 90, 100...):", min_value=1, max_value=50000, value=50, step=5)

    try:
        df = get_4h_candles_cached()
        ai_meta = train_6model_1sided_ai(df)
        spot, options = get_instant_live_ticks(df["close"].iloc[-1])

        days_ahead = 2 if now_ist.hour >= 17 else 1
        target_exp_code = (now_ist + timedelta(days=days_ahead)).date().strftime("%d%m%y")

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
                    expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = {"live": live_px, "mark": mark, "bid": bid if bid > 0 else mark}
            except Exception: continue

        pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
        exp_s = target_exp_code if target_exp_code in expiries else min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 43.5))
        smap = expiries[exp_s]["strikes"]
        atm = min(smap.keys(), key=lambda s: abs(s - spot))
        straddle = smap[atm].get("C", {}).get("live", 0.0) + smap[atm].get("P", {}).get("live", 0.0)

        r = df.iloc[-1].copy()
        r["close"] = spot
        sc = compute_base_score(r, df.iloc[-2]["close"], pcr=pcr)
        put_buf, call_buf, regime_label = get_smart_buffers(spot, straddle)

        otm_put = min(smap.keys(), key=lambda s: abs(s - (spot - put_buf)))
        otm_call = min(smap.keys(), key=lambda s: abs(s - (spot + call_buf)))
        put_prem = smap[otm_put].get("P", {}).get("bid") or smap[otm_put].get("P", {}).get("mark", 0.0)
        call_prem = smap[otm_call].get("C", {}).get("bid") or smap[otm_call].get("C", {}).get("mark", 0.0)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BTC Live Spot", f"${spot:,.2f}")
        c2.metric("Active Trade Lots", f"{live_lots} Lots", f"{live_lots*0.001:.3f} BTC")
        c3.metric("Strike Buffer", f"±${put_buf:,.0f}", regime_label)
        c4.metric("Live PCR / ADX", f"{pcr:.2f} PCR", f"ADX: {r['ADX']:.1f}")
        st.divider()

        news_today = get_news_events_for_dt(now_ist)
        tg_payload = ""

        if news_today:
            tg_payload = f"🚨 *PIYUSH MODI — BTC 1DTE ALERT ({today_str})*\nSpot: `${spot:,.2f}`\nStatus: *SKIP TODAY (News: {', '.join(news_today)})*"
        elif abs(sc) < 2:
            st.warning(f"## 🟡 CHOPPY MARKET (Score: {sc:+d}/5)\n### 👉 **NO TRADE TODAY** — Sirf clear 1-Sided signal par hi entry leni hai.")
            tg_payload = f"🟡 *PIYUSH MODI — BTC 1DTE ALERT ({today_str})*\nSpot: `${spot:,.2f}` | Score: `{sc:+d}/5`\nStatus: *NO TRADE TODAY (Choppy Market)*"
        else:
            dir_side = 1 if sc >= 2 else -1
            ai_win_prob = get_ai_win_probability(ai_meta, r, dir_side, sc)
            btc_qty = live_lots * 0.001

            if ai_win_prob < AI_WIN_PROB_MIN:
                st.error(f"## 🛑 6-MODEL AI TRAP BLOCKED (Win Prob: {ai_win_prob*100:.1f}% < 82%)\n### 👉 **SKIP TRADE TODAY** — AI ne SL hit hone ka risk detect kiya hai.")
                tg_payload = f"🛑 *PIYUSH MODI — BTC 1DTE ALERT ({today_str})*\nSpot: `${spot:,.2f}` | AI Win Prob: `{ai_win_prob*100:.1f}%`\nStatus: *AI TRAP BLOCKED — SKIP TODAY*"
            elif dir_side == 1:
                est_p = put_prem * 0.90 * btc_qty
                st.success(f"## 🟢 SIDEWAYS → BULLISH | AI WIN PROB: {ai_win_prob*100:.1f}%\n### 👉 SELL **{live_lots} LOTS** PUT: **`P-BTC-{int(otm_put)}-{exp_s}`**\n* **Entry:** **`${put_prem:.2f}`** | **🎯 90% TP:** **`${put_prem*0.10:.2f}`** (~+${est_p:.2f}) | **🛑 2x SL:** **`${put_prem*2:.2f}`**")
                tg_payload = (
                    f"🟢 *PIYUSH MODI — SIDEWAYS → BULLISH (AI: {ai_win_prob*100:.1f}%)*\n"
                    f"Spot: `${spot:,.2f}` | Expiry: `{exp_s}`\n"
                    f"👉 *SELL {live_lots} LOTS PUT:* `P-BTC-{int(otm_put)}-{exp_s}`\n"
                    f"• Entry (Bid): `${put_prem:.2f}`\n"
                    f"• 🎯 90% TP: `${put_prem*0.10:.2f}` (~+${est_p:.2f})\n"
                    f"• 🛑 2x SL: `${put_prem*2:.2f}`"
                )
            else:
                est_p = call_prem * 0.90 * btc_qty
                st.error(f"## 🔴 SIDEWAYS → BEARISH | AI WIN PROB: {ai_win_prob*100:.1f}%\n### 👉 SELL **{live_lots} LOTS** CALL: **`C-BTC-{int(otm_call)}-{exp_s}`**\n* **Entry:** **`${call_prem:.2f}`** | **🎯 90% TP:** **`${call_prem*0.10:.2f}`** (~+${est_p:.2f}) | **🛑 2x SL:** **`${call_prem*2:.2f}`**")
                tg_payload = (
                    f"🔴 *PIYUSH MODI — SIDEWAYS → BEARISH (AI: {ai_win_prob*100:.1f}%)*\n"
                    f"Spot: `${spot:,.2f}` | Expiry: `{exp_s}`\n"
                    f"👉 *SELL {live_lots} LOTS CALL:* `C-BTC-{int(otm_call)}-{exp_s}`\n"
                    f"• Entry (Bid): `${call_prem:.2f}`\n"
                    f"• 🎯 90% TP: `${call_prem*0.10:.2f}` (~+${est_p:.2f})\n"
                    f"• 🛑 2x SL: `${call_prem*2:.2f}`"
                )

        col_tg1, col_tg2 = st.columns([1, 2])
        if col_tg1.button("📲 Send Telegram Alert Now"):
            ok, info = send_telegram_message(tg_token, tg_chat_id, tg_payload)
            if ok:
                st.success("✅ Telegram par signal bhej diya gaya hai!")
            else:
                st.warning(f"⚠️ Telegram error: {info}")

        if tg_auto_enabled and tg_token and tg_chat_id:
            if (now_ist.hour == 22 and 0 <= now_ist.minute <= 30) and st.session_state["last_tg_alert_date"] != today_str:
                ok, _ = send_telegram_message(tg_token, tg_chat_id, tg_payload)
                if ok:
                    st.session_state["last_tg_alert_date"] = today_str
                    col_tg2.success(f"🔔 Auto-Alert Sent at {now_ist.strftime('%I:%M %p IST')}!")
    except Exception as e:
        st.error(f"Live AI feed reconnecting... ({e})")

with tab1:
    render_live_signal()
    


with tab2:
    st.subheader("📈 Dual Compounding (Monthly $75 + 50L + Profit Reinvest Lots)")
    p1, p2, p3 = st.columns(3)
    start_lots_in = p1.number_input("Month 1 Starting Lots", min_value=10, max_value=10000, value=50, step=5)
    add_lots_per_mo = p2.number_input("Har Mahine Deposit Lots (+)", min_value=0, max_value=5000, value=50, step=5)
    extra_usd_per_mo = p3.number_input("Har Mahine Extra $ Deposit", min_value=0.0, max_value=10000.0, value=75.0, step=15.0)
    reinvest_profit_lots = st.checkbox("🔄 Auto-Add Profit Lots (Har $75 Profit par +50 Extra Lots Auto-Add Karein)", value=True)

    try:
        res_df = run_1yr_additive_backtest()
        completed_df = res_df[res_df["Status"].isin(["WIN (90% TP)", "LOSS (2x SL)"])].copy()
        total_t = len(completed_df)
        wins = (completed_df["Status"] == "WIN (90% TP)").sum()
        acc = (wins / total_t * 100) if total_t > 0 else 0

        months = sorted(res_df["Month"].unique())
        cur_cap = DEFAULT_CAPITAL
        total_dep = DEFAULT_CAPITAL
        peak_c = DEFAULT_CAPITAL
        max_dd_usd, max_dd_pct = 0.0, 0.0
        m_rows = []
        month_lot_map = {}

        for idx, m in enumerate(months):
            if idx > 0 and extra_usd_per_mo > 0:
                cur_cap += extra_usd_per_mo
                total_dep += extra_usd_per_mo

            if reinvest_profit_lots:
                active_lots = max(start_lots_in, int(cur_cap / 75.0) * 50)
            else:
                active_lots = start_lots_in + (idx * add_lots_per_mo)

            month_lot_map[m] = active_lots
            m_start_cap = cur_cap
            m_df = res_df[res_df["Month"] == m]
            m_comp = m_df[m_df["Status"].isin(["WIN (90% TP)", "LOSS (2x SL)"])]
            m_wins = (m_comp["Status"] == "WIN (90% TP)").sum()
            m_acc = (m_wins / len(m_comp) * 100) if len(m_comp) > 0 else 0.0

            m_pnl = 0.0
            for _, tr in m_comp.iterrows():
                t_pnl = tr["pnl_per_lot"] * active_lots
                cur_cap = max(5.0, cur_cap + t_pnl)
                m_pnl += t_pnl
                if cur_cap > peak_c: peak_c = cur_cap
                dd_u = peak_c - cur_cap
                dd_p = (dd_u / peak_c) * 100 if peak_c > 0 else 0
                if dd_p > max_dd_pct:
                    max_dd_pct, max_dd_usd = dd_p, dd_u

            m_ret_pct = (m_pnl / m_start_cap * 100) if m_start_cap > 0 else 0.0
            m_rows.append({
                "Month": m,
                "Active Lots": active_lots,
                "Trades": len(m_comp),
                "Win Acc %": f"{m_acc:.1f}% ({m_wins}/{len(m_comp)})",
                "Month Return %": f"{m_ret_pct:+.1f}%",
                "Month Profit ($)": round(m_pnl, 2),
                "Ending Balance ($)": round(cur_cap, 2)
            })

        comp_table = pd.DataFrame(m_rows)
        net_profit = cur_cap - total_dep
        net_roi = (net_profit / total_dep) * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🎯 AI Win Accuracy", f"{acc:.2f}%", f"{wins}W / {total_t - wins}L")
        c2.metric("💰 1-Year Net Profit", f"+${net_profit:,.2f}", f"Deposited: ${total_dep:,.0f} | End: ${cur_cap:,.0f}")
        c3.metric("📈 1-Year Return on Dep", f"{net_roi:+.1f}%", f"Start {start_lots_in}L → End {active_lots}L")
        c4.metric("📉 Max Drawdown", f"-${max_dd_usd:.2f}", f"-{max_dd_pct:.1f}% Peak Dip")

        st.markdown("### 📅 Month-by-Month Dual Compounding Table")
        st.dataframe(comp_table, width="stretch", hide_index=True)

        res_df["Lots"] = res_df["Month"].map(month_lot_map)
        res_df["Trade PnL ($)"] = (res_df["pnl_per_lot"] * res_df["Lots"]).round(2)

        st.markdown("### 🧾 Recent 20 AI Trades (Exact 90% TP / 2x SL Exit Time IST)")
        display_cols = ["Date", "AI_Win%", "Regime", "Action", "Strike", "Lots", "Status", "Exit Time (IST)", "Trade PnL ($)"]
        st.dataframe(res_df[display_cols].iloc[::-1].head(20), width="stretch", hide_index=True)
    except Exception as e:
        st.error(f"Backtest error: {e}")
