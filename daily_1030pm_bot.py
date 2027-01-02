import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
MARGIN_USD = float(os.environ.get("MARGIN_USD", "75.0"))
AGGRESSIVE = os.environ.get("AGGRESSIVE_MODE", "false").lower() == "true"

HOST = "api.india.delta.exchange"
BASE = "https://" + HOST + "/v2"
IST = timezone(timedelta(hours=5, minutes=30))

def get_news_events(dt_ist):
    day, weekday = dt_ist.day, dt_ist.weekday()
    alerts = []
    if weekday == 4 and 1 <= day <= 7:
        alerts.append("US NFP (First Friday)")
    if 10 <= day <= 15 and weekday in [1, 2, 3]:
        alerts.append("US CPI/PPI Window")
    if dt_ist.month in [1, 3, 5, 6, 7, 9, 11, 12] and 14 <= day <= 21 and weekday in [1, 2]:
        alerts.append("FOMC Fed Meeting")
    if dt_ist.month == 1 and day in [1, 2]:
        alerts.append("New Year Low-Liquidity Risk")
    return alerts

def get_candles():
    end_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = end_ts - (150 * 14400)
    hdr = {"Accept": "application/json", "User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(
            BASE + "/history/candles",
            params={"resolution": "4h", "symbol": "BTCUSD", "start": start_ts, "end": end_ts},
            headers=hdr, timeout=12
        ).json()
        res = r.get("result") or []
        if len(res) >= 60:
            df = pd.DataFrame(res).sort_values("time").reset_index(drop=True)
            for c in ["open", "high", "low", "close"]:
                df[c] = df[c].astype(float)
            return df
    except Exception:
        pass
    b = requests.get(
        "https://" + "binance.com",
        params={"symbol": "BTCUSDT", "interval": "4h", "limit": 150},
        headers=hdr, timeout=12
    ).json()
    return pd.DataFrame([{"time": int(k[0]//1000), "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4])} for k in b])

def run_bot():
    now_ist = datetime.now(IST)
    df = get_candles()
    df["EMA21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    pdm = np.where((h.diff() > l.diff().abs()) & (h.diff() > 0), h.diff(), 0.0)
    mdm = np.where((l.diff().abs() > h.diff()) & (l.diff() < 0), l.diff().abs(), 0.0)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * (pd.Series(pdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    mdi = 100 * (pd.Series(mdm).ewm(alpha=1/14, adjust=False).mean() / atr14)
    df["ADX"] = ((abs(pdi - mdi) / (pdi + mdi).replace(0, np.nan)) * 100).ewm(alpha=1/14, adjust=False).mean().fillna(20.0)

    atr10 = tr.ewm(alpha=1/10, adjust=False).mean()
    hl2 = (h + l) / 2.0
    up, dn = (hl2 + 3 * atr10).to_numpy(copy=True), (hl2 - 3 * atr10).to_numpy(copy=True)
    stb = np.ones(len(df), dtype=bool)
    for i in range(1, len(df)):
        if c.iloc[i] > up[i - 1]:
            stb[i] = True
        elif c.iloc[i] < dn[i - 1]:
            stb[i] = False
        else:
            stb[i] = stb[i - 1]
            if stb[i] and dn[i] < dn[i - 1]:
                dn[i] = dn[i - 1]
            if not stb[i] and up[i] > up[i - 1]:
                up[i] = up[i - 1]
    df["ST"] = stb

    ts_ms = int(time.time() * 1000)
    hdr = {"Accept": "application/json", "User-Agent": f"DeltaBot/{ts_ms}"}
    spot_res = requests.get(BASE + "/tickers/BTCUSD", headers=hdr, timeout=10).json().get("result") or {}
    spot = float(spot_res.get("spot_price") or spot_res.get("close") or df["close"].iloc[-1])
    options = requests.get(BASE + "/tickers", params={"contract_types": "call_options,put_options", "underlying_asset_symbols": "BTC"}, headers=hdr, timeout=12).json().get("result") or []

    target_exp = (now_ist + timedelta(days=1)).date().strftime("%d%m%y")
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
                expiries[exp_s]["strikes"].setdefault(strike, {})[otype] = {"live": live_px, "mark": mark, "bid": bid if bid > 0 else mark}
        except Exception:
            continue

    pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
    exp_s = target_exp if target_exp in expiries else min(expiries.keys(), key=lambda k: abs(expiries[k]["hrs"] - 19))
    smap = expiries[exp_s]["strikes"]
    atm = min(smap.keys(), key=lambda s: abs(s - spot))
    straddle = smap[atm].get("C", {}).get("live", 0.0) + smap[atm].get("P", {}).get("live", 0.0)

    straddle_pct = (straddle / spot) * 100.0 if spot > 0 else 1.8
    if AGGRESSIVE:
        mult = 1.45 if straddle_pct < 1.8 else 1.65
        buf = max(straddle * mult, spot * 0.032)
    else:
        mult = 1.75 if straddle_pct < 1.8 else 2.00
        buf = max(straddle * mult, spot * 0.040)

    otm_put = min(smap.keys(), key=lambda s: abs(s - (spot - buf)))
    otm_call = min(smap.keys(), key=lambda s: abs(s - (spot + buf)))
    put_prem = smap[otm_put].get("P", {}).get("bid", 0.0)
    call_prem = smap[otm_call].get("C", {}).get("bid", 0.0)

    r = df.iloc[-1]
    sc = (1 if (spot > r["EMA21"] and spot > r["EMA50"]) else (-1 if (spot < r["EMA21"] and spot < r["EMA50"]) else 0))
    sc += 1 if r["ST"] else -1
    sc += 1 if spot >= df.iloc[-2]["close"] else -1
    sc += 1 if pcr >= 0.85 else (-1 if pcr <= 0.65 else 0)
    sc += 1 if r["ADX"] < 20 else (-1 if (r["ADX"] >= 25 and spot < r["EMA21"]) else 0)

    total_lots = max(2, int(round((MARGIN_USD / 75.0) * 50 / 2.0) * 2))
    half_lots = total_lots // 2
    news = get_news_events(now_ist)
    news_txt = f"🚨 <b>NEWS WARNING:</b> {', '.join(news)} (Skip Trade)" if news else "✅ News Filter: Clear"

    if sc >= 2:
        tp_usd = put_prem * 0.90 * (total_lots * 0.001)
        body = (f"🟢 <b>1-SIDED PUT SELL ({total_lots} Lots)</b>\n"
                f"👉 Contract: <code>P-BTC-{int(otm_put)}-{exp_s}</code>\n"
                f"• Bid: <b>${put_prem:.2f}</b> | 🎯 90% TP: <b>${put_prem*0.10:.2f}</b> | 🛑 2x SL: <b>${put_prem*2:.2f}</b>\n"
                f"💰 Est. Profit: <b>+${tp_usd:.2f} (+{(tp_usd/MARGIN_USD)*100:.1f}%)</b>")
    elif sc <= -1:
        tp_usd = call_prem * 0.90 * (total_lots * 0.001)
        body = (f"🔴 <b>BEARISH PROTECTION: 1-SIDED CALL ({total_lots} Lots)</b>\n"
                f"👉 Contract: <code>C-BTC-{int(otm_call)}-{exp_s}</code>\n"
                f"• Bid: <b>${call_prem:.2f}</b> | 🎯 90% TP: <b>${call_prem*0.10:.2f}</b> | 🛑 2x SL: <b>${call_prem*2:.2f}</b>\n"
                f"💰 Est. Profit: <b>+${tp_usd:.2f} (+{(tp_usd/MARGIN_USD)*100:.1f}%)</b>")
    else:
        tp_usd = (put_prem + call_prem) * 0.90 * (half_lots * 0.001)
        body = (f"🟡 <b>STRANGLE ({half_lots} PE + {half_lots} CE)</b>\n"
                f"1️⃣ PUT ({half_lots}L): <code>P-BTC-{int(otm_put)}-{exp_s}</code> (Bid: ${put_prem:.2f} | TP: ${put_prem*0.10:.2f} | SL: ${put_prem*2:.2f})\n"
                f"2️⃣ CALL ({half_lots}L): <code>C-BTC-{int(otm_call)}-{exp_s}</code> (Bid: ${call_prem:.2f} | TP: ${call_prem*0.10:.2f} | SL: ${call_prem*2:.2f})\n"
                f"💰 Est. Total Profit: <b>+${tp_usd:.2f} (+{(tp_usd/MARGIN_USD)*100:.1f}%)</b>")

    msg = f"⚡ <b>DELTA INDIA 1DTE SIGNAL (10:30 PM)</b>\n📊 Spot: <b>${spot:,.2f}</b> | Score: <b>{sc:+d}/5</b> | Margin: <b>${MARGIN_USD:.0f}</b>\n\n{body}\n\n{news_txt}"
    tg_url = "https://" + "api.telegram.org/bot" + BOT_TOKEN + "/sendMessage"
    requests.post(tg_url, json={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=10)

if __name__ == "__main__":
    run_bot()
