import json
import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from datetime import datetime
from typing import Dict, List, Tuple

from src.data_quality import validate_ohlc
from src.portfolio_tracker import (
    append_signal_history,
    register_new_positions,
    update_positions_and_trailing,
)

LINE_CHANNEL_TOKEN = os.environ["LINE_CHANNEL_TOKEN"]
LINE_USER_ID = os.environ["LINE_USER_ID"]

DEFAULT_CONFIG = {
    "account_size": 350000.0,
    "base_risk_pct": 0.01,
    "min_vol_scale": 0.40,
    "max_vol_scale": 1.25,
    "target_yz_vol": 0.25,
    "min_adx": 18.0,
    "atr_stop_mult": 3.0,
    "tp_rr_mult": 3.0,
    "min_price": 0.50,
    "min_bars": 210,
    "risk_free_rate": 0.0225,
    "max_new_signals_per_side": 10,
    "max_open_positions": 8,
}

def load_desk_config(path: str = "config/desk_config.json") -> Dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
            cfg.update(user_cfg)
    return cfg

THAI_SPOT_SSF_TICKERS = [
    "AAV.BK", "ADVANC.BK", "AEONTS.BK", "AMATA.BK", "AOT.BK", "AP.BK", "AWC.BK",
    "BA.BK", "BAM.BK", "BANPU.BK", "BBL.BK", "BCH.BK", "BCP.BK", "BCPG.BK",
    "BDMS.BK", "BEAUTY.BK", "BEC.BK", "BEM.BK", "BGRIM.BK", "BH.BK", "BJC.BK",
    "BLA.BK", "BLAND.BK", "BSRC.BK", "BTG.BK", "BTS.BK", "CBG.BK", "CENTEL.BK",
    "CHG.BK", "CK.BK", "CKP.BK", "COM7.BK", "CPALL.BK", "CPF.BK", "CPN.BK",
    "CRC.BK", "DELTA.BK", "DOHOME.BK", "EA.BK", "EGCO.BK", "EPG.BK", "ERW.BK",
    "FORTH.BK", "GLOBAL.BK", "GPSC.BK", "GULF.BK", "GUNKUL.BK", "HANA.BK",
    "HMPRO.BK", "ICHI.BK", "IRPC.BK", "ITD.BK", "IVL.BK", "JAS.BK", "JMART.BK",
    "JMT.BK", "KBANK.BK", "KCE.BK", "KKP.BK", "KTB.BK", "KTC.BK", "LH.BK",
    "LPN.BK", "MAJOR.BK", "MBK.BK", "MEGA.BK", "MINT.BK", "MTC.BK", "OR.BK",
    "ORI.BK", "OSP.BK", "PLANB.BK", "PRM.BK", "PSH.BK", "PSL.BK", "PTG.BK",
    "PTT.BK", "PTTEP.BK", "PTTGC.BK", "QH.BK", "RATCH.BK", "RBF.BK", "RCL.BK",
    "RS.BK", "S.BK", "SABINA.BK", "SAWAD.BK", "SCB.BK", "SCC.BK", "SCGP.BK",
    "SGP.BK", "SINGER.BK", "SIRI.BK", "SJWD.BK", "SPALI.BK", "SPRC.BK", "STA.BK",
    "STGT.BK", "SUPER.BK", "TASCO.BK", "TCAP.BK", "THANI.BK", "THCOM.BK",
    "TIDLOR.BK", "TIPH.BK", "TISCO.BK", "TKN.BK", "TOP.BK", "TPIPL.BK",
    "TPIPP.BK", "TQM.BK", "TRUE.BK", "TTA.BK", "TTB.BK", "TTW.BK", "TU.BK",
    "TVO.BK", "UNIQ.BK", "VGI.BK", "WHA.BK", "WHAUP.BK"
]

TFEX_FUTURES_PROXIES = {
    "TDEX.BK":  "S50 (TDEX)",
    "GC=F":     "Gold Online",
    "SI=F":     "Silver Online",
    "THB=X":    "USD/THB",
    "EURUSD=X": "EUR/USD",
    "JPY=X":    "USD/JPY"
}

def bs_option_metrics(S: float, K: float, T: float, r: float, sigma: float, opt_type: str = "put") -> Tuple[float, float]:
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return 0.0, 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    if opt_type.lower() == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d1 - sigma * np.sqrt(T))
        delta = float(norm.cdf(d1))
    else:
        price = K * np.exp(-r * T) * norm.cdf(-(d1 - sigma * np.sqrt(T))) - S * norm.cdf(-d1)
        delta = float(norm.cdf(d1) - 1.0)
    return max(float(price), 0.0), delta

def calc_cdc_metrics(df: pd.DataFrame) -> Dict[str, float]:
    open_p, high, low, close = df["Open"], df["High"], df["Low"], df["Close"]
    ap = (high + low + close) / 3.0

    change = (ap - ap.shift(10)).abs()
    vol_sum = ap.diff().abs().rolling(10).sum()
    er = (change / vol_sum.replace(0, np.nan)).fillna(0.0)
    sc = (er * (2.0 / 3.0 - 2.0 / 31.0) + 2.0 / 31.0) ** 2

    kama = np.zeros(len(df))
    kama[0] = ap.iloc[0]
    ap_v, sc_v = ap.values, sc.values
    for i in range(1, len(df)):
        kama[i] = kama[i - 1] + sc_v[i] * (ap_v[i] - kama[i - 1])

    kama_s = pd.Series(kama, index=df.index)
    kama_sig = kama_s.ewm(span=9, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1/14, adjust=False).mean()

    up = high - high.shift(1)
    dn = low.shift(1) - low
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr14
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / atr14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False).mean().fillna(0.0)

    yz_n = 20
    log_oc = np.log(open_p / close.shift(1))
    log_co = np.log(close / open_p)
    log_ho = np.log(high / open_p)
    log_lo = np.log(low / open_p)
    log_hc = np.log(high / close)
    log_lc = np.log(low / close)
    rs_bar = log_ho * log_hc + log_lo * log_lc
    k_yz = 0.34 / (1.34 + (yz_n + 1.0) / (yz_n - 1.0))
    yz_var = (log_oc.rolling(yz_n).var() + k_yz * log_co.rolling(yz_n).var() + (1.0 - k_yz) * rs_bar.rolling(yz_n).mean()).iloc[-1]
    yz_vol = max(np.sqrt(max(float(yz_var), 1e-8) * 252.0), 0.05)

    green_now = (kama_s.iloc[-1] > kama_sig.iloc[-1]) and (ap.iloc[-1] > kama_s.iloc[-1])
    green_prev = (kama_s.iloc[-2] > kama_sig.iloc[-2]) and (ap.iloc[-2] > kama_s.iloc[-2])
    red_now = (kama_s.iloc[-1] < kama_sig.iloc[-1]) and (ap.iloc[-1] < kama_s.iloc[-1])
    red_prev = (kama_s.iloc[-2] < kama_sig.iloc[-2]) and (ap.iloc[-2] < kama_s.iloc[-2])

    return {
        "close": float(close.iloc[-1]),
        "high": float(high.iloc[-1]),
        "low": float(low.iloc[-1]),
        "ema200": float(ema200.iloc[-1]),
        "adx": float(adx.iloc[-1]),
        "atr": float(atr14.iloc[-1]),
        "yz_vol": yz_vol,
        "green_now": green_now,
        "new_buy": green_now and (not green_prev),
        "red_now": red_now,
        "new_sell": red_now and (not red_prev),
    }

def build_bubble(title: str, badge_color: str, items: List[Dict[str, str]], max_items: int = 10) -> Dict:
    rows = []
    for idx, it in enumerate(items[:max_items]):
        row_box = {
            "type": "box",
            "layout": "vertical",
            "margin": "md" if idx > 0 else "none",
            "contents": [
                {
                    "type": "text",
                    "text": it["main"],
                    "weight": "bold",
                    "size": "sm",
                    "color": "#111827",
                    "wrap": True
                },
                {
                    "type": "text",
                    "text": it["sub"],
                    "size": "xs",
                    "color": "#4B5563",
                    "margin": "xs",
                    "wrap": True
                }
            ]
        }
        rows.append(row_box)
        if idx < len(items[:max_items]) - 1:
            rows.append({"type": "separator", "margin": "md", "color": "#E5E7EB"})

    return {
        "type": "bubble",
        "size": "mega",
        "header": {
            "type": "box",
            "layout": "vertical",
            "backgroundColor": badge_color,
            "paddingAll": "14px",
            "contents": [
                {
                    "type": "text",
                    "text": title,
                    "weight": "bold",
                    "size": "md",
                    "color": "#FFFFFF"
                }
            ]
        },
        "body": {
            "type": "box",
            "layout": "vertical",
            "paddingAll": "14px",
            "contents": rows
        }
    }

def send_line_report(fallback_text: str, bubbles: List[Dict]) -> None:
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"
    }
    flex_msg = {
        "type": "flex",
        "altText": fallback_text[:380],
        "contents": {
            "type": "carousel",
            "contents": bubbles
        }
    }
    res = requests.post(url, headers=headers, json={"to": LINE_USER_ID, "messages": [flex_msg]}, timeout=15)
    print(f"LINE Flex Status: {res.status_code}")

    if res.status_code != 200:
        text_msg = {"type": "text", "text": fallback_text[:4900]}
        res2 = requests.post(url, headers=headers, json={"to": LINE_USER_ID, "messages": [text_msg]}, timeout=15)
        print(f"LINE Text Fallback Status: {res2.status_code}")

def run_desk_report(cfg: Dict):
    account_size = float(cfg["account_size"])
    base_risk_pct = float(cfg["base_risk_pct"])
    min_vol_scale = float(cfg["min_vol_scale"])
    max_vol_scale = float(cfg["max_vol_scale"])
    target_yz_vol = float(cfg["target_yz_vol"])
    min_adx = float(cfg["min_adx"])
    atr_stop_mult = float(cfg["atr_stop_mult"])
    tp_rr_mult = float(cfg["tp_rr_mult"])
    min_price = float(cfg["min_price"])
    min_bars = int(cfg["min_bars"])
    r_rate = float(cfg["risk_free_rate"])
    max_per_side = int(cfg["max_new_signals_per_side"])
    max_open = int(cfg.get("max_open_positions", 8))

    all_tickers = list(TFEX_FUTURES_PROXIES.keys()) + THAI_SPOT_SSF_TICKERS
    raw_data = yf.download(all_tickers, period="18mo", interval="1d", group_by="ticker", progress=False, auto_adjust=True)

    today = datetime.now().strftime("%Y-%m-%d")
    tfex_items: List[Dict[str, str]] = []
    buy_candidates = []
    sell_candidates = []
    raw_signals_to_log: List[Dict] = []
    latest_px_map: Dict[str, Dict[str, float]] = {}
    plain_lines = [f"📊 รายงานตลาดไทย SPOT & TFEX ({today})\n", "1. TFEX Futures & Options:"]

    for sym, label in TFEX_FUTURES_PROXIES.items():
        try:
            df = raw_data[sym].dropna()
            ok, _ = validate_ohlc(df, min_bars=min_bars, min_price=0.01)
            if not ok:
                continue

            m = calc_cdc_metrics(df)
            latest_px_map[sym] = m
            is_bull = m["close"] > m["ema200"]
            sl_dist = m["atr"] * atr_stop_mult
            sl_price = max(0.01, m["close"] - sl_dist) if is_bull else (m["close"] + sl_dist)

            if m["new_buy"] and is_bull and m["adx"] >= min_adx:
                act = "🟢 NEW LONG"
            elif m["new_sell"] and (not is_bull) and m["adx"] >= min_adx:
                act = "🔴 NEW SHORT"
            elif m["green_now"] and is_bull and m["adx"] >= min_adx:
                act = "📈 LONG"
            elif m["red_now"] and (not is_bull) and m["adx"] >= min_adx:
                act = "📉 SHORT"
            else:
                act = "⚪ FLAT"

            dec = 4 if sym == "EURUSD=X" else 2
            main_txt = f"{label}: {m['close']:,.{dec}f} | {act}"
            sub_txt = f"ADX {m['adx']:.1f} | Vol {m['yz_vol']*100:.1f}% | SL {sl_price:,.{dec}f}"

            if sym == "TDEX.BK":
                S50 = m["close"] * 100.0
                T = 30.0 / 365.0
                sd1 = S50 * m["yz_vol"] * np.sqrt(T)
                if is_bull:
                    strike = round((S50 - sd1) / 25.0) * 25.0
                    fair_val, delta = bs_option_metrics(S50, strike, T, r_rate, m["yz_vol"], "put")
                    opt_label = f"Short Put K={strike:.0f}"
                else:
                    strike = round((S50 + sd1) / 25.0) * 25.0
                    fair_val, delta = bs_option_metrics(S50, strike, T, r_rate, m["yz_vol"], "call")
                    opt_label = f"Short Call K={strike:.0f}"
                sub_txt += f"\nS50 Opt (~{S50:.0f}): {opt_label} | FV {fair_val:.1f} | Δ {delta:.2f}"

            tfex_items.append({"main": main_txt, "sub": sub_txt})
            plain_lines.append(f"• {main_txt} ({sub_txt.replace(chr(10), ' / ')})")
        except Exception:
            continue

    for ticker in THAI_SPOT_SSF_TICKERS:
        try:
            df = raw_data[ticker].dropna()
            ok, _ = validate_ohlc(df, min_bars=min_bars, min_price=min_price)
            if not ok:
                continue

            m = calc_cdc_metrics(df)
            if m["atr"] <= 0:
                continue
            latest_px_map[ticker] = m

            sl_dist = m["atr"] * atr_stop_mult
            vol_scale = np.clip(target_yz_vol / m["yz_vol"], min_vol_scale, max_vol_scale)
            shares = int(np.floor(((account_size * base_risk_pct * vol_scale) / sl_dist) / 100.0) * 100)
            if shares < 100:
                continue
            ssf_contracts = max(1, round(shares / 1000))
            name = ticker.replace(".BK", "")

            if m["new_buy"] and (m["close"] > m["ema200"]) and (m["adx"] >= min_adx):
                sl_price = max(0.01, m["close"] - sl_dist)
                tp_price = m["close"] + sl_dist * tp_rr_mult
                sig_obj = {
                    "ticker": name, "side": "LONG", "entry": m["close"],
                    "sl": sl_price, "tp": tp_price, "adx": m["adx"],
                    "yz_vol": m["yz_vol"], "shares": shares, "ssf_contracts": ssf_contracts
                }
                raw_signals_to_log.append(sig_obj)
                buy_candidates.append({
                    "adx": m["adx"],
                    "main": f"🟢 {name} @ {m['close']:.2f} | SL {sl_price:.2f} | TP {tp_price:.2f}",
                    "sub": f"Spot {shares:,} หุ้น | SSF {ssf_contracts} สัญญา | ADX {m['adx']:.1f}",
                    "plain": f"🟢 BUY {name} @ {m['close']:.2f} | SL {sl_price:.2f} | TP {tp_price:.2f} | {shares:,} หุ้น / SSF {ssf_contracts}"
                })

            elif m["new_sell"] and (m["close"] < m["ema200"]) and (m["adx"] >= min_adx):
                sl_price = m["close"] + sl_dist
                tp_price = max(0.01, m["close"] - sl_dist * tp_rr_mult)
                sig_obj = {
                    "ticker": name, "side": "SHORT", "entry": m["close"],
                    "sl": sl_price, "tp": tp_price, "adx": m["adx"],
                    "yz_vol": m["yz_vol"], "shares": shares, "ssf_contracts": ssf_contracts
                }
                raw_signals_to_log.append(sig_obj)
                sell_candidates.append({
                    "adx": m["adx"],
                    "main": f"🔴 {name} @ {m['close']:.2f} | SL {sl_price:.2f} | TP {tp_price:.2f}",
                    "sub": f"SSF {ssf_contracts} สัญญา | SBL {shares:,} หุ้น | ADX {m['adx']:.1f}",
                    "plain": f"🔴 SELL {name} @ {m['close']:.2f} | SL {sl_price:.2f} | TP {tp_price:.2f} | SSF {ssf_contracts} / SBL {shares:,}"
                })
        except Exception:
            continue

    buy_candidates.sort(key=lambda x: x["adx"], reverse=True)
    sell_candidates.sort(key=lambda x: x["adx"], reverse=True)

    # บันทึกประวัติสัญญาณ และอัปเดตสถานะไม้ + Trailing Stop
    append_signal_history(today, raw_signals_to_log)
    # แปลง key ของ latest_px_map ให้รองรับทั้งชื่อมี .BK และไม่มี .BK
    clean_px_for_tracker = {}
    for k, v in latest_px_map.items():
        clean_px_for_tracker[k] = v
        clean_px_for_tracker[k.replace(".BK", "")] = v

    still_open, pos_alerts = update_positions_and_trailing(today, clean_px_for_tracker, atr_stop_mult=atr_stop_mult)
    top_new_signals = [
        {"ticker": x["main"].split(" ")[1], "side": "LONG", "entry": float(x["main"].split("@ ")[1].split(" |")[0]),
         "sl": float(x["main"].split("SL ")[1].split(" |")[0]), "tp": float(x["main"].split("TP ")[1]),
         "shares": int(x["sub"].split("Spot ")[1].split(" หุ้น")[0].replace(",", "")),
         "ssf_contracts": int(x["sub"].split("SSF ")[1].split(" สัญญา")[0])}
        for x in buy_candidates[:max_per_side]
    ] + [
        {"ticker": x["main"].split(" ")[1], "side": "SHORT", "entry": float(x["main"].split("@ ")[1].split(" |")[0]),
         "sl": float(x["main"].split("SL ")[1].split(" |")[0]), "tp": float(x["main"].split("TP ")[1]),
         "shares": int(x["sub"].split("SBL ")[1].split(" หุ้น")[0].replace(",", "")),
         "ssf_contracts": int(x["sub"].split("SSF ")[1].split(" สัญญา")[0])}
        for x in sell_candidates[:max_per_side]
    ]
    added_msgs = register_new_positions(today, top_new_signals, max_open=max_open)

    buy_items = [{"main": x["main"], "sub": x["sub"]} for x in buy_candidates]
    sell_items = [{"main": x["main"], "sub": x["sub"]} for x in sell_candidates]

    if not buy_items:
        buy_items.append({"main": "⚪ ไม่มีสัญญาณซื้อใหม่วันนี้", "sub": f"รอ KAMA + EMA200 + ADX >= {min_adx:.0f}"})
        plain_lines.append("⚪ วันนี้ไม่มีสัญญาณซื้อใหม่")
    else:
        plain_lines.extend([x["plain"] for x in buy_candidates[:max_per_side]])

    if not sell_items:
        sell_items.append({"main": "⚪ ไม่มีสัญญาณขายใหม่วันนี้", "sub": f"รอ KAMA < EMA200 + ADX >= {min_adx:.0f}"})
        plain_lines.append("⚪ วันนี้ไม่มีสัญญาณขายใหม่")
    else:
        plain_lines.extend([x["plain"] for x in sell_candidates[:max_per_side]])

    tracker_items: List[Dict[str, str]] = []
    for m_txt in (pos_alerts + added_msgs)[:6]:
        tracker_items.append({"main": m_txt, "sub": f"อัปเดต {today}"})
    for p in still_open[:6]:
        tracker_items.append({
            "main": f"💼 {p['ticker']} ({p['side']}) @ {p['entry']:.2f}",
            "sub": f"SL {p['sl']:.2f} | TP {p['tp']:.2f} | ล่าสุด {p.get('last_close', p['entry']):.2f}"
        })
    if not tracker_items:
        tracker_items.append({"main": "⚪ ยังไม่มีไม้ที่เปิดค้างอยู่", "sub": "ระบบบันทึกประวัติลง state/ เรียบร้อย"})

    bubbles = [
        build_bubble(f"TFEX & OPTIONS ({today})", "#1E3A8A", tfex_items, max_items=max_per_side),
        build_bubble(f"SPOT BUY / LONG SSF ({today})", "#15803D", buy_items, max_items=max_per_side),
        build_bubble(f"SHORT SSF / SBL ({today})", "#B91C1C", sell_items, max_items=max_per_side),
        build_bubble(f"PORTFOLIO & TRAIL ({today})", "#374151", tracker_items, max_items=10),
    ]
    send_line_report("\n".join(plain_lines), bubbles)

if __name__ == "__main__":
    config = load_desk_config("config/desk_config.json")
    run_desk_report(config)
