import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from typing import Dict

LINE_CHANNEL_TOKEN = os.environ["LINE_CHANNEL_TOKEN"]
LINE_USER_ID = os.environ["LINE_USER_ID"]

SET100_TICKERS = [
    "AAV.BK", "ADVANC.BK", "AEONTS.BK", "AMATA.BK", "AOT.BK", "AP.BK", "AWC.BK",
    "BAM.BK", "BANPU.BK", "BBL.BK", "BCH.BK", "BCP.BK", "BCPG.BK", "BDMS.BK",
    "BEM.BK", "BGRIM.BK", "BH.BK", "BJC.BK", "BLA.BK", "BSRC.BK", "BTG.BK",
    "BTS.BK", "CBG.BK", "CENTEL.BK", "CHG.BK", "CK.BK", "CKP.BK", "COM7.BK",
    "CPALL.BK", "CPF.BK", "CPN.BK", "CRC.BK", "DELTA.BK", "DOHOME.BK", "EA.BK",
    "EGCO.BK", "ERW.BK", "FORTH.BK", "GLOBAL.BK", "GPSC.BK", "GULF.BK", "GUNKUL.BK",
    "HANA.BK", "HMPRO.BK", "IRPC.BK", "IVL.BK", "JMART.BK", "JMT.BK", "KBANK.BK",
    "KCE.BK", "KKP.BK", "KTB.BK", "KTC.BK", "LH.BK", "MAJOR.BK", "MBK.BK",
    "MEGA.BK", "MINT.BK", "MTC.BK", "OR.BK", "ORI.BK", "OSP.BK", "PLANB.BK",
    "PRM.BK", "PSL.BK", "PTG.BK", "PTT.BK", "PTTEP.BK", "PTTGC.BK", "QH.BK",
    "RATCH.BK", "RBF.BK", "RCL.BK", "SABINA.BK", "SAWAD.BK", "SCB.BK", "SCC.BK",
    "SCGP.BK", "SINGER.BK", "SIRI.BK", "SJWD.BK", "SPALI.BK", "SPRC.BK", "STA.BK",
    "STGT.BK", "TASCO.BK", "TCAP.BK", "THANI.BK", "TIDLOR.BK", "TIPH.BK", "TISCO.BK",
    "TOP.BK", "TQM.BK", "TRUE.BK", "TTB.BK", "TU.BK", "VGI.BK", "WHA.BK"
]

TFEX_PROXIES = {
    "TDEX.BK": "SET50 ETF / S50 Futures",
    "GC=F":    "Gold Online (GO)",
    "THB=X":   "USD/THB Futures"
}

def send_line_push(msg: str) -> None:
    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LINE_CHANNEL_TOKEN}"
    }
    payload = {
        "to": LINE_USER_ID,
        "messages": [{"type": "text", "text": msg[:4900]}]
    }
    res = requests.post(url, headers=headers, json=payload, timeout=15)
    print(f"LINE API Status: {res.status_code} | Response: {res.text}")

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
        "ema200": float(ema200.iloc[-1]),
        "adx": float(adx.iloc[-1]),
        "atr": float(atr14.iloc[-1]),
        "yz_vol": yz_vol,
        "green_now": green_now,
        "new_buy": green_now and (not green_prev),
        "red_now": red_now,
        "new_sell": red_now and (not red_prev),
    }

def run_line_report(account_size: float = 350000.0):
    all_tickers = list(TFEX_PROXIES.keys()) + SET100_TICKERS
    raw_data = yf.download(all_tickers, period="18mo", interval="1d", group_by="ticker", progress=False, auto_adjust=True)

    today = datetime.now().strftime("%Y-%m-%d")
    lines = [f"📊 รายงานสแกนตลาดไทย & TFEX ({today})\n"]
    lines.append("1. ตลาด TFEX (Futures & Options):")

    for sym, label in TFEX_PROXIES.items():
        try:
            df = raw_data[sym].dropna()
            m = calc_cdc_metrics(df)
            is_bull = m["close"] > m["ema200"]
            sl_dist = m["atr"] * 3.0
            sl_price = m["close"] - sl_dist if is_bull else m["close"] + sl_dist

            if m["new_buy"] and is_bull and m["adx"] >= 18.0:
                act = "🟢 NEW LONG"
            elif m["new_sell"] and (not is_bull) and m["adx"] >= 18.0:
                act = "🔴 NEW SHORT"
            elif m["green_now"] and is_bull and m["adx"] >= 18.0:
                act = "📈 HOLD LONG"
            elif m["red_now"] and (not is_bull) and m["adx"] >= 18.0:
                act = "📉 HOLD SHORT"
            else:
                act = "⚪ FLAT / OPTIONS YIELD"

            lines.append(f"• {label}: {m['close']:,.2f} | ADX {m['adx']:.1f} | {act} (SL {sl_price:,.2f})")

            if sym == "TDEX.BK":
                s50_est = m["close"] * 100.0
                T = 30.0 / 365.0
                sd1 = s50_est * m["yz_vol"] * np.sqrt(T)
                strike = (s50_est - sd1) if is_bull else (s50_est + sd1)
                opt_side = "Short Put (-1SD)" if is_bull else "Short Call (+1SD)"
                lines.append(f"  └ S50 Options (~{s50_est:.0f}): {opt_side} Strike {strike:.0f} (Vol {m['yz_vol']*100:.1f}%)")
        except Exception:
            continue

    lines.append("\n2. หุ้น SET100 & SSF (สัญญาณใหม่วันนี้):")
    stock_hits = []
    for ticker in SET100_TICKERS:
        try:
            df = raw_data[ticker].dropna()
            if len(df) < 210:
                continue
            m = calc_cdc_metrics(df)
            sl_dist = m["atr"] * 3.0
            vol_scale = np.clip(0.25 / m["yz_vol"], 0.40, 1.25)
            shares = int(np.floor(((account_size * 0.01 * vol_scale) / sl_dist) / 100.0) * 100)
            name = ticker.replace(".BK", "")

            if m["new_buy"] and (m["close"] > m["ema200"]) and (m["adx"] >= 18.0):
                stock_hits.append(
                    f"🟢 {name} (BUY) @ {m['close']:.2f} | SL {m['close']-sl_dist:.2f} | TP {m['close']+sl_dist*3:.2f} | {shares:,} หุ้น"
                )
            elif m["new_sell"] and (m["close"] < m["ema200"]) and (m["adx"] >= 18.0):
                stock_hits.append(
                    f"🔴 {name} (SELL/SSF) @ {m['close']:.2f} | SL {m['close']+sl_dist:.2f} | TP {m['close']-sl_dist*3:.2f} | {shares:,} หุ้น"
                )
        except Exception:
            continue

    if not stock_hits:
        lines.append("⚪ วันนี้ไม่มีหุ้นตัวใดเกิดสัญญาณกลับตัวใหม่")
    else:
        lines.extend(stock_hits)

    send_line_push("\n".join(lines))

if __name__ == "__main__":
    run_line_report(account_size=350000.0)
