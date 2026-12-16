import csv
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple

HISTORY_PATH = "state/signal_history.csv"
POSITIONS_PATH = "state/positions.json"

HISTORY_HEADERS = [
    "date", "ticker", "side", "entry", "sl", "tp",
    "adx", "yz_vol", "shares", "ssf_contracts"
]

def ensure_state_files() -> None:
    os.makedirs("state", exist_ok=True)
    if not os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(HISTORY_HEADERS)
    if not os.path.exists(POSITIONS_PATH):
        with open(POSITIONS_PATH, "w", encoding="utf-8") as f:
            json.dump({"open_positions": [], "closed_positions": []}, f, ensure_ascii=False, indent=2)

def append_signal_history(run_date: str, signals: List[Dict]) -> None:
    ensure_state_files()
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for s in signals:
            writer.writerow([
                run_date,
                s["ticker"],
                s["side"],
                round(float(s["entry"]), 4),
                round(float(s["sl"]), 4),
                round(float(s["tp"]), 4),
                round(float(s["adx"]), 2),
                round(float(s["yz_vol"]), 4),
                int(s["shares"]),
                int(s["ssf_contracts"]),
            ])

def update_positions_and_trailing(
    run_date: str,
    latest_prices: Dict[str, Dict[str, float]],
    atr_stop_mult: float = 3.0
) -> Tuple[List[Dict], List[str]]:
    """
    latest_prices: {ticker: {"close": float, "high": float, "low": float, "atr": float}}
    คืนค่า: (รายการไม้ที่ยังเปิดอยู่หลังอัปเดต, รายการข้อความแจ้งเตือนสถานะพอร์ต)
    """
    ensure_state_files()
    with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
        store = json.load(f)

    open_pos = store.get("open_positions", [])
    closed_pos = store.get("closed_positions", [])
    still_open = []
    alerts: List[str] = []

    for pos in open_pos:
        sym = pos["ticker"]
        if sym not in latest_prices:
            still_open.append(pos)
            continue

        px = latest_prices[sym]
        close_p = float(px["close"])
        high_p = float(px["high"])
        low_p = float(px["low"])
        atr_p = float(px["atr"])

        side = pos["side"]
        entry = float(pos["entry"])
        sl = float(pos["sl"])
        tp = float(pos["tp"])
        init_risk = max(abs(entry - float(pos["init_sl"])), 1e-6)

        if side == "LONG":
            # เช็กหลุด SL หรือถึง TP
            if low_p <= sl:
                pos["exit_date"] = run_date
                pos["exit_price"] = sl
                pos["status"] = "STOPPED"
                closed_pos.append(pos)
                alerts.append(f"🛑 {sym} LONG ปิดสถานะ (ชน SL @ {sl:.2f})")
                continue
            if high_p >= tp:
                pos["exit_date"] = run_date
                pos["exit_price"] = tp
                pos["status"] = "TP_HIT"
                closed_pos.append(pos)
                alerts.append(f"🎯 {sym} LONG ปิดกำไร (ถึง TP @ {tp:.2f})")
                continue

            # เลื่อน SL มาที่ทุนเมื่อกำไรถึง >= 1R และขยับ Trailing ตาม ATR
            current_r = (close_p - entry) / init_risk
            new_sl = sl
            if current_r >= 1.0:
                new_sl = max(new_sl, entry)
            if atr_p > 0:
                trail_sl = close_p - (atr_p * atr_stop_mult)
                if trail_sl > new_sl:
                    new_sl = trail_sl

            if new_sl > sl + 1e-6:
                pos["sl"] = round(new_sl, 4)
                pos["last_update"] = run_date
                alerts.append(f"⏫ {sym} LONG ขยับ Trailing SL -> {pos['sl']:.2f} (R={current_r:.1f})")

            pos["last_close"] = round(close_p, 4)
            still_open.append(pos)

        else:  # SHORT
            if high_p >= sl:
                pos["exit_date"] = run_date
                pos["exit_price"] = sl
                pos["status"] = "STOPPED"
                closed_pos.append(pos)
                alerts.append(f"🛑 {sym} SHORT ปิดสถานะ (ชน SL @ {sl:.2f})")
                continue
            if low_p <= tp:
                pos["exit_date"] = run_date
                pos["exit_price"] = tp
                pos["status"] = "TP_HIT"
                closed_pos.append(pos)
                alerts.append(f"🎯 {sym} SHORT ปิดกำไร (ถึง TP @ {tp:.2f})")
                continue

            current_r = (entry - close_p) / init_risk
            new_sl = sl
            if current_r >= 1.0:
                new_sl = min(new_sl, entry)
            if atr_p > 0:
                trail_sl = close_p + (atr_p * atr_stop_mult)
                if trail_sl < new_sl:
                    new_sl = trail_sl

            if new_sl < sl - 1e-6:
                pos["sl"] = round(new_sl, 4)
                pos["last_update"] = run_date
                alerts.append(f"⏬ {sym} SHORT ขยับ Trailing SL -> {pos['sl']:.2f} (R={current_r:.1f})")

            pos["last_close"] = round(close_p, 4)
            still_open.append(pos)

    store["open_positions"] = still_open
    store["closed_positions"] = closed_pos
    with open(POSITIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)

    return still_open, alerts

def register_new_positions(run_date: str, signals: List[Dict], max_open: int = 8) -> List[str]:
    """เปิดไม้ใหม่ตามสัญญาณที่เข้ามา (จำกัดจำนวนไม้เปิดพร้อมกันเพื่อคุมความเสี่ยงพอร์ต)"""
    ensure_state_files()
    with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
        store = json.load(f)

    open_pos = store.get("open_positions", [])
    existing_tickers = {p["ticker"] for p in open_pos}
    added_msgs: List[str] = []

    for s in signals:
        if len(open_pos) >= max_open:
            break
        if s["ticker"] in existing_tickers:
            continue

        new_p = {
            "ticker": s["ticker"],
            "side": s["side"],
            "entry_date": run_date,
            "entry": round(float(s["entry"]), 4),
            "init_sl": round(float(s["sl"]), 4),
            "sl": round(float(s["sl"]), 4),
            "tp": round(float(s["tp"]), 4),
            "shares": int(s["shares"]),
            "ssf_contracts": int(s["ssf_contracts"]),
            "last_close": round(float(s["entry"]), 4),
        }
        open_pos.append(new_p)
        existing_tickers.add(s["ticker"])
        added_msgs.append(f"📌 เปิดไม้ใหม่ {s['ticker']} {s['side']} @ {s['entry']:.2f} (SL {s['sl']:.2f} / TP {s['tp']:.2f})")

    store["open_positions"] = open_pos
    with open(POSITIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)

    return added_msgs
