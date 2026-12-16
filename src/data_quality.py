import pandas as pd
import numpy as np
from typing import Tuple

def validate_ohlc(df: pd.DataFrame, min_bars: int = 210, min_price: float = 0.01) -> Tuple[bool, str]:
    if df is None or df.empty:
        return False, "empty_df"

    required_cols = {"Open", "High", "Low", "Close"}
    if not required_cols.issubset(df.columns):
        return False, "missing_cols"

    clean = df[list(required_cols)].dropna().copy()
    if len(clean) < min_bars:
        return False, f"insufficient_bars:{len(clean)}"

    # ตรวจราคาติดลบหรือต่ำกว่าเกณฑ์ขั้นต่ำ
    last_close = float(clean["Close"].iloc[-1])
    if np.isnan(last_close) or last_close < min_price:
        return False, f"low_close:{last_close}"

    # ตรวจว่ามีช่วงที่ High < Low หรือมีค่า <= 0 ผิดปกติในข้อมูลล่าสุดหรือไม่
    recent = clean.tail(30)
    if (recent[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False, "non_positive_price"
    if (recent["High"] < recent["Low"]).any():
        return False, "high_lt_low"

    # ตรวจแท่งล่าสุดว่ามีช่วงราคาเป็นศูนย์ (นิ่งสนิทผิดปกติ) หรือไม่
    if float(recent["High"].iloc[-1]) == float(recent["Low"].iloc[-1]):
        return False, "zero_range_bar"

    return True, "ok"
