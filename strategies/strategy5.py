

from __future__ import annotations

from pathlib import Path
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore", category=FutureWarning)



DATA_DIR = Path(".")

FILES = {
    "1month": "XAU_1Month_data.csv",
    "1w": "XAU_1w_data.csv",
    "1d": "XAU_1d_data.csv",
    "4h": "XAU_4h_data.csv",
    "1h": "XAU_1h_data.csv",
    "30m": "XAU_30m_data.csv",
    "15m": "XAU_15m_data.csv",
    "5m": "XAU_5m_data.csv",
    "1m": "XAU_1m_data.csv",
}

INITIAL_CAPITAL = 10_000.0

BASKET_RISK = 0.0070                 
MAX_BASKET_RISK = 0.0080              
MAX_LAYERS = 2
LAYER_WEIGHTS = np.array([0.70, 0.30], dtype=float)

ADD_INTERVAL_ATR = 0.85
STOP_BUFFER_ATR = 1.15
REWARD_RISK = 2.25
ADD_ATR_TIMEFRAME = "1h"

ENTRY_SCORE_MIN = 0.40
ADD_SCORE_MIN = 0.45
MIN_MACRO_ALIGNMENT = 2
ADX_MIN = 14.0
ADX_MAX = 50.0
MIN_ATR_RATIO = 0.55
MAX_ATR_RATIO = 3.00

MAX_GROSS_LEVERAGE = 2.5
MAX_UNITS_PER_POSITION = 1_000.0
MAX_TRADES_PER_DAY = 5
MAX_DAILY_LOSS_PCT = 0.0150     
MAX_CONSECUTIVE_LOSING_BASKETS = 4
COOLDOWN_MINUTES = 45
MAX_HOLDING_HOURS = 120
BREAK_EVEN_AT_R = 1.20
TRAIL_START_AT_R = 2.00
TRAIL_ATR_MULTIPLE = 2.75
EXIT_ON_TREND_REVERSAL = True

SPREAD_USD_PER_OZ = 0.30
SLIPPAGE_USD_PER_OZ_PER_SIDE = 0.05
COMMISSION_USD_PER_LOT_PER_SIDE = 0.00

OZ_PER_LOT = 100.0

USE_SESSION_FILTER = False
SESSION_START = "07:00"
SESSION_END = "20:00"

TIMESTAMPS_ARE_BAR_OPEN = True

TIMEFRAME_DELTAS = {
    "1w": pd.Timedelta(days=7),
    "1d": pd.Timedelta(days=1),
    "4h": pd.Timedelta(hours=4),
    "1h": pd.Timedelta(hours=1),
    "30m": pd.Timedelta(minutes=30),
    "15m": pd.Timedelta(minutes=15),
    "5m": pd.Timedelta(minutes=5),
    "1m": pd.Timedelta(minutes=1),
}

OUTPUT_TRADE_LOG = "xau_v5_trade_log.csv"
OUTPUT_YEARLY = "xau_v5_yearly_returns.csv"
OUTPUT_MONTHLY = "xau_v5_monthly_returns.csv"
OUTPUT_METRICS = "xau_v5_summary_metrics.csv"
OUTPUT_CHART = "xau_mtf_backtest_V5.png"




def load_csv(filename: str) -> pd.DataFrame:
    """Load a broker OHLC CSV with flexible column names and validate candles."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path.resolve()}\n"
            "Put all nine raw OHLC files in DATA_DIR or change FILES/DATA_DIR."
        )

    raw = pd.read_csv(path, sep=None, engine="python")
    raw.columns = [str(c).strip() for c in raw.columns]
    column_map = {c.lower(): c for c in raw.columns}

    date_column = next(
        (column_map[k] for k in ("date", "datetime", "time", "timestamp") if k in column_map),
        None,
    )
    if date_column is None:
        raise ValueError(f"{filename}: missing Date/Datetime/Time/Timestamp column")

    required = ("open", "high", "low", "close")
    missing = [c.upper() for c in required if c not in column_map]
    if missing:
        raise ValueError(f"{filename}: missing OHLC columns: {', '.join(missing)}")

    d = raw[[date_column] + [column_map[c] for c in required]].copy()
    d.columns = ["Date", "Open", "High", "Low", "Close"]

    dates = pd.to_datetime(d["Date"], format="%Y.%m.%d %H:%M", errors="coerce")
    bad = dates.isna()
    if bad.any():
        dates.loc[bad] = pd.to_datetime(d.loc[bad, "Date"], errors="coerce")
    d["Date"] = dates

    for col in ("Open", "High", "Low", "Close"):
        d[col] = pd.to_numeric(d[col], errors="coerce")

    d = d.dropna().set_index("Date").sort_index()
    d = d[~d.index.duplicated(keep="last")]

    valid = (
        (d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (d["High"] >= d[["Open", "Low", "Close"]].max(axis=1))
        & (d["Low"] <= d[["Open", "High", "Close"]].min(axis=1))
    )
    d = d.loc[valid]

    if d.empty:
        raise ValueError(f"{filename}: no valid OHLC bars remain")
    if not d.index.is_monotonic_increasing:
        raise ValueError(f"{filename}: timestamps are not sorted")

    return d.astype(float)


def load_all_data() -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    print("\n========== V5 DATA LOADING ==========")
    for tf, filename in FILES.items():
        data[tf] = load_csv(filename)
        print(
            f"{tf:>7} | {len(data[tf]):>11,} bars | "
            f"{data[tf].index[0]} -> {data[tf].index[-1]}"
        )
    return data


def completion_times(index: pd.DatetimeIndex, timeframe: str) -> pd.DatetimeIndex:
    """Timestamp at which each candle has fully completed and is observable."""
    if not TIMESTAMPS_ARE_BAR_OPEN:
        return index
    if timeframe == "1month":
        return index + pd.DateOffset(months=1)
    return index + TIMEFRAME_DELTAS[timeframe]




def calculate_indicators(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Calculate causal EMA, ATR, RSI, MACD, Fibonacci and S/R features."""
    d = df.copy()

    if timeframe == "1month":
        fast, slow = 12, 36
    elif timeframe == "1w":
        fast, slow = 20, 50
    elif timeframe in ("1d", "4h", "1h"):
        fast, slow = 50, 200
    else:
        fast, slow = 20, 50

    d["ema_fast"] = d["Close"].ewm(span=fast, adjust=False, min_periods=fast).mean()
    d["ema_slow"] = d["Close"].ewm(span=slow, adjust=False, min_periods=slow).mean()
    d["trend"] = np.select(
        [d["ema_fast"] > d["ema_slow"], d["ema_fast"] < d["ema_slow"]],
        [1, -1],
        default=0,
    ).astype(int)

    prev_close = d["Close"].shift(1)
    true_range = pd.concat(
        [
            d["High"] - d["Low"],
            (d["High"] - prev_close).abs(),
            (d["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d["atr"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    up_move = d["High"].diff()
    down_move = -d["Low"].diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=d.index)
    atr_safe = d["atr"].replace(0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    minus_di = 100.0 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    atr_median = d["atr"].rolling(100, min_periods=30).median()
    d["atr_ratio"] = d["atr"] / atr_median.replace(0, np.nan)

    delta = d["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    d.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100.0
    d["rsi"] = d["rsi"].fillna(50.0)

    ema12 = d["Close"].ewm(span=12, adjust=False).mean()
    ema26 = d["Close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    d["macd_hist"] = macd - macd_signal

    leg_high = d["High"].rolling(60, min_periods=20).max().shift(1)
    leg_low = d["Low"].rolling(60, min_periods=20).min().shift(1)
    swing_range = (leg_high - leg_low).replace(0, np.nan)
    fib_382 = leg_high - 0.382 * swing_range
    fib_618 = leg_high - 0.618 * swing_range
    d["fib_long"] = (d["Close"] >= fib_618) & (d["Close"] <= fib_382)

    d["resistance"] = d["High"].rolling(50, min_periods=20).max().shift(1)
    d["support"] = d["Low"].rolling(50, min_periods=20).min().shift(1)
    sr_range = (d["resistance"] - d["support"]).replace(0, np.nan)
    d["near_support"] = (
        (d["Close"] > d["support"])
        & (d["Close"] < d["support"] + 0.5 * sr_range)
    )

    bullish = pd.DataFrame(
        {
            "trend": d["trend"] == 1,
            "rsi": d["rsi"].between(35, 60) & (d["rsi"] > d["rsi"].shift(1)),
            "macd": d["macd_hist"] > d["macd_hist"].shift(1),
            "candle": (d["Close"] > d["Open"]) & (d["Close"] > d["Close"].shift(1)),
            "fib": d["fib_long"],
            "support": d["near_support"],
        },
        index=d.index,
    )
    d["long_score"] = bullish.astype(float).mean(axis=1)

    d["ready"] = d["ema_slow"].notna() & d["atr"].notna() & d["adx"].notna()
    return d




def build_multi_timeframe_dataframe(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    features = {tf: calculate_indicators(frame, tf) for tf, frame in data.items()}

    base = features["1m"].copy()
    base.index.name = "bar_time"
    base = base.rename(
        columns={
            "trend": "1m_trend",
            "long_score": "1m_long_score",
            "atr": "1m_atr",
            "rsi": "1m_rsi",
            "macd_hist": "1m_macd_hist",
            "adx": "1m_adx",
            "atr_ratio": "1m_atr_ratio",
            "ready": "1m_ready",
            "ema_fast": "1m_ema_fast",
            "ema_slow": "1m_ema_slow",
        }
    )
    base["decision_time"] = completion_times(base.index, "1m")
    base = base.reset_index().sort_values("decision_time")

    higher_timeframes = ["1month", "1w", "1d", "4h", "1h", "30m", "15m", "5m"]
    for tf in higher_timeframes:
        h = features[tf][
            ["trend", "long_score", "atr", "rsi", "macd_hist", "adx", "atr_ratio", "ready", "ema_fast", "ema_slow"]
        ].copy()
        h["available_at"] = completion_times(h.index, tf)
        h = h.reset_index(drop=True).rename(
            columns={
                "trend": f"{tf}_trend",
                "long_score": f"{tf}_long_score",
                "atr": f"{tf}_atr",
                "rsi": f"{tf}_rsi",
                "macd_hist": f"{tf}_macd_hist",
                "adx": f"{tf}_adx",
                "atr_ratio": f"{tf}_atr_ratio",
                "ready": f"{tf}_ready",
                "ema_fast": f"{tf}_ema_fast",
                "ema_slow": f"{tf}_ema_slow",
            }
        )
        h = h.sort_values("available_at")
        base = pd.merge_asof(
            base.sort_values("decision_time"),
            h,
            left_on="decision_time",
            right_on="available_at",
            direction="backward",
            allow_exact_matches=True,
        )
        base = base.drop(columns=["available_at"])

    base = base.set_index("bar_time").sort_index()
    if base.index.has_duplicates:
        raise ValueError("1-minute execution dataframe contains duplicate timestamps")
    return base




def generate_signals(d: pd.DataFrame) -> pd.DataFrame:
    """Growth-oriented long-only trend/pullback signals with causal MTF data."""
    d = d.copy()
    timeframes = ["1month", "1w", "1d", "4h", "1h", "30m", "15m", "5m", "1m"]
    for tf in timeframes:
        d[f"{tf}_trend"] = d[f"{tf}_trend"].fillna(0).astype(int)
        d[f"{tf}_long_score"] = d[f"{tf}_long_score"].fillna(0.0)
        d[f"{tf}_ready"] = d[f"{tf}_ready"].fillna(False).astype(bool)

    d["all_ready"] = np.logical_and.reduce(
        [d[f"{tf}_ready"].to_numpy(dtype=bool) for tf in timeframes]
    )
    d["macro_bull"] = sum(
        (d[f"{tf}_trend"] == 1).astype(int) for tf in ["1month", "1w", "1d"]
    )

    context_ok = (d["1d_trend"] >= 0) & (d["4h_trend"] == 1) & (d["1h_trend"] >= 0)
    setup_score = (d["30m_long_score"] + d["15m_long_score"]) / 2.0
    setup_ok = (
        (d["30m_trend"] >= 0) & (d["15m_trend"] >= 0)
        & ((d["30m_trend"] == 1) | (d["15m_trend"] == 1))
        & (setup_score >= ENTRY_SCORE_MIN)
    )
    regime_ok = (
        d["1h_adx"].between(ADX_MIN, ADX_MAX)
        & d["1h_atr_ratio"].between(MIN_ATR_RATIO, MAX_ATR_RATIO)
    )

    trigger = (
        (d["5m_trend"] == 1)
        & (d["1m_trend"] >= 0)
        & d["1m_rsi"].between(42, 70)
        & (d["Close"] > d["1m_ema_fast"])
        & (d["Close"] > d["Open"])
        & (d["1m_macd_hist"] > d["1m_macd_hist"].shift(1))
        & ((d["Close"] > d["High"].shift(1)) | (d["Close"].shift(1) <= d["1m_ema_fast"].shift(1)))
    ).fillna(False)

    d["long_signal"] = (
        d["all_ready"]
        & (d["macro_bull"] >= MIN_MACRO_ALIGNMENT)
        & context_ok & setup_ok & regime_ok & trigger
    ).fillna(False)

    d["long_add_confirm"] = (
        d["all_ready"]
        & (d["4h_trend"] == 1) & (d["1h_trend"] >= 0)
        & (d["30m_trend"] >= 0) & (d["15m_trend"] >= 0)
        & (d["5m_trend"] == 1)
        & d["1h_adx"].between(ADX_MIN, ADX_MAX)
        & (d["15m_long_score"] >= ADD_SCORE_MIN)
        & d["1m_rsi"].between(40, 68)
        & (d["Close"] > d["Open"])
        & (d["Close"] > d["1m_ema_fast"])
        & (d["1m_macd_hist"] > d["1m_macd_hist"].shift(1))
    ).fillna(False)

    d["long_exit_signal"] = (
        (d["4h_trend"] <= 0) & (d["1h_trend"] < 0)
    ) if EXIT_ON_TREND_REVERSAL else False
    d["setup_quality"] = (
        0.5 * d["macro_bull"] / 3.0
        + 0.25 * ((d["30m_long_score"] + d["15m_long_score"]) / 2.0)
        + 0.25 * ((d["1h_adx"].clip(ADX_MIN, 35.0) - ADX_MIN) / max(1.0, 35.0 - ADX_MIN))
    ).clip(0.0, 1.0)
    return d




def cost_per_side_per_oz() -> float:
    commission_per_oz = COMMISSION_USD_PER_LOT_PER_SIDE / OZ_PER_LOT
    return SPREAD_USD_PER_OZ / 2.0 + SLIPPAGE_USD_PER_OZ_PER_SIDE + commission_per_oz


def round_trip_cost_per_oz() -> float:
    return 2.0 * cost_per_side_per_oz()


def update_basket_target(basket: dict) -> None:
    total_units = sum(p["units"] for p in basket["positions"])
    if total_units <= 0:
        raise ValueError("Cannot update target for a basket with no units")

    basket["total_units"] = total_units
    basket["avg_entry"] = sum(p["entry"] * p["units"] for p in basket["positions"]) / total_units
    distance = basket["avg_entry"] - basket["stop"]
    if distance <= 0:
        raise ValueError("Long basket stop must be below average entry")
    basket["target"] = basket["avg_entry"] + REWARD_RISK * distance


def add_position(
    basket: dict,
    price: float,
    timestamp: pd.Timestamp,
    layer_index: int,
) -> bool:
    """Add a layer only if risk and gross-notional limits permit it."""
    if layer_index >= MAX_LAYERS:
        return False
    if not np.isfinite(price) or price <= basket["stop"]:
        return False

    stop_distance = price - basket["stop"]
    if stop_distance <= 0:
        return False

    layer_risk_cash = basket["risk_cash"] * float(LAYER_WEIGHTS[layer_index])
    risk_per_oz = stop_distance + round_trip_cost_per_oz()
    if risk_per_oz <= 0 or not np.isfinite(risk_per_oz):
        return False

    units_by_risk = layer_risk_cash / risk_per_oz
    units_by_hard_cap = MAX_UNITS_PER_POSITION

    gross_notional_used = sum(p["entry"] * p["units"] for p in basket["positions"])
    max_gross_notional = basket["start_equity"] * MAX_GROSS_LEVERAGE
    remaining_notional = max(0.0, max_gross_notional - gross_notional_used)
    units_by_leverage = remaining_notional / price if price > 0 else 0.0

    units = min(units_by_risk, units_by_hard_cap, units_by_leverage)
    if not np.isfinite(units) or units <= 0:
        return False

    entry_cost = units * cost_per_side_per_oz()
    basket["positions"].append(
        {
            "entry": float(price),
            "units": float(units),
            "entry_time": timestamp,
            "layer": layer_index + 1,
            "risk_allocation": float(layer_risk_cash),
            "entry_cost": float(entry_cost),
        }
    )
    basket["entry_cost"] += entry_cost
    update_basket_target(basket)
    return True


def create_basket(
    price: float,
    atr: float,
    timestamp: pd.Timestamp,
    bar_index: int,
    equity: float,
    risk_multiplier: float = 1.0,
) -> Optional[dict]:
    if not np.isfinite(atr) or atr <= 0 or not np.isfinite(price) or price <= 0:
        return None

    stop_distance = (
        (MAX_LAYERS - 1) * ADD_INTERVAL_ATR + STOP_BUFFER_ATR
    ) * atr
    if stop_distance <= 0:
        return None

    basket = {
        "direction": 1,
        "start_time": timestamp,
        "start_index": bar_index,
        "start_equity": float(equity),
        "first_entry": float(price),
        "initial_atr": float(atr),
        "stop": float(price - stop_distance),
        "initial_stop_distance": float(stop_distance),
        "target": None,
        "risk_cash": float(equity * min(MAX_BASKET_RISK, BASKET_RISK * risk_multiplier)),
        "entry_cost": 0.0,
        "positions": [],
    }

    if not add_position(basket, price, timestamp, 0):
        return None
    return basket




def check_gap_exit(basket: dict, open_price: float) -> Optional[Tuple[float, str]]:
    """Use the actual next-bar open if price has gapped beyond a stop/target."""
    if open_price <= basket["stop"]:
        return float(open_price), "STOP_GAP"
    if open_price >= basket["target"]:
        return float(open_price), "TARGET_GAP"
    return None


def check_intrabar_exit(basket: dict, high: float, low: float) -> Optional[Tuple[float, str]]:
    stop_hit = low <= basket["stop"]
    target_hit = high >= basket["target"]

    if stop_hit:
        return float(basket["stop"]), "STOP"
    if target_hit:
        return float(basket["target"]), "TARGET"
    return None


def close_basket(
    basket: dict,
    exit_price: float,
    timestamp: pd.Timestamp,
    exit_reason: str,
    balance: float,
    trades: list,
    bar_index: int,
) -> Tuple[float, float]:
    gross_pnl = sum(
        (exit_price - p["entry"]) * p["units"]
        for p in basket["positions"]
    )
    exit_cost = sum(p["units"] * cost_per_side_per_oz() for p in basket["positions"])
    total_cost = basket["entry_cost"] + exit_cost
    net_pnl = gross_pnl - total_cost
    new_balance = balance + net_pnl

    total_units = basket["total_units"]
    avg_entry = basket["avg_entry"]
    planned_risk = basket["risk_cash"]

    trades.append(
        {
            "entry_time": basket["start_time"],
            "exit_time": timestamp,
            "direction": "LONG",
            "layers": len(basket["positions"]),
            "first_entry": basket["first_entry"],
            "average_entry": avg_entry,
            "exit_price": exit_price,
            "stop_loss": basket["stop"],
            "take_profit": basket["target"],
            "units": total_units,
            "lots_approx": total_units / OZ_PER_LOT,
            "gross_pnl": gross_pnl,
            "costs": total_cost,
            "net_pnl": net_pnl,
            "planned_basket_risk": planned_risk,
            "net_R_multiple": net_pnl / planned_risk if planned_risk > 0 else np.nan,
            "return_on_start_equity_pct": (
                100.0 * net_pnl / basket["start_equity"]
                if basket["start_equity"] > 0 else np.nan
            ),
            "bars_held": int(bar_index - basket["start_index"]),
            "holding_hours": (timestamp - basket["start_time"]).total_seconds() / 3600.0,
            "exit_reason": exit_reason,
        }
    )
    return new_balance, net_pnl




def run_backtest(d: pd.DataFrame) -> Tuple[pd.Series, pd.DataFrame]:
    if MAX_LAYERS != len(LAYER_WEIGHTS) or not np.isclose(LAYER_WEIGHTS.sum(), 1.0):
        raise ValueError("MAX_LAYERS and LAYER_WEIGHTS are inconsistent")
    if not 0 < BASKET_RISK < 0.05:
        raise ValueError("BASKET_RISK must be > 0 and < 5%")
    if len(d) < 2:
        raise ValueError("Not enough usable 1-minute bars")

    balance = float(INITIAL_CAPITAL)
    basket: Optional[dict] = None
    trades = []
    equity = np.full(len(d), np.nan, dtype=float)

    def arr(col: str) -> np.ndarray:
        if col not in d.columns:
            raise KeyError(f"Backtest column missing: {col}")
        return d[col].to_numpy()

    open_a, high_a, low_a, close_a = (arr(x) for x in ("Open", "High", "Low", "Close"))
    atr_a = arr(f"{ADD_ATR_TIMEFRAME}_atr")
    long_signal_a = arr("long_signal")
    add_confirm_a = arr("long_add_confirm")
    exit_signal_a = arr("long_exit_signal")
    quality_a = arr("setup_quality")
    times = d.index

    equity[0] = balance
    peak_equity = balance
    current_day = None
    day_start_equity = balance
    entries_today = 0
    consecutive_losing_baskets = 0
    loss_streak_pause_until: Optional[pd.Timestamp] = None
    last_exit_time: Optional[pd.Timestamp] = None

    def mark_to_market(close_price: float) -> float:
        if basket is None:
            return balance
        gross = sum((close_price - p["entry"]) * p["units"] for p in basket["positions"])
        estimated_exit = sum(p["units"] * cost_per_side_per_oz() for p in basket["positions"])
        return balance + gross - basket["entry_cost"] - estimated_exit

    def finish_basket(price: float, ts: pd.Timestamp, reason: str, idx: int):
        nonlocal balance, basket, last_exit_time, consecutive_losing_baskets, loss_streak_pause_until, peak_equity
        balance, pnl = close_basket(basket, price, ts, reason, balance, trades, idx)
        peak_equity = max(peak_equity, balance)
        consecutive_losing_baskets = consecutive_losing_baskets + 1 if pnl <= 0 else 0
        if consecutive_losing_baskets >= MAX_CONSECUTIVE_LOSING_BASKETS:
            loss_streak_pause_until = ts + pd.Timedelta(hours=24)
            consecutive_losing_baskets = 0
        last_exit_time = ts
        basket = None
        return pnl

    print("\\n========== V5 BACKTEST ==========")
    print(f"Long-only | conditional layers: {MAX_LAYERS} | basket risk: {BASKET_RISK:.2%}")

    for i in range(1, len(d)):
        if i % 1_000_000 == 0:
            print(f"Processed {i:,} / {len(d):,} bars")

        ts = times[i]
        day_key = ts.date()
        if current_day != day_key:
            current_day = day_key
            day_start_equity = float(equity[i - 1]) if np.isfinite(equity[i - 1]) else balance
            entries_today = 0

        o, h, l, c = map(float, (open_a[i], high_a[i], low_a[i], close_a[i]))
        prev_entry = bool(long_signal_a[i - 1])
        prev_add = bool(add_confirm_a[i - 1])
        prev_exit = bool(exit_signal_a[i - 1])
        prev_atr = float(atr_a[i - 1]) if np.isfinite(atr_a[i - 1]) else np.nan
        prev_low = float(low_a[i - 1])
        prev_close = float(close_a[i - 1])
        prev_quality = float(quality_a[i - 1]) if np.isfinite(quality_a[i - 1]) else 0.5
        closed_this_bar = False

        current_mtm = mark_to_market(o)
        daily_loss_hit = current_mtm <= day_start_equity * (1.0 - MAX_DAILY_LOSS_PCT)

        if basket is not None:
            gap = check_gap_exit(basket, o)
            if gap is not None:
                px, why = gap
                finish_basket(px, ts, why, i)
                closed_this_bar = True
            elif prev_exit:
                finish_basket(o, ts, "TREND_REVERSAL", i)
                closed_this_bar = True
            elif (ts - basket["start_time"]) >= pd.Timedelta(hours=MAX_HOLDING_HOURS):
                finish_basket(o, ts, "TIME_STOP", i)
                closed_this_bar = True
            else:
                if (not daily_loss_hit and len(basket["positions"]) < MAX_LAYERS
                        and prev_add and basket["stop"] < basket["first_entry"]):
                    layer_idx = len(basket["positions"])
                    add_level = basket["first_entry"] - ADD_INTERVAL_ATR * basket["initial_atr"] * layer_idx
                    if prev_low <= add_level and prev_close > add_level and o > basket["stop"]:
                        add_position(basket, o, ts, layer_idx)

                hit = check_intrabar_exit(basket, h, l)
                if hit is not None:
                    px, why = hit
                    finish_basket(px, ts, why, i)
                    closed_this_bar = True
                else:
                    initial_risk_distance = basket["initial_stop_distance"]
                    favorable = c - basket["first_entry"]
                    if favorable >= BREAK_EVEN_AT_R * initial_risk_distance:
                        basket["stop"] = max(basket["stop"], basket["first_entry"])
                    if favorable >= TRAIL_START_AT_R * initial_risk_distance and np.isfinite(prev_atr) and prev_atr > 0:
                        candidate = c - TRAIL_ATR_MULTIPLE * prev_atr
                        basket["stop"] = max(basket["stop"], candidate)
                    if basket["stop"] >= basket["target"]:
                        basket["target"] = basket["stop"] + max(0.25 * prev_atr, 0.05 * basket["initial_atr"])

        if basket is None and not closed_this_bar:
            mtm_now = mark_to_market(c)
            daily_loss_hit = mtm_now <= day_start_equity * (1.0 - MAX_DAILY_LOSS_PCT)
            streak_hit = (
                loss_streak_pause_until is not None and ts < loss_streak_pause_until
            )
            trade_cap_hit = entries_today >= MAX_TRADES_PER_DAY
            cooldown_ok = (
                last_exit_time is None
                or ts - last_exit_time >= pd.Timedelta(minutes=COOLDOWN_MINUTES)
            )

            session_ok = True
            if USE_SESSION_FILTER:
                clock = ts.strftime("%H:%M")
                session_ok = (
                    SESSION_START <= clock <= SESSION_END
                    if SESSION_START <= SESSION_END
                    else (clock >= SESSION_START or clock <= SESSION_END)
                )

            if prev_entry and not daily_loss_hit and not streak_hit and not trade_cap_hit and cooldown_ok and session_ok:
                quality_multiplier = 0.85 + 0.30 * float(np.clip(prev_quality, 0.0, 1.0))
                drawdown_from_peak = (peak_equity - mtm_now) / peak_equity if peak_equity > 0 else 0.0
                dd_multiplier = 1.0 if drawdown_from_peak < 0.05 else (0.70 if drawdown_from_peak < 0.08 else 0.50)
                risk_multiplier = min(1.15, quality_multiplier) * dd_multiplier
                basket = create_basket(o, prev_atr, ts, i, max(0.0, mtm_now), risk_multiplier)
                if basket is not None:
                    entries_today += 1
                    hit = check_intrabar_exit(basket, h, l)
                    if hit is not None:
                        px, why = hit
                        finish_basket(px, ts, why, i)

        equity[i] = mark_to_market(c)

    if basket is not None:
        finish_basket(float(close_a[-1]), times[-1], "END_OF_DATA", len(d) - 1)
        equity[-1] = balance

    eq = pd.Series(equity, index=d.index, name="equity")
    eq = eq.replace([np.inf, -np.inf], np.nan).ffill().fillna(INITIAL_CAPITAL)
    return eq, pd.DataFrame(trades)




def calculate_metrics(eq: pd.Series, trades: pd.DataFrame) -> dict:
    daily = eq.resample("1D").last().dropna()
    daily_returns = daily.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    elapsed_years = (
        (eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 24 * 3600)
        if len(eq) > 1 else 0.0
    )
    final_equity = float(eq.iloc[-1])
    total_return = final_equity / INITIAL_CAPITAL - 1.0

    if elapsed_years > 0 and final_equity > 0:
        cagr = (final_equity / INITIAL_CAPITAL) ** (1.0 / elapsed_years) - 1.0
    else:
        cagr = -1.0 if final_equity <= 0 else 0.0

    sharpe = 0.0
    sortino = 0.0
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(252))
    downside = daily_returns[daily_returns < 0]
    if len(downside) > 1 and downside.std() > 0:
        sortino = float(daily_returns.mean() / downside.std() * np.sqrt(252))

    drawdown = eq / eq.cummax() - 1.0
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0

    if len(trades):
        wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"]
        losses = trades.loc[trades["net_pnl"] <= 0, "net_pnl"]
        win_rate = len(wins) / len(trades)
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        average_trade = float(trades["net_pnl"].mean())
        average_win = float(wins.mean()) if len(wins) else 0.0
        average_loss = float(losses.mean()) if len(losses) else 0.0
        average_r = float(trades["net_R_multiple"].mean())
        avg_holding_hours = float(trades["holding_hours"].mean())
        max_holding_hours = float(trades["holding_hours"].max())
        exit_reasons = trades["exit_reason"].value_counts().to_dict()
    else:
        win_rate = 0.0
        profit_factor = 0.0
        average_trade = average_win = average_loss = average_r = 0.0
        avg_holding_hours = max_holding_hours = 0.0
        exit_reasons = {}

    if len(trades):
        ordered = trades.sort_values("net_pnl", ascending=False)
        total_profit = float(trades.loc[trades["net_pnl"] > 0, "net_pnl"].sum())
        top1 = float(ordered.head(1)["net_pnl"].clip(lower=0).sum())
        top5 = float(ordered.head(5)["net_pnl"].clip(lower=0).sum())
        top10 = float(ordered.head(10)["net_pnl"].clip(lower=0).sum())
        top1_profit_share_pct = 100.0 * top1 / total_profit if total_profit > 0 else 0.0
        top5_profit_share_pct = 100.0 * top5 / total_profit if total_profit > 0 else 0.0
        top10_profit_share_pct = 100.0 * top10 / total_profit if total_profit > 0 else 0.0
        loss_flags = (trades["net_pnl"].to_numpy() <= 0)
        run = max_run = 0
        for flag in loss_flags:
            run = run + 1 if flag else 0
            max_run = max(max_run, run)
        max_consecutive_losses = int(max_run)
        profitable_months_pct = float((calculate_period_returns(eq, "month")["Return %"] > 0).mean() * 100.0)
    else:
        top1_profit_share_pct = top5_profit_share_pct = top10_profit_share_pct = 0.0
        max_consecutive_losses = 0
        profitable_months_pct = 0.0

    yearly_returns_for_metrics = calculate_period_returns(eq, "year")
    if len(yearly_returns_for_metrics):
        first_ts, last_ts = eq.index[0], eq.index[-1]
        complete_mask = []
        for period in yearly_returns_for_metrics["Period"].astype(int):
            starts_early = (first_ts.year < period) or (first_ts.year == period and first_ts.month == 1 and first_ts.day <= 5)
            ends_late = (last_ts.year > period) or (last_ts.year == period and last_ts.month == 12 and last_ts.day >= 26)
            complete_mask.append(starts_early and ends_late)
        complete_years = yearly_returns_for_metrics.loc[complete_mask]
        annual_min_return = float(complete_years["Return %"].min()) if len(complete_years) else float("nan")
        annual_years_at_20 = int((complete_years["Return %"] >= 20.0).sum()) if len(complete_years) else 0
        annual_years_tested = int(len(complete_years))
    else:
        annual_min_return = float("nan")
        annual_years_at_20 = annual_years_tested = 0

    monthly = eq.groupby(eq.index.to_period("M")).last()
    monthly_returns = monthly.pct_change().dropna()
    average_monthly = float(monthly_returns.mean() * 100.0) if len(monthly_returns) else 0.0

    return {
        "Strategy Version": "V5 Growth-Oriented Conditional-Layer Long-Only MTF",
        "Base Basket Risk %": BASKET_RISK * 100.0,
        "Maximum Basket Risk %": MAX_BASKET_RISK * 100.0,
        "Maximum Layers": MAX_LAYERS,
        "Initial Capital": INITIAL_CAPITAL,
        "Final Equity": final_equity,
        "Net Profit": final_equity - INITIAL_CAPITAL,
        "Total Return %": total_return * 100.0,
        "CAGR %": cagr * 100.0,
        "Minimum Completed Calendar-Year Return %": annual_min_return,
        "Completed Years >= 20%": annual_years_at_20,
        "Completed Calendar Years Tested": annual_years_tested,
        "Average Monthly Return %": average_monthly,
        "Daily Sharpe": sharpe,
        "Daily Sortino": sortino,
        "Maximum Drawdown %": max_dd * 100.0,
        "Completed Baskets": int(len(trades)),
        "Win Rate %": win_rate * 100.0,
        "Profit Factor": profit_factor,
        "Average Trade P/L": average_trade,
        "Average Winner P/L": average_win,
        "Average Loser P/L": average_loss,
        "Average Net R": average_r,
        "Average Holding Hours": avg_holding_hours,
        "Maximum Holding Hours": max_holding_hours,
        "Profitable Months %": profitable_months_pct,
        "Top 1 Winner Share of Gross Profits %": top1_profit_share_pct,
        "Top 5 Winners Share of Gross Profits %": top5_profit_share_pct,
        "Top 10 Winners Share of Gross Profits %": top10_profit_share_pct,
        "Maximum Consecutive Losing Baskets": max_consecutive_losses,
        "Exit Reasons": str(exit_reasons),
    }


def calculate_period_returns(eq: pd.Series, period: str) -> pd.DataFrame:
    if period == "year":
        grouped = eq.groupby(eq.index.year).last()
    elif period == "month":
        grouped = eq.groupby(eq.index.to_period("M")).last()
    else:
        raise ValueError("period must be 'year' or 'month'")

    rows = []
    previous_equity = INITIAL_CAPITAL
    for key, ending_equity in grouped.items():
        ending_equity = float(ending_equity)
        profit = ending_equity - previous_equity
        pct = (profit / previous_equity * 100.0) if previous_equity else 0.0
        rows.append(
            {
                "Period": str(key),
                "Starting Equity": previous_equity,
                "Ending Equity": ending_equity,
                "Profit/Loss": profit,
                "Return %": pct,
            }
        )
        previous_equity = ending_equity
    return pd.DataFrame(rows)




def save_results(eq: pd.Series, trades: pd.DataFrame) -> None:
    metrics = calculate_metrics(eq, trades)
    yearly = calculate_period_returns(eq, "year")
    monthly = calculate_period_returns(eq, "month")
    drawdown = (eq / eq.cummax() - 1.0) * 100.0

    print("\n========== V5 OVERALL RESULTS ==========")
    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            display = "inf" if np.isinf(value) else f"{value:,.3f}"
        else:
            display = str(value)
        print(f"{key:30s}: {display}")

    print("\n========== YEARLY RETURNS ==========")
    if len(yearly):
        print(
            yearly.to_string(
                index=False,
                formatters={
                    "Starting Equity": "{:,.2f}".format,
                    "Ending Equity": "{:,.2f}".format,
                    "Profit/Loss": "{:+,.2f}".format,
                    "Return %": "{:+.2f}%".format,
                },
            )
        )

    yearly.to_csv(OUTPUT_YEARLY, index=False)
    monthly.to_csv(OUTPUT_MONTHLY, index=False)
    trades.to_csv(OUTPUT_TRADE_LOG, index=False)
    pd.DataFrame([metrics]).to_csv(OUTPUT_METRICS, index=False)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 16),
        gridspec_kw={"height_ratios": [3.0, 1.2, 1.3, 1.5]},
    )

    axes[0].plot(eq.index, eq.values, label="V5 Growth Long-only MTF", linewidth=1.25)
    axes[0].axhline(INITIAL_CAPITAL, color="gray", linestyle=":", linewidth=1)
    axes[0].set_title("XAU/USD V5 Growth Long-only Multi-Timeframe - Equity Curve", fontweight="bold")
    axes[0].set_ylabel("Equity ($)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].fill_between(eq.index, drawdown.values, 0, alpha=0.25, color="red")
    axes[1].plot(eq.index, drawdown.values, color="red", linewidth=0.8)
    axes[1].set_title("Drawdown (%)")
    axes[1].set_ylabel("DD %")
    axes[1].grid(alpha=0.25)

    if len(yearly):
        yearly_colors = np.where(yearly["Return %"] >= 0, "green", "red")
        axes[2].bar(yearly["Period"], yearly["Return %"], color=yearly_colors, alpha=0.8)
        axes[2].axhline(20.0, color="darkorange", linestyle="--", linewidth=1.2, label="20% research target")
        axes[2].legend()
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("Yearly Returns (%)")
    axes[2].set_ylabel("Return %")
    axes[2].grid(axis="y", alpha=0.25)

    if len(trades):
        trade_colors = np.where(trades["net_pnl"] >= 0, "green", "red")
        axes[3].bar(np.arange(len(trades)), trades["net_pnl"], color=trade_colors, alpha=0.8)
    axes[3].axhline(0, color="black", linewidth=0.8)
    axes[3].set_title(f"Net P/L per Basket - {len(trades)} baskets")
    axes[3].set_xlabel("Basket number")
    axes[3].set_ylabel("P/L ($)")
    axes[3].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUTPUT_CHART, dpi=160, bbox_inches="tight")
    plt.show()

    print("\n========== FILES SAVED ==========")
    for filename in (OUTPUT_CHART, OUTPUT_YEARLY, OUTPUT_MONTHLY, OUTPUT_TRADE_LOG, OUTPUT_METRICS):
        print(filename)




def main() -> None:
    data = load_all_data()

    print("\n========== INDICATOR CALCULATION / MTF MERGE ==========")
    mtf = build_multi_timeframe_dataframe(data)

    print("\n========== LONG-ONLY SIGNAL GENERATION ==========")
    mtf = generate_signals(mtf)

    mtf = mtf.loc[mtf["all_ready"]].copy()
    if mtf.empty:
        raise RuntimeError(
            "No usable 1M bars after warm-up. Check that all nine timeframe files "
            "contain enough history; the monthly 36-EMA requires at least 36 monthly bars."
        )

    print(f"Usable 1-minute bars: {len(mtf):,}")
    print(f"Start: {mtf.index[0]}")
    print(f"End:   {mtf.index[-1]}")
    print(f"Long entry signals: {int(mtf['long_signal'].sum()):,}")
    print(f"Long add confirmations: {int(mtf['long_add_confirm'].sum()):,}")

    eq, trades = run_backtest(mtf)
    save_results(eq, trades)


if __name__ == "__main__":
    main()
