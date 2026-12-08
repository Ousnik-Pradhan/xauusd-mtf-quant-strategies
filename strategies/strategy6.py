"""XAU/USD MULTI-TIMEFRAME LONG-ONLY STRATEGY - VERSION 6
=====================================================

V6 is a regime-neutral research revision of the V2/V3/V4/V5 long-only MTF
basket system. It has no date-specific rules, no hard-coded knowledge of the
2020-2026 gold rally, and no use of future candle values in signal generation.
All decisions use completed candles and execute at the next 1M open.

Research controls added in V6
-----------------------------
1. Two distinct causal entry setups: pullback reclaim and short-range breakout.
2. A stronger trend-quality filter without requiring every timeframe to align.
3. Conditional second layer; most basket risk remains in the first entry.
4. A trend-runner mode for exceptionally strong contemporaneous conditions;
   ordinary conditions retain a finite risk/reward target.
5. Mark-to-market peak-equity drawdown throttling and a hard new-entry pause.
6. Correct calendar-year returns with partial years explicitly marked.
7. Separate chronological research diagnostics before/after 2020-01-01.
8. Optional 1.0x / 1.5x / 2.0x transaction-cost stress tests.
9. Profit concentration diagnostics so a few outlier baskets cannot hide
   otherwise weak performance.
10. Unlevered gold buy-and-hold benchmark over the identical usable period.

IMPORTANT RESEARCH LIMITATION
-----------------------------
V6 does not know the future and contains no 2020-2026-specific rule. However,
prior versions were reviewed using results through 2026. Therefore the
post-2020 report is a chronological diagnostic, NOT a genuinely untouched
blind holdout. A truly blind validation requires freezing V6 before viewing
results on a new, unseen sample.

This is a historical research backtester, not a live trading bot or a promise
of profitability. It does not model all broker-specific execution details,
liquidity, spread spikes, financing, margin calls or market closures. Verify
XAU/USD contract sizing and broker costs before interpreting results.
"""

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

BASKET_RISK = 0.0075                 
MAX_BASKET_RISK = 0.0085              
MAX_LAYERS = 2
LAYER_WEIGHTS = np.array([0.80, 0.20], dtype=float)

ADD_INTERVAL_ATR = 0.85
STOP_BUFFER_ATR = 1.15
REWARD_RISK = 2.50
ADD_ATR_TIMEFRAME = "1h"

ENTRY_SCORE_MIN = 0.38
ADD_SCORE_MIN = 0.48
MIN_MACRO_ALIGNMENT = 2
ADX_MIN = 12.0
ADX_MAX = 55.0
MIN_ATR_RATIO = 0.45
MAX_ATR_RATIO = 3.50

MAX_GROSS_LEVERAGE = 2.5
MAX_UNITS_PER_POSITION = 1_000.0
MAX_TRADES_PER_DAY = 5
MAX_DAILY_LOSS_PCT = 0.0150     
MAX_CONSECUTIVE_LOSING_BASKETS = 4
COOLDOWN_MINUTES = 45
MAX_HOLDING_HOURS = 120
BREAK_EVEN_AT_R = 1.25
TRAIL_START_AT_R = 1.75
TRAIL_ATR_MULTIPLE = 2.75
EXIT_ON_TREND_REVERSAL = True

SPREAD_USD_PER_OZ = 0.30
SLIPPAGE_USD_PER_OZ_PER_SIDE = 0.05
COMMISSION_USD_PER_LOT_PER_SIDE = 0.00

OZ_PER_LOT = 100.0

USE_SESSION_FILTER = False
SESSION_START = "07:00"
SESSION_END = "20:00"

RESEARCH_SPLIT_DATE = pd.Timestamp("2020-01-01")
ANNUAL_RETURN_TARGET_PCT = 30.0  
MAX_ENTRY_DRAWDOWN_PCT = 0.12    
STRONG_TREND_ADX = 28.0
STRONG_TREND_QUALITY = 0.68
STRONG_TREND_RUNNER = True       
RUN_COST_STRESS_TESTS = False   
COST_SCENARIO_MULTIPLIER = 1.0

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

OUTPUT_TRADE_LOG = "xau_v6_trade_log.csv"
OUTPUT_YEARLY = "xau_v6_yearly_returns.csv"
OUTPUT_MONTHLY = "xau_v6_monthly_returns.csv"
OUTPUT_METRICS = "xau_v6_summary_metrics.csv"
OUTPUT_CHART = "xau_mtf_backtest_V6.png"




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
    print("\n========== V6 DATA LOADING ==========")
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

    d["prior_high_20"] = d["High"].rolling(20, min_periods=10).max().shift(1)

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
            "prior_high_20": "1m_prior_high_20",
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
    """Date-blind long-only signals from completed multi-timeframe candles."""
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

    context_ok = (
        (d["1d_trend"] >= 0)
        & (d["4h_trend"] == 1)
        & (d["1h_trend"] >= 0)
    )
    setup_score = (d["30m_long_score"] + d["15m_long_score"]) / 2.0
    setup_ok = (
        (d["30m_trend"] >= 0)
        & (d["15m_trend"] >= 0)
        & ((d["30m_trend"] == 1) | (d["15m_trend"] == 1))
        & (setup_score >= ENTRY_SCORE_MIN)
    )

    regime_ok = (
        d["1h_adx"].between(ADX_MIN, ADX_MAX)
        & d["1h_atr_ratio"].between(MIN_ATR_RATIO, MAX_ATR_RATIO)
    )

    pullback_reclaim = (
        (d["Low"].shift(1) <= d["1m_ema_fast"].shift(1))
        & (d["Close"] > d["1m_ema_fast"])
        & (d["Close"] > d["Open"])
        & d["1m_rsi"].between(42, 69)
        & (d["1m_macd_hist"] > d["1m_macd_hist"].shift(1))
    )
    short_breakout = (
        (d["Close"] > d["1m_prior_high_20"])
        & (d["Close"] > d["Open"])
        & d["1m_rsi"].between(50, 74)
        & (d["1m_macd_hist"] > 0)
        & (d["1m_macd_hist"] > d["1m_macd_hist"].shift(1))
    )
    execution_ok = (
        (d["5m_trend"] == 1)
        & (d["1m_trend"] >= 0)
        & (d["Close"] > d["1m_ema_fast"])
        & (pullback_reclaim | short_breakout)
    ).fillna(False)

    d["long_signal"] = (
        d["all_ready"]
        & (d["macro_bull"] >= MIN_MACRO_ALIGNMENT)
        & context_ok
        & setup_ok
        & regime_ok
        & execution_ok
    ).fillna(False)

    d["long_add_confirm"] = (
        d["all_ready"]
        & (d["4h_trend"] == 1)
        & (d["1h_trend"] >= 0)
        & (d["30m_trend"] >= 0)
        & (d["15m_trend"] >= 0)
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

    adx_quality = (
        (d["1h_adx"].clip(ADX_MIN, 38.0) - ADX_MIN)
        / max(1.0, 38.0 - ADX_MIN)
    )
    d["setup_quality"] = (
        0.45 * d["macro_bull"] / 3.0
        + 0.30 * setup_score.clip(0.0, 1.0)
        + 0.25 * adx_quality.clip(0.0, 1.0)
    ).clip(0.0, 1.0)
    d["strong_trend_signal"] = (
        (d["macro_bull"] >= 2)
        & (d["1h_adx"] >= STRONG_TREND_ADX)
        & (d["setup_quality"] >= STRONG_TREND_QUALITY)
    ).fillna(False)
    return d




def cost_per_side_per_oz() -> float:
    commission_per_oz = COMMISSION_USD_PER_LOT_PER_SIDE / OZ_PER_LOT
    raw_cost = SPREAD_USD_PER_OZ / 2.0 + SLIPPAGE_USD_PER_OZ_PER_SIDE + commission_per_oz
    return raw_cost * COST_SCENARIO_MULTIPLIER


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
    if basket.get("runner_mode", False):
        basket["target"] = np.inf
    else:
        basket["target"] = basket["avg_entry"] + float(basket["reward_risk"]) * distance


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
    runner_mode: bool = False,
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
        "reward_risk": float(REWARD_RISK),
        "runner_mode": bool(runner_mode and STRONG_TREND_RUNNER),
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
            "take_profit": basket["target"] if np.isfinite(basket["target"]) else np.nan,
            "runner_mode": bool(basket.get("runner_mode", False)),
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

    print("\n========== V6 BACKTEST ==========")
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
        peak_equity = max(peak_equity, current_mtm)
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
                dd_now = (peak_equity - current_mtm) / peak_equity if peak_equity > 0 else 0.0
                if (not daily_loss_hit and dd_now < MAX_ENTRY_DRAWDOWN_PCT
                        and len(basket["positions"]) < MAX_LAYERS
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
                if drawdown_from_peak >= MAX_ENTRY_DRAWDOWN_PCT:
                    risk_multiplier = 0.0
                elif drawdown_from_peak < 0.04:
                    dd_multiplier = 1.0
                elif drawdown_from_peak < 0.07:
                    dd_multiplier = 0.80
                elif drawdown_from_peak < 0.10:
                    dd_multiplier = 0.60
                else:
                    dd_multiplier = 0.40
                risk_multiplier = min(1.10, quality_multiplier) * dd_multiplier
                runner_signal = bool(d["strong_trend_signal"].iloc[i - 1])
                basket = create_basket(
                    o, prev_atr, ts, i, max(0.0, mtm_now), risk_multiplier,
                    runner_mode=runner_signal,
                )
                if basket is not None:
                    entries_today += 1
                    hit = check_intrabar_exit(basket, h, l)
                    if hit is not None:
                        px, why = hit
                        finish_basket(px, ts, why, i)

        equity[i] = mark_to_market(c)
        peak_equity = max(peak_equity, float(equity[i]))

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
    complete_years = yearly_returns_for_metrics.loc[yearly_returns_for_metrics["Complete Period"]]
    annual_min_return = float(complete_years["Return %"].min()) if len(complete_years) else float("nan")
    annual_mean_return = float(complete_years["Return %"].mean()) if len(complete_years) else float("nan")
    annual_median_return = float(complete_years["Return %"].median()) if len(complete_years) else float("nan")
    annual_years_at_30 = int((complete_years["Return %"] >= 30.0).sum()) if len(complete_years) else 0
    annual_years_tested = int(len(complete_years))

    monthly = eq.groupby(eq.index.to_period("M")).last()
    monthly_returns = monthly.pct_change().dropna()
    average_monthly = float(monthly_returns.mean() * 100.0) if len(monthly_returns) else 0.0

    return {
        "Strategy Version": "V6 Regime-Neutral Growth-Oriented Conditional-Layer Long-Only MTF",
        "Base Basket Risk %": BASKET_RISK * 100.0,
        "Maximum Basket Risk %": MAX_BASKET_RISK * 100.0,
        "Maximum Layers": MAX_LAYERS,
        "Research Split Date (diagnostic only)": str(RESEARCH_SPLIT_DATE.date()),
        "Annual Return Research Target %": ANNUAL_RETURN_TARGET_PCT,
        "Initial Capital": INITIAL_CAPITAL,
        "Final Equity": final_equity,
        "Net Profit": final_equity - INITIAL_CAPITAL,
        "Total Return %": total_return * 100.0,
        "CAGR %": cagr * 100.0,
        "Average Completed Calendar-Year Return %": annual_mean_return,
        "Median Completed Calendar-Year Return %": annual_median_return,
        "Minimum Completed Calendar-Year Return %": annual_min_return,
        "Completed Years >= 30%": annual_years_at_30,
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
    """Return calendar periods using prior-period equity; flag partial years."""
    if period == "year":
        keys = sorted(pd.Index(eq.index.year).unique())
        rows = []
        first_ts, last_ts = eq.index[0], eq.index[-1]
        for year in keys:
            current = eq.loc[eq.index.year == year]
            prior = eq.loc[eq.index.year < year]
            if len(prior):
                start_equity = float(prior.iloc[-1])
                has_start_boundary = True
            else:
                start_equity = float(INITIAL_CAPITAL)
                has_start_boundary = first_ts <= pd.Timestamp(year=year, month=1, day=7)
            end_equity = float(current.iloc[-1])
            has_end_boundary = (year < last_ts.year) or (last_ts >= pd.Timestamp(year=year, month=12, day=26))
            complete = bool(has_start_boundary and has_end_boundary)
            pnl = end_equity - start_equity
            pct = (end_equity / start_equity - 1.0) * 100.0 if start_equity > 0 else 0.0
            rows.append({
                "Period": str(year), "Starting Equity": start_equity,
                "Ending Equity": end_equity, "Profit/Loss": pnl,
                "Return %": pct, "Complete Period": complete,
            })
        return pd.DataFrame(rows)

    if period == "month":
        grouped = eq.groupby(eq.index.to_period("M")).last()
        rows = []
        previous_equity = float(INITIAL_CAPITAL)
        for key, ending_equity in grouped.items():
            ending_equity = float(ending_equity)
            pnl = ending_equity - previous_equity
            pct = (ending_equity / previous_equity - 1.0) * 100.0 if previous_equity > 0 else 0.0
            rows.append({
                "Period": str(key), "Starting Equity": previous_equity,
                "Ending Equity": ending_equity, "Profit/Loss": pnl,
                "Return %": pct, "Complete Period": True,
            })
            previous_equity = ending_equity
        return pd.DataFrame(rows)

    raise ValueError("period must be 'year' or 'month'")


def calculate_research_segments(eq: pd.Series, trades: pd.DataFrame) -> pd.DataFrame:
    """Chronological diagnostics only; split date is never used by signals."""
    rows = []
    segments = [
        ("Before split (development-era diagnostic)", eq.index[0], RESEARCH_SPLIT_DATE),
        ("After split (chronological diagnostic; not blind)", RESEARCH_SPLIT_DATE, eq.index[-1] + pd.Timedelta(minutes=1)),
    ]
    for label, start, end in segments:
        part = eq.loc[(eq.index >= start) & (eq.index < end)]
        if len(part) < 2:
            continue
        prior = eq.loc[eq.index < part.index[0]]
        start_equity = float(prior.iloc[-1]) if len(prior) else float(INITIAL_CAPITAL)
        ending_equity = float(part.iloc[-1])
        years = (part.index[-1] - part.index[0]).total_seconds() / (365.25 * 86400.0)
        cagr = ((ending_equity / start_equity) ** (1.0 / years) - 1.0) * 100.0 if years > 0 and start_equity > 0 and ending_equity > 0 else np.nan
        segment_dd = float((part / part.cummax() - 1.0).min() * 100.0)
        segment_trades = trades.loc[
            (pd.to_datetime(trades["entry_time"]) >= part.index[0])
            & (pd.to_datetime(trades["exit_time"]) <= part.index[-1])
        ] if len(trades) and {"entry_time", "exit_time"}.issubset(trades.columns) else pd.DataFrame()
        pnl = float(segment_trades["net_pnl"].sum()) if len(segment_trades) else 0.0
        rows.append({
            "Segment": label, "Start": str(part.index[0]), "End": str(part.index[-1]),
            "Starting Equity": start_equity, "Ending Equity": ending_equity,
            "CAGR %": cagr, "Maximum Drawdown %": segment_dd,
            "Closed Baskets": int(len(segment_trades)), "Closed Trade Net P/L": pnl,
        })
    return pd.DataFrame(rows)




def save_results(eq: pd.Series, trades: pd.DataFrame, close_prices: pd.Series) -> None:
    metrics = calculate_metrics(eq, trades)
    yearly = calculate_period_returns(eq, "year")
    monthly = calculate_period_returns(eq, "month")
    segments = calculate_research_segments(eq, trades)
    close_prices = close_prices.reindex(eq.index).ffill().dropna()
    if close_prices.empty or close_prices.iloc[0] <= 0:
        raise ValueError("Cannot build buy-and-hold benchmark from invalid close prices")
    benchmark = INITIAL_CAPITAL * close_prices / float(close_prices.iloc[0])
    benchmark = benchmark.reindex(eq.index).ffill()
    benchmark_yearly = calculate_period_returns(benchmark, "year")
    benchmark_cagr_years = (benchmark.index[-1] - benchmark.index[0]).total_seconds() / (365.25 * 86400.0)
    benchmark_cagr = ((float(benchmark.iloc[-1]) / INITIAL_CAPITAL) ** (1.0 / benchmark_cagr_years) - 1.0) * 100.0 if benchmark_cagr_years > 0 and benchmark.iloc[-1] > 0 else np.nan
    benchmark_dd = float((benchmark / benchmark.cummax() - 1.0).min() * 100.0)
    benchmark_complete_years = benchmark_yearly.loc[benchmark_yearly["Complete Period"]]
    metrics["Buy & Hold Final Equity (Unlevered)"] = float(benchmark.iloc[-1])
    metrics["Buy & Hold CAGR % (Unlevered)"] = benchmark_cagr
    metrics["Buy & Hold Maximum Drawdown %"] = benchmark_dd
    metrics["Buy & Hold Average Complete-Year Return %"] = float(benchmark_complete_years["Return %"].mean()) if len(benchmark_complete_years) else np.nan
    drawdown = (eq / eq.cummax() - 1.0) * 100.0

    print("\n========== V6 OVERALL RESULTS ==========")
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
    segments.to_csv("xau_v6_research_segments.csv", index=False)
    benchmark_yearly.to_csv("xau_v6_buy_hold_yearly_returns.csv", index=False)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 16),
        gridspec_kw={"height_ratios": [3.0, 1.2, 1.3, 1.5]},
    )

    axes[0].plot(eq.index, eq.values, label="V6 Regime-Neutral Long-only MTF", linewidth=1.25)
    axes[0].plot(benchmark.index, benchmark.values, label="Gold buy & hold (unlevered reference)", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[0].axhline(INITIAL_CAPITAL, color="gray", linestyle=":", linewidth=1)
    axes[0].set_title("XAU/USD V6 Regime-Neutral Growth Long-only Multi-Timeframe - Equity Curve", fontweight="bold")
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
        yearly_colors = [
            ("green" if ret >= 0 else "red") if complete else "gray"
            for ret, complete in zip(yearly["Return %"], yearly["Complete Period"])
        ]
        axes[2].bar(yearly["Period"], yearly["Return %"], color=yearly_colors, alpha=0.8)
        axes[2].axhline(ANNUAL_RETURN_TARGET_PCT, color="darkorange", linestyle="--", linewidth=1.2, label="30% research target")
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
    for filename in (OUTPUT_CHART, OUTPUT_YEARLY, OUTPUT_MONTHLY, OUTPUT_TRADE_LOG, OUTPUT_METRICS, "xau_v6_research_segments.csv", "xau_v6_buy_hold_yearly_returns.csv"):

        print(filename)


def run_cost_stress_tests(mtf: pd.DataFrame) -> pd.DataFrame:
    """Optional full reruns at higher transaction-cost assumptions."""
    global COST_SCENARIO_MULTIPLIER
    rows = []
    original = COST_SCENARIO_MULTIPLIER
    try:
        for multiplier in (1.0, 1.5, 2.0):
            COST_SCENARIO_MULTIPLIER = multiplier
            eq, trades = run_backtest(mtf)
            metrics = calculate_metrics(eq, trades)
            rows.append({
                "Cost Multiplier": multiplier,
                "Final Equity": metrics["Final Equity"],
                "CAGR %": metrics["CAGR %"],
                "Maximum Drawdown %": metrics["Maximum Drawdown %"],
                "Profit Factor": metrics["Profit Factor"],
                "Completed Baskets": metrics["Completed Baskets"],
            })
    finally:
        COST_SCENARIO_MULTIPLIER = original
    result = pd.DataFrame(rows)
    result.to_csv("xau_v6_cost_stress.csv", index=False)
    return result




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

    print("\nResearch split (diagnostic only; never used by signals):", RESEARCH_SPLIT_DATE.date())
    print("Signal rules are date-blind; no calendar-date branch exists in generate_signals().")
    eq, trades = run_backtest(mtf)
    save_results(eq, trades, mtf["Close"])
    if RUN_COST_STRESS_TESTS:
        print("\n========== TRANSACTION-COST STRESS TESTS ==========")
        print(run_cost_stress_tests(mtf).to_string(index=False))


if __name__ == "__main__":
    main()
