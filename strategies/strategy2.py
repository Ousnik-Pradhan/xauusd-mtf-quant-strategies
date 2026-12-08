

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore", category=FutureWarning)



DATA_DIR = Path(".")

INITIAL_CAPITAL = 10_000.0

BASKET_RISK = 0.01

MAX_LAYERS = 5

ADD_INTERVAL_ATR = 0.75

STOP_BUFFER_ATR = 0.75

REWARD_RISK = 2.0

ADD_ATR_TIMEFRAME = "1h"

COST_PER_SIDE = 0.00005

ENTRY_SCORE_MIN = 0.55
ADD_SCORE_MIN = 0.45

MIN_MACRO_ALIGNMENT = 2
MIN_CONTEXT_ALIGNMENT = 1

OZ_PER_LOT = 100.0

MAX_UNITS_PER_POSITION = 1_000_000.0

LAYER_WEIGHTS = np.array(
    [0.40, 0.20, 0.15, 0.15, 0.10],
    dtype=float
)

LAYER_WEIGHTS /= LAYER_WEIGHTS.sum()

FILES = {
    "1month": "XAU_1Month_data.csv",
    "1w":     "XAU_1w_data.csv",
    "1d":     "XAU_1d_data.csv",
    "4h":     "XAU_4h_data.csv",
    "1h":     "XAU_1h_data.csv",
    "30m":    "XAU_30m_data.csv",
    "15m":    "XAU_15m_data.csv",
    "5m":     "XAU_5m_data.csv",
    "1m":     "XAU_1m_data.csv",
}

TIMESTAMPS_ARE_BAR_OPEN = True

TIMEFRAME_DELTAS = {
    "1m": pd.Timedelta(minutes=1),
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "30m": pd.Timedelta(minutes=30),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "1w": pd.Timedelta(days=7),
}



def load_csv(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}"
        )

    raw = pd.read_csv(
        path,
        sep=None,
        engine="python"
    )

    raw.columns = [
        str(c).strip() for c in raw.columns
    ]

    column_map = {
        c.lower(): c for c in raw.columns
    }

    date_column = next(
        (
            column_map[k]
            for k in (
                "date",
                "datetime",
                "time",
                "timestamp"
            )
            if k in column_map
        ),
        None
    )

    if date_column is None:
        raise ValueError(
            f"{filename}: missing Date column"
        )

    for col in ["open", "high", "low", "close"]:

        if col not in column_map:
            raise ValueError(
                f"{filename}: missing {col.upper()} column"
            )

    df = raw[
        [
            date_column,
            column_map["open"],
            column_map["high"],
            column_map["low"],
            column_map["close"],
        ]
    ].copy()

    df.columns = [
        "Date", "Open", "High", "Low", "Close"
    ]

    dates = pd.to_datetime(
        df["Date"],
        format="%Y.%m.%d %H:%M",
        errors="coerce"
    )

    bad = dates.isna()

    if bad.any():
        dates.loc[bad] = pd.to_datetime(
            df.loc[bad, "Date"],
            errors="coerce"
        )

    df["Date"] = dates

    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna()

    df = df.set_index("Date").sort_index()

    df = df[
        ~df.index.duplicated(keep="last")
    ]

    valid = (
        (df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        &
        (df["High"] >= df[["Open", "Low", "Close"]].max(axis=1))
        &
        (df["Low"] <= df[["Open", "High", "Close"]].min(axis=1))
    )

    df = df.loc[valid]

    if df.empty:
        raise ValueError(
            f"{filename}: no valid OHLC data"
        )

    return df.astype(float)


def load_all_data():

    data = {}

    print("\n========== DATA LOADING ==========\n")

    for tf, filename in FILES.items():

        data[tf] = load_csv(filename)

        print(
            f"{tf:>7} | "
            f"{len(data[tf]):>10,} bars | "
            f"{data[tf].index[0]} -> "
            f"{data[tf].index[-1]}"
        )

    return data



def completion_times(index, timeframe):

    if not TIMESTAMPS_ARE_BAR_OPEN:
        return index

    if timeframe == "1month":
        return index + pd.DateOffset(months=1)

    return index + TIMEFRAME_DELTAS[timeframe]



def calculate_indicators(df, timeframe):

    d = df.copy()


    if timeframe == "1month":
        fast, slow = 12, 36

    elif timeframe == "1w":
        fast, slow = 20, 50

    elif timeframe in ("1d", "4h", "1h"):
        fast, slow = 50, 200

    else:
        fast, slow = 20, 50


    d["ema_fast"] = d["Close"].ewm(
        span=fast,
        adjust=False
    ).mean()

    d["ema_slow"] = d["Close"].ewm(
        span=slow,
        adjust=False
    ).mean()

    d["trend"] = np.where(
        d["ema_fast"] > d["ema_slow"],
        1,
        np.where(
            d["ema_fast"] < d["ema_slow"],
            -1,
            0
        )
    )


    prev_close = d["Close"].shift(1)

    tr = pd.concat(
        [
            d["High"] - d["Low"],
            (d["High"] - prev_close).abs(),
            (d["Low"] - prev_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    d["atr"] = tr.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()


    delta = d["Close"].diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    d["rsi"] = 100 - (
        100 / (1 + rs)
    )

    d.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi"
    ] = 100

    d["rsi"] = d["rsi"].fillna(50)


    e12 = d["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    e26 = d["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    macd = e12 - e26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    d["macd_hist"] = macd - signal


    leg_high = d["High"].rolling(
        60,
        min_periods=20
    ).max().shift(1)

    leg_low = d["Low"].rolling(
        60,
        min_periods=20
    ).min().shift(1)

    swing_range = (
        leg_high - leg_low
    ).replace(0, np.nan)

    fib_382 = leg_high - 0.382 * swing_range
    fib_618 = leg_high - 0.618 * swing_range

    fib_382_upper = leg_low + 0.382 * swing_range
    fib_618_upper = leg_low + 0.618 * swing_range

    d["fib_long"] = (
        (d["Close"] >= fib_618)
        &
        (d["Close"] <= fib_382)
    )

    d["fib_short"] = (
        (d["Close"] >= fib_382_upper)
        &
        (d["Close"] <= fib_618_upper)
    )


    d["resistance"] = d["High"].rolling(
        50,
        min_periods=20
    ).max().shift(1)

    d["support"] = d["Low"].rolling(
        50,
        min_periods=20
    ).min().shift(1)

    sr_range = (
        d["resistance"] - d["support"]
    ).replace(0, np.nan)

    d["near_support"] = (
        (d["Close"] > d["support"])
        &
        (d["Close"] < d["support"] + 0.5 * sr_range)
    )

    d["near_resistance"] = (
        (d["Close"] < d["resistance"])
        &
        (d["Close"] > d["resistance"] - 0.5 * sr_range)
    )


    bullish = pd.DataFrame(
        {
            "trend": d["trend"] == 1,

            "rsi": (
                d["rsi"].between(35, 60)
                &
                (d["rsi"] > d["rsi"].shift(1))
            ),

            "macd": (
                d["macd_hist"] >
                d["macd_hist"].shift(1)
            ),

            "candle": (
                (d["Close"] > d["Open"])
                &
                (d["Close"] > d["Close"].shift(1))
            ),

            "fib": d["fib_long"],

            "support": d["near_support"],
        }
    )

    bearish = pd.DataFrame(
        {
            "trend": d["trend"] == -1,

            "rsi": (
                d["rsi"].between(40, 65)
                &
                (d["rsi"] < d["rsi"].shift(1))
            ),

            "macd": (
                d["macd_hist"] <
                d["macd_hist"].shift(1)
            ),

            "candle": (
                (d["Close"] < d["Open"])
                &
                (d["Close"] < d["Close"].shift(1))
            ),

            "fib": d["fib_short"],

            "resistance": d["near_resistance"],
        }
    )

    d["long_score"] = bullish.astype(float).mean(axis=1)

    d["short_score"] = bearish.astype(float).mean(axis=1)

    d["ready"] = (
        d["Close"].rolling(
            slow,
            min_periods=slow
        ).count() >= slow
    ) & d["atr"].notna()

    return d



def build_multi_timeframe_dataframe(data):

    features = {
        tf: calculate_indicators(df, tf)
        for tf, df in data.items()
    }

    base = features["1m"].copy()

    base.index.name = "bar_time"

    rename_1m = {
        "trend": "1m_trend",
        "long_score": "1m_long_score",
        "short_score": "1m_short_score",
        "atr": "1m_atr",
        "rsi": "1m_rsi",
        "macd_hist": "1m_macd_hist",
        "ready": "1m_ready",
    }

    base = base.rename(columns=rename_1m)

    base["decision_time"] = completion_times(
        base.index,
        "1m"
    )

    base = base.reset_index().sort_values(
        "decision_time"
    )


    for tf in [
        "1month",
        "1w",
        "1d",
        "4h",
        "1h",
        "30m",
        "15m",
        "5m",
    ]:

        h = features[tf][
            [
                "trend",
                "long_score",
                "short_score",
                "atr",
                "rsi",
                "macd_hist",
                "ready",
            ]
        ].copy()

        h["available_at"] = completion_times(
            h.index,
            tf
        )

        h = h.reset_index(drop=True)

        h = h.rename(
            columns={
                c: f"{tf}_{c}"
                for c in [
                    "trend",
                    "long_score",
                    "short_score",
                    "atr",
                    "rsi",
                    "macd_hist",
                    "ready",
                ]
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

    return base



def generate_signals(d):

    d = d.copy()

    timeframes = [
        "1month",
        "1w",
        "1d",
        "4h",
        "1h",
        "30m",
        "15m",
        "5m",
        "1m",
    ]


    for tf in timeframes:

        d[f"{tf}_trend"] = (
            d[f"{tf}_trend"]
            .fillna(0)
            .astype(int)
        )

        for suffix in [
            "long_score",
            "short_score",
        ]:

            d[f"{tf}_{suffix}"] = (
                d[f"{tf}_{suffix}"].fillna(0)
            )

        d[f"{tf}_ready"] = (
            d[f"{tf}_ready"]
            .fillna(False)
            .astype(bool)
        )


    ready = np.logical_and.reduce(
        [
            d[f"{tf}_ready"].to_numpy(dtype=bool)
            for tf in timeframes
        ]
    )

    d["all_ready"] = ready


    macro_tfs = [
        "1month",
        "1w",
        "1d",
    ]

    d["macro_bull"] = sum(
        (d[f"{tf}_trend"] == 1).astype(int)
        for tf in macro_tfs
    )

    d["macro_bear"] = sum(
        (d[f"{tf}_trend"] == -1).astype(int)
        for tf in macro_tfs
    )


    context_tfs = [
        "4h",
        "1h",
    ]

    d["context_bull"] = sum(
        (d[f"{tf}_trend"] == 1).astype(int)
        for tf in context_tfs
    )

    d["context_bear"] = sum(
        (d[f"{tf}_trend"] == -1).astype(int)
        for tf in context_tfs
    )


    d["setup_long"] = (
        d["30m_long_score"] +
        d["15m_long_score"]
    ) / 2

    d["setup_short"] = (
        d["30m_short_score"] +
        d["15m_short_score"]
    ) / 2


    d["long_trigger"] = (
        (d["5m_trend"] == 1)
        &
        (d["1m_trend"] == 1)
        &
        d["1m_rsi"].between(45, 70)
        &
        (
            d["1m_macd_hist"] >
            d["1m_macd_hist"].shift(1)
        )
    )

    d["short_trigger"] = (
        (d["5m_trend"] == -1)
        &
        (d["1m_trend"] == -1)
        &
        d["1m_rsi"].between(30, 55)
        &
        (
            d["1m_macd_hist"] <
            d["1m_macd_hist"].shift(1)
        )
    )


    common_long = (
        d["all_ready"]
        &
        (d["macro_bull"] >= MIN_MACRO_ALIGNMENT)
        &
        (d["context_bull"] >= MIN_CONTEXT_ALIGNMENT)
        &
        d["long_trigger"].fillna(False)
    )

    common_short = (
        d["all_ready"]
        &
        (d["macro_bear"] >= MIN_MACRO_ALIGNMENT)
        &
        (d["context_bear"] >= MIN_CONTEXT_ALIGNMENT)
        &
        d["short_trigger"].fillna(False)
    )

    d["long_add_confirm"] = (
        common_long
        &
        (d["setup_long"] >= ADD_SCORE_MIN)
    )

    d["short_add_confirm"] = (
        common_short
        &
        (d["setup_short"] >= ADD_SCORE_MIN)
    )


    raw_long = (
        common_long
        &
        (d["setup_long"] >= ENTRY_SCORE_MIN)
    )

    raw_short = (
        common_short
        &
        (d["setup_short"] >= ENTRY_SCORE_MIN)
    )

    d["long_signal"] = raw_long & ~raw_short

    d["short_signal"] = raw_short & ~raw_long

    return d



def update_basket_target(basket):

    total_units = sum(
        p["units"] for p in basket["positions"]
    )

    basket["total_units"] = total_units

    basket["avg_entry"] = (
        sum(
            p["entry"] * p["units"]
            for p in basket["positions"]
        ) / total_units
    )

    distance = abs(
        basket["avg_entry"] - basket["stop"]
    )

    basket["target"] = (
        basket["avg_entry"]
        +
        basket["direction"] * REWARD_RISK * distance
    )


def add_position(
    basket,
    price,
    timestamp,
    layer_index
):

    if layer_index >= MAX_LAYERS:
        return False

    stop_distance = abs(
        price - basket["stop"]
    )

    if stop_distance <= 0:
        return False

    layer_risk = (
        basket["risk_cash"]
        *
        LAYER_WEIGHTS[layer_index]
    )

    units = layer_risk / stop_distance

    units = min(
        units,
        MAX_UNITS_PER_POSITION
    )

    if units <= 0 or not np.isfinite(units):
        return False

    entry_cost = (
        abs(price * units) * COST_PER_SIDE
    )

    basket["positions"].append(
        {
            "entry": price,
            "units": units,
            "entry_time": timestamp,
            "layer": layer_index + 1,
        }
    )

    basket["entry_cost"] += entry_cost

    update_basket_target(basket)

    return True


def create_basket(
    direction,
    price,
    atr,
    timestamp,
    bar_index,
    equity
):

    if not np.isfinite(atr) or atr <= 0:
        return None

    stop_distance = (
        (
            (MAX_LAYERS - 1) * ADD_INTERVAL_ATR
            + STOP_BUFFER_ATR
        )
        * atr
    )

    stop = price - direction * stop_distance

    basket = {
        "direction": direction,

        "start_time": timestamp,

        "start_index": bar_index,

        "start_equity": equity,

        "first_entry": price,

        "initial_atr": atr,

        "stop": stop,

        "target": None,

        "risk_cash": equity * BASKET_RISK,

        "entry_cost": 0.0,

        "positions": [],
    }

    if not add_position(
        basket,
        price,
        timestamp,
        0
    ):
        return None

    return basket



def check_gap_exit(basket, open_price):

    direction = basket["direction"]

    stop = basket["stop"]

    target = basket["target"]

    if direction == 1:

        if open_price <= stop:
            return open_price, "STOP_GAP"

        if open_price >= target:
            return open_price, "TARGET_GAP"

    else:

        if open_price >= stop:
            return open_price, "STOP_GAP"

        if open_price <= target:
            return open_price, "TARGET_GAP"

    return None


def check_intrabar_exit(
    basket,
    high,
    low
):

    direction = basket["direction"]

    stop = basket["stop"]

    target = basket["target"]

    if direction == 1:

        stop_hit = low <= stop

        target_hit = high >= target

    else:

        stop_hit = high >= stop

        target_hit = low <= target


    if stop_hit:
        return stop, "STOP"

    if target_hit:
        return target, "TARGET"

    return None



def close_basket(
    basket,
    exit_price,
    timestamp,
    exit_reason,
    balance,
    trades,
    bar_index
):

    direction = basket["direction"]

    gross_pnl = sum(
        (
            exit_price - p["entry"]
        )
        * direction
        * p["units"]
        for p in basket["positions"]
    )

    exit_cost = sum(
        abs(exit_price * p["units"])
        * COST_PER_SIDE
        for p in basket["positions"]
    )

    total_cost = (
        basket["entry_cost"] + exit_cost
    )

    net_pnl = gross_pnl - total_cost

    balance += net_pnl

    total_units = basket["total_units"]

    trades.append(
        {
            "entry_time": basket["start_time"],

            "exit_time": timestamp,

            "direction": (
                "LONG" if direction == 1
                else "SHORT"
            ),

            "layers": len(basket["positions"]),

            "first_entry": basket["first_entry"],

            "average_entry": basket["avg_entry"],

            "exit_price": exit_price,

            "stop_loss": basket["stop"],

            "take_profit": basket["target"],

            "units": total_units,

            "lots_approx": total_units / OZ_PER_LOT,

            "gross_pnl": gross_pnl,

            "costs": total_cost,

            "net_pnl": net_pnl,

            "return_on_start_equity_pct": (
                100 * net_pnl / basket["start_equity"]
            ),

            "bars_held": (
                bar_index - basket["start_index"]
            ),

            "exit_reason": exit_reason,
        }
    )

    return balance



def run_backtest(d):

    if MAX_LAYERS != len(LAYER_WEIGHTS):
        raise ValueError(
            "MAX_LAYERS must equal the number of LAYER_WEIGHTS"
        )

    if len(d) < 2:
        raise ValueError(
            "Not enough usable 1-minute bars"
        )

    balance = INITIAL_CAPITAL

    basket = None

    trades = []

    equity = np.full(
        len(d),
        np.nan,
        dtype=float
    )


    def arr(column):
        return d[column].to_numpy()

    open_a = arr("Open")
    high_a = arr("High")
    low_a = arr("Low")
    close_a = arr("Close")

    atr_a = arr(f"{ADD_ATR_TIMEFRAME}_atr")

    long_signal = arr("long_signal")
    short_signal = arr("short_signal")

    long_confirm = arr("long_add_confirm")
    short_confirm = arr("short_add_confirm")

    times = d.index

    equity[0] = balance

    print("\n========== BACKTEST ==========\n")

    for i in range(1, len(d)):

        if i % 1_000_000 == 0:
            print(
                f"Processed {i:,} / {len(d):,} bars"
            )

        o = float(open_a[i])

        h = float(high_a[i])

        l = float(low_a[i])

        c = float(close_a[i])

        timestamp = times[i]

        previous_long = bool(long_signal[i - 1])

        previous_short = bool(short_signal[i - 1])

        previous_long_confirm = bool(
            long_confirm[i - 1]
        )

        previous_short_confirm = bool(
            short_confirm[i - 1]
        )

        previous_atr = float(
            atr_a[i - 1]
        )

        closed_this_bar = False


        if basket is not None:


            gap_exit = check_gap_exit(
                basket,
                o
            )

            if gap_exit is not None:

                px, reason = gap_exit

                balance = close_basket(
                    basket,
                    px,
                    timestamp,
                    reason,
                    balance,
                    trades,
                    i
                )

                basket = None

                closed_this_bar = True

            else:

                direction = basket["direction"]

                current_layers = len(
                    basket["positions"]
                )


                if current_layers < MAX_LAYERS:

                    layer_index = current_layers

                    add_level = (
                        basket["first_entry"]
                        -
                        direction
                        * ADD_INTERVAL_ATR
                        * basket["initial_atr"]
                        * layer_index
                    )

                    if direction == 1:

                        adverse_move = o <= add_level

                        confirmed = previous_long_confirm

                    else:

                        adverse_move = o >= add_level

                        confirmed = previous_short_confirm

                    if adverse_move and confirmed:

                        add_position(
                            basket,
                            o,
                            timestamp,
                            layer_index
                        )


                if basket is not None:

                    exit_result = check_intrabar_exit(
                        basket,
                        h,
                        l
                    )

                    if exit_result is not None:

                        px, reason = exit_result

                        balance = close_basket(
                            basket,
                            px,
                            timestamp,
                            reason,
                            balance,
                            trades,
                            i
                        )

                        basket = None

                        closed_this_bar = True


        if basket is None and not closed_this_bar:


            if previous_long and not previous_short:

                basket = create_basket(
                    direction=1,
                    price=o,
                    atr=previous_atr,
                    timestamp=timestamp,
                    bar_index=i,
                    equity=balance
                )

            elif previous_short and not previous_long:

                basket = create_basket(
                    direction=-1,
                    price=o,
                    atr=previous_atr,
                    timestamp=timestamp,
                    bar_index=i,
                    equity=balance
                )


            if basket is not None:

                exit_result = check_intrabar_exit(
                    basket,
                    h,
                    l
                )

                if exit_result is not None:

                    px, reason = exit_result

                    balance = close_basket(
                        basket,
                        px,
                        timestamp,
                        reason,
                        balance,
                        trades,
                        i
                    )

                    basket = None


        if basket is None:

            equity[i] = balance

        else:

            direction = basket["direction"]

            unrealized = sum(
                (
                    c - p["entry"]
                )
                * direction
                * p["units"]
                for p in basket["positions"]
            )

            equity[i] = (
                balance
                + unrealized
                - basket["entry_cost"]
            )


    if basket is not None:

        final_price = float(close_a[-1])

        balance = close_basket(
            basket,
            final_price,
            times[-1],
            "END_OF_DATA",
            balance,
            trades,
            len(d) - 1
        )

        equity[-1] = balance

    eq = pd.Series(
        equity,
        index=d.index,
        name="equity"
    )

    eq = eq.replace(
        [np.inf, -np.inf],
        np.nan
    ).ffill()

    return eq, pd.DataFrame(trades)



def calculate_metrics(eq, trades):

    daily = eq.resample("1D").last().dropna()

    daily_returns = (
        daily.pct_change()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    years = (
        eq.index[-1] - eq.index[0]
    ).total_seconds() / (
        365.25 * 24 * 60 * 60
    )

    final_equity = float(eq.iloc[-1])

    total_return = (
        final_equity / INITIAL_CAPITAL - 1
    )

    if years > 0 and final_equity > 0:

        cagr = (
            (final_equity / INITIAL_CAPITAL)
            ** (1 / years)
        ) - 1

    else:

        cagr = -1.0 if final_equity <= 0 else 0.0

    sharpe = 0.0

    if (
        len(daily_returns) > 1
        and daily_returns.std() > 0
    ):

        sharpe = (
            daily_returns.mean()
            / daily_returns.std()
            * np.sqrt(252)
        )

    drawdown = (
        eq / eq.cummax() - 1
    )

    max_dd = float(drawdown.min())

    if len(trades):

        wins = trades.loc[
            trades["net_pnl"] > 0,
            "net_pnl"
        ]

        losses = trades.loc[
            trades["net_pnl"] <= 0,
            "net_pnl"
        ]

        win_rate = (
            len(wins) / len(trades)
        )

        if losses.sum() < 0:

            profit_factor = (
                wins.sum() / abs(losses.sum())
            )

        else:

            profit_factor = np.inf

        average_trade = trades["net_pnl"].mean()

    else:

        win_rate = 0.0

        profit_factor = 0.0

        average_trade = 0.0

    monthly = eq.groupby(
        eq.index.to_period("M")
    ).last()

    monthly_returns = monthly.pct_change().dropna()

    average_monthly = (
        monthly_returns.mean() * 100
        if len(monthly_returns)
        else 0.0
    )

    return {
        "Initial Capital": INITIAL_CAPITAL,

        "Final Equity": final_equity,

        "Total Return %": total_return * 100,

        "CAGR %": cagr * 100,

        "Average Monthly Return %": average_monthly,

        "Daily Sharpe": sharpe,

        "Maximum Drawdown %": max_dd * 100,

        "Completed Baskets": len(trades),

        "Win Rate %": win_rate * 100,

        "Profit Factor": profit_factor,

        "Average Trade P/L": average_trade,
    }



def calculate_period_returns(eq, period):

    if period == "year":

        grouped = eq.groupby(
            eq.index.year
        ).last()

    elif period == "month":

        grouped = eq.groupby(
            eq.index.to_period("M")
        ).last()

    else:

        raise ValueError("Unsupported period")

    rows = []

    previous_equity = INITIAL_CAPITAL

    for key, ending_equity in grouped.items():

        profit = (
            ending_equity - previous_equity
        )

        percentage = (
            profit / previous_equity * 100
            if previous_equity != 0
            else 0
        )

        rows.append(
            {
                "Period": str(key),

                "Starting Equity": previous_equity,

                "Ending Equity": ending_equity,

                "Profit/Loss": profit,

                "Return %": percentage,
            }
        )

        previous_equity = ending_equity

    return pd.DataFrame(rows)



def save_results(eq, trades):

    metrics = calculate_metrics(
        eq,
        trades
    )

    yearly = calculate_period_returns(
        eq,
        "year"
    )

    monthly = calculate_period_returns(
        eq,
        "month"
    )

    drawdown = (
        eq / eq.cummax() - 1
    ) * 100


    print("\n========== OVERALL RESULTS ==========\n")

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):

            if np.isinf(value):
                display = "inf"
            else:
                display = f"{value:,.3f}"

        else:

            display = str(value)

        print(
            f"{key:30s}: {display}"
        )

    print("\n========== YEARLY RETURNS ==========\n")

    if len(yearly):

        print(
            yearly.to_string(
                index=False,
                formatters={
                    "Starting Equity": "{:,.2f}".format,
                    "Ending Equity": "{:,.2f}".format,
                    "Profit/Loss": "{:+,.2f}".format,
                    "Return %": "{:+.2f}%".format,
                }
            )
        )


    yearly.to_csv(
        "xau_yearly_returns.csv",
        index=False
    )

    monthly.to_csv(
        "xau_monthly_returns.csv",
        index=False
    )

    trades.to_csv(
        "xau_trade_log.csv",
        index=False
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        "xau_summary_metrics.csv",
        index=False
    )


    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 16),
        gridspec_kw={
            "height_ratios": [
                3,
                1.2,
                1.3,
                1.5
            ]
        }
    )


    axes[0].plot(
        eq.index,
        eq.values,
        label="MTF Strategy",
        linewidth=1.4
    )


    axes[0].axhline(
        INITIAL_CAPITAL,
        color="gray",
        linestyle=":",
        linewidth=1
    )

    axes[0].set_title(
        "XAU/USD Multi-Timeframe Strategy - Equity Curve",
        fontsize=13,
        fontweight="bold"
    )

    axes[0].set_ylabel("Equity ($)")

    axes[0].yaxis.set_major_formatter(
        FuncFormatter(
            lambda x, _: f"${x:,.0f}"
        )
    )

    axes[0].legend()

    axes[0].grid(alpha=0.25)


    axes[1].fill_between(
        eq.index,
        drawdown.values,
        0,
        alpha=0.3,
        color="red"
    )

    axes[1].plot(
        eq.index,
        drawdown.values,
        color="red",
        linewidth=0.8
    )

    axes[1].set_title("Drawdown (%)")

    axes[1].set_ylabel("DD %")

    axes[1].grid(alpha=0.25)


    if len(yearly):

        colors = np.where(
            yearly["Return %"] >= 0,
            "green",
            "red"
        )

        axes[2].bar(
            yearly["Period"],
            yearly["Return %"],
            color=colors,
            alpha=0.8
        )

    axes[2].axhline(
        0,
        color="black",
        linewidth=0.8
    )

    axes[2].set_title(
        "Yearly Returns (%)"
    )

    axes[2].set_ylabel("Return %")

    axes[2].grid(
        axis="y",
        alpha=0.25
    )


    if len(trades):

        colors = np.where(
            trades["net_pnl"] >= 0,
            "green",
            "red"
        )

        axes[3].bar(
            np.arange(len(trades)),
            trades["net_pnl"],
            color=colors,
            alpha=0.8
        )

    axes[3].axhline(
        0,
        color="black",
        linewidth=0.8
    )

    axes[3].set_title(
        f"Net P/L per Basket - {len(trades)} baskets"
    )

    axes[3].set_xlabel("Basket number")

    axes[3].set_ylabel("P/L ($)")

    axes[3].grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        "xau_mtf_backtest.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.show()

    print("\n========== FILES SAVED ==========\n")

    print("xau_mtf_backtest.png")
    print("xau_yearly_returns.csv")
    print("xau_monthly_returns.csv")
    print("xau_trade_log.csv")
    print("xau_summary_metrics.csv")



def main():

    data = load_all_data()

    print("\n========== INDICATOR CALCULATION ==========\n")

    mtf = build_multi_timeframe_dataframe(
        data
    )

    print("\n========== SIGNAL GENERATION ==========\n")

    mtf = generate_signals(
        mtf
    )


    mtf = mtf.loc[
        mtf["all_ready"]
    ].copy()

    if mtf.empty:

        raise RuntimeError(
            "No usable bars after indicator warm-up. "
            "Check your timeframe history and date alignment."
        )

    print(
        f"Usable 1-minute bars: {len(mtf):,}"
    )

    print(
        f"Start: {mtf.index[0]}"
    )

    print(
        f"End:   {mtf.index[-1]}"
    )

    print("\n========== RUNNING BACKTEST ==========\n")

    eq, trades = run_backtest(
        mtf
    )

    save_results(
        eq,
        trades
    )


if __name__ == "__main__":

    main()
