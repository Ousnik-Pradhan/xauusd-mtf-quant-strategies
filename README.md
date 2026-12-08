# Aurum MTF — XAU/USD Strategy Research Lab

**A Python research and backtesting project for multi-timeframe XAU/USD (gold) trading strategies.**

Aurum MTF explores how higher-timeframe market context, lower-timeframe entry confirmation, position sizing, basket management and transaction costs affect a systematic gold-trading strategy. The repository contains the research iterations from **V2 through V6**, including their equity-curve and performance charts.

> **Research project only.** This repository is a historical backtester, not a broker-connected trading bot, investment recommendation or promise of future returns. Backtests are sensitive to data quality, execution assumptions and market conditions. Do not use the results as a substitute for independent validation or broker-specific testing.

## At a glance

- Instrument: XAU/USD (gold against the US dollar).
- Strategy family: multi-timeframe technical analysis and basket-based position management.
- Data frequency: 1-minute execution bars, combined with 5-minute, 15-minute, 30-minute, 1-hour, 4-hour, daily, weekly and monthly context.
- Starting balance used in the supplied research runs: **$10,000**.
- Strategy versions included: **V2, V3, V4, V5 and V6**.
- Main implementation language: Python.
- Minimum system memory: **12 GB RAM**.

## How the strategy works

The framework uses a top-down process. Higher timeframes provide context; lower timeframes are used to confirm and time entries.

| Timeframe group | Role in the strategy |
|---|---|
| Monthly, weekly, daily | Macro direction and broad market context |
| 4-hour, 1-hour | Intermediate trend confirmation |
| 30-minute, 15-minute | Setup quality and pullback context |
| 5-minute, 1-minute | Entry confirmation and execution timing |

The backtest uses completed candles for its signals and, in the later versions, models entry at the next 1-minute bar open. The strategy versions differ in their entry filters, risk controls, layer rules and exit management; consult the corresponding source file before interpreting a particular result.

### Version history

| Version | Research focus | Main characteristics |
|---|---|---|
| **V2** | Original multi-timeframe basket strategy | Long and short signals, up to five basket layers, shared basket risk budget |
| **V3** | Long-only redesign | Removes short entries, limits baskets to two layers, strengthens confirmation and introduces additional risk controls |
| **V4** | Balanced long-only revision | Adds ADX/ATR regime filters, conditional second-layer logic, drawdown and time-based controls |
| **V5** | Growth-oriented revision | Relaxes selected entry filters, adjusts risk and reward/risk settings, retains conditional two-layer management |
| **V6** | Regime-neutral growth research | Uses pullback-reclaim and breakout entry paths, drawdown-aware risk throttling, trend-runner logic, cost-stress options and a gold buy-and-hold reference |

The versions are preserved as separate scripts so that a researcher can reproduce and compare the historical iterations.

## Research results and interpretation

The images below are the supplied backtest charts for each included version. They are included as historical research artifacts, not as evidence that the strategy will make money in future markets.

### V2 — Original multi-timeframe strategy

![V2 XAU/USD multi-timeframe backtest](assets/results/xau_mtf_backtest_V2.png)

### V3 — Long-only multi-timeframe strategy

![V3 XAU/USD long-only multi-timeframe backtest](assets/results/xau_mtf_backtest_V3.png)

### V4 — Balanced long-only multi-timeframe strategy

![V4 XAU/USD balanced multi-timeframe backtest](assets/results/xau_mtf_backtest_V4.png)

### V5 — Growth-oriented long-only strategy

![V5 XAU/USD growth multi-timeframe backtest](assets/results/xau_mtf_backtest_V5.png)

### V6 — Regime-neutral growth long-only strategy

![V6 XAU/USD regime-neutral multi-timeframe backtest](assets/results/xau_mtf_backtest_V6.png)

### V6 reported metrics

The supplied V6 summary CSV reports the following results for its tested historical sample:

| Metric | V6 result |
|---|---:|
| Initial capital | $10,000.00 |
| Final strategy equity | $27,330.31 |
| Total return | +173.30% |
| CAGR | 5.53% |
| Average completed-calendar-year return | 4.56% |
| Median completed-calendar-year return | 1.86% |
| Lowest completed-calendar-year return | -6.60% |
| Maximum drawdown | -11.80% |
| Completed baskets | 969 |
| Win rate | 38.80% |
| Profit factor | 1.41 |
| Average net P/L per basket | $17.88 |

For comparison, the supplied **unlevered buy-and-hold reference** over the same usable period reports final equity of **$73,948.58**, CAGR of **11.31%** and maximum drawdown of **-45.50%**. V6 had a substantially smaller historical drawdown, but it did **not** beat buy-and-hold on final equity or CAGR.

The V6 annual-return ambition in the code is a research target, not an achieved outcome. In the supplied summary, only 1 of 18 completed calendar years reached 30%. The final chart may also show a partial current year; do not compare a partial-year return directly with full calendar years.

**Important validation limitation:** the historical periods shown have already been examined during strategy development. A date-independent signal rule is not the same thing as a blind out-of-sample test. A genuinely unseen validation sample requires freezing the rules before examining that sample.

Supporting reference data supplied with the repository is stored in [`results/reference/`](results/reference/): V2 trade/yearly logs and V6 summary/buy-and-hold yearly returns.

## Repository layout

```text
xauusd-mtf-strategy-lab/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── #put the .csv files here
├── strategies/
│   ├── xau_mtf_v2.py
│   ├── xau_mtf_v3.py
│   ├── xau_mtf_v4.py
│   ├── xau_mtf_v5.py
│   └── xau_mtf_v6.py
├── assets/
│   └── results/
│       ├── xau_mtf_backtest_V2.png
│       ├── xau_mtf_backtest_V3.png
│       ├── xau_mtf_backtest_V4.png
│       ├── xau_mtf_backtest_V5.png
│       └── xau_mtf_backtest_V6.png
└── results/
    └── reference/
        ├── xau_trade_log_V2.csv
        ├── xau_yearly_returns_V2.csv
        ├── xau_v6_summary_metrics.csv
        └── xau_v6_buy_hold_yearly_returns.csv
```

Raw market data and newly generated backtest outputs are excluded from Git by `.gitignore`. Add your own data locally; do not publish broker-proprietary or licensed market data unless you have permission.

## Data Source

The historical XAU/USD (Gold vs US Dollar) price data used in this project was sourced from Kaggle:

- **Dataset:** [XAU/USD Gold Price Historical Data (2004–2024)](https://www.kaggle.com/datasets/novandraanugrah/xauusd-gold-price-historical-data-2004-2024)
- **Platform:** Kaggle
- **Contributor:** novandraanugrah
- **Asset:** XAU/USD (Gold)
- **Coverage:** 2004–2024

The dataset was used for historical analysis, strategy development, and backtesting across multiple timeframes.

**Note:** The original market data is not included in this repository due to its large file size. Users must obtain the dataset from the original Kaggle source before running the backtesting scripts.

Please refer to the original Kaggle dataset page for its licensing and usage terms.

## Minimum system requirements

| Component | Minimum | Recommended |
|---|---|---|
| Operating system | 64-bit Windows 10/11, macOS or Linux | 64-bit desktop OS |
| RAM | **8 GB** | 16 GB for long, dense 1-minute histories |
| CPU | 4-core 64-bit processor | 6–8 modern cores |
| Storage | 5 GB free, plus space for OHLC data and outputs | SSD with additional data space |
| Python | Python 3.10 or newer | Python 3.11 or newer |
| GPU | Not required | Not required |

Memory usage depends heavily on the length and density of the 1-minute dataset and on how many processes are open. Sixteen gigabytes is the project's stated minimum, not a guarantee that every very large dataset will fit without memory pressure.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR-GITHUB-USERNAME>/xauusd-mtf-strategy-lab.git
cd xauusd-mtf-strategy-lab
```

Replace `<YOUR-GITHUB-USERNAME>` with your GitHub username after creating the repository.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add your OHLC data

Put the nine historical CSV files in the repository's `data/` directory. The scripts expect these exact filenames by default:

```text
data/
├── XAU_1Month_data.csv
├── XAU_1w_data.csv
├── XAU_1d_data.csv
├── XAU_4h_data.csv
├── XAU_1h_data.csv
├── XAU_30m_data.csv
├── XAU_15m_data.csv
├── XAU_5m_data.csv
└── XAU_1m_data.csv
```

Each file must contain a timestamp column and OHLC columns. Accepted timestamp column names include `Date`, `Datetime`, `Time` or `Timestamp`; OHLC headers are `Open`, `High`, `Low` and `Close` (case-insensitive).

Example CSV structure:

```csv
Date,Open,High,Low,Close
2024.01.02 00:00,2062.10,2063.20,2061.80,2062.90
2024.01.02 00:01,2062.90,2063.50,2062.50,2063.30
```

The example rows are illustrative only; use real historical candles from a source whose data-use terms permit your research. The scripts assume that timestamps represent **candle opening times** by default. Keep timestamps/timezones consistent across all nine timeframes, ensure candles are chronologically ordered, and avoid duplicate or malformed rows. Each timeframe must contain enough history for its indicators to warm up; V6 specifically needs sufficient monthly history for its long monthly EMA.

### 5. Run a strategy version

Run commands from the repository root:

```bash
python strategies/xau_mtf_v2.py
python strategies/xau_mtf_v3.py
python strategies/xau_mtf_v4.py
python strategies/xau_mtf_v5.py
python strategies/xau_mtf_v6.py
```

Run one version at a time. Each script reads its required CSV files from `data/` and writes its chart and CSV reports into the current working directory (the repository root when using the commands above). V2–V6 generate version-specific outputs; V2 uses the original generic output filenames.

### 6. Review the generated reports

The later versions generate a combination of:

- Equity curve and drawdown chart (`.png`).
- Yearly and monthly return tables (`.csv`).
- Completed basket/trade log (`.csv`).
- Summary performance metrics (`.csv`).
- V6 additionally produces research-segment and gold buy-and-hold comparison reports; optional transaction-cost stress tests can be enabled in its configuration.

Keep the raw output files when comparing versions. Compare results using identical input data ranges and broker-cost assumptions wherever possible.

## Configuration and assumptions

The main parameters are defined near the top of each Python script. Examples include initial capital, basket risk, layer count, entry thresholds, ATR spacing, risk/reward, spread, slippage and contract size.

Key assumptions to review before interpreting results:

1. **XAU/USD contract specification:** some code assumes 100 ounces per standard lot. Verify this against the broker/instrument you are researching.
2. **Transaction costs:** later versions use configured spread, slippage and commission assumptions. These are placeholders until calibrated to your broker and trading conditions. V2 uses a different provisional notional-percentage cost model, so raw version-to-version comparisons are not perfectly like-for-like.
3. **Execution:** OHLC backtests cannot reconstruct the exact order book, queue position, partial fills or every intrabar price path. Gap and stop handling are approximations.
4. **Financing and margin:** overnight swaps/financing, margin calls, broker leverage restrictions, liquidity disruptions and market closures are not fully represented.
5. **Data quality:** different vendors can have different XAU/USD candles, timestamps, session boundaries and spreads. A change in source data can change the results.
6. **No live execution:** the scripts load data, calculate signals, simulate trades and export reports. They do not connect to a broker or place live orders.

## Reproducibility checklist

Before accepting a result, verify that:

- All nine input datasets come from a consistent source and use a consistent timezone.
- Candle timestamps are correctly interpreted as open times.
- No future candle information leaks into the signal or execution logic.
- Spread, slippage, commission, contract size and position units match the intended broker as closely as possible.
- Versions are compared over identical date ranges and with consistent assumptions.
- Parameters are not selected solely because they maximize the same historical sample being reported.
- Performance is checked on a genuinely unseen period and with walk-forward/robustness tests.
- Drawdown, losing streaks, concentration of profits and sensitivity to higher transaction costs are reviewed alongside returns.

## How to contribute

Issues and pull requests are welcome for bug fixes, clearer documentation, data-validation improvements and reproducible research. When reporting a result, include the strategy version, data source/date range, parameter changes, cost assumptions and generated summary metrics. Do not upload licensed market data without redistribution permission.

## License

See the [LICENSE](LICENSE) file for licensing information.

---

<p align="center">
  **Aurum MTF**
  <br/>
  <i>**“Engineering data-driven, multi-timeframe strategies for the gold market.”**</i>
</p>
