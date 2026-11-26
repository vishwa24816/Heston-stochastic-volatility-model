# Heston Stochastic Volatility Model on Nifty 50

A 10-cell Jupyter notebook that fits a Heston stochastic volatility model to Nifty 50 (`^NSEI`) historical data from Yahoo Finance, simulates price and volatility paths, and forecasts future volatility. It also compares the forecast with a GJR-GARCH model and with India VIX.

> **Important:** yfinance has no NSE option chain. The model is calibrated to **historical returns**, not to market option prices. Outputs such as the volatility smile are *model-implied*, not market-fitted.

---

## Contents

1. [Overview](#overview)
2. [The Heston model](#the-heston-model)
3. [Requirements](#requirements)
4. [Quick start](#quick-start)
5. [Cell-by-cell guide](#cell-by-cell-guide)
6. [Parameters you can tweak](#parameters-you-can-tweak)
7. [Interpreting the outputs](#interpreting-the-outputs)
8. [Limitations](#limitations)
9. [Troubleshooting](#troubleshooting)
10. [Possible extensions](#possible-extensions)
11. [Disclaimer](#disclaimer)

---

## Overview

| Stage | Cells | What happens |
|---|---|---|
| Setup and data | 1-2 | Install packages, download Nifty 50 prices, compute log returns |
| Calibration | 3 | Estimate κ, θ, ξ, ρ and the current variance v₀ from history |
| Simulation | 4-7 | Simulate Heston paths, plot them, study return distributions, derive a model-implied smile |
| Volatility forecasting | 8-10 | Forecast vol with a fan chart, compare with GJR-GARCH, build a term structure, compare with India VIX |

## The Heston model

Under the risk-neutral measure, the asset price S and its instantaneous variance v follow:

```
dS = r S dt + sqrt(v) S dW1
dv = κ (θ − v) dt + ξ sqrt(v) dW2
corr(dW1, dW2) = ρ
```

| Parameter | Meaning | Typical effect |
|---|---|---|
| κ (kappa) | Speed of mean reversion of variance | Higher κ means vol returns to its long-run level faster |
| θ (theta) | Long-run variance | √θ is the long-run annualised volatility |
| ξ (xi) | Volatility of variance ("vol of vol") | Higher ξ means fatter tails and a more curved smile |
| ρ (rho) | Correlation between price and variance shocks | Negative ρ produces equity-style skew |
| v₀ | Current variance | Starting point of the forecast |

The **Feller condition** `2κθ > ξ²` keeps variance strictly positive. The notebook prints whether it holds. If it fails, the simulator's full-truncation scheme still works.

## Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab
- Internet access (for Yahoo Finance)
- Packages: `yfinance`, `numpy`, `pandas`, `scipy`, `matplotlib`, `arch`

Both pip installs are included in the notebook (Cell 1 and Cell 9).

## Quick start

```bash
pip install jupyter
jupyter notebook
```

Create a new notebook and paste each cell in order, or run the cells one after another. **Run cells in order**: later cells depend on variables defined earlier (`ANN`, `rv`, `S0`, `V0`, `r`, `kappa`, `theta`, `xi`, `rho`, `simulate_heston`).

Runtime depends on your machine. Cell 7 (200,000 paths) is the slowest. Cell 8 (20,000 paths) is moderate. The rest are fast.

## Cell-by-cell guide

### Cell 1: Install
Installs the core libraries with `%pip`. Run once per environment.

### Cell 2: Imports and data
- Downloads daily Nifty 50 data (`^NSEI`) from 2015-01-01 with adjusted prices.
- Computes daily log returns: `ln(P_t / P_{t-1})`.
- Prints the last few closing prices as a sanity check.

**Creates:** `df`, `close`, `ret`

### Cell 3: Variance proxy and parameter estimation
- Builds a **21-day rolling realised variance**, annualised by 252, as a proxy for the unobservable variance process.
- Estimates κ and θ by regressing a discretised CIR process: `dv/√v = κθ·dt/√v − κ√v·dt + ξ dW`.
- Estimates ξ from the regression residuals.
- Estimates ρ as the correlation between returns and variance changes.
- Applies guards (`κ ≥ 0.5`, `θ ≥ 1e-4`) so a degenerate fit does not break the simulator.
- Sets `S0` (last close), `V0` (latest realised variance) and `r = 6.5%` as the risk-free rate.
- Prints the fitted parameters and the Feller check.

**Creates:** `ANN`, `dt`, `rv`, `kappa`, `theta`, `xi`, `rho`, `S0`, `V0`, `r`

### Cell 4: Heston simulator
Defines `simulate_heston(S0, v0, r, kappa, theta, xi, rho, T, steps, n, seed)`:
- **Full-truncation Euler** scheme: negative variance is floored at zero inside the drift and diffusion terms.
- Correlated shocks via `zs = ρ·z1 + √(1−ρ²)·z2`.
- Log-Euler update for the price, which keeps S positive.
- Returns arrays `S` and `V` of shape `(steps+1, n)`.

Also runs a default simulation: 1 year, 252 steps, 2,000 paths.

### Cell 5: History and simulated paths
A 2×2 figure:
1. Nifty 50 close price history
2. 21-day realised vol with the long-run level √θ marked
3. 50 simulated Nifty price paths (1 year)
4. 50 simulated volatility paths

Use it to check that simulated dynamics look plausible next to history.

### Cell 6: Return distribution vs normal
Overlays histograms of the Heston-simulated 1-year log-returns, historical rolling 1-year log-returns and a fitted normal curve. It shows the fat tails and skew Heston can produce relative to a Gaussian.

### Cell 7: Model-implied volatility smile
- Simulates 200,000 paths over 3 months.
- Prices European calls by Monte Carlo across strikes from 90% to 110% of spot.
- Inverts Black-Scholes with `brentq` to get implied volatility at each strike.
- Plots implied vol against moneyness.

Negative ρ gives a downward-sloping skew. Larger ξ gives more curvature. Strikes where inversion fails come out as `NaN`.

### Cell 8: Heston volatility forecast and fan chart
- **Analytical mean forecast:** `E[v_t] = θ + (v₀ − θ)·e^{−κt}`, shown as `√` of that for volatility.
- **Monte Carlo distribution:** 20,000 paths over 63 trading days (about 3 months).
- Plots the 5-95% and 25-75% bands, the median, the analytical mean and the long-run vol line, against the last 150 days of realised vol.
- Prints current vol and the 1-month and 3-month expected vol.

The future date axis uses business days and ignores NSE holidays.

### Cell 9: GJR-GARCH comparison
- Installs `arch` and fits **GJR-GARCH(1,1,1) with Student-t errors** on returns (in %).
- Forecasts variance over the same 63-day horizon, annualised.
- Plots the Heston mean and the GARCH forecast, with the Heston 5-95% band for context.

GARCH is a standard benchmark. Large gaps in the early days usually come from different starting points (see Interpreting the outputs).

### Cell 10: Term structure, realised-vol distribution, India VIX
Two panels:
1. **Term structure:** expected *average* vol over horizons of 1 to 252 days:
   `sqrt( θ + (v₀ − θ)(1 − e^{−κT}) / (κT) )`
   India VIX (`^INDIAVIX`) is plotted as a point at about 30 calendar days when the download succeeds.
2. **Distribution of realised vol over the next 21 trading days**, computed from the simulated paths, with the current level and the median forecast marked.

Prints the 5th, 50th and 95th percentiles of the next-21-day realised vol.

## Parameters you can tweak

| Where | Parameter | Default | Notes |
|---|---|---|---|
| Cell 2 | `start` | 2015-01-01 | Longer history gives a more stable θ |
| Cell 3 | rolling window | 21 | Variance proxy window |
| Cell 3 | `r` | 0.065 | Risk-free rate, adjust to the current India rate |
| Cell 3 | κ floor | 0.5 | Guard against a degenerate fit |
| Cell 4 | `n`, `steps` | 2000, 252 | Lower for speed, raise for accuracy |
| Cell 7 | `T`, `n` | 0.25, 200,000 | Most expensive cell |
| Cell 8 | `horizon` | 63 | Trading days to forecast |
| Cell 8 | `n` | 20,000 | Paths for the fan chart |

## Interpreting the outputs

- **Fan chart (Cell 8):** The red dashed line is the expected vol path, decaying toward √θ. The bands show the spread of possible vol paths. Wider bands mean larger ξ.
- **Half-life of vol shocks:** `ln(2) / κ` years. A small κ means vol shocks fade slowly.
- **Heston vs GARCH (Cell 9):** Heston starts from the 21-day realised variance, which lags. GARCH starts from the latest conditional variance. Both should converge toward their own long-run levels.
- **India VIX (Cell 10):** VIX is *implied* volatility and usually sits above realised vol because of the variance risk premium. Do not expect the Heston curve to match it.
- **Smile (Cell 7):** A downward skew with ρ < 0 mirrors typical equity index behaviour, but the level and slope here come from historical calibration, not market quotes.

## Limitations

- **No option-price calibration.** Parameters come from returns, not from the NSE option chain.
- **Rough variance proxy.** The overlapping 21-day window makes the proxy highly autocorrelated, which biases κ downward. Weekly (non-overlapping) sampling, GARCH or a realised-kernel estimate would be better.
- **Physical vs risk-neutral measure.** The notebook uses `r` as the drift in simulation, so it works under a risk-neutral setup while calibrating on historical data. Treat forecasts as illustrative.
- **Euler discretisation error.** Small, but present, especially when the Feller condition fails.
- **Holidays ignored** in the forecast date axis.
- **Data quality.** Yahoo Finance data can have gaps or revisions.
- **No backtest.** Forecast accuracy is not evaluated out of sample.

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| Empty `df` or download error | Yahoo rate limit or network issue | Retry, or upgrade `yfinance` with `%pip install -U yfinance` |
| `close` is a DataFrame, not a Series | yfinance returns a MultiIndex | `.squeeze()` is already applied, make sure it was not removed |
| κ looks tiny or huge | Noisy variance proxy | Use a longer history, weekly sampling or a different estimator |
| `NaN` in the smile | `brentq` cannot invert deep OTM/ITM prices | Narrow the strike range or increase the number of paths |
| `^INDIAVIX` returns nothing | Ticker unavailable on Yahoo | Cell 10 handles this and skips the VIX point |
| Cell 7 is slow or runs out of memory | 200,000 paths × 63 steps | Reduce `n` to 50,000 |
| `arch` import error | Not installed in the active kernel | Run `%pip install arch` and restart the kernel |

## Possible extensions

- Calibrate to the NSE option chain (Zerodha Kite API, NSE website or a data vendor) using a characteristic-function pricer and `scipy.optimize.least_squares`.
- Add a rolling out-of-sample backtest: refit on data to date *t*, forecast 21 days, compare with realised vol.
- Replace the variance proxy with a realised-kernel or intraday-based estimate.
- Use a higher-order or exact scheme (Andersen QE) for variance simulation.
- Add jumps (Bates model) for sharper short-term skew.
- Price Nifty options (calls, puts, strangles and so on) under the fitted model.

## Disclaimer

This notebook is for education and research. It is not financial advice, and model outputs should not be used on their own for trading decisions.
