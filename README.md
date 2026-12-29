# Quantitative Analysis Portfolio

A public portfolio of reproducible quantitative research, with clear questions, documented methods, and honest out-of-sample evaluation.

The portfolio homepage is `index.html`, styled with `styles.css`. To publish it with GitHub Pages after merging the portfolio PR, open **Settings → Pages**, choose **Deploy from a branch**, then select **main** and **/(root)**.

## Project 1: Forecasting short-term realized volatility

**Question:** Do lagged price and volume features improve forecasts of the next five trading sessions' realized volatility compared with a simple 20-session historical-volatility baseline?

This project compares:
- A **baseline**: trailing 20-session standard deviation of daily log returns.
- A **Ridge regression** model: lagged returns, absolute returns, rolling volatility, 20-session momentum, and volume changes.

The target is the annualized root mean square of the next five daily log returns. All features are known at the forecast date. Evaluation uses five expanding-window time-series folds with a five-session gap, so future observations do not enter training labels at the fold boundary.

### Run it

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Activate the virtual environment, then:
python -m pip install -r requirements.txt
python src/volatility_forecast.py --ticker SPY --start 2005-01-01
```

The script downloads adjusted daily prices through `yfinance`, prints out-of-fold MAE, RMSE, and R² for both forecasts, and writes:
- `outputs/volatility_forecast_metrics.csv`
- `outputs/volatility_forecast_predictions.csv`
- `outputs/volatility_forecast.png`

Use `--ticker`, `--start`, and `--output-dir` to change the symbol, history start date, or output location. Results can vary as the data provider revises its history.

### Sample run

SPY data retrieved on 2026-12-29 produced 4,555 out-of-fold forecasts from 2008-11-17 through 2026-12-28.

| Forecast | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| 20-session volatility baseline | 0.05854 | 0.09161 | 0.303 |
| Ridge regression | 0.04981 | 0.07733 | 0.504 |

In this run, Ridge reduced MAE by 14.9% and RMSE by 15.6% relative to the baseline. These are descriptive results from one dataset and evaluation design; they do not establish that the improvement will persist or can be traded.

### Method and interpretation

The walk-forward predictions are generated only for held-out periods. MAE and RMSE compare forecast errors in annualized volatility units; R² is reported as a descriptive measure and can be negative. The model is useful only if it improves on the baseline out of sample, and even then the result does not establish a tradable edge. This is an exploratory modeling exercise, not investment advice.

### Data and limitations

The example uses SPY adjusted daily market data retrieved at run time with the open-source `yfinance` Python package. The repository does not commit downloaded market data. Check the data provider's terms and availability before reuse. This single-asset historical study does not model execution, transaction costs, portfolio constraints, or changing market regimes. It should not be used to make investment decisions.
