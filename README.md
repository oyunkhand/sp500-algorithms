# S&P 500 algorithms

29 trading algorithms for S&P 500 stocks, from linear models and neural networks to clusters, Kalman filters and minimum-variance portfolios, tested on data up to December 2026 with costs, a look-ahead audit and placebo markets.

**Main result: none of them beat holding SPY, and the best score is no better than luck would give.** The repository documents a careful negative result. It is research code, not investment advice.

![Best result against placebo markets](figures/placebo.png)

The best of 28 variants (`blend_24_v2`) had an alpha t-ratio of 2.56 in 2010-2018. The same search in 20 placebo markets, where nothing can be predicted, found 2.56 or more in 4 of them. The 95% bar was 3.41. After 2018 the alpha of the winner was close to zero.

## Results

After costs, July 2010 to December 2026.

| Algorithm | Return | Sharpe | Drawdown | Alpha t | Sharpe 2019-22 | Sharpe 2023-26 |
|---|--:|--:|--:|--:|--:|--:|
| **SPY** | 15.0% | 0.88 | -34% |  | 0.66 | 1.19 |
| [`minimum_variance`](algorithms/minimum_variance.py) | 3.3% | 0.48 | -19% | 0.66 | 0.28 | 0.37 |
| [`blend_27`](algorithms/blend_27.py) | 2.4% | 0.45 | -16% | 1.14 | 0.19 | -0.03 |
| [`minimum_variance_v2`](algorithms/minimum_variance_v2.py) | 3.1% | 0.45 | -17% | 0.89 | 0.32 | 0.00 |
| [`minimum_variance_v3`](algorithms/minimum_variance_v3.py) | 2.5% | 0.38 | -18% | 0.66 | 0.33 | 0.05 |
| [`blend_24_v2`](algorithms/blend_24_v2.py) | 1.8% | 0.38 | -16% | 1.36 | -0.06 | -0.07 |
| [`three_layers`](algorithms/three_layers.py) | 2.8% | 0.33 | -19% | 2.71 | 0.34 | -0.25 |
| [`blend_24`](algorithms/blend_24.py) | 1.5% | 0.31 | -16% | 1.08 | 0.00 | 0.00 |
| [`gradient_boosting_v2`](algorithms/gradient_boosting_v2.py) | 0.9% | 0.15 | -19% | 0.04 | 0.34 | 0.61 |
| [`partial_least_squares`](algorithms/partial_least_squares.py) | 1.4% | 0.12 | -33% | -0.47 | 0.31 | 0.08 |
| [`residual_trend_filter_v2`](algorithms/residual_trend_filter_v2.py) | 1.0% | 0.06 | -42% | 0.57 | -0.10 | 0.32 |
| [`lasso`](algorithms/lasso.py) | 0.7% | 0.05 | -40% | -0.35 | 0.18 | 0.10 |
| [`gradient_boosting`](algorithms/gradient_boosting.py) | 0.3% | 0.03 | -34% | -0.44 | 0.16 | 0.13 |
| [`neural_network`](algorithms/neural_network.py) | -0.1% | -0.01 | -36% | -0.93 | 0.29 | -0.01 |
| [`partial_least_squares_v2`](algorithms/partial_least_squares_v2.py) | -0.1% | -0.01 | -19% | 0.74 | -0.40 | -0.01 |
| [`winner_classifier`](algorithms/winner_classifier.py) | -0.4% | -0.03 | -40% | -0.79 | 0.23 | -0.06 |
| [`ridge`](algorithms/ridge.py) | -0.4% | -0.03 | -39% | -0.95 | 0.22 | -0.02 |
| [`winner_classifier_v2`](algorithms/winner_classifier_v2.py) | -0.2% | -0.04 | -22% | 0.05 | -0.35 | 0.18 |
| [`random_features_kernel`](algorithms/random_features_kernel.py) | -0.5% | -0.08 | -27% | -0.73 | 0.52 | -0.51 |
| [`residual_trend_filter`](algorithms/residual_trend_filter.py) | -1.8% | -0.10 | -56% | 0.48 | -0.24 | -0.01 |
| [`random_forest`](algorithms/random_forest.py) | -1.2% | -0.10 | -42% | -0.64 | 0.16 | -0.20 |
| [`cluster_momentum`](algorithms/cluster_momentum.py) | -2.0% | -0.11 | -50% | 0.11 | -0.11 | -0.31 |
| [`online_experts`](algorithms/online_experts.py) | -2.6% | -0.17 | -53% | -1.02 | 0.14 | -0.33 |
| [`random_forest_v2`](algorithms/random_forest_v2.py) | -1.2% | -0.17 | -32% | -0.99 | -0.39 | 0.23 |
| [`market_regimes`](algorithms/market_regimes.py) | -3.1% | -0.20 | -60% | -0.74 | 0.19 | -0.50 |
| [`lasso_v2`](algorithms/lasso_v2.py) | -2.0% | -0.21 | -50% | -0.54 | -0.53 | 0.57 |
| [`state_neighbours_v2`](algorithms/state_neighbours_v2.py) | -3.6% | -0.35 | -53% | -1.46 | -0.24 | -0.51 |
| [`calendar_seasonality`](algorithms/calendar_seasonality.py) | -4.0% | -0.38 | -63% | -1.73 | -0.59 | 0.19 |
| [`state_neighbours`](algorithms/state_neighbours.py) | -6.8% | -0.40 | -77% | -1.31 | -0.32 | -0.92 |
| [`pca_reversal`](algorithms/pca_reversal.py) | -5.9% | -1.04 | -64% | -4.78 | -1.13 | -0.90 |

Return is per year and drawdown is the worst loss from a peak.

<details>
<summary><b>What each algorithm does</b></summary>

- [`minimum_variance`](algorithms/minimum_variance.py): the long-only portfolio with the lowest predicted variance, from a Ledoit-Wolf covariance matrix, hedged with SPY by its past beta.
- [`blend_27`](algorithms/blend_27.py): three quarters or so in the minimum-variance book of cash-rich companies, the rest in the latent-factor book: the mean of the risk-balanced blend and the minimum-variance book.
- [`minimum_variance_v2`](algorithms/minimum_variance_v2.py): same minimum-variance portfolio, but only among companies with above-median free cash flow yield, so that calm stocks are not bought at any price.
- [`minimum_variance_v3`](algorithms/minimum_variance_v3.py): minimum-variance portfolio among companies that are above the median on the mean of two ranks, free cash flow yield and low share issuance, hedged with SPY.
- [`blend_24_v2`](algorithms/blend_24_v2.py): the minimum-variance book and the latent-factor book, sized so that each contributes the same past risk.
- [`three_layers`](algorithms/three_layers.py): three layers: accounts choose the companies, correlation spreads the weights, average stock variance sets the size.
- [`blend_24`](algorithms/blend_24.py): half in the minimum-variance book of cash-rich companies hedged with SPY, half in the long-short book of the latent-factor model on company accounts.
- [`gradient_boosting_v2`](algorithms/gradient_boosting_v2.py): boosted trees on a three-month horizon with averaged forecasts, ranked inside volatility groups.
- [`partial_least_squares`](algorithms/partial_least_squares.py): three latent factors chosen to covary with next month's return.
- [`residual_trend_filter_v2`](algorithms/residual_trend_filter_v2.py): the drift filter with a slower gain and ranks inside volatility groups.
- [`lasso`](algorithms/lasso.py): sparse linear model: the same features, but a lasso penalty keeps only the strongest.
- [`gradient_boosting`](algorithms/gradient_boosting.py): boosted shallow trees on the 19 features.
- [`neural_network`](algorithms/neural_network.py): the average of three small neural networks (16 and 8 units) on the 19 features.
- [`partial_least_squares_v2`](algorithms/partial_least_squares_v2.py): latent factors from company accounts only, on a three-month horizon.
- [`winner_classifier`](algorithms/winner_classifier.py): logistic regression that predicts whether a stock lands in the top or the bottom fifth next month, ignoring the middle.
- [`ridge`](algorithms/ridge.py): linear regression with a ridge penalty on 19 ranked price and account features.
- [`winner_classifier_v2`](algorithms/winner_classifier_v2.py): the classifier on account features only, on a three-month horizon, ranked inside volatility groups.
- [`random_features_kernel`](algorithms/random_features_kernel.py): Kernel regression through 300 random Fourier features and a ridge penalty.
- [`residual_trend_filter`](algorithms/residual_trend_filter.py): a Kalman filter estimates each stock's current drift after removing the market.
- [`random_forest`](algorithms/random_forest.py): a forest of random trees (extra trees) on the 19 features.
- [`cluster_momentum`](algorithms/cluster_momentum.py): groups stocks into 20 clusters by the correlation of their returns, then buys stocks of the clusters with the best past 6 months and shorts those of the worst.
- [`online_experts`](algorithms/online_experts.py): treats the 19 signals as experts and updates their weights every month by exponentiated gains.
- [`random_forest_v2`](algorithms/random_forest_v2.py): random trees on a three-month horizon with averaged forecasts, ranked inside volatility groups so that the book does not bet on risky against calm stocks.
- [`market_regimes`](algorithms/market_regimes.py): a three-state Gaussian mixture on market volatility and trend.
- [`lasso_v2`](algorithms/lasso_v2.py): lasso on a three-month horizon, with the last three forecasts averaged, to cut turnover.
- [`state_neighbours_v2`](algorithms/state_neighbours_v2.py): state-weighted signals, ranked inside volatility groups.
- [`calendar_seasonality`](algorithms/calendar_seasonality.py): ranks stocks by their average return in the same calendar month of the past five years.
- [`state_neighbours`](algorithms/state_neighbours.py): finds the 24 past months whose market state (volatility, trend, dispersion, bond trend) is closest to now, and weights each of the 19 signals by its average payoff in those months.
- [`pca_reversal`](algorithms/pca_reversal.py): statistical arbitrage: removes 10 principal components from the past year's returns and bets against each stock's 5-day residual move.

</details>

Alpha is the return that holding SPY, TLT and GLD does not explain. Most algorithms are long-short, so Sharpe and alpha are fairer comparisons with SPY than the raw return. All periods are in [`algorithms/metrics.csv`](algorithms/metrics.csv).

## Run

```bash
pip install -r requirements.txt
python score.py algorithms/minimum_variance.py --audit
python placebo.py algorithms/minimum_variance.py algorithms/lasso_v2.py --worlds 20
python -m pytest -q tests
```

The first run downloads about 290 MB of public data into `data/`.

## Write your own

```python
PARAMS = {"window": 252}

def weights(d, p):
    momentum = d["ret"].rolling(p["window"]).sum().where(d["member"])
    top = (momentum.rank(axis=1, pct=True) > 0.9).astype(float)
    return top.div(top.sum(axis=1).clip(lower=1), axis=0)
```

Save it as a file in `algorithms/` and score it. Row `t` may use data up to the close of day `t`. `d` holds `ret`, `member`, `dollar_volume`, `etf` and the company accounts `net_income`, `operating_cash_flow`, `capex`, `revenue`, `operating_income`, `total_assets`, `total_debt`, `buybacks`, `dividends_paid`, `shares` and `market_cap`.

## Method

- **Timing.** Signal at one close, trade at the next close, first return the day after that.
- **Costs.** 0.05% of each dollar traded, and 0.5% a year on short positions.
- **Universe.** Companies count only on days when they were in the index. Companies that failed or left are included.
- **Accounts.** Yearly figures as first filed with the SEC, used from the first trading day after the filing. Later restatements are ignored. Coverage is 98% of company-days in 2012-2018, and lower in 2010-2011.
- **Learning models.** Refit every 12 months on past months only.
- **Placebo markets.** The surprises of each day keep or flip their sign at random, for all stocks together. Volatility, correlations and buy-and-hold returns stay, and predictability disappears.

## Limits

- 2010-2018 was used to design the algorithms and choose the winner. The years 2019-2026 were looked at more than once, so they are not an untouched test. Only new days are.
- `three_layers` came from an earlier search that chose it on 2010-2014 and looked at 2015-2018. Its alpha t-ratio does not count that search, and it lost money in 2023-2026.
- The tests can miss real effects. With a planted signal worth 10% a year between the top and the bottom fifth, four of the models reached a mean t-ratio of only 1.0 to 2.0.
- In the placebo test shown above, algorithms that use prices only were scored from 2004. `placebo.py` scores all of them from July 2010, so its numbers differ slightly.
- Accounts are yearly. Quarterly reports, book equity and gross profit are missing.

## Data

- Prices and index membership: [Johnbrick123/sp500-data](https://github.com/Johnbrick123/sp500-data)
- Company accounts, derived from SEC filings: [loosygoosie/sec-dataset](https://github.com/loosygoosie/sec-dataset)

The data are downloaded from these sources and not included here.

## License

The code is released under the [MIT License](LICENSE). The downloaded data keep the terms of their own sources.
