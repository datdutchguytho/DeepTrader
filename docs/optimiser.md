# Trade Advisor: what to buy and sell now

Code: `src/stockml/portfolio/advisor.py` · dashboard page **7 · Trade Advisor**

> A research tool, not investment advice. The forecasts are only as good as their
> out-of-sample rank IC (Results page), and that is small on real stocks.

The **Strategy Backtest** page backtests a strategy over a whole period. The **Trade Advisor** answers a
single question for one day: *given my money, my trading costs and what I already hold,
what should I hold now, and is switching worth it?*

## Inputs

| Input | Used for |
|---|---|
| models to blend | the ranking signal (rank z-scores averaged, as on the Portfolio page) |
| decision date | normally the newest day ("live": features known, outcome not yet) |
| new cash | added to the value of your current holdings = the money to allocate |
| cost (bps) | proportional cost of every trade: spread + commission |
| fixed fee per trade | e.g. a broker's minimum commission |
| holding period | days until you decide again; costs are paid once, returns earned over the period |
| risk limit | maximum volatility (deterministic) or maximum CVaR (probabilistic) |
| max weight, cash, whole shares | portfolio limits |
| current portfolio | shares per ticker, typed in or imported from a broker export (below) |

Training now also forecasts the **newest day** in the dataset (split `live`, saved in
`predictions.parquet` and `live_distribution.parquet`). For advice about tomorrow, update the
dataset and train again; older experiments only reach the last test day.

## Current portfolio: import and holdings outside the dataset

**Trade Republic.** In the app: Profile → Account statements → Transaction export, whole
period, CSV (an Excel copy of the same table works too). Each row is a booking; trades are
`category = TRADING`, `type = BUY / SELL` (savings plans and saveback are BUYs), `symbol` is
the ISIN and `shares` the quantity. A position is bought − sold per ISIN; positions sold to
zero disappear. The cash balance is estimated as the sum of `amount` minus fees plus taxes:
compare it with the app before using it as *new cash*.

Other brokers: any CSV/Excel with an ISIN or ticker column and a quantity column is read
(column names in English, German, Dutch or French; `;` and decimal commas are fine). With a
buy/sell column it is read as transactions, without one as a list of positions.

**ISIN → ticker.** The dataset uses tickers, brokers use ISINs. In order: the map you saved
before (`data/isin_map.csv`, written when you click *Use these holdings*), a built-in list of
common ETFs (e.g. `IE00B4L5Y983` → `EUNL.DE`), then *Look up missing tickers online*, which asks
[OpenFIGI](https://www.openfigi.com/api) and prefers a ticker in the dataset, then a US listing,
then a European exchange (Yahoo suffixes `.DE`, `.AS`, `.L`, ...). The ticker column stays
editable; clear it to leave a position out.

**Holdings outside the dataset** (index ETFs, stocks of other markets, crypto) have no
forecast. Once their prices are saved (*Fetch prices*: Yahoo, adjusted for dividends,
converted to USD like the stocks, stored with the benchmarks) they are:

* **valued**: part of the money in total, so weights and the budget are right;
* **in the risk**: their returns enter the PCA factor model, so the limit sees, e.g., that a
  world ETF already moves with US large caps (with `risk_model: factorvae` the PCA model is
  used instead, as FactorVAE has no exposures for them);
* **never traded**: their weight is fixed in every choice (even above *max weight*), and their
  expected return is 0 (no view).

Without saved prices they are ignored, as before, and listed in the notes.

## Step 1 · Expected returns over the holding period

A model predicts tomorrow. Holding for $h$ days earns what the signal still says about
days $2, 3, \dots, h$, which is usually much less. The optimiser measures this on the
validation period:

$$
IC(k) = \text{rank IC of today's signal with the return } k+1 \text{ days later}, \qquad
\mu_i = \Big(\sum_{k=0}^{h-1} IC(k)\Big)\, \sigma_i\, z_i \quad \text{(Grinold)}
$$

If the cumulative IC is $\le 0$ the expected returns are zero and the result is the lowest-risk
portfolio (mostly cash when cash is allowed).

## Step 2 · Risk: deterministic vs probabilistic

| | Deterministic | Probabilistic |
|---|---|---|
| models | anything that gives a score | plus a distribution model (`garch`, `gru_t`, `factorvae`, ...) |
| volatility per stock | last 60 days | the model's forecast for that day |
| tails | normal | the model's Student-t degrees of freedom |
| co-movement | PCA factors of 250 days | PCA, or FactorVAE's learned factors for that day |
| expected return | Grinold from the scores | Grinold, or the distribution model's own mean × persistence |
| risk measured as | variance (closed form) | simulated outcomes |
| risk limit | volatility ≤ limit | **CVaR 5%** ≤ limit: average loss in the worst 5% of outcomes |
| optimisation | quadratic (mean-variance) | linear programme (Rockafellar & Uryasev, 2000) |

Why CVaR for the probabilistic case: two portfolios with the same volatility can have very
different crash risk. With fat tails (low degrees of freedom) and a common "stress" shock
that hits all stocks on the same day, the simulated worst 5% is worse than a normal
distribution suggests, and the optimiser holds less of the stocks that cause it.

The simulation (both modes, so the choices can be compared on equal terms): for each of
2000 scenarios and each day of the holding period, draw factor shocks (shared by all stocks
through their exposures) and stock-specific shocks, Student-t where the model gives tails;
add the expected returns.

## Step 3 · Costs and the decision to switch

$$
\max_w \; (\mu - r_{\text{cash}})^\top w - c \sum_i \lvert w_i - w_{\text{now},i}\rvert
\quad \text{s.t.} \quad \text{risk}(w) \le \text{limit}, \quad 0 \le w_i \le w_{\max}, \quad \sum_i w_i \le 1
$$

($= 1$ when cash is not allowed). The exact problem, in both modes, is in
[How the portfolio is optimised](optimisation.md).

* Proportional costs are inside the optimisation, so it only trades where the expected gain
  over the holding period beats the cost.
* A **fixed fee** cannot be put in a convex problem. After each solve, any trade whose
  expected gain does not cover the fee (or is below *Skip trades below*) is cancelled, and the
  rest is optimised again.
* `max weight` limits buying. A position you already hold that is bigger may be kept.
* Rounding to whole shares, and fees, come out of the cash.

The page compares four choices on the same simulated outcomes:

| Choice | Meaning |
|---|---|
| do nothing | current holdings, new cash stays cash |
| keep holdings, invest new cash | no sales: the new cash is invested around what you hold |
| rebalance (cost-aware) | the optimum above: may sell, but only where it pays |
| full switch to ideal | the best portfolio if trading were free, then paying the full costs to get there |

**Switch** is recommended when the cost-aware rebalance has a higher expected profit after
costs than not switching *and* ends ahead in more than half of the simulated outcomes. The
table shows expected profit, volatility, VaR and CVaR, costs, and that probability. The
histogram shows the whole distribution of profit or loss per choice. The efficient frontier
shows how much expected return each extra unit of risk buys.

## Outlook: the chance of a profit

Under the advice, the page simulates the recommended portfolio (and, if you hold stocks, *do
nothing*) bought now and **held without trading** for 1 week to 6 months, and shows the
distribution of the profit, the chance of a profit, the expected and median profit, the 5%
worst case and the chance of losing more than 10%, plus how these develop day by day.

Each of the $n$ simulated paths draws daily returns $\varepsilon_{i,s}$ from a risk model
(factor shocks with a common stress variable, Student-$t$ stock shocks). By default this is a
distribution model trained in the experiment (GARCH if there is one), **also when the advice
used the deterministic method**: that method's normal shocks make crashes too rare, so the
worst cases would look too mild. *Risk and tails from* on the page chooses the model; the
expected returns stay the advice's.
With $m_i$ the money in stock $i$, $c$ the cash, $C$ the trading costs, $\mu_i$ the expected
return over the holding period of $H$ days, $d$ the assumed daily market growth and $r$ the
interest rate per year, the profit after $t$ trading days is

$$
P_t = \sum_i m_i \Big( \sum_{s=1}^{t} \varepsilon_{i,s} + \mu_i \frac{\min(t, H)}{H} + d\,t \Big)
      - C + c\, r\, \frac{t}{252},
$$

and the chance of a profit is the share of paths with $P_t > 0$. Two assumptions matter:

* **The models' edge is used up after the holding period.** Their forecasts are measured
  (by the IC) only up to $H$ days, so a longer period adds risk but no more edge. In reality
  you would rebalance in between, which the Strategy Backtest simulates.
* **Market growth $d$.** The models rank stocks against each other; they say nothing about
  the market as a whole. *Long-run average* sets $d$ to the average daily return of an
  equal-weight portfolio of the stocks up to the decision date. A dataset of today's
  companies overstates it (the ones that failed are missing), so *none* ($d = 0$) is the
  cautious choice.

Returns are added up rather than compounded, as in the advice's own simulation; over a few
months the difference is small.

## Your currency: euros for US stocks

A euro investor holding US stocks earns the stock's return **and** the dollar's move against
the euro. With *Your currency* = EUR every price is multiplied by the exchange rate of its day,

$$P^{\text{EUR}}_{i,t} = P^{\text{USD}}_{i,t}\,X_t,\qquad
1+r^{\text{EUR}}_{i,t} = (1+r^{\text{USD}}_{i,t})(1+f_t),$$

where $X_t$ is euros per dollar and $f_t$ its daily change. Because the prices themselves are
converted, everything downstream is in euros: holdings' values, realised volatility, the PCA
risk model (the dollar shows up as a common factor of all US stocks), the simulated outcomes,
CVaR, the outlook and the backtest. A distribution model's volatility forecast (made in
dollars) is converted as

$$\sigma^2_{\text{EUR}} = \sigma^2_{\text{USD}} + \sigma_f^2 + 2\beta_i\sigma_f^2,$$

with $\sigma_f$ the exchange rate's volatility and $\beta_i$ the stock's sensitivity to it over
the last 250 days.

* **Where the rate comes from.** Data page → 📏 Benchmarks → Yahoo, ticker `EURUSD=X`
  (dollars per euro; it is inverted automatically), or a CSV saved under that name.
* **Conversion cost.** *Currency conversion (bps)* is added to every trade's proportional cost.
  0 for Trade Republic: US stocks are bought in euros on its venue and the conversion is in
  the spread. Brokers that convert automatically typically charge 15-50 bps.
* **Benchmarks** in the Strategy Backtest are converted when they are listed in dollars (SPY,
  URTH) and kept as they are when listed in euros (IWDA.AS, VWCE.DE).
* The Trade Republic preset sets EUR; choose *the stocks' (USD)* to switch the conversion off.

## Limits

* Prices are the last close in the dataset; real fills differ (spread, market impact).
* Cash earns the interest rate you set (or the ECB rate with the Trade Republic preset); no taxes; long only.
* A model's IC on the validation period is an estimate; with a few hundred days it is noisy,
  and it is the single biggest driver of how aggressively the optimiser trades.

## References

* Rockafellar, R.T., Uryasev, S. (2000). Optimization of conditional value-at-risk. *J. Risk* 2.
* Grinold, R., Kahn, R. (2000). *Active Portfolio Management*, 2nd ed.
* Gârleanu, N., Pedersen, L. (2013). Dynamic trading with predictable returns and transaction costs. *J. Finance* 68.
* Markowitz, H. (1952). Portfolio selection. *J. Finance* 7.

## Interest on cash

`cash_rate` (per year): money left in cash earns it over the holding period, so a stock is
only bought if its expected return beats the cash rate, and the outcomes of each choice
include the interest. The **Trade Republic** preset fills in today's ECB deposit rate.
