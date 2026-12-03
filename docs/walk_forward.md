# Walk-forward testing

One train / validation / test split gives one test period. A year in which a model looks
good can be a lucky year. **Walk-forward testing** retrains every model on earlier periods
and tests each on the period that follows it, so you get several test periods, all truly
out-of-sample.

## How to turn it on

Set `walk_forward_folds` (Train page → *How the days are split* → *walk forward folds*, or
`data: {walk_forward_folds: 4}` in a config). With $K$ folds every model is trained $K$
times, so a run takes about $K$ times as long.

## How the folds are made

The last fold is the ordinary split. Each earlier fold moves the test window back by one
test period; its validation period sits just before its test, and it trains on everything
before that (a growing window):

```
fold 1: [train ..........][valid][test 1]
fold 2: [train ....................][valid][test 2]
fold K: [train ..............................][valid][test K]   <- the ordinary split
```

The test windows are as long as the ordinary test period and follow each other without a
gap, so together they cover $K \times$ the test period. Between the periods sit
`embargo_days`, as usual. A fold needs at least 120 training days; folds that don't fit
are skipped (the Train page's checks tell you beforehand).

Market features are standardised again for every fold with its own training days, so no
fold sees statistics of the future. Stock features and labels are standardised per day
across stocks, which never looks ahead.

## What you get

On the **Results** page, the period *walk-forward (all test periods)* scores the
predictions of all folds as **one long test**: the same tables and charts as for the test
period, with $K$ times as many days. The t-statistic of the mean rank IC grows roughly with
the square root of the number of days,

$$
t = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}} \sqrt{n_{\text{days}}},
$$

so a real but small edge that was invisible in one year can become clear over four, and a
lucky year gets diluted.

**Skill per test period** shows the rank IC of every model in every fold. A model whose IC
is positive in most periods is more trustworthy than one with a large IC in a single
period.

Each fold's training curves are kept in `runs/<experiment>/<model>/folds/<k>/`; the
combined tables are `walk_forward_*.parquet` and the predictions (with the fold number)
`walk_forward_predictions.parquet`. The Strategy Backtest and the Trade Advisor still use
the ordinary split (the last fold's model).

## Monitor page

During walk-forward training the model's row shows *fold k/K* next to the epoch, and the
progress covers all folds. *Finish now* ends the current fold's training (keeping its best
epoch) and the next fold starts normally; *Skip* abandons the model.
