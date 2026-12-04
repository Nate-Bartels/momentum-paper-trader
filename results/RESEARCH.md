# Strategy research summary (frozen 2026-12-02, fingerprint eb20d9bc7cb6)

Data: 1,505 current S&P 1500 + watchlist stocks, daily, split/dividend-adjusted, 2004–2026-11-30.
Execution model: signal at close, fill at next open ± 10 bps; stops fill at min(stop, open) − 10 bps.
Protocol: 28 variants × {train 2006–2015, validation 2016–2020}; top-4 by train Sharpe → best validation Sharpe
(must beat baseline). The chosen variant was run once on 2021-01 → 2026-11 (out-of-sample).

Disclosure: round 1 (single-rule changes to the proposal) selected "15% trailing stop", whose out-of-sample run
was viewed (CAGR +2.1% vs SPY +13.8%). Round 2 (looser exits) was then added after a sanity check
showed tight stops and 50-day exits were whipsawing winners. Round 2 was still selected on 2006–2020 data only,
but the OOS period is no longer perfectly untouched. Treat the OOS figures as slightly optimistic.

| Period | Strategy CAGR | SPY CAGR | Equal-wt universe | Max DD | Sharpe | 6-mo windows beating SPY |
|---|---:|---:|---:|---:|---:|---:|
| Train 2006–2015 | +1.7% | +7.1% | +10.9% | −38% | 0.19 | 44% |
| Validation 2016–2020 | +31.2% | +15.5% | +17.3% | −23% | 1.16 | 69% |
| **Out-of-sample 2021–2026** | **+3.9%** | **+13.8%** | +13.1% | −41% | 0.29 | 44% |
| Full 2006–2026 | +9.5% | +10.7% | +12.8% | −42% | 0.46 | 50% |

Original proposal (10% stop, 2-day 50d exit, 60% weak cap) out-of-sample: CAGR +3.4%, Sharpe 0.26, max DD −37%.

What the research says:
* No configuration showed a reliable edge over SPY. The strategy is extremely streaky: +63% in 2020 and 2024,
  −21% in 2025 and −25% in 2006. In about half of all 6-month windows it beats SPY, so a single 6-month test is
  close to a coin flip, with roughly twice SPY's volatility.
* Tight exits hurt: a 10% fixed stop and the "2 closes below the 50d MA" rule cut winners during normal pullbacks.
  Wider exits (a 25% catastrophic stop plus exiting when the stock drops out of the top 20% by momentum rank)
  did better in both training and validation.
* The market-regime filter is the most useful risk control. Going to cash when SPY is below its 200d MA
  roughly halved drawdowns in 2008 and 2022.
* Volatility-adjusted ranking, ATR stops, risk-based sizing, a volume factor and breakout confirmation did not
  consistently help.
* Higher costs matter: at 25 bps slippage, CAGR falls by about 1.5–2 points a year.
* Earnings momentum was not tested because no free point-in-time fundamentals source was available. The
  universe is survivorship-biased, which flatters all stock-level results, including the equal-weight control.

**Correction (2026-12-03):** the 2021–2026 period was viewed several times during development (a partial-data
smoke test, round 1, the baseline and round 2), so it is not a clean out-of-sample test. The regime-filter
effect, measured afterwards on the frozen rules (worst drop within the year, with vs without the filter):
2008 −3.5% vs −63.0%; 2022 −18.8% vs −26.5%.
