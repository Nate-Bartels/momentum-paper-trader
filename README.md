# Momentum Paper-Trading System

A fully automated, rules-based momentum strategy that trades **simulated money only** in an
Alpaca paper account for six months, then reports whether it beat SPY and MTUM after accounting for risk.

> **No real money, ever.** The broker client (`mtrader/broker.py`) has the paper endpoint
> `https://paper-api.alpaca.markets` hard-coded. It refuses to start if any other trading URL is
> configured, and it refuses to send orders unless the account number is a paper account (`PA…`).
> There is no code path to Robinhood or to any live brokerage.

## Why this platform

| Option | Verdict |
|---|---|
| **Alpaca paper trading** ✅ | Free; full REST API for orders, positions and account; free historical daily bars (SIP, all US stocks, adjusted for splits and dividends); market clock and holiday calendar; real stop orders. It behaves like a real broker (opening fills, gaps, partial fills), which a home-made simulator would only approximate. |
| QuantConnect | Excellent backtesting, but unattended paper trading needs a paid live node (the free tier has 0 live nodes; the Researcher tier is about $84/month). It would also mean rewriting everything in LEAN. |
| Investopedia simulator | No official API. Scraping the website would be unreliable and against its terms, so it can't run unattended. |
| Custom simulator | Not needed: Alpaca already provides a simulated broker with real market data. |

**Scheduler and hosting:** GitHub Actions runs the engine on GitHub's servers on a cron schedule, so your PC
can be off. After every run, the state (trades, decisions, equity) is committed back to the repository, which
gives a complete audit trail. The dashboard is a static page served by GitHub Pages. Cost: **$0**. A public
repo has unlimited Actions minutes. A private repo uses about 400 of the 2,000 free minutes a month, but
Pages on a private repo requires GitHub Pro.

## How it works

```
mtrader/
  broker.py        Alpaca PAPER client (orders, positions, clock, calendar, daily bars) + retry/backoff
  indicators.py    3/6/12-1 month returns, relative strength vs SPY, 20/50/200d MAs, ATR, 52w-high proximity, volume surge
  strategy.py      ranking, entry rules, exits, stops, sizing, sector/correlation limits, market regime (pure functions)
  risk.py          hard pre-trade checks: no duplicates, no oversizing, no shorting, no margin, position and exposure caps
  engine.py        live orchestration: reconcile → validate data → decide → check → place orders → maintain stops
  backtest.py      event-driven backtester that calls the SAME strategy functions as the live engine
  storage.py       state/ files (atomic writes); alerts.py (webhook alerts); report.py (dashboard + report)
scripts/           build_universe, fetch_history, research (backtests), freeze, verify_setup
config/            universe.csv (S&P 1500 + GICS sectors), universe_extra.csv (watchlist), strategy.toml (FROZEN)
state/             written by the engine: trades.csv, orders.jsonl, decisions/, equity.csv, runs.jsonl, alerts.jsonl …
docs/              generated dashboard (index.html) and report.md, served by GitHub Pages
```

**Daily cycle** (all times are handled in America/New_York; the engine checks Alpaca's clock and calendar,
so weekends, holidays and half-days are handled automatically):

| UTC cron | What happens |
|---|---|
| 08:17, 10:17, 12:20, 13:05 | **Decision run** (before the open). The engine loads the previous session's *completed* daily bars, checks they are fresh and complete, then computes exits, regime trims, monthly trims and (on the first session of each week) new entries. It places **market-on-open** orders. Signals from day *t*'s close are executed at day *t+1*'s open, exactly as in the backtest. |
| 14:50, 17:30 | Reconciles fills, logs each one with its reason, and places or raises a **GTC stop order** on every position. If both pre-open runs were missed, the decision is made now with regular market orders. After 15:30 ET it waits for the next session. |
| 21:20, 22:40 | **End of day.** Records an equity snapshot and dividend-adjusted SPY/MTUM benchmarks, then rebuilds the dashboard. |
| 23:00 | **Watchdog.** Fails, which makes GitHub e-mail you, if no successful run has happened in about 30 hours. |

Every run is idempotent. Decisions are made at most once per session, and client order IDs are deterministic,
so Alpaca rejects accidental duplicates. If data is stale or incomplete, the engine places **no** orders,
raises an alert and retries at the next scheduled run. The resting stop orders at the broker keep protecting
positions in the meantime.

## Setup (about 15 minutes, done once)

1. **Alpaca paper account.** Sign up at alpaca.markets (no funding or brokerage application is needed for
   paper-only use). In the dashboard, switch to **Paper Trading**, open the paper account settings and
   **reset the balance to $100,000**, then generate **paper API keys**.
2. **Check the keys locally (optional):**
   ```powershell
   $env:ALPACA_API_KEY_ID="PK..."; $env:ALPACA_API_SECRET_KEY="..."; python scripts/verify_setup.py
   ```
3. **GitHub repository.** Create a new repo (public is recommended; see the cost note above) and push this folder to it.
4. **Secrets and variables.** In the repo, go to *Settings → Secrets and variables → Actions*:
   - Secrets: `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`. Optional: `ALERT_WEBHOOK_URL`, which can be an
     ntfy.sh topic URL such as `https://ntfy.sh/<random-topic>` for phone push notifications, or a Discord or
     Slack webhook.
   - Variable: `TRADING_MODE` = `active`.
5. **Permissions.** Under *Settings → Actions → General → Workflow permissions*, choose **Read and write**.
6. **Dashboard.** Under *Settings → Pages*, set Source to *Deploy from a branch*, branch `main`, folder `/docs`.
7. **Start.** Under *Actions → trade → Run workflow*, use mode `run`. The first decision run starts the
   six-month clock. The test ends automatically on the same date six months later: the engine liquidates,
   records the final result and stops trading.

## Monitoring

- **Dashboard:** `https://<your-user>.github.io/<repo>/`. It shows value, P&L, returns against SPY and MTUM,
  the equity curve, drawdown, daily/weekly/monthly returns, holdings, the full trade history with the reason
  for every trade, the latest rankings, the watchlist reassessment, the run log, alerts and the backtest.
- **Is it running?** The green or red health pill at the top of the dashboard, the *Actions* tab (every run is
  listed), and `state/runs.jsonl`. GitHub e-mails you whenever a run or the watchdog fails.
- **Kill switch:** set the repo variable `TRADING_MODE` to `paused` (no new orders; stops stay in place),
  `liquidate` (sell everything), or `active`. To stop everything at once, disable the *trade* workflow.

## Strategy and research

The full results are in `results/` and on the dashboard. Selection protocol: variants were compared on
**2006–2015 (training)**, confirmed on **2016–2020 (validation)**, and the chosen variant was then run
on **2021–Nov 2026** (not a clean out-of-sample test: see the correction in results/RESEARCH.md). The parameters are frozen in `config/strategy.toml`. Every trade
records the strategy fingerprint it was made under, and `CHANGES.md` logs any change made during the test.

**Known limitations:** the universe is today's S&P 1500, which creates survivorship bias. To account for this,
the strategy is also compared with an equal-weight portfolio of the same universe. Earnings and fundamental
momentum were not tested because no free, point-in-time fundamentals source is reliable enough. Six months is
far too short to prove an edge.

## Re-running the research

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt pytest lxml
.venv\Scripts\python scripts/build_universe.py      # refresh S&P 1500 list + sectors
.venv\Scripts\python scripts/fetch_history.py       # ~1 hour, research data only
.venv\Scripts\python scripts/research.py            # ~10 minutes
.venv\Scripts\python -m pytest -q
```
