# Quant Portfolio Analytics

A full-stack web application for quantitative portfolio analysis. Enter a set of holdings and it pulls live market data, computes risk-adjusted performance metrics, runs mean-variance optimization to trace the efficient frontier, and backtests the optimized allocation against both your original weights and the S&P 500.

![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![React](https://img.shields.io/badge/React-18-61dafb)
![TypeScript](https://img.shields.io/badge/TypeScript-5.5-3178c6)
![Tests](https://img.shields.io/badge/tests-273%20passing-2fbf71)

---

## What it does

The tool is built around one argument: **mean-variance optimization looks impressive in-sample and mostly fails out-of-sample.** Everything below either demonstrates that or quantifies how much to trust any given number.

### The headline result

A walk-forward test re-fits each allocation rule at every rebalance using only data available at that time, holds the weights forward through returns the optimizer has never seen, lets them drift with the market in between, and charges transaction costs on the turnover this generates.

On a typical five-stock portfolio over five years, max-Sharpe optimization scores about **1.39 in-sample and 0.87 out-of-sample**, and loses to naive equal weighting — reproducing DeMiguel, Garlappi & Uppal (2009). Estimation error in expected returns swamps the benefit of optimizing over them, and the optimizer's 0.82x annual turnover pays for the privilege. Risk parity and hierarchical risk parity, neither of which needs a return forecast, come out on top.

The in-sample backtest is still shown alongside it, precisely so the gap is visible.

### The principled repair

If historical means are the problem, the fix is to stop estimating them. **Black-Litterman** reverse-optimizes the market's own capitalization weights into the returns the market must already be assuming — no sample means anywhere — and then moves off that prior only as far as an explicit view at an explicit confidence justifies.

Views are entered as sentences, absolute ("AAPL returns 12% a year") or relative ("AAPL beats XOM by 9%"), each with a confidence slider mapped through Idzorek's method onto the view-uncertainty matrix. With no views the posterior is exactly the prior and the optimum is the market portfolio.

The claim is then tested rather than asserted: the equilibrium prior runs as its own row in the walk-forward table, with historical cap weights reconstructed as `shares × price` so there is no lookahead. On a five-year book it lands around Sharpe 1.01 against 0.74 for both max-Sharpe variants — better than optimizing over historical means, still short of equal weight.

### Correlation under stress

A single correlation matrix averaged over the whole sample is the most misleading number in portfolio analysis. Splitting by the benchmark's return decile shows why: average pairwise correlation on a typical five-stock book runs **0.03 in calm markets and 0.23 in the worst decile**, so the diversification the average implies is largely absent on the days it is supposed to matter. Rendered as calm and stressed matrices side by side with a delta view, plus per-asset downside and upside betas.

The split is by benchmark return, not portfolio return — conditioning on the portfolio's own losses would be circular.

### Statistical inference

Every headline metric is a point estimate from one finite, non-normal, autocorrelated sample:

- **Probabilistic Sharpe ratio** (Bailey & López de Prado) — probability the true Sharpe exceeds zero, with the estimator's standard error widened for skew and kurtosis.
- **Deflated Sharpe ratio** — the same test against the Sharpe a *lucky* search would produce. Sweeping 25 frontier portfolios and reporting the best is multiple hypothesis testing, and the expected maximum under a null of no skill is the honest benchmark.
- **Stationary bootstrap** (Politis & Romano) — 2,000 block resamples for a confidence interval on the Sharpe that preserves volatility clustering, rather than an IID bootstrap that would come out artificially narrow.
- **Jarque-Bera** normality test on the return distribution.

### Risk decomposition

- **Ledoit-Wolf shrinkage**, implemented from the closed-form optimal intensity rather than imported — no hyperparameter, no cross-validation, and guaranteed well-conditioned.
- **Marchenko-Pastur denoising** — random-matrix theory gives the eigenvalue distribution of a correlation matrix built from pure noise, so anything inside the bulk can be flattened before the matrix is inverted.
- **Euler risk contributions** — weight is not risk; a 25% position in AAPL routinely carries 35% of portfolio volatility.
- **Meucci's effective number of bets** — exponential entropy of variance shares across principal components. Five correlated holdings frequently score below 1.5.
- **Equal-risk-contribution (risk parity)** weights, solved as a constrained least-squares problem.

### Conditional volatility

- **GARCH(1,1)** fitted by maximum likelihood, written from the log-likelihood rather than imported from `arch`, with a mean-reverting forecast and shock half-life.
- **EWMA** (RiskMetrics, λ = 0.94).
- **Engle's ARCH-LM test**, which is the diagnostic that justifies fitting a conditional model at all.

### Tail risk, validated

- **Cornish-Fisher modified VaR**, correcting the normal quantile for skew and fat tails.
- **Rolling out-of-sample VaR backtest** with **Kupiec** proportion-of-failures and **Christoffersen** independence tests, plus the joint conditional-coverage test. Each day's VaR is estimated from prior data only, so this measures how the model would actually have performed.

### Factor attribution

Multi-factor regression against market, size, value, momentum, quality and low-volatility spreads built from liquid ETFs, with **Newey-West** HAC standard errors implemented by hand. Single-index Jensen's alpha credits the manager for every style tilt in the book; this separates the tilts from what is left over.

### AI Portfolio Strategist

A multi-agent financial advisor, adapted from Google's [ADK financial-advisor sample](https://github.com/google/adk-samples/tree/main/go/agents/financial-advisor), running as a separate Go service (`agent/`). Ask about one ticker and a coordinator orchestrates four Gemini-backed personas in sequence:

- **Data Analyst** — calls this repo's own `/api/ticker/{ticker}/metrics` endpoint (price, volatility, drawdown, factor loadings, ML regime label) as a function tool, so every downstream persona argues from the same real numbers rather than the model's training data.
- **Growth Strategist**, **Macro Risk Assessor**, **Value Investor** — each takes a stance grounded in the data analyst's output, with instructions enforcing zero filler and a number behind every claim.

The FastAPI backend proxies `/api/advisor/*` to the Go service's SSE API, so the browser only ever talks to one origin.

### Also included

Risk metrics (Sharpe, Sortino, max drawdown, VaR/CVaR, beta, alpha), the efficient frontier with the current portfolio plotted against it, a correlation heatmap, an underwater plot, sector composition, shareable URLs, and **PDF export** via a print stylesheet — charts stay vector, not screenshots.

---

## Architecture

```
backend/          FastAPI service
  app/
    main.py         API routes and request orchestration
    data.py         yfinance price fetching, TTL-cached
    metrics.py      risk metrics via empyrical
    optimize.py     efficient frontier via PyPortfolioOpt
    backtest.py     in-sample cumulative growth
    schemas.py      Pydantic request/response models
    advanced.py     orchestrates the blocks below, each degrading independently
    risk_stats.py   PSR, DSR, stationary bootstrap, Cornish-Fisher,
                    Kupiec, Christoffersen, Newey-West
    risk_model.py   Ledoit-Wolf, Marchenko-Pastur, Euler risk
                    contributions, effective bets, risk parity
    volatility.py   GARCH(1,1) MLE, EWMA, ARCH-LM
    walkforward.py  out-of-sample rolling backtest with turnover costs
    factors.py      multi-factor regression on ETF spreads
    regimes.py      correlation and beta split by market regime
    blacklitterman.py  equilibrium prior, views, posterior frontier
    broker.py       Alpaca paper-trading client and rebalance order diffing
    ticker_metrics.py  single-ticker snapshot for the AI advisor's data analyst
    advisor.py      proxies /api/advisor/* to the Go agent service's SSE API
  tests/            seeded numerics tests plus HTTP contract tests

frontend/         React + TypeScript + Vite
  src/
    App.tsx       layout and API integration
    components/   builder, metrics grid, charts, analytics panels, AdvisorPanel

agent/            Go ADK multi-agent financial advisor (separate service)
  main.go           coordinator wiring, launched via ADK's web/api launcher
  agents/           data analyst + growth/macro/value personas, prompts
  agents/quantmetrics/  function tool calling the backend's ticker snapshot
```

A single `POST /api/analyze` call returns metrics, optimization results, and the backtest together, so the UI renders in one round trip. Price downloads are cached for an hour to stay well within Yahoo Finance's rate limits.

### Tech stack

| Layer | Choice |
|---|---|
| API | FastAPI, Pydantic v2, Uvicorn |
| Quant | PyPortfolioOpt, empyrical, pandas, NumPy |
| Data | yfinance (Yahoo Finance, no API key required) |
| Frontend | React 18, TypeScript, Vite, Recharts |

---

## Running locally

Requires Python 3.12 and Node 18+.

**Backend**

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000 --no-proxy-headers
```

**Frontend** (in a second terminal)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev server proxies `/api` to the backend on port 8000, so no CORS setup is needed in development. Analytics run with no token. Paper trading stays locked until you export `BROKER_API_TOKEN` (and the Alpaca paper keys) on the API and paste that token into the panel.

---

## API

### `POST /api/analyze`

```json
{
  "holdings": [
    { "ticker": "AAPL", "weight": 0.4 },
    { "ticker": "MSFT", "weight": 0.3 },
    { "ticker": "JNJ",  "weight": 0.3 }
  ],
  "benchmark": "^GSPC",
  "period": "3y"
}
```

Weights must sum to 1.0. `period` accepts any yfinance period string (`1y`, `2y`, `3y`, `5y`, `10y`).

Returns `metrics`, `optimization` (frontier points, optimal weights, correlation matrix), and `backtest` (aligned date and growth series). Typically under a second against warm price data.

### `POST /api/advanced`

Same request body. Returns five independently-degradable blocks — `inference`, `risk_structure`, `volatility`, `walk_forward`, `factors` — each either carrying its payload or `{"available": false, "reason": "..."}`.

Split from `/api/analyze` deliberately: this path fits a GARCH model by maximum likelihood, bootstraps 2,000 resamples, and re-runs six optimizers at every rebalance, so it takes roughly 3-8 seconds. The frontend renders the headline metrics first and streams these in behind them rather than making the fast path wait.

### `POST /api/black-litterman`

Takes the portfolio plus a `views` array — each view `absolute` or `relative`, with a target return and a 0-1 confidence. Returns equilibrium and posterior expected returns, market and posterior-optimal weights, and both frontiers.

### `GET /api/ticker/{ticker}/metrics`

Single-ticker snapshot (not portfolio-shaped): last price, annualized return and volatility, max drawdown, trailing P/E, dividend yield, ML regime classification, and factor loadings. Backs the AI advisor's data analyst persona, and is a plain REST endpoint anyone can call directly.

### `POST /api/advisor/session`, `POST /api/advisor/chat`

Bridge to the Go agent service. `session` creates an ADK session for a `user_id`; `chat` forwards a message over SSE and streams back each persona's response as it's generated. See the AI Portfolio Strategist section above for the agent architecture.

Interactive docs are served at `/docs`.

### Authentication, rate limits, and CORS

Read-only analytics stay public, with no token, so the demo still loads:

- `POST /api/analyze`
- `POST /api/advanced`
- `POST /api/black-litterman`
- `GET /api/ticker/{ticker}/metrics`
- `POST /api/advisor/session` and `POST /api/advisor/chat`
- `GET /health`

`/api/broker/*` is the exception. Those routes can read the paper account and submit orders, so they require `Authorization: Bearer <BROKER_API_TOKEN>`. There is one paper account and no user store, so this is a shared secret rather than a JWT: the token does not identify a person, it only gates the broker. Missing credentials are 401. A wrong token is 403. If `BROKER_API_TOKEN` is unset the routes return 503 and do not fall open.

Submitting an order is unchanged: `POST /api/broker/rebalance/submit` only accepts the order list the caller already previewed and confirmed. It does not recompute weights.

Rate limits are fixed windows per client and per scope. The client is the socket peer unless `TRUSTED_PROXY_HOPS` is set. That value is how many proxies append to `X-Forwarded-For` (set it to `1` on Render). A prepended fake address does not get its own bucket. Uvicorn is started with `--no-proxy-headers`, so it does not rewrite that peer from `X-Forwarded-For` before this code runs. The local default would trust loopback, and the Vite proxy connects from loopback. Defaults are 30/60 for broker routes, 20/60 for compute (`analyze`, `advanced`, `black-litterman`), 60/60 for `GET /api/ticker/{ticker}/metrics`, and 20/60 for the advisor proxy. Ticker lookups are separate so the Go agent's calls from one service IP do not spend the interactive compute budget. Override with `RATE_LIMIT_BROKER`, `RATE_LIMIT_COMPUTE`, `RATE_LIMIT_TICKER`, or `RATE_LIMIT_ADVISOR` set to `COUNT/SECONDS` (for example `10/60`). `0/60` disables that scope. A limited call returns 429 with `Retry-After`. The limiter is in-process, which matches a single Render worker, and expired windows are dropped. Health checks are not limited.

CORS is not authentication. `CORS_ORIGINS` is a comma-separated list of browser origins. When it is unset, `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, and `http://127.0.0.1:4173` are allowed, so `npm run dev` and `npm run preview` keep working. Any other browser origin is rejected. Requests with no `Origin` header (curl, the Go agent) are unaffected.

The React paper-trading panel does not call the broker until it has a token. Paste `BROKER_API_TOKEN` into the panel (stored in `sessionStorage` for that tab) or set `VITE_BROKER_API_TOKEN` at frontend build time. The Vite variable is inlined into the JavaScript bundle, so anyone who can load the site can read it. Leave it unset on a public deploy and paste the token when you want the panel.

---

## Testing

Python 3.12, from `backend/`:

```bash
pip install -r requirements-dev.txt
ruff check app tests
mypy app
python -m pytest tests/ -q --cov=app --cov-report=term-missing --cov-fail-under=85
```

273 tests. Coverage of `app` is 89.7%, and pytest fails if it drops under 85%. `ruff` is the linter. `mypy` typechecks `app` with `check_untyped_defs` on. Libraries that do not ship stubs (pandas, scipy, yfinance, PyPortfolioOpt, scikit-learn, empyrical) are ignored as imports; the rest of our code is not. CI runs the same three commands on Python 3.12, then `npm run build` in `frontend/`. Python 3.13 is not used because the pinned pandas and numpy wheels do not install on it.

The numerics tests are seeded. They are written against closed forms and known-parameter simulations rather than recorded outputs, so a failure is a real regression:

- GARCH is fitted to simulated paths with known ω, α, β and checked for parameter recovery.
- Risk contributions are asserted to sum exactly to portfolio volatility (Euler's theorem), and denoising to preserve the trace of the correlation matrix.
- Newey-West standard errors are checked to collapse to White's HC0 at zero lags, and to widen under injected autocorrelation.
- Kupiec's statistic is asserted against its closed form at the zero-exception and all-exception boundaries.
- Effective bets is checked to equal *n* for uncorrelated assets and 1 for perfectly correlated ones.
- The walk-forward engine is tested for **no lookahead**: rewriting the tail of the price history must leave the earliest out-of-sample block bit-identical.
- Black-Litterman is checked against its own boundaries: no views leaves the posterior exactly equal to the prior, full confidence binds the view exactly, and zero confidence leaves the prior untouched.
- Regime correlation is checked on synthetic data with a deliberately elevated tail correlation, and downside/upside capture is checked to recover a known ratio.

HTTP tests use FastAPI's `TestClient` with yfinance, Alpaca, and the advisor proxy stubbed, so the suite stays offline. They cover validation errors, degraded advanced blocks, broker auth (401 without a token, 403 with the wrong one, 503 when the server token is unset), rate limits, and CORS.

---

## Deployment

`render.yaml` is a Render Blueprint that provisions both services and wires them together — the frontend receives the API's hostname automatically via `VITE_API_BASE`, so there is no URL to hardcode.

1. Sign in at [render.com](https://render.com) with GitHub.
2. **New → Blueprint**, select this repository, and apply.

Render builds `quant-portfolio-api` (Python web service), `quant-financial-advisor` (the Go agent, Docker), and `quant-portfolio-web` (static site). On the free tier the API sleeps after ~15 minutes idle, so the first request after a pause takes roughly 50 seconds to wake it.

**AI Portfolio Strategist (required for that panel to work):** the Go agent calls Gemini and needs an API key, set on the **`quant-financial-advisor`** service (Render dashboard → service → Environment — not in `render.yaml`):

- `GOOGLE_API_KEY` — a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey). The free tier is rate-limited (5 requests/minute at time of writing); a paid key removes that ceiling.

Without it set, the agent service starts but every chat turn returns a "quota exceeded" or auth error, and the panel surfaces that error inline rather than hanging.

**Paper trading (optional, and locked until you set a token):** `/api/broker/*` requires a bearer token in addition to the Alpaca paper keys. Set these on **`quant-portfolio-api`** (Render dashboard, or the `sync: false` entries in `render.yaml`). Do not commit the values.

- `BROKER_API_TOKEN`: long random string. Until this is set, every broker route returns 503 and will not read balances or place orders. Analytics keep working.
- `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`: a paper key pair. Until these are set, an authenticated broker call returns 503.
- `CORS_ORIGINS`: the blueprint sets `https://quant-portfolio-web.onrender.com`. If the static site uses another hostname, add it (comma-separated) or the browser will block the API. Until it includes the site you actually serve, the deployed UI cannot call the API.
- `TRUSTED_PROXY_HOPS`: set to `1` on Render so the rate limit uses the proxy-appended client address. Leave it unset when the API is reached directly. The blueprint sets `1`.
- `RATE_LIMIT_BROKER`, `RATE_LIMIT_COMPUTE`, `RATE_LIMIT_TICKER`, `RATE_LIMIT_ADVISOR`: optional `COUNT/SECONDS` overrides. Ticker defaults to 60/60 so advisor tool calls do not share the 20/60 compute budget.

On **`quant-portfolio-web`**, `VITE_BROKER_API_TOKEN` is optional and is inlined into the bundle at build time. Leave it unset unless you accept that anyone who loads the site can read the token. With it unset, the paper-trading panel stays locked until someone pastes the same `BROKER_API_TOKEN` into the form. A change to that variable needs a frontend rebuild.

Generate a *paper* key pair from the Alpaca dashboard, not a live one. Alpaca issues separate key pairs for its paper and live endpoints, and live keys will not authenticate against paper. The client (`backend/app/broker.py`) hardcodes Alpaca's paper endpoint (`paper=True`) regardless of which keys are supplied, so no env var can point this feature at a live account.

**What breaks until the new variables are set:**

- `CORS_ORIGINS` missing or wrong: the deployed site's browser calls fail CORS. Local `npm run dev` still works, because the default allows the Vite origin.
- `BROKER_API_TOKEN` missing: paper trading returns 503. The rest of the API is unchanged.
- `VITE_BROKER_API_TOKEN` missing: the public panel shows an unlock form instead of account balances. Nothing else in the UI changes.
- Alpaca keys missing: same as before, broker calls 503 after the token check passes.

To deploy elsewhere, the frontend is a plain static bundle (`npm run build` → `dist/`) for Vercel, Netlify, or any static host — set `VITE_API_BASE` to the API's URL at build time. The backend runs on anything that hosts a Python web service, including the included `Dockerfile`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT --no-proxy-headers
```

---

## Notes and limitations

Mean-variance optimization is highly sensitive to its return estimates. Because expected returns come from historical means, the "optimal" weights describe what would have worked over the lookback window, not what will work going forward. Rather than leave that as a caveat, the walk-forward test measures it: the gap between in-sample and out-of-sample Sharpe *is* the cost of the assumption, and it is usually large enough that equal weighting wins.

The frontier is therefore presented as a diagnostic of the current allocation, not a recommendation.

Known limitations of the analysis itself:

- **Factor proxies are ETF spreads, not the Fama-French research factors.** They are tradeable, which makes the residual alpha more meaningful, but they are noisier and the ETFs carry their own fees and tracking error.
- **Marchenko-Pastur denoising assumes many assets and many observations.** With a handful of holdings the bulk edge is indicative rather than reliable, and the UI says so.
- **A single walk-forward path is one sample.** It shows what happened over one history, not a distribution of outcomes; combinatorially-purged cross-validation would be the stronger design.
- **GARCH(1,1) assumes Gaussian innovations,** which understates the tails it is being used to model. A Student-t or skewed-t likelihood would fit daily equity returns better.
- **Transaction costs are a flat 10bps on turnover** — no market impact, no bid-ask modelling, no borrow costs.
- **The market-implied risk aversion is inflated by the 0% risk-free rate.** δ = (market return − rf) / variance, so with rf pinned at zero a strong bull window pushes δ into the 4-9 range and the equilibrium returns scale with it. They are meaningful as *relative* magnitudes and as a prior to be updated, not as forecasts.
- **Idzorek confidence is calibrated for absolute views.** A relative view at 50% confidence moves the posterior far less than an absolute one, because omega for a spread scales with the spread's variance. Both endpoints still behave correctly; the panel says so rather than hiding it.
- Metrics use a 0% risk-free rate. Long-only, fully-invested constraints apply (no shorting or leverage).

Educational project — not investment advice.
