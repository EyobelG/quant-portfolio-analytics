import { FormEvent, useEffect, useRef, useState } from "react";
import type {
  BrokerAccount,
  BrokerOrder,
  DriftRow,
  Holding,
  OrderResult,
  RebalancePreview,
} from "../types";

const money = (v: number) =>
  v.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

// Optional build-time token. It is baked into the static bundle, so leave it
// unset on a public site and paste the token into the panel instead.
const BUILD_TOKEN = (import.meta.env.VITE_BROKER_API_TOKEN ?? "").trim();
const STORAGE_KEY = "quantfolio.brokerToken";

function readSessionToken(): string {
  try {
    return (sessionStorage.getItem(STORAGE_KEY) ?? "").trim();
  } catch {
    return "";
  }
}

function initialToken(): string {
  return readSessionToken() || BUILD_TOKEN;
}

async function readBody(res: Response): Promise<Record<string, unknown>> {
  let parsed: unknown;
  try {
    parsed = await res.json();
  } catch {
    if (!res.ok) return {};
    throw new Error(`Request failed (${res.status}): response was not JSON`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    if (!res.ok) return {};
    throw new Error(`Request failed (${res.status}): response was not a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

// Below this, a diff is normal day-to-day price noise, not something worth
// interrupting the user over.
const DRIFT_ALERT_THRESHOLD = 5;

export default function BrokerPanel({
  holdings,
  period,
  apiBase,
}: {
  holdings: Holding[];
  period: string;
  apiBase: string;
}) {
  const [account, setAccount] = useState<BrokerAccount | null>(null);
  const [configured, setConfigured] = useState(true);
  const [preview, setPreview] = useState<RebalancePreview | null>(null);
  const [results, setResults] = useState<OrderResult[] | null>(null);
  const [orders, setOrders] = useState<BrokerOrder[]>([]);
  const [drift, setDrift] = useState<DriftRow[]>([]);
  const [previewing, setPreviewing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [token, setToken] = useState(initialToken);
  const [draft, setDraft] = useState("");
  const [authRejected, setAuthRejected] = useState(false);
  const [configDetail, setConfigDetail] = useState<string | null>(null);
  // Lock hides the build-time token too, so a pasted replacement can take over.
  const [suppressed, setSuppressed] = useState(false);
  // Bumped on lock and unlock. Responses from an older generation are ignored,
  // so a preview that was in flight cannot come back after the panel locks.
  const generation = useRef(0);
  // Stays set until the HTTP call finishes, including across lock and unlock,
  // so a second paper order cannot be sent while the first is still in flight.
  const submitInFlight = useRef(false);
  const activeToken = suppressed ? "" : token;
  const notified = useRef(new Set<string>());

  const loadDrift = async (gen: number) => {
    if (!activeToken) return;
    try {
      const res = await fetch(`${apiBase}/api/broker/drift`, {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify({
          holdings: holdings.filter((h) => h.ticker.trim() !== ""),
          period,
        }),
      });
      if (gen !== generation.current) return;
      if (res.status === 401 || res.status === 403) {
        rejectToken();
        return;
      }
      if (res.status === 503 || !res.ok) return;
      const body = await readBody(res);
      if (gen !== generation.current) return;
      const rows: DriftRow[] = Array.isArray(body.drift) ? (body.drift as DriftRow[]) : [];
      setDrift(rows);

      if (typeof Notification !== "undefined" && Notification.permission === "granted") {
        for (const row of rows) {
          if (Math.abs(row.drift_pct) >= DRIFT_ALERT_THRESHOLD && !notified.current.has(row.ticker)) {
            notified.current.add(row.ticker);
            new Notification(`${row.ticker} has drifted ${row.drift_pct.toFixed(1)}pts from target`, {
              body: `Target ${row.target_pct.toFixed(1)}% · Actual ${row.actual_pct.toFixed(1)}% — consider rebalancing.`,
            });
          }
        }
      }
    } catch {
      // Non-fatal — the drift row in the table just stays stale.
    }
  };

  const authHeaders = (json: boolean): HeadersInit => {
    const headers: Record<string, string> = {};
    if (json) headers["Content-Type"] = "application/json";
    if (activeToken) headers.Authorization = `Bearer ${activeToken}`;
    return headers;
  };

  const rejectToken = () => {
    setAuthRejected(true);
    setAccount(null);
    setPreview(null);
    setConfigured(true);
  };

  const loadAccount = async (gen: number) => {
    if (!activeToken) return;
    try {
      const res = await fetch(`${apiBase}/api/broker/account`, { headers: authHeaders(false) });
      if (gen !== generation.current) return;
      if (res.status === 401 || res.status === 403) {
        rejectToken();
        return;
      }
      if (res.status === 503) {
        const body = await readBody(res);
        if (gen !== generation.current) return;
        setConfigured(false);
        setConfigDetail(typeof body.detail === "string" ? body.detail : null);
        return;
      }
      if (!res.ok) throw new Error(`Request failed (${res.status})`);
      const accountBody = await readBody(res);
      if (gen !== generation.current) return;
      if (typeof accountBody.equity !== "number") {
        throw new Error("Broker account response was missing balances");
      }
      setAccount(accountBody as unknown as BrokerAccount);
      setConfigured(true);
      setAuthRejected(false);
      setConfigDetail(null);
    } catch {
      // A transient Alpaca hiccup should not block the rest of the page. The
      // "Preview rebalance" button surfaces the same error if it recurs.
    }
  };

  const loadOrders = async (gen: number) => {
    if (!activeToken) return;
    try {
      const res = await fetch(`${apiBase}/api/broker/orders`, { headers: authHeaders(false) });
      if (gen !== generation.current) return;
      if (res.status === 401 || res.status === 403) {
        rejectToken();
        return;
      }
      if (!res.ok) return;
      const body = await readBody(res);
      if (gen !== generation.current) return;
      setOrders(Array.isArray(body.orders) ? (body.orders as BrokerOrder[]) : []);
    } catch {
      // Non-fatal. The history table just stays empty.
    }
  };

  useEffect(() => {
    if (!activeToken) return;
    const gen = generation.current;
    loadAccount(gen);
    loadOrders(gen);
    if (typeof Notification !== "undefined" && Notification.permission === "default") {
      Notification.requestPermission();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [apiBase, activeToken]);

  const unlock = (event: FormEvent) => {
    event.preventDefault();
    const next = draft.trim();
    if (!next) return;
    generation.current += 1;
    try {
      sessionStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Private mode can reject sessionStorage. The in-memory token still works.
    }
    setSuppressed(false);
    setAuthRejected(false);
    setError(null);
    setPreview(null);
    setToken(next);
    setDraft("");
  };

  const lock = () => {
    generation.current += 1;
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore. Clearing the in-memory token is enough for this page view.
    }
    setSuppressed(true);
    setAuthRejected(false);
    setAccount(null);
    setPreview(null);
    setResults(null);
    setOrders([]);
    setError(null);
    setPreviewing(false);
    setConfigured(true);
  };

  useEffect(() => {
    if (configured && activeToken) loadDrift(generation.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [configured, activeToken, holdings, period]);

  const runPreview = async () => {
    const gen = generation.current;
    setPreviewing(true);
    setError(null);
    setResults(null);
    setPreview(null);
    try {
      const res = await fetch(`${apiBase}/api/broker/rebalance/preview`, {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify({
          holdings: holdings.filter((h) => h.ticker.trim() !== ""),
          period,
        }),
      });
      if (gen !== generation.current) return;
      if (res.status === 401 || res.status === 403) {
        rejectToken();
        return;
      }
      const body = await readBody(res);
      if (gen !== generation.current) return;
      if (!res.ok) {
        throw new Error(
          typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`,
        );
      }
      if (!Array.isArray(body.orders) || typeof body.strategy_label !== "string") {
        throw new Error("Broker preview did not return an order list");
      }
      setPreview(body as unknown as RebalancePreview);
    } catch (e) {
      if (gen === generation.current) {
        setError(e instanceof Error ? e.message : "Something went wrong");
      }
    } finally {
      if (gen === generation.current) setPreviewing(false);
    }
  };

  const submit = async () => {
    if (!preview || submitInFlight.current) return;
    const gen = generation.current;
    const confirmed = preview;
    submitInFlight.current = true;
    setSubmitting(true);
    setError(null);
    try {
      const res = await fetch(`${apiBase}/api/broker/rebalance/submit`, {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify({
          orders: confirmed.orders.map((o) => ({
            ticker: o.ticker,
            side: o.side,
            notional: o.notional,
          })),
        }),
      });
      if (gen !== generation.current) return;
      if (res.status === 401 || res.status === 403) {
        rejectToken();
        return;
      }
      const body = await readBody(res);
      if (gen !== generation.current) return;
      if (!res.ok) {
        throw new Error(
          typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`,
        );
      }
      if (!Array.isArray(body.results)) {
        throw new Error("Broker submit did not return order results");
      }
      setResults(body.results as OrderResult[]);
      setPreview(null);
      loadAccount(gen);
      loadOrders(gen);
    } catch (e) {
      if (gen === generation.current) {
        setError(e instanceof Error ? e.message : "Something went wrong");
      }
    } finally {
      submitInFlight.current = false;
      setSubmitting(false);
    }
  };

  if (!activeToken || authRejected) {
    return (
      <div className="panel">
        <h2>Paper Trading (Alpaca)</h2>
        <p className="panel-sub">
          Broker routes require a bearer token (<code>BROKER_API_TOKEN</code> on the API). The rest
          of this page stays available without one. Paste the token to unlock the panel for this
          browser session. It is kept in session storage and is not written into the page.
        </p>
        {authRejected && (
          <div className="error-box">The server rejected that token. Check that it matches the API.</div>
        )}
        <form className="broker-unlock" onSubmit={unlock}>
          <input
            type="password"
            autoComplete="off"
            placeholder="Broker API token"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            aria-label="Broker API token"
          />
          <button className="primary-btn" type="submit" disabled={draft.trim() === ""}>
            Unlock
          </button>
        </form>
      </div>
    );
  }

  if (!configured) {
    return (
      <div className="panel">
        <h2>Paper Trading (Alpaca)</h2>
        <p className="panel-sub">
          {configDetail ??
            "Not configured on this server. Set BROKER_API_TOKEN plus ALPACA_API_KEY and ALPACA_SECRET_KEY (a paper key pair, not a live one) on the API service."}
        </p>
        <button className="ghost-btn" type="button" onClick={lock}>
          Lock panel
        </button>
      </div>
    );
  }

  return (
    <div className="panel">
      <h2>Paper Trading (Alpaca)</h2>
      <p className="panel-sub">
        Sends real orders to your Alpaca <strong>paper</strong> account — simulated fills, no real
        money. "Preview rebalance" picks whichever allocation currently backtests best
        out-of-sample in the walk-forward test above and diffs it against your paper positions;
        nothing is sent to Alpaca until you confirm.
      </p>

      {account && (
        <div className="finding-box">
          <div className="finding-headline">Paper account</div>
          <p>
            Equity <strong>{money(account.equity)}</strong> · Cash{" "}
            <strong>{money(account.cash)}</strong> · Buying power{" "}
            <strong>{money(account.buying_power)}</strong>
          </p>
        </div>
      )}

      {drift.length > 0 && (
        <div className="matrix-scroll">
          <table className="weights-table">
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Target</th>
                <th>Actual</th>
                <th>Drift</th>
              </tr>
            </thead>
            <tbody>
              {drift.map((d) => (
                <tr key={d.ticker}>
                  <td>{d.ticker}</td>
                  <td className="muted-cell">{d.target_pct.toFixed(1)}%</td>
                  <td className="muted-cell">{d.actual_pct.toFixed(1)}%</td>
                  <td className={Math.abs(d.drift_pct) >= DRIFT_ALERT_THRESHOLD ? "bad" : undefined}>
                    {d.drift_pct >= 0 ? "+" : ""}
                    {d.drift_pct.toFixed(1)}pts
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {error && <div className="error-box">{error}</div>}

      <div className="results-actions" style={{ marginBottom: 16 }}>
        <button className="primary-btn" onClick={runPreview} disabled={previewing || submitting}>
          {submitting ? "Sending order…" : previewing ? "Computing rebalance…" : "Preview rebalance"}
        </button>
        <button className="ghost-btn" type="button" onClick={lock}>
          Lock panel
        </button>
        {preview && (
          <button className="ghost-btn" onClick={submit} disabled={submitting}>
            {submitting ? "Sending…" : "Send to Alpaca (paper)"}
          </button>
        )}
      </div>

      {preview && (
        <>
          <p className="panel-sub">
            Best out-of-sample strategy: <strong>{preview.strategy_label}</strong> (Sharpe{" "}
            {preview.strategy_sharpe.toFixed(2)})
          </p>
          {preview.orders.length === 0 ? (
            <p className="panel-sub">
              Already within a dollar of target on every position — nothing to trade.
            </p>
          ) : (
            <div className="matrix-scroll">
              <table className="weights-table">
                <thead>
                  <tr>
                    <th>Ticker</th>
                    <th>Side</th>
                    <th>Notional</th>
                    <th>Current</th>
                    <th>Target</th>
                    <th>Target weight</th>
                  </tr>
                </thead>
                <tbody>
                  {preview.orders.map((o) => (
                    <tr key={o.ticker}>
                      <td>{o.ticker}</td>
                      <td className={o.side === "buy" ? "good" : "bad"}>{o.side.toUpperCase()}</td>
                      <td>{money(o.notional)}</td>
                      <td className="muted-cell">{money(o.current_value)}</td>
                      <td>{money(o.target_value)}</td>
                      <td className="muted-cell">{pct(preview.target_weights[o.ticker] ?? 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      {results && (
        <>
          <p className="panel-sub">Order results</p>
          <div className="matrix-scroll">
            <table className="weights-table">
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>Side</th>
                  <th>Notional</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {results.map((r, i) => (
                  <tr key={`${r.ticker}-${i}`}>
                    <td>{r.ticker}</td>
                    <td className={r.side === "buy" ? "good" : "bad"}>{r.side.toUpperCase()}</td>
                    <td>{money(r.notional)}</td>
                    <td className={r.status === "failed" ? "bad" : undefined}>
                      {r.error ?? r.status}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {orders.length > 0 && (
        <>
          <p className="panel-sub">Recent orders</p>
          <div className="matrix-scroll">
            <table className="weights-table">
              <thead>
                <tr>
                  <th>Ticker</th>
                  <th>Side</th>
                  <th>Notional</th>
                  <th>Status</th>
                  <th>Submitted</th>
                </tr>
              </thead>
              <tbody>
                {orders.map((o) => (
                  <tr key={o.id}>
                    <td>{o.symbol}</td>
                    <td className={o.side === "buy" ? "good" : "bad"}>{o.side.toUpperCase()}</td>
                    <td>{o.notional != null ? money(o.notional) : "—"}</td>
                    <td className="muted-cell">{o.status}</td>
                    <td className="muted-cell">
                      {o.submitted_at ? new Date(o.submitted_at).toLocaleString() : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
