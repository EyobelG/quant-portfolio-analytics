import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { CvarBlock } from "../types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export default function CvarPanel({ cv }: { cv: CvarBlock }) {
  if (!cv.available) {
    return (
      <div className="panel">
        <h2>Tail Risk (CVaR)</h2>
        <p className="panel-sub">{cv.reason}</p>
      </div>
    );
  }

  const { tickers, weights, cvar, var: varValue, alpha, n_tail_observations, percent_contributions,
    min_cvar_weights, min_cvar_expected_return, min_cvar_value } = cv;

  const riskData = tickers.map((t, i) => ({
    ticker: t,
    weight: weights[i],
    cvarShare: percent_contributions[i],
    gap: percent_contributions[i] - weights[i],
  }));

  const weightsData = tickers.map((t, i) => ({
    ticker: t,
    current: weights[i],
    minCvar: min_cvar_weights[i],
    diff: min_cvar_weights[i] - weights[i],
  }));

  return (
    <div className="panel">
      <h2>Tail Risk (CVaR)</h2>
      <p className="panel-sub">
        At the {pct(alpha)} level, this portfolio's worst {n_tail_observations} days averaged a{" "}
        {pct(cvar)} loss (CVaR), versus a {pct(varValue)} threshold (VaR) for entering that tail at
        all. Volatility contribution and tail contribution are different questions — a holding can
        carry an ordinary share of day-to-day variance while still dominating the worst days.
      </p>

      <div className="stat-strip">
        <div>
          <div className="stat-label">CVaR (Expected Shortfall)</div>
          <div className="stat-value">{pct(cvar)}</div>
        </div>
        <div>
          <div className="stat-label">VaR</div>
          <div className="stat-value">{pct(varValue)}</div>
        </div>
        <div>
          <div className="stat-label">Confidence level</div>
          <div className="stat-value">{pct(1 - alpha)}</div>
        </div>
      </div>

      <h3 className="sub-heading">Capital weight versus CVaR contribution</h3>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={riskData} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
          <CartesianGrid stroke="#2a3142" strokeDasharray="3 3" />
          <XAxis dataKey="ticker" stroke="#8b95ab" tick={{ fontSize: 12 }} />
          <YAxis
            stroke="#8b95ab"
            tick={{ fontSize: 11 }}
            tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
          />
          <Tooltip
            contentStyle={{ background: "#161b26", border: "1px solid #2a3142", borderRadius: 8 }}
            formatter={(v: number, name: string) => [
              pct(v),
              name === "weight" ? "Capital weight" : "CVaR contribution",
            ]}
          />
          <Bar dataKey="weight" fill="#4f7cff" name="weight" radius={[3, 3, 0, 0]} />
          <Bar dataKey="cvarShare" fill="#dc5454" name="cvarShare" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-note">
        {riskData
          .filter((r) => r.gap > 0.1)
          .map((r) => r.ticker)
          .join(", ") || "No holding"}{" "}
        carries a CVaR share meaningfully larger than its capital weight — the names disproportionately
        present on the worst days, not just on an average one.
      </p>

      <h3 className="sub-heading">Current weights versus the minimum-CVaR portfolio</h3>
      <div className="matrix-scroll">
        <table className="weights-table">
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Current weight</th>
              <th>Min-CVaR weight</th>
              <th>Difference</th>
            </tr>
          </thead>
          <tbody>
            {weightsData.map((r) => (
              <tr key={r.ticker}>
                <td className="ticker-cell">{r.ticker}</td>
                <td>{pct(r.current)}</td>
                <td>{pct(r.minCvar)}</td>
                <td className={r.diff > 0.02 ? "good" : r.diff < -0.02 ? "bad" : "muted-cell"}>
                  {r.diff >= 0 ? "+" : ""}
                  {pct(r.diff)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-note">
        The minimum-CVaR portfolio — solved directly on the historical return scenarios via the
        Rockafellar-Uryasev linear program, with no covariance matrix and no normality assumption —
        has a CVaR of {pct(min_cvar_value)} and an expected annual return of{" "}
        {pct(min_cvar_expected_return)}, versus {pct(cvar)} CVaR for the current allocation.
      </p>
    </div>
  );
}
