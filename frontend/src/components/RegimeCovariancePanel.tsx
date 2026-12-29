import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { RegimeCovariance } from "../types";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export default function RegimeCovariancePanel({ rc }: { rc: RegimeCovariance }) {
  if (!rc.available) {
    return (
      <div className="panel">
        <h2>Regime-Blended Risk</h2>
        <p className="panel-sub">{rc.reason}</p>
      </div>
    );
  }

  const {
    tickers,
    level_names,
    current_regime,
    current_regime_probabilities,
    blended_volatility,
    flat_volatility,
    max_correlation_shift,
  } = rc;

  const volData = tickers.map((t) => ({
    ticker: t,
    blended: blended_volatility[t],
    flat: flat_volatility[t],
  }));

  return (
    <div className="panel">
      <h2>Regime-Blended Risk</h2>
      <p className="panel-sub">
        A covariance matrix averaged over the whole lookback window pretends the calmest and most
        stressed days share one correlation structure. This blends a separate covariance per
        unsupervised regime by today's probability of being in each one, so the risk model used
        right now reacts to what kind of market today resembles.
      </p>

      <div className="stat-strip">
        <div>
          <div className="stat-label">Current regime</div>
          <div className="stat-value">{current_regime}</div>
        </div>
        {level_names.map((name) => (
          <div key={name}>
            <div className="stat-label">{name} probability</div>
            <div className="stat-value">{pct(current_regime_probabilities[name])}</div>
          </div>
        ))}
        <div>
          <div className="stat-label">Max correlation shift</div>
          <div className="stat-value">{pct(max_correlation_shift)}</div>
        </div>
      </div>

      <h3 className="sub-heading">Blended versus flat volatility</h3>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={volData} margin={{ top: 8, right: 16, bottom: 4, left: 4 }}>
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
              name === "blended" ? "Regime-blended volatility" : "Flat whole-sample volatility",
            ]}
          />
          <Bar dataKey="flat" fill="#dc5454" name="flat" radius={[3, 3, 0, 0]} />
          <Bar dataKey="blended" fill="#4f7cff" name="blended" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
      <p className="chart-note">
        The largest off-diagonal correlation entry moves by {pct(max_correlation_shift)} between
        the flat whole-sample covariance and today's regime-blended one — the single number that
        says whether today's regime actually changes the risk picture, or whether the long-run
        average still holds.
      </p>
    </div>
  );
}
