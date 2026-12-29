import { useEffect, useState } from "react";
import { Line, LineChart, ResponsiveContainer } from "recharts";
import type { MacroSeries } from "../types";

export default function MacroPanel({ apiBase }: { apiBase: string }) {
  const [series, setSeries] = useState<MacroSeries[]>([]);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(`${apiBase}/api/macro`);
        if (!res.ok || cancelled) return;
        const body = await res.json();
        setSeries(body.series ?? []);
        setUpdatedAt(new Date());
      } catch {
        if (!cancelled) setError(true);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [apiBase]);

  if (error || series.length === 0) return null;

  return (
    <div className="panel">
      <h2>Macro Backdrop</h2>
      <p className="panel-sub">
        Fed funds rate, 10-year Treasury yield, unemployment, and CPI year-over-year, via FRED.
        {updatedAt && (
          <span className="muted-cell"> Updated {updatedAt.toLocaleDateString()}.</span>
        )}
      </p>
      <div className="metrics-grid">
        {series.map((s) => (
          <div className="metric-card" key={s.series_id}>
            <div className="metric-label">{s.label}</div>
            <div className="metric-value">
              {s.latest.toFixed(2)}
              {s.unit}
            </div>
            {s.change_1y !== null && (
              <div className={`metric-hint ${s.change_1y >= 0 ? "good" : "bad"}`}>
                {s.change_1y >= 0 ? "+" : ""}
                {s.change_1y.toFixed(2)}
                {s.unit} over 1y
              </div>
            )}
            <div style={{ height: 40, marginTop: 8 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={s.history}>
                  <Line
                    type="monotone"
                    dataKey="value"
                    stroke={s.change_1y !== null && s.change_1y < 0 ? "#f87171" : "#22d3ee"}
                    strokeWidth={1.6}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
