import { useEffect, useRef, useState } from "react";
import type { MarketPulseItem } from "../types";

const REFRESH_MS = 60_000;

export default function MarketPulse({ apiBase }: { apiBase: string }) {
  const [items, setItems] = useState<MarketPulseItem[]>([]);
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null);
  const [flash, setFlash] = useState(false);

  // Avoids a flash animation on the very first load, when there's nothing to
  // compare the new numbers against.
  const loadedOnce = useRef(false);

  useEffect(() => {
    let cancelled = false;

    const load = async () => {
      try {
        const res = await fetch(`${apiBase}/api/market/pulse`);
        if (!res.ok || cancelled) return;
        const body = await res.json();
        setItems(body.items ?? []);
        setUpdatedAt(new Date());
        if (loadedOnce.current) {
          setFlash(true);
          setTimeout(() => setFlash(false), 600);
        }
        loadedOnce.current = true;
      } catch {
        // Transient hiccup — keep showing the last good snapshot.
      }
    };

    load();
    const id = setInterval(load, REFRESH_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [apiBase]);

  if (items.length === 0) return null;

  return (
    <div className={`market-pulse ${flash ? "flash" : ""}`}>
      {items.map((it) => (
        <span className="pulse-item" key={it.symbol}>
          <span className="pulse-label">{it.label}</span>
          <span className="pulse-price">{it.price.toLocaleString()}</span>
          <span className={`pulse-change ${it.change_pct >= 0 ? "good" : "bad"}`}>
            {it.change_pct >= 0 ? "▲" : "▼"} {Math.abs(it.change_pct).toFixed(2)}%
          </span>
        </span>
      ))}
      {updatedAt && (
        <span className="pulse-updated">
          Updated {updatedAt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
        </span>
      )}
    </div>
  );
}
