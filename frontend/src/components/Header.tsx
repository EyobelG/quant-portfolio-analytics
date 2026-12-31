import { useEffect, useState } from "react";
import Logo from "./Logo";
import MarketPulse from "./MarketPulse";

const SECTIONS = [
  { id: "metrics", label: "Metrics" },
  { id: "backtest", label: "Backtest" },
  { id: "risk", label: "Risk" },
  { id: "frontier", label: "Frontier" },
  { id: "composition", label: "Composition" },
  { id: "allocation", label: "Allocation" },
  { id: "cvar", label: "Tail Risk" },
  { id: "macro", label: "Macro" },
];

export default function Header({ hasResults, apiBase }: { hasResults: boolean; apiBase: string }) {
  const [active, setActive] = useState<string>("");
  const [menuOpen, setMenuOpen] = useState(false);

  // Highlight the nav link for whichever section is currently in view.
  useEffect(() => {
    if (!hasResults) {
      setActive("");
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (visible) setActive(visible.target.id);
      },
      { rootMargin: "-96px 0px -55% 0px", threshold: [0.15, 0.4, 0.75] }
    );

    const nodes = SECTIONS.map((s) => document.getElementById(s.id)).filter(
      (n): n is HTMLElement => n !== null
    );
    nodes.forEach((n) => observer.observe(n));
    return () => observer.disconnect();
  }, [hasResults]);

  const jumpTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    setMenuOpen(false);
  };

  return (
    <header className="site-header">
      <div className="site-header-inner">
        <a className="brand" href="#top" onClick={() => setMenuOpen(false)}>
          <Logo />
          <span className="brand-text">
            <span className="brand-name">QuantFolio</span>
            <span className="brand-tag">Portfolio Analytics</span>
          </span>
        </a>

        {hasResults && (
          <nav className={`site-nav ${menuOpen ? "open" : ""}`}>
            {SECTIONS.map((s) => (
              <button
                key={s.id}
                className={`nav-link ${active === s.id ? "active" : ""}`}
                onClick={() => jumpTo(s.id)}
              >
                {s.label}
              </button>
            ))}
          </nav>
        )}

        <div className="header-right">
          {hasResults && (
            <button
              className="menu-toggle"
              onClick={() => setMenuOpen((o) => !o)}
              aria-label="Toggle navigation menu"
              aria-expanded={menuOpen}
            >
              <span className={`burger ${menuOpen ? "open" : ""}`} />
            </button>
          )}
        </div>
      </div>
      <MarketPulse apiBase={apiBase} />
    </header>
  );
}
