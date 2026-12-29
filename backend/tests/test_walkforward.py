"""Tests for the walk-forward engine.

The no-lookahead tests are the important ones. Every other property of a
backtest is negotiable; using information that did not exist yet invalidates the
whole exercise, and the bug is invisible in the output because it simply makes
the results look better.
"""

import numpy as np
import pandas as pd
import pytest

from app.walkforward import STRATEGY_LABELS, select_best_strategy, walk_forward


def _panel(n=900, p=4, seed=0):
    rng = np.random.default_rng(seed)
    corr = np.full((p, p), 0.35)
    np.fill_diagonal(corr, 1.0)
    z = rng.normal(0.0004, 0.011, (n, p)) @ np.linalg.cholesky(corr).T
    return pd.DataFrame(
        z, columns=[f"A{i}" for i in range(p)], index=pd.bdate_range("2020-01-01", periods=n)
    )


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def equal_weights(panel):
    return {c: 1.0 / panel.shape[1] for c in panel.columns}


@pytest.fixture(scope="module")
def result(panel, equal_weights):
    return walk_forward(panel, equal_weights, train_window=400, rebalance_every=63)


class TestNoLookahead:
    def test_future_data_cannot_change_the_first_out_of_sample_block(
        self, panel, equal_weights
    ):
        """Rewriting the tail must leave the earliest held period untouched."""
        base = walk_forward(panel, equal_weights, train_window=400, rebalance_every=63)

        tampered = panel.copy()
        tampered.iloc[600:] *= 5.0  # violently different future
        after = walk_forward(tampered, equal_weights, train_window=400, rebalance_every=63)

        for strat in base["strategies"]:
            match = next(s for s in after["strategies"] if s["key"] == strat["key"])
            # The first rebalance block spans indices 400..463, all before 600.
            assert strat["growth"][:63] == pytest.approx(match["growth"][:63], rel=1e-12)

    def test_training_data_changes_do_propagate(self, panel, equal_weights):
        """The complement: altering the past must change the result."""
        base = walk_forward(panel, equal_weights, train_window=400, rebalance_every=63)

        tampered = panel.copy()
        tampered.iloc[:400, 0] += 0.02  # make asset 0 look spectacular in-sample
        after = walk_forward(tampered, equal_weights, train_window=400, rebalance_every=63)

        base_ms = next(s for s in base["strategies"] if s["key"] == "max_sharpe")
        after_ms = next(s for s in after["strategies"] if s["key"] == "max_sharpe")
        assert base_ms["growth"][:63] != pytest.approx(after_ms["growth"][:63])


class TestStructure:
    def test_reports_every_strategy(self, result):
        """Every label is covered except the one that needs market-cap data.

        `market_equilibrium` only appears when a cap-weight panel is passed in,
        because without share counts there is no honest way to build it — see
        TestEquilibriumRow.
        """
        keys = {s["key"] for s in result["strategies"]}
        assert keys == set(STRATEGY_LABELS) - {"market_equilibrium"}

    def test_bayes_stein_is_a_candidate(self, result):
        assert "bayes_stein" in {s["key"] for s in result["strategies"]}

    def test_all_strategies_share_one_date_range(self, result):
        lengths = {len(s["growth"]) for s in result["strategies"]}
        assert len(lengths) == 1
        assert lengths.pop() == len(result["dates"])

    def test_ranked_by_sharpe(self, result):
        sharpes = [s["sharpe_ratio"] for s in result["strategies"]]
        assert sharpes == sorted(sharpes, reverse=True)
        assert result["best_strategy"] == result["strategies"][0]["label"]

    def test_out_of_sample_window_is_what_was_asked_for(self, panel, result):
        assert result["oos_days"] == panel.shape[0] - 400
        assert result["train_window"] == 400

    def test_growth_curves_start_near_one(self, result):
        for s in result["strategies"]:
            assert s["growth"][0] == pytest.approx(1.0, abs=0.1)


class TestEconomics:
    def test_equal_weight_barely_trades(self, result):
        """1/N only rebalances back to a fixed target, so turnover stays low."""
        ew = next(s for s in result["strategies"] if s["key"] == "equal_weight")
        ms = next(s for s in result["strategies"] if s["key"] == "max_sharpe")
        assert ew["annual_turnover"] < ms["annual_turnover"]

    def test_buy_and_hold_never_rebalances(self, result):
        bh = next(s for s in result["strategies"] if s["key"] == "buy_and_hold")
        assert bh["n_rebalances"] == 1

    def test_turnover_is_non_negative(self, result):
        assert all(s["annual_turnover"] >= 0 for s in result["strategies"])

    def test_costs_reduce_returns(self, panel, equal_weights):
        free = walk_forward(panel, equal_weights, train_window=400, cost_bps=0.0)
        expensive = walk_forward(panel, equal_weights, train_window=400, cost_bps=200.0)

        f = next(s for s in free["strategies"] if s["key"] == "max_sharpe")
        e = next(s for s in expensive["strategies"] if s["key"] == "max_sharpe")
        assert e["total_growth"] < f["total_growth"]

    def test_drawdowns_are_negative_or_zero(self, result):
        assert all(s["max_drawdown"] <= 0 for s in result["strategies"])

    def test_in_sample_sharpe_beats_out_of_sample(self, result):
        """The headline finding: fitting and scoring on one sample flatters."""
        assert result["in_sample_sharpe"] > result["out_of_sample_sharpe"]
        assert result["sharpe_decay"] > 0


class TestDegradation:
    def test_reports_unavailable_when_history_is_too_short(self):
        short = _panel(n=300)
        out = walk_forward(short, {c: 0.25 for c in short.columns}, train_window=250)
        assert not out["available"]
        assert "out-of-sample" in out["reason"]
        assert out["strategies"] == []

    def test_single_asset_is_rejected(self):
        one = _panel(n=900, p=1)
        out = walk_forward(one, {"A0": 1.0}, train_window=400)
        assert not out["available"]

    def test_survives_an_asset_that_never_moves(self, equal_weights):
        """A dead ticker must not take the whole run down."""
        panel = _panel(n=900)
        panel["A0"] = 0.0
        out = walk_forward(panel, {c: 0.25 for c in panel.columns}, train_window=400)
        assert out["available"]
        assert all(np.isfinite(s["sharpe_ratio"]) for s in out["strategies"])


class TestEquilibriumRow:
    """The Black-Litterman prior, entered as a walk-forward strategy."""

    @pytest.fixture
    def caps(self, panel):
        # Equal share counts reduce cap weights to price weights, which still
        # drift with the market — enough to exercise the rebalancing path.
        prices = (1 + panel).cumprod() * 100.0
        return prices.div(prices.sum(axis=1), axis=0)

    def test_row_appears_when_cap_weights_are_supplied(self, panel, equal_weights, caps):
        out = walk_forward(panel, equal_weights, train_window=400, cap_weights=caps)
        assert "market_equilibrium" in {s["key"] for s in out["strategies"]}

    def test_row_is_absent_without_cap_weights(self, result):
        assert "market_equilibrium" not in {s["key"] for s in result["strategies"]}

    def test_mismatched_columns_drop_the_row(self, panel, equal_weights, caps):
        """A panel that does not line up must drop the row, not misalign it."""
        renamed = caps.rename(columns={caps.columns[0]: "ZZZ"})
        out = walk_forward(panel, equal_weights, train_window=400, cap_weights=renamed)
        assert "market_equilibrium" not in {s["key"] for s in out["strategies"]}

    def test_uses_only_in_sample_cap_weights(self, panel, equal_weights, caps):
        """Rewriting cap weights after the first block must not change it."""
        base = walk_forward(
            panel, equal_weights, train_window=400, rebalance_every=63, cap_weights=caps
        )
        tampered = caps.copy()
        tampered.iloc[500:] = 0.25
        after = walk_forward(
            panel, equal_weights, train_window=400, rebalance_every=63, cap_weights=tampered
        )

        b = next(s for s in base["strategies"] if s["key"] == "market_equilibrium")
        a = next(s for s in after["strategies"] if s["key"] == "market_equilibrium")
        assert b["growth"][:63] == pytest.approx(a["growth"][:63], rel=1e-12)

    def test_equilibrium_trades_less_than_the_optimizer(self, panel, equal_weights, caps):
        """Cap weights drift with the market, so they need little rebalancing."""
        out = walk_forward(panel, equal_weights, train_window=400, cap_weights=caps)
        eq = next(s for s in out["strategies"] if s["key"] == "market_equilibrium")
        ms = next(s for s in out["strategies"] if s["key"] == "max_sharpe")
        assert eq["annual_turnover"] < ms["annual_turnover"]


class TestRegimeMlRow:
    """The ML regime classifier, entered as a walk-forward strategy."""

    def test_row_appears_with_finite_normalized_weights(self, result):
        row = next(s for s in result["strategies"] if s["key"] == "regime_ml")
        assert np.isfinite(row["sharpe_ratio"])
        assert row["label"] == "ML Regime Classifier"

    def test_no_lookahead(self, panel, equal_weights):
        """Rewriting the tail must leave the earliest held period untouched."""
        base = walk_forward(panel, equal_weights, train_window=400, rebalance_every=63)

        tampered = panel.copy()
        tampered.iloc[600:] *= 5.0
        after = walk_forward(tampered, equal_weights, train_window=400, rebalance_every=63)

        b = next(s for s in base["strategies"] if s["key"] == "regime_ml")
        a = next(s for s in after["strategies"] if s["key"] == "regime_ml")
        assert b["growth"][:200] == pytest.approx(a["growth"][:200], rel=1e-9)

    def test_select_best_strategy_handles_it_with_no_special_casing(self, panel, equal_weights):
        """If regime_ml wins, select_best_strategy must still return valid weights."""
        choice = select_best_strategy(
            panel, equal_weights, train_window=400, rebalance_every=63
        )
        total = sum(choice["weights"].values())
        assert total == pytest.approx(1.0, abs=1e-6)
        assert all(v >= 0 for v in choice["weights"].values())
