"""The fast calibration and solver paths against slower independent references."""

import subprocess
import sys

import numpy as np
import pytest
from scipy import optimize

from mergerlab import (
    CalibrationError,
    Margins,
    Market,
    ModelSpec,
    NestedLogit,
    Ownership,
    Shares,
    calibrate_ces,
    solve_bertrand,
)
from mergerlab.demand.ces import _implied_margins
from mergerlab.simulate import calibrate


def _random_ces_market(rng, n_margins, n=5, firms=3):
    shares = rng.dirichlet(np.ones(n + 1) * 2)[:n]
    margins = np.full(n, np.nan)
    margins[rng.choice(n, n_margins, replace=False)] = rng.uniform(0.15, 0.7, n_margins)
    return Market.build(
        rng.uniform(0.5, 3.0, n),
        Shares.total(shares, "revenue"),
        Margins.lerner(margins),
        [f"F{i % firms}" for i in range(n)],
    )


def _sigma_by_scipy(market):
    """Bounded scalar minimisation of the squared margin errors, from the first-order conditions."""
    known = np.isfinite(market.lerner)

    def loss(sigma):
        fit = _implied_margins(sigma, market.shares.values, market.prices, market.ownership.matrix)
        return float(np.sum((fit - market.lerner)[known] ** 2))

    grid = 1.0 + np.geomspace(1e-2, 60.0, 400)
    k = int(np.argmin([loss(s) for s in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]
    return optimize.minimize_scalar(
        loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
    ).x


@pytest.mark.parametrize("n_margins", [1, 2, 4])
def test_ces_sigma_matches_a_numerical_least_squares_fit(n_margins):
    rng = np.random.default_rng(n_margins)
    for _ in range(25):
        mk = _random_ces_market(rng, n_margins)
        sigma = calibrate_ces(mk).parameters["sigma"]
        assert sigma == pytest.approx(_sigma_by_scipy(mk), rel=2e-6)


def test_ces_single_margin_closed_form_for_a_multi_product_firm():
    mk = Market.build(
        [1.0, 2.0, 1.5],
        Shares.total([0.2, 0.1, 0.4], "revenue"),
        Margins.lerner([0.4, np.nan, np.nan]),
        ["A", "A", "B"],
    )
    cal = calibrate_ces(mk)
    assert cal.parameters["sigma"] == pytest.approx((1 / 0.4 - 0.3) / 0.7, rel=1e-14)
    np.testing.assert_allclose(cal.fitted_margins[:2], 0.4, rtol=1e-13)


def test_ces_with_partial_ownership_uses_the_general_fit():
    omega = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mk = Market(
        np.ones(3),
        Shares.total([0.3, 0.2, 0.3], "revenue"),
        Margins.lerner([0.45, np.nan, np.nan]),
        Ownership(omega),
        ("a", "b", "c"),
    )
    cal = calibrate_ces(mk)
    assert cal.fitted_margins[0] == pytest.approx(0.45, abs=1e-10)


def test_ces_rejects_margins_at_the_search_boundary():
    mk = Market.build(
        [1.0, 1.0],
        Shares.total([0.3, 0.3], "revenue"),
        Margins.lerner([1e-5, np.nan]),
        ["A", "B"],
    )
    with pytest.raises(CalibrationError, match="search boundary"):
        calibrate_ces(mk)


def test_ownership_partition():
    assert Ownership.from_owners(["A", "A", "B"]).is_partition
    assert not Ownership(np.array([[1.0, 0.5], [0.5, 1.0]])).is_partition
    not_transitive = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    assert not Ownership(not_transitive).is_partition


def test_combined_evaluation_equals_separate_calls():
    mk = Market.build(
        [1.0, 1.3, 0.8, 1.1],
        Shares.total([0.3, 0.2, 0.2, 0.1], "revenue"),
        Margins.lerner([0.35, np.nan, np.nan, np.nan]),
        list("ABCD"),
        outside_price=1.0,
    )
    specs = [
        ModelSpec("logit"),
        ModelSpec("nested_logit", nests=(0, 0, 1, 1), sigma=0.3),
        ModelSpec("ces"),
        ModelSpec("linear", fill_margins_from="logit"),
        ModelSpec("pcaids", market_elasticity=-1.4),
    ]
    p = np.array([1.1, 1.2, 0.9, 1.0])
    for spec in specs:
        demand = calibrate(spec, mk).demand
        q, jac = demand.quantities_and_jacobian(p)
        np.testing.assert_allclose(q, demand.quantities(p), rtol=1e-13)
        for k in range(4):  # Jacobian against a central difference
            h = np.zeros(4)
            h[k] = 1e-6
            fd = (demand.quantities(p + h) - demand.quantities(p - h)) / 2e-6
            np.testing.assert_allclose(jac[:, k], fd, rtol=1e-6, atol=1e-8)


def test_solver_agrees_with_an_unswitched_fixed_point():
    """Early hand-over to Newton reaches the root of the fixed point run to convergence."""
    rng = np.random.default_rng(11)
    for _ in range(30):
        demand = NestedLogit(
            rng.uniform(0.5, 2.5, 5), rng.uniform(1, 3), rng.uniform(0, 0.8), [0, 0, 1, 1, 2]
        )
        costs = rng.uniform(0.4, 1.0, 5)
        omega = Ownership.from_owners(["A", "A", "B", "C", "D"]).matrix
        p = costs + 1.0
        for _ in range(20000):
            lam, gamma = demand.zeta_terms(p)
            new = costs + (demand.quantities(p) + (omega * gamma.T) @ (p - costs)) / lam
            done = np.max(np.abs(new - p)) < 1e-15
            p = new
            if done:
                break
        eq = solve_bertrand(demand, costs, omega, costs + 1.0)
        np.testing.assert_allclose(eq.prices, p, rtol=1e-11)


def test_importing_the_command_line_does_not_load_scipy():
    code = "import sys, mergerlab.cli; print(any(m.split('.')[0] == 'scipy' for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
