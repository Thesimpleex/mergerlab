"""Sensitivity rows and break-even efficiency against direct recalculation and closed forms."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy import optimize, stats

from mergerlab import (
    CalibrationError,
    Margins,
    Market,
    ModelSpec,
    Priors,
    Shares,
    breakeven_efficiency,
    cmcr_two_product,
    quick_case,
    run_monte_carlo,
    sensitivity_analysis,
    simulate_one,
    solve_bertrand,
)
from mergerlab._numeric import bracketed_root
from mergerlab.cli import bundled_case_text
from mergerlab.sensitivity import case_sensitivity
from mergerlab.simulate import calibrate


def symmetric_market(margin=0.4, share=0.25, outside=0.25):
    """Three identical single-product firms; every margin is known."""
    n = round((1 - outside) / share)
    return Market.build(
        [1.0] * n,
        Shares.total([share] * n, "quantity"),
        Margins.lerner([margin] * n),
        [f"F{i}" for i in range(n)],
        outside_price=1.0,
    )


def asymmetric_market():
    return Market.build(
        [1.0, 1.6, 0.9, 1.2],
        Shares.total([0.28, 0.12, 0.25, 0.15], "revenue"),
        Margins.lerner([0.35, np.nan, np.nan, np.nan]),
        list("ABCD"),
        outside_price=1.1,
        revenue=100.0,
    )


ALL = [
    ModelSpec("logit"),
    ModelSpec("nested_logit", nests=(0, 0, 1, 1), sigma=0.3),
    ModelSpec("ces"),
    ModelSpec("linear", fill_margins_from="logit"),
    ModelSpec("pcaids", market_elasticity=-1.2),
]


@pytest.mark.parametrize("kind", ["logit", "ces", "linear", "pcaids"])
def test_break_even_equals_cmcr_in_a_symmetric_merger(kind):
    mk = symmetric_market()
    post = mk.ownership.merged(["F0", "F1"])
    b = breakeven_efficiency(ModelSpec(kind), mk, post)
    assert b.ok
    assert b.saving == pytest.approx(b.cmcr[0], rel=1e-9)
    assert b.saving_amount == pytest.approx(b.cmcr_amount, rel=1e-9)
    np.testing.assert_allclose(b.price_change, 0.0, atol=1e-10)


def test_symmetric_logit_break_even_matches_werdens_closed_form():
    mk = symmetric_market(margin=0.4, share=0.25)
    b = breakeven_efficiency(ModelSpec("logit"), mk, mk.ownership.merged(["F0", "F1"]))
    d = 0.25 / 0.75  # logit diversion s_j / (1 - s_i)
    assert b.saving == pytest.approx(cmcr_two_product(0.4, 0.4, d, d), rel=1e-9)


@pytest.mark.parametrize("spec", ALL, ids=lambda s: s.kind)
def test_break_even_holds_the_average_and_not_the_single_prices(spec):
    """Independent check: scipy's root finder on equilibria solved from scratch."""
    mk = asymmetric_market()
    post = mk.ownership.merged(["A", "B"])
    b = breakeven_efficiency(spec, mk, post)
    assert b.ok
    cal = calibrate(spec, mk)
    w = np.array([0.28, 0.12])

    def average(e):
        costs = cal.costs * np.array([1 - e, 1 - e, 1, 1])
        p = solve_bertrand(cal.demand, costs, post, mk.prices).prices
        return float(w @ (p / mk.prices - 1)[:2] / w.sum())

    assert average(0.0) > 0
    root = optimize.brentq(average, 0.0, 1.2 * b.cmcr.max(), xtol=1e-13)
    assert b.saving == pytest.approx(root, rel=1e-8)
    assert average(b.saving) == pytest.approx(0.0, abs=1e-10)
    assert b.cmcr[0] != pytest.approx(b.cmcr[1], rel=1e-3)
    assert abs(b.price_change[0]) > 1e-4 and b.price_change[0] * b.price_change[1] < 0
    # the CMCR, unlike the break-even saving, restores every single price
    costs = cal.costs * np.array([1 - b.cmcr[0], 1 - b.cmcr[1], 1, 1])
    np.testing.assert_allclose(
        solve_bertrand(cal.demand, costs, post, mk.prices).prices, mk.prices, rtol=1e-9
    )


def test_break_even_reports_a_saving_that_cannot_be_reached():
    mk = Market.build(
        [1.0, 1.0],
        Shares.total([0.49, 0.49], "quantity"),
        Margins.lerner([0.93, np.nan]),
        ["A", "B"],
        outside_price=1.0,
    )
    b = breakeven_efficiency(ModelSpec("logit"), mk, mk.ownership.merged(["A", "B"]))
    assert b.status == "not_reachable"
    assert "no saving below 100%" in b.message
    assert b.saving is None and b.average_change_without > 0


@pytest.mark.parametrize("kind", ["logit", "ces", "linear", "pcaids"])
def test_break_even_is_found_where_the_cmcr_exceeds_one_half(kind):
    """Three of four firms merge without other sellers: upper bounds far above the CMCR fail."""
    case = quick_case([33, 28, 22, 17], [1, 2, 3], 45).case
    spec = next(s for s in case.models if s.kind == kind)
    b = breakeven_efficiency(spec, case.market, case.post)
    assert b.ok, b.message
    assert 0.5 < b.cmcr.min() < b.saving < b.cmcr.max()
    after = simulate_one(spec, case.market, case.post, efficiency=b.saving)
    w = np.array([33, 28, 22]) / 83
    assert w @ after.price_change[:3] == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize(
    ("shares", "kwargs"),
    [([80, 4, 16], {"outside_share": 10}), ([80, 3, 17], {"market_elasticity": -0.4})],
)
def test_break_even_where_the_merger_without_a_saving_withdraws_a_product(shares, kwargs):
    """Linear demand, large and small firm: only a saving keeps the small product on sale."""
    case = quick_case(shares, [1, 2], 60, **kwargs).case
    spec = next(s for s in case.models if s.kind == "linear")
    out = simulate_one(spec, case.market, case.post)
    assert out.status == "corner_solution" and "Firm 2 would be withdrawn" in out.message
    # by hand: the first-order conditions are linear and hold only at negative sales
    cal = out.calibration
    b = cal.demand.slopes
    own = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]]) * b.T
    p = np.linalg.solve(b + own, own @ cal.costs - cal.demand.intercept)
    assert (cal.demand.intercept + b @ p)[1] < 0
    r = breakeven_efficiency(spec, case.market, case.post)
    assert r.average_change_without is None
    if r.ok:
        assert "without a saving" in r.message
        after = simulate_one(spec, case.market, case.post, efficiency=r.saving)
        w = np.array(shares[:2]) / sum(shares[:2])
        assert w @ after.price_change[:2] == pytest.approx(0.0, abs=1e-10)
    else:
        assert r.status == "corner_solution"


def test_failed_calibrations_and_solves_raise_no_numerical_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        case = quick_case([60, 40], [1, 2], 40).case
        kinds = {s.kind: simulate_one(s, case.market, case.post).status for s in case.models}
        case_sensitivity(case)
    assert kinds["pcaids"] == kinds["ces"] == "solver_failed"
    assert kinds["logit"] == kinds["linear"] == "ok"


def _row(report, key, kind):
    return next(r for r in report.rows if r.input == key and r.kind == kind)


def test_rows_equal_a_direct_simulation_at_the_end_of_the_range():
    mk = asymmetric_market()
    post = mk.ownership.merged(["A", "B"])
    priors = Priors(
        margin_halfwidth=0.05,
        sigma_range=(0.1, 0.4),
        market_elasticity_range=(-1.6, -0.8),
        outside_share_range=(0.1, 0.3),
    )
    report = sensitivity_analysis(mk, post, ALL, priors)
    w = np.array([0.28, 0.12])

    def direct(spec, market):
        return float(w @ simulate_one(spec, market, post).price_change[:2] / w.sum())

    low_margin = replace(mk, margins=Margins.lerner([0.30, np.nan, np.nan, np.nan]))
    more_outside = replace(
        mk, shares=Shares.total(np.array([0.28, 0.12, 0.25, 0.15]) / 0.8 * 0.7, "revenue")
    )
    cases = [
        ("margin:P1", "logit", "low", ALL[0], low_margin),
        ("margin:P1", "ces", "low", ALL[2], low_margin),
        ("margin:P1", "pcaids", "low", ALL[4], low_margin),
        ("sigma", "nested_logit", "high", replace(ALL[1], sigma=0.4), mk),
        ("market_elasticity", "pcaids", "low", replace(ALL[4], market_elasticity=-1.6), mk),
        ("outside_share", "logit", "high", ALL[0], more_outside),
        ("outside_share", "linear", "high", ALL[3], more_outside),
    ]
    for key, kind, side, spec, market in cases:
        end = getattr(_row(report, key, kind), side)
        assert end.average_change == pytest.approx(direct(spec, market), rel=1e-10), (key, kind)
    assert not [r for r in report.rows if r.input == "outside_share" and r.kind == "pcaids"]
    assert not [r for r in report.rows if r.input == "sigma" and r.kind != "nested_logit"]
    swings = [r.swing for r in report.rows]
    assert swings == sorted(swings, reverse=True)
    assert "linear-demand diversion ratios" in " ".join(report.not_varied)


def test_diversion_ends_are_the_percentiles_of_the_monte_carlo_draws():
    """The ends agree with the empirical 5th and 95th percentile of the Dirichlet draws."""
    from mergerlab.uncertainty import _draw_diversion

    mk = asymmetric_market()
    post = mk.ownership.merged(["A", "B"])
    report = sensitivity_analysis(
        mk, post, [ALL[3]], Priors(margin_halfwidth=0.0, diversion_concentration=30.0)
    )
    row = _row(report, "diversion", "linear")
    rng = np.random.default_rng(4)
    draws = np.array([_draw_diversion(mk, 30.0, rng).matrix[[0, 1], [1, 0]] for _ in range(6000)])
    w = np.array([0.28, 0.12]) / 0.40
    for end, q in ((row.low, 0.05), (row.high, 0.95)):
        assert end.value == pytest.approx(float(w @ np.quantile(draws, q, axis=0)), abs=0.006)
    assert row.base_value == pytest.approx(float(w @ _base_diversion(mk)))
    assert row.low.average_change < row.base_change < row.high.average_change


def _base_diversion(mk):
    q = mk.shares.to_quantity(mk.prices, mk.outside_price).values
    return q[1] / (1 - q[0]), q[0] / (1 - q[1])


def test_beta_marginal_of_the_dirichlet_is_what_the_ends_use():
    d_ab, d_ba = _base_diversion(asymmetric_market())
    mk = asymmetric_market()
    report = sensitivity_analysis(
        mk,
        mk.ownership.merged(["A", "B"]),
        [ALL[3]],
        Priors(margin_halfwidth=0.0, diversion_concentration=12.0),
    )
    w = np.array([0.28, 0.12]) / 0.40
    ends = [
        float(w @ [stats.beta(12 * d, 12 * (1 - d)).ppf(q) for d in (d_ab, d_ba)])
        for q in (0.05, 0.95)
    ]
    row = report.rows[0]
    assert [row.low.value, row.high.value] == pytest.approx(ends, rel=1e-9)


def test_an_end_that_cannot_be_calibrated_is_reported_with_the_last_value_that_works(tmp_path):
    path = tmp_path / "heinz.toml"
    path.write_text(bundled_case_text("heinz"), encoding="utf-8")
    from mergerlab import load_case

    case = load_case(path)
    report = case_sensitivity(case)
    row = _row(report, "sigma", "nested_logit")
    assert row.low.ok and not row.high.ok
    assert row.high.average_change is None and "Gerber" in row.high.message
    limit = row.high.limit_value
    spec = next(m for m in case.models if m.kind == "nested_logit")
    calibrate(replace(spec, sigma=limit - 1e-6), case.market)
    with pytest.raises(CalibrationError):
        calibrate(replace(spec, sigma=limit + 1e-6), case.market)
    # closed form of the limit: Gerber sits alone in its nest, so its margin is
    # 1 / (alpha (1 - s_G)) for every sigma and reaches one where alpha = 1 / (1 - s_G)
    direct = calibrate(replace(spec, sigma=limit), case.market)
    assert direct.parameters["alpha"] == pytest.approx(1 / (1 - 0.65), rel=1e-5)
    assert row.swing == pytest.approx(row.high.limit_change - row.low.average_change)


def test_forms_that_fail_at_the_base_case_are_listed_not_dropped():
    mk = asymmetric_market()
    report = sensitivity_analysis(
        mk, mk.ownership.merged(["A", "B"]), [ModelSpec("logit"), ModelSpec("linear")]
    )
    assert set(report.base) == {"logit"}
    assert "margin for every product" in report.failed["linear"]
    assert [b.status for b in report.breakeven] == ["ok", "calibration_failed"]


def test_efficiency_of_the_case_shifts_the_rows_but_not_the_break_even():
    mk = asymmetric_market()
    post = mk.ownership.merged(["A", "B"])
    plain = sensitivity_analysis(mk, post, [ALL[0]])
    saved = sensitivity_analysis(mk, post, [ALL[0]], efficiency=0.05)
    assert saved.base["logit"] < plain.base["logit"]
    assert saved.breakeven[0].saving == pytest.approx(plain.breakeven[0].saving)


def test_outside_share_range_is_drawn_in_the_monte_carlo_bands():
    mk = asymmetric_market()
    post = mk.ownership.merged(["A", "B"])
    priors = Priors(margin_halfwidth=0.0, outside_share_range=(0.1, 0.3))
    mc = run_monte_carlo(mk, post, [ALL[0], ALL[4]], priors, draws=60, seed=3)
    assert np.ptp(mc.party_change["logit"]) > 0.005
    assert np.ptp(mc.party_change["pcaids"]) < 1e-12  # within-market shares do not change
    lo, hi = mc.covered_range("logit", "outside_share")
    assert 0.1 <= lo < 0.13 and 0.27 < hi <= 0.3
    ends = sensitivity_analysis(mk, post, [ALL[0]], priors).rows[0]
    effects = mc.party_change["logit"]
    assert ends.high.average_change <= effects.min() and effects.max() <= ends.low.average_change


def test_outside_share_range_needs_an_outside_good():
    mk = Market.build(
        [1.0, 1.0, 1.0],
        Shares.within([0.4, 0.3, 0.3], "revenue"),
        Margins.lerner([0.4, np.nan, np.nan]),
        list("ABC"),
    )
    with pytest.raises(ValueError, match="outside good"):
        run_monte_carlo(
            mk,
            mk.ownership.merged(["A", "B"]),
            [ModelSpec("pcaids")],
            Priors(outside_share_range=(0.1, 0.2)),
            draws=2,
        )
    with pytest.raises(ValueError, match="between 0 and 1"):
        Priors(outside_share_range=(0.0, 0.2))


@pytest.mark.parametrize(
    ("f", "lo", "hi"),
    [
        (lambda x: x**3 - 2, 0.0, 2.0),
        (lambda x: np.cos(x) - x, 0.0, 1.0),
        (lambda x: np.exp(-20 * x) - 0.5, 0.0, 1.0),
    ],
)
def test_bracketed_root_matches_brentq(f, lo, hi):
    assert bracketed_root(f, lo, hi) == pytest.approx(
        optimize.brentq(f, lo, hi, xtol=1e-15), abs=1e-5
    )
    assert abs(f(bracketed_root(f, lo, hi))) < 1e-12


def test_bracketed_root_handles_a_flat_root():
    """At a triple root the residual tolerance of 1e-12 allows an error of 1e-4 in the root."""
    assert bracketed_root(lambda x: (x - 0.3) ** 3, 0.0, 1.0) == pytest.approx(0.3, abs=1e-4)


def test_bracketed_root_needs_a_sign_change():
    with pytest.raises(ValueError, match="change sign"):
        bracketed_root(lambda x: x + 1, 0.0, 1.0)
