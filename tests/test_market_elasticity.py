"""Calibration to a market elasticity, other sellers and welfare, against independent equilibria.

The reference uses nothing from the package: demand functions written out here, with every other
seller as an explicit product at a fixed price, derivatives by complex steps and scipy's root
finder. Outside share and price coefficient are found numerically from the margin and from a
simultaneous price increase of all sellers, not from the closed form.
"""

import numpy as np
import pytest
from scipy import integrate, optimize

from mergerlab import (
    CalibrationError,
    Margins,
    Market,
    ModelSpec,
    Shares,
    TwoLevelCES,
    implied_outside_share,
    quick_case,
    simulate_merger,
)
from mergerlab.metrics import aggregate_elasticity
from mergerlab.simulate import calibrate

SPECS = [
    ModelSpec("logit"),
    ModelSpec("linear", fill_margins_from="logit"),
    ModelSpec("ces"),
    ModelSpec("pcaids"),
]


def jacobian(q, p):
    """``dq_j / dp_k`` by complex steps."""
    out = np.empty((p.size, p.size))
    for k in range(p.size):
        step = p.astype(complex)
        step[k] += 1e-30j
        out[:, k] = q(step).imag / 1e-30
    return out


class Reference:
    """One demand form for listed products plus an optional last product with a fixed price."""

    def __init__(self, kind, revenue_shares, prices, margin, elasticity):
        self.kind, self.p = kind, np.asarray(prices, float)
        self.w = np.asarray(revenue_shares, float)
        self.units = self.w / self.p  # units at market sales of one
        self.m, self.e = margin, elasticity
        if kind in ("logit", "linear"):
            found = optimize.root(self._logit_conditions, [0.0, 0.0], tol=1e-14)
            assert np.max(np.abs(self._logit_conditions(found.x))) < 1e-12
            self._logit_at(found.x)
        if kind == "linear":
            base = self.q_logit
            jac = jacobian(base, self.p)
            self.q = lambda p: base(self.p) + jac @ (p - self.p)
        elif kind == "logit":
            self.q = self.q_logit
        elif kind == "ces":
            own = optimize.brentq(lambda s: self._own(self._ces(s)) + 1 / margin, 1.01, 200)
            self.q = self._ces(own)
        else:
            own = optimize.brentq(lambda k: self._own(self._pcaids(k)) + 1 / margin, 1e-6, 200)
            self.q = self._pcaids(own)

    def _own(self, q):
        """Own-price elasticity of the first product."""
        return jacobian(q, self.p)[0, 0] * self.p[0] / q(self.p)[0]

    def _logit_at(self, x):
        alpha, s0 = np.exp(x[0]), 1 / (1 + np.exp(-x[1]))
        s = (1 - s0) * self.units / self.units.sum()
        size = self.units.sum() / (1 - s0)

        def q(p):
            e = s / s0 * np.exp(-alpha * (p - self.p))
            return size * e / (1 + e.sum())

        self.q_logit, self.outside = q, s0

    def _logit_conditions(self, x):
        self._logit_at(x)
        up = (self.q_logit(self.p * (1 + 1e-30j)).sum().imag / 1e-30) / self.units.sum()
        return np.array([self._own(self.q_logit) * self.m + 1, up + self.e])

    def _ces(self, sigma):
        def q(p):
            t = self.w * (p / self.p) ** (1 - sigma)
            index = t.sum() ** (1 / (1 - sigma))
            return index ** (1 - self.e) * t / t.sum() / p

        return q

    def _pcaids(self, k):
        slopes = -k * (np.diag(self.w) - np.outer(self.w, self.w))

        def q(p):
            x = np.log(p / self.p)
            index = self.w @ x + x @ slopes @ x / 2
            return np.exp((1 - self.e) * index) * (self.w + slopes @ x) / p

        return q

    def merge(self, i, j, n_listed):
        """Prices after products i and j merge, products from ``n_listed`` on at fixed prices."""
        n = self.p.size
        owner = np.eye(n)
        jac = jacobian(self.q, self.p)
        costs = self.p + self.q(self.p) / np.diag(jac)
        owner[i, j] = owner[j, i] = 1

        def full(x):
            return np.append(self.p[:n_listed] * np.exp(x), self.p[n_listed:])

        def foc(x):
            p = full(x)
            f = self.q(p) + (owner * jacobian(self.q, p).T) @ (p - costs)
            return (f / self.q(self.p))[:n_listed]

        sol = optimize.root(foc, np.full(n_listed, 0.03), tol=1e-13)
        assert np.max(np.abs(foc(sol.x))) < 1e-10
        return full(sol.x)[:n_listed]

    def harm(self, new, n_listed):
        """Integral of demand over prices, as a share of the sales of the listed products."""
        d = np.append(new, self.p[n_listed:]) - self.p
        area = integrate.quad(lambda t: self.q(self.p + t * d) @ d, 0, 1, epsabs=1e-13)[0]
        return area / self.w[:n_listed].sum()


CASES = [
    # revenue shares of the listed products, share of other sellers, prices, elasticity, margin
    ([0.35, 0.25, 0.40], 0.0, [1.0, 1.0, 1.0], 1.0, 0.30),
    ([0.30, 0.25, 0.20, 0.15], 0.10, [1.0, 1.0, 1.0, 1.0], 1.0, 0.40),
    ([0.35, 0.25, 0.30], 0.10, [2.0, 3.1, 1.4], 1.7, 0.35),
    ([0.20, 0.30, 0.45], 0.05, [9.0, 11.0, 10.0], 0.5, 0.45),
]


def build(shares, others, prices, elasticity, margin, basis="revenue", **kwargs):
    n = len(shares)
    p = np.asarray(prices, float)
    values = np.asarray(shares, float)
    if basis == "quantity":
        price = values.sum() / (values / p).sum()  # other sellers charge the average price
        units = np.append(values / p, others / price)
        values, others = units[:n] / units.sum(), units[n] / units.sum()
    return Market.build(
        p,
        Shares.within(values, basis, others or None),
        Margins.lerner([margin] + [np.nan] * (n - 1)),
        [f"F{i}" for i in range(n)],
        market_elasticity=-elasticity,
        **kwargs,
    )


@pytest.mark.parametrize("basis", ["revenue", "quantity"])
@pytest.mark.parametrize(("shares", "others", "prices", "elasticity", "margin"), CASES)
def test_price_effects_and_harm_match_independent_equilibria(
    shares, others, prices, elasticity, margin, basis
):
    n = len(shares)
    market = build(shares, others, prices, elasticity, margin, basis)
    result = simulate_merger(market, market.ownership.merged(["F0", "F1"]), SPECS)
    average = sum(shares) / (np.array(shares) / prices).sum()
    all_shares = [*shares, others] if others else shares
    all_prices = [*prices, average] if others else prices
    for outcome in result.outcomes:
        assert outcome.ok, outcome.message
        ref = Reference(outcome.spec.kind, all_shares, all_prices, margin, elasticity)
        # the reference is a market whose units fall by E% when every seller raises prices by 1%
        q0, q1 = ref.q(ref.p).sum(), ref.q(ref.p * (1 + 1e-30j)).sum().imag / 1e-30
        assert q1 / q0 == pytest.approx(-elasticity, rel=1e-10)
        expected = ref.merge(0, 1, n)
        np.testing.assert_allclose(outcome.prices_post, expected, rtol=1e-8)
        assert outcome.consumer_harm == pytest.approx(ref.harm(expected, n), rel=1e-7)
        assert outcome.calibration.fitted_margins[0] == pytest.approx(margin, rel=1e-10)
        if not others:
            assert outcome.implied_market_elasticity == pytest.approx(-elasticity, rel=1e-10)
        if outcome.spec.kind == "logit":
            derived = outcome.calibration.parameters["outside_good_share"]
            assert derived == pytest.approx(ref.outside, rel=1e-9)


def test_reference_case_with_equal_prices():
    """Shares 40/35/25, the last two merge, 30% margin, market elasticity -1.

    At equal prices every form has the same elasticities before the merger, so the CMCR agrees
    and the price effects differ by curvature alone.
    """
    market = Market.build(
        [1.0] * 3,
        Shares.within([0.40, 0.35, 0.25], "revenue"),
        Margins.lerner([np.nan, 0.30, np.nan]),
        ["A", "B", "C"],
        market_elasticity=-1.0,
    )
    specs = [*SPECS[:3], ModelSpec("pcaids", known_index=1)]
    result = simulate_merger(market, market.ownership.merged(["B", "C"]), specs)
    effects = {o.spec.kind: result.party_price_change(o) for o in result.outcomes}
    expected = {"linear": 0.068, "logit": 0.074, "ces": 0.133, "pcaids": 0.149}
    assert effects == pytest.approx(expected, abs=5e-4)
    # closed form of the CMCR from margins and diversion, Werden (1996)
    e, m = 1.0, 0.30
    alpha = (1 / m - e * 0.35) / 0.65
    s0 = e / alpha
    assert s0 == pytest.approx(0.218, abs=5e-4)
    s = (1 - s0) * np.array([0.35, 0.25])
    margin = 1 / (alpha * (1 - s))
    d = s[::-1] / (1 - s)
    cmcr = (margin * d.prod() + margin[::-1] * d) / ((1 - margin) * (1 - d.prod()))
    for o in result.outcomes:
        np.testing.assert_allclose(o.cmcr.relative[1:], cmcr, rtol=1e-9)
    assert (0.35 * cmcr[0] + 0.25 * cmcr[1]) / 0.60 == pytest.approx(0.172, abs=5e-4)


def test_outside_share_matches_the_closed_form():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(2, 7))
        s = rng.dirichlet(np.full(n, 3.0))
        p = rng.uniform(0.5, 3.0, n)
        m = rng.uniform(0.1, 0.8)
        mean = s @ p
        limit = mean / (m * p[0])
        e = rng.uniform(0.02, 0.98) * limit
        market = Market.build(
            p,
            Shares.within(s, "quantity"),
            Margins.lerner([m] + [np.nan] * (n - 1)),
            [f"F{i}" for i in range(n)],
            market_elasticity=-e,
        )
        alpha = (1 / (m * p[0]) - e * s[0] / mean) / (1 - s[0])
        share = implied_outside_share(market)
        assert share == pytest.approx(e / (alpha * mean), rel=1e-11)
        own_share = (1 - share) * s[0]
        assert 1 / (alpha * p[0] * (1 - own_share)) == pytest.approx(m, rel=1e-10)


@pytest.mark.parametrize("sigma", [0.0, 0.3, 0.7])
def test_nested_logit_reaches_the_market_elasticity(sigma):
    market = Market.build(
        [1.0, 1.4, 0.9, 1.1],
        Shares.within([0.3, 0.2, 0.35, 0.15], "revenue"),
        Margins.lerner([0.4, np.nan, np.nan, np.nan]),
        ["A", "B", "A", "C"],
        market_elasticity=-0.8,
    )
    cal = calibrate(ModelSpec("nested_logit", nests=(0, 0, 1, 1), sigma=sigma), market)
    assert aggregate_elasticity(cal.demand, market.prices) == pytest.approx(-0.8, rel=1e-10)
    assert cal.fitted_margins[0] == pytest.approx(0.4, rel=1e-10)
    if sigma == 0.0:
        plain = calibrate(ModelSpec("logit"), market)
        np.testing.assert_allclose(cal.costs, plain.costs, rtol=1e-10)


def test_several_margins_are_fitted_at_the_stated_elasticity():
    market = Market.build(
        [1.0, 1.0, 1.0],
        Shares.within([0.5, 0.3, 0.2], "revenue"),
        Margins.lerner([0.42, 0.33, np.nan]),
        ["A", "B", "C"],
        market_elasticity=-1.2,
    )
    for kind in ("logit", "ces"):
        cal = calibrate(ModelSpec(kind), market)
        assert aggregate_elasticity(cal.demand, market.prices) == pytest.approx(-1.2, rel=1e-9)
        r = cal.margin_residuals[:2]
        assert r[0] * r[1] < 0 and np.max(np.abs(r)) < 0.03


def test_ces_for_partial_ownership_agrees_with_the_closed_form_for_whole_firms():
    from mergerlab.demand.ces import _sigma_by_least_squares, _sigma_from_margins

    market = build([0.35, 0.25, 0.40], 0.0, [1.0, 2.0, 1.5], 1.3, 0.3)
    w, m = market.shares.values, market.lerner
    known = np.isfinite(m)
    numeric = _sigma_by_least_squares(market, w, m, known, -1.3)
    assert numeric == pytest.approx(_sigma_from_margins(m[known], w[known], 1.3), rel=1e-6)


@pytest.mark.parametrize("kind", ["logit", "linear", "ces", "pcaids"])
def test_an_elasticity_beyond_that_of_the_firm_is_refused(kind):
    market = build([0.35, 0.25, 0.40], 0.0, [1.0, 1.0, 1.0], 3.5, 0.30)
    spec = next(s for s in SPECS if s.kind == kind)
    with pytest.raises(CalibrationError, match=r"weaker than -3\.33|would not be substitutes"):
        calibrate(spec, market)


def test_pcaids_refuses_products_that_would_be_complements():
    market = Market.build(
        [1.0, 1.0],
        Shares.within([0.6, 0.4], "revenue"),
        Margins.lerner([0.4, np.nan]),
        ["A", "B"],
    )
    with pytest.raises(CalibrationError, match=r"-2\.5, is not stronger than the market"):
        calibrate(ModelSpec("pcaids", market_elasticity=-2.6), market)


def test_an_outside_share_and_an_elasticity_exclude_each_other():
    with pytest.raises(ValueError, match="either an outside share or a market elasticity"):
        Market.build(
            [1.0, 1.0],
            Shares.total([0.5, 0.3], "revenue"),
            Margins.lerner([0.3, np.nan]),
            ["A", "B"],
            market_elasticity=-1.0,
        )


def test_two_level_ces_jacobian_and_limits():
    rng = np.random.default_rng(3)
    w = np.array([0.3, 0.25, 0.2])
    p0 = np.array([1.0, 2.0, 1.5])
    for eps in (-0.4, -1.0, -2.2):
        d = TwoLevelCES(w, 3.0, eps, 10.0, p0)
        p = p0 * rng.uniform(0.8, 1.3, 3)
        np.testing.assert_allclose(d.jacobian(p), jacobian(d.quantities, p), rtol=1e-12)
        np.testing.assert_allclose(p0 * d.quantities(p0), 10.0 * w, rtol=1e-14)
    near = TwoLevelCES(w, 3.0, -1.0 - 1e-9, 10.0, p0).consumer_surplus(p)
    assert near == pytest.approx(TwoLevelCES(w, 3.0, -1.0, 10.0, p0).consumer_surplus(p), rel=1e-8)


# ------------------------------------------------------------------------ amounts and scale


@pytest.mark.parametrize("known_outside", [False, True])
def test_amounts_do_not_depend_on_price_scale_or_share_basis(known_outside):
    """Without a stated revenue, sales are one: harm and synergies are shares of sales."""
    prices = np.array([1.0, 1.6, 0.7])
    revenue_shares = np.array([0.35, 0.25, 0.40])
    units = revenue_shares / prices
    seen = []
    for scale in (1.0, 100.0, 0.02):
        for basis in ("revenue", "quantity"):
            v = revenue_shares if basis == "revenue" else units / units.sum()
            kwargs = {"market_elasticity": -1.0}
            shares = Shares.within(v, basis)
            if known_outside:
                mean = 1.0 / units.sum()  # the outside good at the average price
                kwargs = {"outside_price": scale * mean}
                shares = shares.with_outside(0.2)
            market = Market.build(
                scale * prices,
                shares,
                Margins.lerner([0.3, np.nan, np.nan]),
                ["A", "B", "C"],
                **kwargs,
            )
            assert market.inside_revenue == pytest.approx(1.0, rel=1e-14)
            result = simulate_merger(market, market.ownership.merged(["A", "B"]), SPECS)
            seen.append(
                [
                    x
                    for o in result.outcomes
                    for x in (
                        result.party_price_change(o),
                        o.consumer_harm,
                        o.required_synergy_total,
                        o.parties_surplus_change,
                    )
                ]
            )
    for row in seen[1:]:
        np.testing.assert_allclose(row, seen[0], rtol=1e-8)


def test_shares_keep_other_sellers_and_the_outside_good_apart():
    s = Shares.total([0.4, 0.3], "quantity", outside=0.2, others=0.1)
    inside = s.in_market()
    np.testing.assert_allclose(inside.values, [0.5, 0.375])
    assert (inside.others, inside.outside) == (pytest.approx(0.125), None)
    one = s.with_one_alternative()
    assert (one.outside, one.others) == (pytest.approx(0.3), None)
    # conversion there and back, other sellers at a price of their own
    back = s.to_revenue([1.0, 2.0], 1.5, 4.0).to_quantity([1.0, 2.0], 1.5, 4.0)
    np.testing.assert_allclose([*back.values, back.others, back.outside], [0.4, 0.3, 0.1, 0.2])
    # without one they charge the average price of the listed products
    r = Shares.within([0.5, 0.3], "quantity", 0.2).to_revenue([1.0, 3.0])
    assert r.others == pytest.approx(0.2)
    with pytest.raises(ValueError, match="other sellers"):
        Shares.within([0.5, 0.3], "quantity", 0.1)


# --------------------------------------------------------- several margins, other sellers


def three_margins(others=0.0, margins=(0.20, 0.45, 0.30)):
    shares = np.array([0.40, 0.35, 0.25]) * (1 - others)
    return Market.build(
        [1.0] * 3,
        Shares.within(shares, "revenue", others or None),
        Margins.lerner(list(margins)),
        ["A", "B", "C"],
        market_elasticity=-1.0,
    )


@pytest.mark.parametrize("others", [0.0, 0.1])
def test_linear_demand_with_several_margins_misses_the_market_elasticity(others):
    market = three_margins(others)
    result = simulate_merger(market, market.ownership.merged(["B", "C"]), SPECS)
    meets = {o.spec.kind: o.meets_market_elasticity for o in result.outcomes}
    assert meets == {"logit": True, "ces": True, "pcaids": True, "linear": False}
    if others == 0.0:
        # by hand: own slopes -s / m, diversion of a logit with the outside share it implies
        s0 = implied_outside_share(market)
        s, m = np.array([0.40, 0.35, 0.25]), np.array([0.20, 0.45, 0.30])
        d = (1 - s0) * s[None, :] / (1 - (1 - s0) * s[:, None])
        np.fill_diagonal(d, -1.0)
        expected = float((s / m) @ d.sum(axis=1))
        linear = next(o for o in result.outcomes if o.spec.kind == "linear")
        assert linear.implied_market_elasticity == pytest.approx(expected, rel=1e-10)
        assert expected == pytest.approx(-1.158, abs=5e-4)
    one = three_margins(others, (np.nan, 0.45, np.nan))
    specs = [ModelSpec("linear", fill_margins_from="logit")]
    (o,) = simulate_merger(one, one.ownership.merged(["B", "C"]), specs).outcomes
    assert o.meets_market_elasticity is True
    known = Market.build(
        [1.0] * 3,
        Shares.total([0.4, 0.3, 0.2], "revenue"),
        Margins.lerner([0.3, np.nan, np.nan]),
        ["A", "B", "C"],
        outside_price=1.0,
    )
    (o,) = simulate_merger(known, known.ownership.merged(["B", "C"]), specs).outcomes
    assert o.meets_market_elasticity is None


def test_the_stated_elasticity_is_compared_at_the_decimals_shown():
    """Margins rounded to three digits move linear demand off -1 only beyond the second decimal."""
    first = three_margins(margins=(0.30, np.nan, np.nan))
    margins = tuple(np.round(calibrate(ModelSpec("logit"), first).fitted_margins, 3))
    market = three_margins(margins=margins)
    specs = [ModelSpec("linear"), ModelSpec("logit_alm")]
    linear, alm = simulate_merger(market, market.ownership.merged(["B", "C"]), specs).outcomes
    assert 1e-5 < abs(linear.implied_market_elasticity + 1) < 5e-3
    assert linear.meets_market_elasticity is True
    # three digits do not pin down the outside share, so the logit that reads it off them misses
    assert abs(alm.implied_market_elasticity + 1) > 5e-3
    assert alm.meets_market_elasticity is False


@pytest.mark.parametrize("rest", [[45], [25, 20], [15, 15, 15]])
def test_fixed_prices_of_other_sellers_understate_the_price_effect(rest):
    effects = []
    for shares in ([30, 25], [30, 25, *rest]):
        case = quick_case(shares, [1, 2], 40).case
        r = simulate_merger(case.market, case.post, case.models)
        effects.append([r.party_price_change(o) for o in r.outcomes])
    assert all(fixed < listed for fixed, listed in zip(*effects, strict=True))


def test_fixed_prices_of_other_sellers_understate_a_price_fall_after_a_saving_as_well():
    effects = []
    for shares in ([30, 25], [30, 25, 45]):
        case = quick_case(shares, [1, 2], 40, efficiency=40).case
        r = simulate_merger(case.market, case.post, case.models, efficiency=case.efficiency)
        effects.append([r.party_price_change(o) for o in r.outcomes])
    assert all(listed < fixed < 0 for fixed, listed in zip(*effects, strict=True))


@pytest.mark.parametrize("elasticity", [-1.0, -0.7, -0.4])
@pytest.mark.parametrize("kind", ["ces", "pcaids"])
def test_a_monopoly_in_an_inelastic_market_has_prices_without_bound(kind, elasticity):
    case = quick_case([60, 40], [1, 2], 40, market_elasticity=elasticity).case
    spec = next(s for s in case.models if s.kind == kind)
    r = simulate_merger(case.market, case.post, [spec])
    assert r.outcomes[0].status == "solver_failed"
    assert "prices rise without bound" in r.outcomes[0].message
    # the monopolist's profit does rise with every common increase
    demand, costs = r.outcomes[0].calibration.demand, r.outcomes[0].calibration.costs
    profit = [(t - costs) @ demand.quantities(np.full(2, t)) for t in (1.0, 10.0, 1e3, 1e5)]
    assert np.all(np.diff(profit) > 0)


def test_an_elastic_market_keeps_the_monopoly_price_finite():
    case = quick_case([60, 40], [1, 2], 40, market_elasticity=-1.5).case
    r = simulate_merger(case.market, case.post, case.models)
    assert all(o.ok for o in r.outcomes)
    ces = next(o for o in r.outcomes if o.spec.kind == "ces")
    # Lerner condition of a monopolist: the margin of the index is 1 / 1.5
    index_margin = 1 - (ces.calibration.costs / ces.prices_post)
    assert np.all(index_margin > 0.6) and np.all(index_margin < 0.73)
