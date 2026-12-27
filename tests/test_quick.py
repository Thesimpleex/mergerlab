"""`mergerlab quick`: hand-coded equilibria, assumptions, input checks and the saved case file."""

import numpy as np
import pytest
from scipy import optimize

from mergerlab import InputError, analyze, load_case, quick_case
from mergerlab.cli import main

SHARES = [30, 25, 20, 15]


def outcome(q, kind):
    an = analyze(q.case, draws=0)
    return next(o for o in an.simulation.outcomes if o.spec.kind == kind)


def solve(foc, n):
    """Root of a first-order-condition system, by scipy and from pre-merger prices of one."""
    sol = optimize.root(foc, np.ones(n), tol=1e-13)
    assert np.max(np.abs(foc(sol.x))) < 1e-10
    return sol.x


def partners(n):
    """Whose profits firm i internalises after firms 0 and 1 merge."""
    own = np.eye(n)
    own[0, 1] = own[1, 0] = 1
    return own


def test_logit_matches_an_equilibrium_written_out_by_hand():
    s, m = np.array(SHARES) / 100, 0.4  # the remaining 10% are other sellers at fixed prices
    alpha = (1 / m - s[0]) / (1 - s[0])  # market elasticity -1 at equal prices of one
    s0 = 1 / alpha
    s = (1 - s0) * s
    costs = 1 - 1 / (alpha * (1 - s))
    fixed = s0 + (1 - s0) * 0.10
    delta = np.log(s / fixed)

    def foc(p):
        e = np.exp(delta - alpha * (p - 1))
        q = e / (1 + e.sum())
        dq = alpha * (np.outer(q, q) - np.diag(q))  # dq_j / dp_i
        return q + (partners(4) * dq) @ (p - costs)

    q = quick_case(SHARES, [1, 2], 40)
    np.testing.assert_allclose(outcome(q, "logit").prices_post, solve(foc, 4), rtol=1e-9)


def test_ces_matches_an_equilibrium_written_out_by_hand():
    s, m = np.array(SHARES) / 100, 0.4
    sigma = (1 / m - s[0]) / (1 - s[0])  # margin = 1 / (sigma (1 - s) + s) at an elasticity of -1
    costs = 1 - 1 / (sigma * (1 - s) + s)

    def foc(p):
        t = s * p ** (1 - sigma)
        w = t / (0.10 + t.sum())
        x = w / p  # quantities at a constant market expenditure of one
        dx = (sigma - 1) * np.outer(w, x) - np.diag(sigma * x)  # p_i dx_j / dp_i
        return x + (partners(4) * (dx / p[:, None])) @ (p - costs)

    q = quick_case(SHARES, [1, 2], 40)
    np.testing.assert_allclose(outcome(q, "ces").prices_post, solve(foc, 4), rtol=1e-9)


def test_linear_matches_the_closed_form_of_a_linear_system():
    s, m = np.array(SHARES) / 100, 0.4
    s = (1 - (1 - s[0]) / (1 / m - s[0])) * s  # outside share from the logit, 1 / alpha
    margins = m * (1 - s[0]) / (1 - s)  # logit margins at equal prices
    slope = s / margins  # own slope from the single-product condition q = b (p - c)
    diversion = s[None, :] / (1 - s[:, None])
    jac = slope[:, None] * diversion  # dq_j / dp_i
    np.fill_diagonal(jac, -slope)
    # q + (own * jac)(p - c) = 0 with q = s + jac' (p - 1), linear in p
    own = partners(4) * jac
    p = np.linalg.solve(jac.T + own, jac.T @ np.ones(4) - s + own @ (1 - margins))
    q = quick_case(SHARES, [1, 2], 40)
    np.testing.assert_allclose(outcome(q, "linear").prices_post, p, rtol=1e-10)


def test_pcaids_own_elasticity_is_minus_one_over_the_margin():
    q = quick_case(SHARES, [1, 2], 40, market_elasticity=-0.8)
    o = outcome(q, "pcaids")
    assert o.calibration.fitted_margins[0] == pytest.approx(0.4, rel=1e-12)
    # Epstein and Rubinfeld: e_ii = -1 + b_ii / w_i + w_i (e + 1), b_jj from proportionality;
    # the shares are those of the market, 10% of other sellers included
    w = np.array(SHARES) / 100
    b0 = w[0] * (-2.5 + 1 - w[0] * (-0.8 + 1))
    b = b0 * w * (1 - w) / (w[0] * (1 - w[0]))
    own = -1 + b / w + w * (-0.8 + 1)
    np.testing.assert_allclose(o.calibration.fitted_margins, -1 / own, rtol=1e-10)


def test_every_form_runs_and_only_an_explicit_outside_share_replaces_the_elasticity():
    q = quick_case([40, 35, 25], [2, 3], 30, market_elasticity=-1.4)
    with_outside = quick_case([40, 35, 25], [2, 3], 30, outside_share=10)
    for x in (q, with_outside):
        assert [m.kind for m in x.case.models] == ["logit", "ces", "linear", "pcaids"]
        assert [k for k, _ in x.needs_assumption] == ["Nested logit"]
    assert q.case.market.market_elasticity == -1.4 and q.case.market.shares.outside is None
    assert with_outside.case.market.market_elasticity is None
    assert with_outside.case.market.shares.outside == pytest.approx(0.1)
    a, b = (analyze(x.case, draws=0).simulation for x in (q, with_outside))
    implied = [o.implied_market_elasticity for o in a.outcomes]
    assert implied == pytest.approx([-1.4] * 4, rel=1e-10)
    assert len({round(o.implied_market_elasticity, 3) for o in b.outcomes}) == 3
    # neither the derived nor the assumed outside share touches the concentration measures
    assert a.concentration.hhi_pre == pytest.approx(40**2 + 35**2 + 25**2)
    assert b.concentration.hhi_pre == pytest.approx(a.concentration.hhi_pre)
    assert b.concentration.hhi_post == pytest.approx(a.concentration.hhi_post)


def test_shares_below_one_hundred_leave_the_rest_to_other_sellers():
    q = quick_case([30, 25, 20, 15], [1, 2], 40)
    assert q.case.market.shares.others == pytest.approx(0.1)
    c = analyze(q.case, draws=0).simulation.concentration
    assert (c.hhi_pre, c.delta_hhi) == (pytest.approx(2150), pytest.approx(1500))
    both = quick_case([30, 25, 20, 15], [1, 2], 40, outside_share=20).case
    assert both.market.shares.others == pytest.approx(0.08)
    c = analyze(both, draws=0).simulation.concentration
    assert (c.hhi_pre, c.delta_hhi) == (pytest.approx(2150), pytest.approx(1500))


def test_the_saved_ranges_vary_the_elasticity_of_every_form():
    from mergerlab import case_sensitivity

    r = case_sensitivity(quick_case([40, 35, 25], [2, 3], 30).case)
    varied = {x.kind for x in r.rows if x.input == "market_elasticity"}
    assert varied == {"logit", "ces", "linear", "pcaids"}
    assert all(x.low.ok and x.high.ok for x in r.rows)
    strong = quick_case([40, 35, 25], [2, 3], 80, market_elasticity=-1.2)
    lo, hi = strong.case.priors.market_elasticity_range
    assert -1 / 0.8 < lo < -1.2 < hi


def test_rounded_shares_are_rescaled_and_said_so():
    q = quick_case([40.2, 35.1, 25.0], [1, 2], 30)
    assert q.case.market.shares.values.sum() == pytest.approx(1.0)
    assert dict(q.assumptions)["Rounding"].startswith("shares sum to 100.3%")


def test_every_filled_in_input_is_listed():
    notes = dict(quick_case(SHARES, [1, 2], 40).assumptions)
    assert set(notes) == {
        "Competition", "Margin", "Market elasticity", "Switching", "Other sellers", "Prices",
    }  # fmt: skip
    assert "Bertrand" in notes["Competition"] and "one more unit" in notes["Competition"]
    assert "keep their prices" in notes["Other sellers"] and "lower bound" in notes["Other sellers"]
    assert "in proportion to market shares" in notes["Switching"]
    full = {k for k, _ in quick_case([40, 35, 25], [1, 2], 40).assumptions}
    assert "Other sellers" not in full
    priced = quick_case(SHARES, [1, 2], 40, prices=[1, 2, 3, 4], outside_share=10).assumptions
    assert {"Outside price", "Outside good"} <= {k for k, _ in priced}
    assert "Prices" not in {k for k, _ in priced}


def test_the_margin_belongs_to_the_first_merging_firm_or_the_one_named():
    lerner = quick_case(SHARES, [3, 1], 40).case.market.lerner
    assert np.flatnonzero(np.isfinite(lerner)).tolist() == [2]
    lerner = quick_case(SHARES, [1, 2], 40, margin_of=4).case.market.lerner
    assert np.flatnonzero(np.isfinite(lerner)).tolist() == [3]


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--prices", "2", "3", "2.5", "1.7", "--share-basis", "quantity"],
        ["--prices", "2", "3", "2.5", "1.7", "--names", 'Ä "x"', "B # c", "C\\d", "[D]"],
        ["--revenue", "120", "--unit", "million", "--currency", "EUR", "--efficiency", "3"],
        ["--market-elasticity", "-0.7", "--margin-of", "3"],
        ["--outside-share", "12"],
    ],
)
def test_the_saved_case_gives_the_same_results(tmp_path, capsys, extra):
    path = tmp_path / "saved.toml"
    argv = ["--shares", "33.3", "25.1", "20", "15", "--merge", "1", "2", "--margin", "37", *extra]
    assert main(["quick", *argv, "--save", str(path)]) == 0
    capsys.readouterr()
    kwargs = {}
    for flag, key, kind in (
        ("--prices", "prices", float),
        ("--names", "names", str),
    ):
        if flag in extra:
            at = extra.index(flag) + 1
            kwargs[key] = [kind(x) for x in extra[at : at + 4]]
    for flag, key, kind in (
        ("--share-basis", "share_basis", str),
        ("--revenue", "revenue", float),
        ("--unit", "revenue_unit", str),
        ("--currency", "currency", str),
        ("--efficiency", "efficiency", float),
        ("--outside-share", "outside_share", float),
        ("--market-elasticity", "market_elasticity", float),
        ("--margin-of", "margin_of", int),
    ):
        if flag in extra:
            kwargs[key] = kind(extra[extra.index(flag) + 1])
    direct = analyze(quick_case([33.3, 25.1, 20, 15], [1, 2], 37, **kwargs).case, draws=0)
    again = analyze(load_case(path), draws=0)
    for a, b in zip(direct.simulation.outcomes, again.simulation.outcomes, strict=True):
        assert a.ok and b.ok and a.spec.kind == b.spec.kind
        np.testing.assert_array_equal(a.prices_post, b.prices_post)
        assert a.consumer_harm == b.consumer_harm
    assert again.simulation.concentration == direct.simulation.concentration


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"margin": 0.4}, "did you mean 40"),
        ({"margin": 120}, "between 0 and 100"),
        ({"names": ["A", "B"]}, "2 names for 4 shares"),
        ({"names": ["A", "A", "B", "C"]}, "different from each other"),
        ({"prices": [1, 2]}, "2 prices for 4 shares"),
        ({"prices": [1, 2, 0, 1]}, "must be positive"),
        ({"revenue": -1}, "must be positive"),
        ({"efficiency": 100}, "between 0 and 100"),
        ({"market_elasticity": 1}, "must be negative"),
        ({"margin_of": 7}, "between 1 and 4"),
        ({"outside_share": 100}, "between 0 and 100"),
        ({"market_elasticity": -2.6}, r"weaker than -2\.5"),
        ({"share_basis": "value"}, "'revenue' or 'quantity'"),
        ({"shares": [0.3, 0.25, 0.2]}, "did you mean 30 25 20"),
        ({"shares": [80, 60]}, r"at most 100 \(got 140\)"),
        ({"shares": [30, float("nan"), 20]}, "must be positive"),
        ({"shares": [30]}, "at least two firms"),
        ({"merge": [0, 1]}, r"between 1 and 4 \(got 0\)"),
        ({"merge": [1, 9]}, r"between 1 and 4 \(got 9\)"),
        ({"merge": [2, 2]}, "two different firms"),
    ],
)
def test_quick_rejects_inconsistent_input(kwargs, message):
    args = {"shares": SHARES, "merge": [1, 2], "margin": 40, **kwargs}
    with pytest.raises(InputError, match=message) as caught:
        quick_case(**args)
    assert "--" not in str(caught.value) and "<" not in str(caught.value)
    assert caught.value.for_command_line().startswith("--")
