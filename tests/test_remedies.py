"""Single-product divestiture evaluation."""

from dataclasses import replace

import numpy as np
import pytest

from mergerlab import (
    Margins,
    Market,
    ModelSpec,
    Ownership,
    Shares,
    compare_divestitures,
    evaluate_divestitures,
    simulate_one,
)


def two_by_two_market():
    """A owns a1, a2; B owns b1, b2; C is a fringe brand. Logit with a known outside share."""
    return Market.build(
        [1.0, 1.1, 0.9, 1.0, 1.0],
        Shares.total([0.18, 0.08, 0.20, 0.06, 0.28], "quantity"),
        Margins.lerner([0.35, np.nan, np.nan, np.nan, np.nan]),
        ["A", "A", "B", "B", "C"],
        labels=["a1", "a2", "b1", "b2", "c"],
    )


def test_every_divestiture_lowers_harm_and_options_are_ranked():
    mk = two_by_two_market()
    post = mk.ownership.merged(["A", "B"])
    report = evaluate_divestitures(ModelSpec("logit"), mk, post)
    base = report.baseline.consumer_harm
    assert base is not None and base > 0
    assert [o.label for o in report.options].count("a1") == 1
    harms = [o.consumer_harm for o in report.options]
    assert all(h is not None and 0 <= h < base for h in harms)
    assert harms == sorted(harms)
    assert report.best is report.options[0]
    for o in report.options:
        assert o.max_price_change is not None and o.max_price_change < max(
            report.baseline.price_change
        )


def test_divesting_the_closest_substitute_of_the_biggest_product_helps_most():
    mk = two_by_two_market()
    post = mk.ownership.merged(["A", "B"])
    report = evaluate_divestitures(ModelSpec("logit"), mk, post)
    # logit diversion is proportional to share, so the largest overlapping product is the
    # one whose removal from the merged firm's portfolio removes most internalised diversion
    assert report.best is not None and report.best.label in {"a1", "b1"}


def test_single_product_firms_are_fully_restored_by_any_divestiture():
    mk = Market.build(
        [1.0, 1.0, 1.0],
        Shares.total([0.3, 0.25, 0.25], "quantity"),
        Margins.lerner([0.4, np.nan, np.nan]),
        ["X", "Y", "Z"],
    )
    post = mk.ownership.merged(["X", "Y"])
    report = evaluate_divestitures(ModelSpec("logit"), mk, post)
    for o in report.options:
        np.testing.assert_allclose(o.outcome.prices_post, mk.prices, rtol=1e-10)
        assert o.consumer_harm == pytest.approx(0.0, abs=1e-10)


def test_restoring_pre_merger_ownership_and_matching_a_direct_simulation():
    mk = two_by_two_market()
    post = mk.ownership.merged(["A", "B"])
    out = simulate_one(ModelSpec("logit"), mk, mk.ownership)
    np.testing.assert_allclose(out.prices_post, mk.prices, rtol=1e-10)
    report = evaluate_divestitures(ModelSpec("logit"), mk, post, candidates=[1])
    owners = list(post.owners)
    owners[1] = "divested:a2"
    direct = simulate_one(ModelSpec("logit"), mk, Ownership.from_owners(owners))
    assert report.options[0].consumer_harm == pytest.approx(direct.consumer_harm)


def test_validation():
    mk = two_by_two_market()
    post = mk.ownership.merged(["A", "B"])
    with pytest.raises(ValueError, match="merging parties"):
        evaluate_divestitures(ModelSpec("logit"), mk, post, candidates=[4])
    with pytest.raises(ValueError, match="does not differ"):
        evaluate_divestitures(ModelSpec("logit"), mk, mk.ownership)
    with pytest.raises(ValueError, match="from_owners"):
        evaluate_divestitures(ModelSpec("logit"), mk, Ownership(np.eye(5)))


def test_the_divested_product_does_not_get_the_mergers_cost_saving():
    """An efficiency belongs to the merged firm; the buyer inherits the pre-merger cost."""
    mk = two_by_two_market()
    post, spec = mk.ownership.merged(["A", "B"]), ModelSpec("logit")
    report = evaluate_divestitures(spec, mk, post, efficiency=0.10)
    for option in report.options:
        o = option.outcome
        demand, costs = o.calibration.demand, o.calibration.costs.copy()
        owners = list(post.owners)
        owners[option.product] = "buyer"
        ownership = Ownership.from_owners(owners)
        kept = [i for i in range(mk.n_products) if owners[i] == "A"]
        costs[kept] *= 0.90
        # first-order conditions of every firm at the reported prices and these costs
        p = o.prices_post
        foc = demand.quantities(p) + (ownership.matrix * demand.jacobian(p).T) @ (p - costs)
        assert np.max(np.abs(foc) / demand.quantities(p)) < 1e-9


def test_compare_divestitures_agrees_with_direct_simulations_of_every_option():
    mk = replace(two_by_two_market(), outside_price=1.0)
    post, spec = mk.ownership.merged(["A", "B"]), ModelSpec("logit")
    specs = [spec, ModelSpec("ces")]
    report = compare_divestitures(specs, mk, post)
    w = mk.prices * mk.quantities()
    for option in report.options:
        owners = list(post.owners)
        owners[option.product] = "buyer"
        ownership = Ownership.from_owners(owners)
        for s in specs:
            harm = simulate_one(s, mk, post).consumer_harm
            direct = simulate_one(s, mk, ownership)
            assert option.remaining[s.kind] == pytest.approx(direct.consumer_harm / harm, rel=1e-8)
            idx = list(report.parties)
            average = float(w[idx] @ direct.price_change[idx] / w[idx].sum())
            assert option.average_change[s.kind] == pytest.approx(average, abs=1e-10)
        shares = [
            sum(mk.shares.values[i] for i in range(mk.n_products) if owners[i] == o)
            for o in dict.fromkeys(owners)
        ]
        assert option.concentration.hhi_post == pytest.approx(1e4 * sum(x * x for x in shares))
    means = [o.mean_remaining for o in report.options]
    assert means == sorted(means)
    for s in specs:
        best = report.best(s.kind)
        assert best.remaining[s.kind] == min(o.remaining[s.kind] for o in report.usable)


def test_options_that_undo_the_merger_are_marked():
    mk = Market.build(
        [1.0, 1.0, 1.0],
        Shares.total([0.3, 0.3, 0.2], "quantity"),
        Margins.lerner([0.4, np.nan, np.nan]),
        ["A", "B", "C"],
        outside_price=1.0,
    )
    report = compare_divestitures([ModelSpec("logit")], mk, mk.ownership.merged(["A", "B"]))
    assert report.usable == () and report.best("logit") is None
    assert all(o.undoes_merger for o in report.options)
