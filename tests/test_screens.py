import numpy as np
import pytest

from mergerlab.screens import (
    ALL_RULESETS,
    Concentration,
    concentration,
    delta_hhi_pair,
    hhi,
    screen,
    screen_eu2004,
    screen_eu2026,
    screen_us2010,
    screen_us2023,
)
from mergerlab.units import Ownership, Shares


def conc(pre, delta, share=0.2):
    return Concentration(pre, pre + delta, delta, share, 5, 4)


def test_hhi_examples_from_the_guidelines():
    assert hhi([0.2] * 5) == pytest.approx(2000)  # 2023 Guidelines, footnote 13
    assert hhi([1 / 6] * 6) == pytest.approx(1666.667, abs=1e-3)
    assert hhi([0.4, 0.2, 0.15, 0.15, 0.10]) == pytest.approx(2550)  # EU guidelines, footnote 18
    assert delta_hhi_pair(0.30, 0.15) == pytest.approx(900)  # EU guidelines, footnote 19


def test_delta_hhi_equals_difference_of_hhi():
    s = np.array([0.30, 0.15, 0.25, 0.20, 0.10])
    pre = Ownership.from_owners(list("ABCDE"))
    post = pre.merged(["A", "B"])
    c = concentration(Shares.within(s, "revenue"), pre, post)
    assert c.hhi_pre == pytest.approx(hhi(s))
    assert c.delta_hhi == pytest.approx(delta_hhi_pair(0.30, 0.15))
    assert c.merged_share == pytest.approx(0.45)
    assert (c.n_firms_pre, c.n_firms_post) == (5, 4)


def test_outside_good_conventions():
    s = Shares.total([0.3, 0.2, 0.1], "revenue")
    pre = Ownership.from_owners(["A", "B", "C"])
    post = pre.merged(["A", "B"])
    atom = concentration(s, pre, post, outside="atomistic")
    excl = concentration(s, pre, post, outside="exclude")
    assert atom.hhi_pre == pytest.approx(1e4 * (0.09 + 0.04 + 0.01))
    assert excl.hhi_pre == pytest.approx(1e4 * (0.25 + 0.111111 + 0.027778), rel=1e-4)
    assert excl.hhi_pre > atom.hhi_pre


def test_us2023_thresholds():
    assert screen_us2023(conc(1700, 150)).status == "presumed_harmful"  # post 1850 > 1800
    assert screen_us2023(conc(1700, 100)).status == "no_presumption"  # delta must exceed 100
    assert screen_us2023(conc(1700, 101)).status == "presumed_harmful"
    assert screen_us2023(conc(1650, 150)).status == "no_presumption"  # post exactly 1800
    assert screen_us2023(conc(900, 150, share=0.31)).status == "presumed_harmful"
    assert screen_us2023(conc(900, 150, share=0.30)).status == "no_presumption"
    assert screen_us2023(conc(900, 100, share=0.40)).status == "no_presumption"


def test_us2010_categories():
    assert screen_us2010(conc(1800, 99)).status == "unlikely_concerns"
    assert screen_us2010(conc(1000, 300)).status == "unlikely_concerns"  # post 1300 < 1500
    assert screen_us2010(conc(1800, 150)).status == "warrants_scrutiny"  # moderately concentrated
    assert screen_us2010(conc(2000, 100)).status == "unlikely_concerns"  # moderate needs > 100
    assert screen_us2010(conc(2500, 150)).status == "warrants_scrutiny"  # highly, 100-200
    assert screen_us2010(conc(2500, 201)).status == "presumed_harmful"
    assert screen_us2010(conc(2500, 200)).status == "warrants_scrutiny"


def test_eu2004_indicators():
    assert screen_eu2004(conc(500, 400, share=0.30)).status == "unlikely_concerns"  # post < 1000
    assert screen_eu2004(conc(1500, 200, share=0.35)).status == "unlikely_concerns"  # delta < 250
    assert screen_eu2004(conc(1500, 300, share=0.35)).status == "warrants_scrutiny"
    assert screen_eu2004(conc(2500, 149, share=0.35)).status == "unlikely_concerns"
    assert screen_eu2004(conc(2500, 150, share=0.35)).status == "warrants_scrutiny"
    assert screen_eu2004(conc(3000, 800, share=0.20)).status == "unlikely_concerns"  # share <= 25%
    assert screen_eu2004(conc(3000, 800, share=0.55)).status == "possible_dominance"
    assert "40% to 50%" in screen_eu2004(conc(3000, 800, share=0.45)).summary


@pytest.mark.parametrize(
    ("post", "expected"),
    [(1499, "unlikely_concerns"), (1500, "warrants_scrutiny"), (1501, "warrants_scrutiny")],
)
def test_us2010_unconcentrated_boundary_is_1500(post, expected):
    assert screen_us2010(conc(post - 150, 150)).status == expected


@pytest.mark.parametrize(
    ("post", "expected"),
    [(2500, "warrants_scrutiny"), (2501, "warrants_scrutiny")],
)
def test_us2010_moderately_concentrated_summary_follows_the_status(post, expected):
    res = screen_us2010(conc(post - 150, 150))
    assert res.status == expected and "warrants scrutiny" in res.summary
    exact = screen_us2010(conc(1900, 100))
    assert exact.status == "unlikely_concerns" and "warrants scrutiny" not in exact.summary


@pytest.mark.parametrize(
    ("share", "expected"),
    [
        (0.25, "unlikely_concerns"),
        (0.2501, "warrants_scrutiny"),
        (0.30, "warrants_scrutiny"),
        (0.4999, "warrants_scrutiny"),
        (0.50, "possible_dominance"),
    ],
)
def test_eu2004_share_boundaries(share, expected):
    assert screen_eu2004(conc(3000, 800, share=share)).status == expected


@pytest.mark.parametrize(
    ("post", "delta", "expected"),
    [
        (999, 300, "unlikely_concerns"),  # HHI below 1,000
        (1000, 300, "warrants_scrutiny"),
        (1749, 249, "unlikely_concerns"),  # 1,000-2,000 band, delta below 250
        (1750, 250, "warrants_scrutiny"),
        (1800, 251, "warrants_scrutiny"),
        (2000, 249, "unlikely_concerns"),  # upper end of the band
        (2000, 250, "warrants_scrutiny"),
        (2150, 149, "unlikely_concerns"),  # above 2,000, delta below 150
        (2150, 150, "warrants_scrutiny"),
        (2001, 200, "warrants_scrutiny"),
    ],
)
def test_eu2004_hhi_and_delta_boundaries(post, delta, expected):
    assert screen_eu2004(conc(post - delta, delta, share=0.35)).status == expected


def test_screen_runs_all_rulesets_and_rejects_unknown():
    res = screen(conc(1700, 150))
    assert [r.ruleset for r in res] == ["us2023", "us2010", "eu2026"]
    everything = screen(conc(1700, 150), ALL_RULESETS)
    assert [r.ruleset for r in everything] == ["us2023", "us2010", "eu2026", "eu2004"]
    assert all(r.citation and r.reference for r in everything)
    with pytest.raises(ValueError, match="unknown rule set"):
        screen(conc(1700, 150), ("us1992",))


def test_hhi_rejects_nan_and_empty_input():
    with pytest.raises(ValueError, match="finite"):
        hhi([0.5, float("nan")])
    with pytest.raises(ValueError, match="non-empty"):
        hhi([])


def test_hhi_input_validation():
    with pytest.raises(ValueError, match="fractions"):
        hhi([0.7, 0.5])
    with pytest.raises(ValueError, match="fractions"):
        delta_hhi_pair(0.7, 0.5)


@pytest.mark.parametrize(
    ("post", "delta", "share", "expected"),
    [
        (3000, 800, 0.2499, "unlikely_concerns"),  # point a: below 25%
        (3000, 800, 0.25, "no_indicator"),
        (3000, 149, 0.4999, "unlikely_concerns"),  # point b: below 50% and delta below 150
        (3000, 150, 0.4999, "no_indicator"),
        (3000, 149, 0.50, "possible_dominance"),  # paragraph 116
        (999, 300, 0.26, "unlikely_concerns"),  # point c: HHI below 1,000
        (1000, 300, 0.26, "no_indicator"),
        (1000, 249, 0.26, "unlikely_concerns"),  # point d: 1,000 to 2,000, delta below 250
        (2000, 249, 0.26, "unlikely_concerns"),
        (2000, 250, 0.26, "no_indicator"),
        (2001, 249, 0.26, "no_indicator"),
    ],
)
def test_eu2026_boundaries(post, delta, share, expected):
    res = screen_eu2026(conc(post - delta, delta, share=share))
    assert res.status == expected
    assert "presumption of harm" in res.summary or expected == "unlikely_concerns"


def test_eu2026_names_high_shares_and_highly_concentrated_markets():
    assert "paragraph 131" not in screen_eu2026(conc(1700, 300, share=0.35)).summary
    assert "highly concentrated" in screen_eu2026(conc(1701, 300, share=0.35)).summary
    assert "high combined share (40.0%)" in screen_eu2026(conc(1701, 300, share=0.40)).summary


def exact_status(shares, merged, unknown=0):
    """Readings from integer percent shares in integer arithmetic.

    ``unknown`` is the size of one further seller, in percentage points.
    """
    a, b = (shares[i] for i in merged)
    delta = 2 * a * b
    post = sum(x * x for x in shares) + delta + unknown**2
    s = a + b
    us2023 = "presumed_harmful" if delta > 100 and (post > 1800 or s > 30) else "no_presumption"
    if delta < 100 or post < 1500 or (post <= 2500 and delta == 100):
        us2010 = "unlikely_concerns"
    elif post > 2500 and delta > 200:
        us2010 = "presumed_harmful"
    else:
        us2010 = "warrants_scrutiny"
    band = post < 1000 or (post <= 2000 and delta < 250)
    if s >= 50:
        eu2026 = eu2004 = "possible_dominance"
    else:
        eu2026 = "unlikely_concerns" if s < 25 or delta < 150 or band else "no_indicator"
        eu2004 = "unlikely_concerns" if s <= 25 or band else "warrants_scrutiny"
        if post > 2000 and delta < 150:
            eu2004 = "unlikely_concerns"
    return {"us2023": us2023, "us2010": us2010, "eu2026": eu2026, "eu2004": eu2004}


def test_readings_at_integer_percentages_are_free_of_binary_rounding():
    """Every pair of integer shares, in several markets, with and without other sellers."""
    checked = depends = 0
    for a in range(1, 60):
        for b in range(1, a + 1):
            for rest in ([20, 10], [30], [10, 10, 5], [25, 15], [12, 8, 5, 5], [1]):
                shares = [a, b, *rest]
                total = sum(shares)
                if total > 100:
                    continue
                owners = [f"F{i}" for i in range(len(shares))]
                pre = Ownership.from_owners(owners)
                others = (100 - total) / 100 if total < 100 else None
                s = Shares.within([x / 100 for x in shares], "revenue", others)
                c = concentration(s, pre, pre.merged(owners[:2]))
                low = exact_status(shares, (0, 1))
                high = exact_status(shares, (0, 1), unknown=100 - total)
                for r in screen(c, ALL_RULESETS):
                    ends = (low[r.ruleset], high[r.ruleset])
                    if ends[0] == ends[1]:
                        assert (r.status, r.bounds) == (ends[0], None), shares
                    else:
                        assert (r.status, r.bounds) == ("depends_on_others", ends), shares
                        depends += 1
                checked += 1
    assert checked > 5000 and depends > 1000


def test_other_sellers_count_in_the_market_and_the_outside_good_only_on_request():
    owners = Ownership.from_owners(["A", "B", "C"])
    post = owners.merged(["A", "B"])
    s = Shares.total([0.30, 0.20, 0.20], "revenue", outside=0.20, others=0.10)
    inside = concentration(s, owners, post, outside="exclude")
    assert inside.merged_share == pytest.approx(0.625)
    assert inside.hhi_pre == pytest.approx(37.5**2 + 25**2 + 25**2)
    everything = concentration(s, owners, post)
    assert everything.merged_share == pytest.approx(0.5)


def unlisted(*shares):
    """Two or more listed firms, the first two merge, the rest of the market is of unknown size."""
    pre = Ownership.from_owners([f"F{i}" for i in range(len(shares))])
    s = Shares.within([x / 100 for x in shares], "revenue", (100 - sum(shares)) / 100)
    return concentration(s, pre, pre.merged(["F0", "F1"]))


def test_no_all_clear_from_an_hhi_that_is_only_a_lower_bound():
    c = unlisted(20, 10)  # HHI 900 if the other 70% are many, 900 + 70^2 if they are one firm
    assert (c.hhi_post, c.hhi_post_upper) == (pytest.approx(900), pytest.approx(5800))
    assert c.hhi_pre_upper == pytest.approx(5400)
    results = {r.ruleset: r for r in screen(c, ALL_RULESETS)}
    assert {r.status for r in results.values()} == {"depends_on_others"}
    assert results["us2023"].bounds == ("no_presumption", "presumed_harmful")
    assert results["us2010"].bounds == ("unlikely_concerns", "presumed_harmful")
    assert results["eu2026"].bounds == ("unlikely_concerns", "no_indicator")
    assert results["eu2004"].bounds == ("unlikely_concerns", "warrants_scrutiny")
    for r in results.values():
        assert "900 (many small sellers)" in r.summary and "5,800 (one firm)" in r.summary


def test_reasons_that_do_not_rest_on_the_hhi_level_give_a_reading_all_the_same():
    a = screen_eu2026(unlisted(15, 5))  # point (a), share below 25%
    b = screen_eu2026(unlisted(28, 2))  # point (b), share below 50% and delta 112
    assert a.status == b.status == "unlikely_concerns"
    assert "(point a)" in a.summary and "(point c)" not in a.summary
    assert "(point b)" in b.summary and "HHI" not in b.summary
    high = screen_us2023(unlisted(30, 25))
    assert high.status == "presumed_harmful"
    assert "post-merger HHI of at least 3,025 exceeds 1,800" in high.summary
    low = screen_us2010(unlisted(20, 18, 15, 15, 12, 10))  # HHI 2,138, with one more firm 2,238
    assert low.status == "warrants_scrutiny"


def test_equal_readings_at_both_ends_hold_in_between():
    """Two unknown sellers of any sizes never give a reading outside the two ends."""
    order = ["unlikely_concerns", "no_presumption", "warrants_scrutiny", "no_indicator"]
    order += ["presumed_harmful", "possible_dominance"]
    for listed in ((20, 10), (15, 5), (24, 6), (30, 12), (35, 4), (12, 11, 30)):
        rest = 100 - sum(listed)
        ends = {r.ruleset: r.bounds or (r.status,) * 2 for r in screen(unlisted(*listed))}
        for x in range(rest + 1):
            shares = [*listed, x, rest - x]
            for name, status in exact_status(shares, (0, 1)).items():
                if name in ends:
                    low, high = (order.index(s) for s in ends[name])
                    assert low <= order.index(status) <= high
