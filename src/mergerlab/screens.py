"""Concentration measures and versioned guideline screens.

Thresholds are taken from the official texts:

* U.S. Department of Justice and Federal Trade Commission, *Merger Guidelines* (December
  18, 2023), section 2.1 (Guideline 1), pp. 5-6.
* U.S. Department of Justice and Federal Trade Commission, *Horizontal Merger
  Guidelines* (August 19, 2010), section 5.3, pp. 18-19.
* European Commission, *Guidelines on the assessment of horizontal mergers under the
  Council Regulation on the control of concentrations between undertakings*, OJ C 31,
  5.2.2004, p. 5, paragraphs 17 to 21. They apply to mergers notified before 2027.
* European Commission, *Guidelines on the assessment of mergers under Council Regulation
  (EC) No 139/2004*, C(2026) 8802 final, 7.12.2026, paragraphs 67, 69, 116, 131 and 133.
  They supersede the 2004 text and apply to mergers notified from 1 January 2027
  (paragraph 3).

A screen is a first indicator. None of the guidelines turns these numbers into a
finding. The U.S. 2023 presumption is rebuttable. Both EU texts name levels at which
concerns are unlikely and attach no presumption of harm to the levels above them; the 2004
text says so expressly for its HHI levels (paragraph 21). The EU screens therefore never
return ``presumed_harmful``: a combined share of 50% or more is reported as
``possible_dominance`` (2004: paragraph 17, 2026: paragraph 116).

Measures are rounded to nine decimals before they are compared with a threshold, so that a
share of 16% plus 14% does not exceed 30% through binary rounding.

If part of the market belongs to sellers of unknown size, its HHI lies between two values: the
one computed here, where each of them is negligible, and that plus the square of their joint
share, where they are one firm. Every rule set is applied at both ends. If the readings differ
the result is ``depends_on_others``. For a given change and combined share the readings only move
from milder to stricter as the HHI rises, so equal readings at both ends hold in between as well.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .formatting import hhi_ends, points
from .units import FloatArray, Ownership, Shares

Status = Literal[
    "presumed_harmful",
    "warrants_scrutiny",
    "unlikely_concerns",
    "no_presumption",
    "possible_dominance",
    "no_indicator",
    "depends_on_others",
]
READINGS: dict[Status, str] = {
    "presumed_harmful": "presumption triggered",
    "possible_dominance": "may indicate dominance",
    "warrants_scrutiny": "warrants scrutiny",
    "unlikely_concerns": "concerns unlikely",
    "no_presumption": "no presumption",
    "no_indicator": "no indicator of absence of concerns",
    "depends_on_others": "depends on the other sellers",
}
"""Every status in words."""
ALL_RULESETS = ("us2023", "us2010", "eu2026", "eu2004")
"""Every rule set that can be selected."""
RULESETS = ("us2023", "us2010", "eu2026")
"""Rule sets applied by default; ``eu2004`` is for mergers notified before 2027."""


@dataclass(frozen=True)
class Concentration:
    """HHI statistics of a merger, in points on the 0 to 10,000 scale.

    ``others`` is the share of sellers whose sizes are unknown. They add nothing to ``hhi_pre``
    and ``hhi_post``, which are therefore lower bounds; the change is exact.
    """

    hhi_pre: float
    hhi_post: float
    delta_hhi: float
    merged_share: float
    n_firms_pre: int
    n_firms_post: int
    others: float = 0.0

    @property
    def hhi_pre_upper(self) -> float:
        """HHI before the merger if the sellers of unknown size are one firm."""
        return self.hhi_pre + 1e4 * self.others**2

    @property
    def hhi_post_upper(self) -> float:
        """HHI after the merger if the sellers of unknown size are one firm."""
        return self.hhi_post + 1e4 * self.others**2


@dataclass(frozen=True)
class GuidelineResult:
    """Outcome of one guideline rule set.

    ``bounds`` holds the readings at the lowest and at the highest HHI that sellers of unknown
    size allow, if the two differ; ``status`` is then ``depends_on_others``.
    """

    ruleset: str
    name: str
    status: Status
    summary: str
    citation: str
    reference: str = ""
    bounds: tuple[Status, Status] | None = None


def hhi(shares: ArrayLike, ownership: Ownership | None = None) -> float:
    """Herfindahl-Hirschman index ``10^4 sum_f s_f^2`` of share fractions.

    With an ownership matrix the products of one owner are aggregated into a firm.
    """
    s = np.asarray(shares, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("shares must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(s)):
        raise ValueError("shares must be finite")
    if np.any(s < 0) or s.sum() > 1 + 1e-9:
        raise ValueError("shares must be a vector of non-negative fractions summing to at most 1")
    if ownership is None:
        return float(1e4 * np.sum(s**2))
    if not ownership.is_binary:
        raise ValueError("HHI needs binary ownership; aggregate partial ownership first")
    return float(1e4 * s @ (ownership.matrix @ s))


def delta_hhi_pair(share_a: float, share_b: float) -> float:
    """``2 s_a s_b 10^4``: the HHI increase when two firms with these shares merge."""
    if not (0 <= share_a <= 1 and 0 <= share_b <= 1 and share_a + share_b <= 1 + 1e-12):
        raise ValueError("shares must be fractions whose sum does not exceed 1")
    return 2e4 * share_a * share_b


def concentration(
    shares: Shares,
    pre: Ownership,
    post: Ownership,
    outside: Literal["atomistic", "exclude"] = "atomistic",
) -> Concentration:
    """HHI before and after the change from ``pre`` to ``post`` ownership.

    Other sellers belong to the market: they count in every share, but add nothing to the
    HHI because the size of each is unknown, so the HHI level is a lower bound when there
    are any. ``outside="exclude"`` leaves the outside good out of the market.
    ``outside="atomistic"`` counts it like other sellers; that is right only where the
    outside share stands for a fringe of small sellers. For shares without an outside good
    the two coincide.
    """
    market = shares if outside == "atomistic" else shares.in_market()
    s: FloatArray = market.values
    hhi_pre = hhi(s, pre)
    hhi_post = hhi(s, post)
    changed = pre.merging_products(post)
    merged = float(s[changed].sum()) if changed.any() else 0.0
    n_pre = round(float(np.sum(1.0 / pre.matrix.sum(axis=1))))
    n_post = round(float(np.sum(1.0 / post.matrix.sum(axis=1))))
    others = market.others or 0.0
    return Concentration(hhi_pre, hhi_post, hhi_post - hhi_pre, merged, n_pre, n_post, others)


def _compared(c: Concentration) -> tuple[float, float, float]:
    """Post-merger HHI, HHI change and combined share, free of binary rounding noise."""
    return round(c.hhi_post, 9), round(c.delta_hhi, 9), round(c.merged_share, 9)


def _at_both_ends(
    rule: Callable[[Concentration, str], GuidelineResult],
) -> Callable[[Concentration], GuidelineResult]:
    """Apply a rule at the lowest and the highest HHI that sellers of unknown size allow.

    ``rule`` takes the measures and the text that states the post-merger HHI.
    """

    @functools.wraps(rule)
    def screen_at_both_ends(c: Concentration) -> GuidelineResult:
        lower, upper = hhi_ends(c.hhi_post, c.hhi_post_upper)
        if points(c.hhi_post) == points(c.hhi_post_upper) and (
            rule(c, "").status == rule(_as_one_firm(c), "").status
        ):
            return rule(c, points(c.hhi_post))
        low, high = rule(c, f"of at least {lower}"), rule(_as_one_firm(c), f"of at most {upper}")
        if low.status == high.status:
            # the reasons for a mild reading must hold up to the highest HHI
            return high if low.status in ("unlikely_concerns", "no_presumption") else low
        return replace(
            low,
            status="depends_on_others",
            summary=f"Depends on the other sellers, whose sizes are unknown: "
            f"{READINGS[low.status]} at a post-merger HHI of {lower} (many small sellers), "
            f"{READINGS[high.status]} at {upper} (one firm).",
            bounds=(low.status, high.status),
        )

    return screen_at_both_ends


def _as_one_firm(c: Concentration) -> Concentration:
    return replace(c, hhi_pre=c.hhi_pre_upper, hhi_post=c.hhi_post_upper, others=0.0)


@_at_both_ends
def screen_us2023(c: Concentration, level: str) -> GuidelineResult:
    """2023 U.S. Merger Guidelines, Guideline 1 (section 2.1).

    Presumption if post-merger HHI exceeds 1,800 and the increase exceeds 100, or if the
    merged firm's share exceeds 30% and the increase exceeds 100. Not meeting a threshold
    is not a safe harbour.
    """
    cite = "2023 Merger Guidelines, Guideline 1 (section 2.1, pp. 5-6)"
    ref = "Guideline 1"
    post, delta, share = _compared(c)
    by_hhi = post > 1800 and delta > 100
    by_share = share > 0.30 and delta > 100
    if by_hhi or by_share:
        reasons = []
        if by_hhi:
            reasons.append(
                f"post-merger HHI {level} exceeds 1,800 and the increase "
                f"{c.delta_hhi:,.0f} exceeds 100"
            )
        if by_share:
            reasons.append(
                f"the merged firm's share {c.merged_share:.1%} exceeds 30% with an HHI "
                f"increase of {c.delta_hhi:,.0f}"
            )
        return GuidelineResult(
            "us2023",
            "U.S. Merger Guidelines 2023",
            "presumed_harmful",
            "Structural presumption triggered: " + "; ".join(reasons) + ".",
            cite,
            ref,
        )
    return GuidelineResult(
        "us2023",
        "U.S. Merger Guidelines 2023",
        "no_presumption",
        "Neither structural threshold is exceeded (post-merger HHI "
        f"{level}, increase {c.delta_hhi:,.0f}, merged share "
        f"{c.merged_share:.1%}); this is not a safe harbour.",
        cite,
        ref,
    )


@_at_both_ends
def screen_us2010(c: Concentration, level: str) -> GuidelineResult:
    """2010 U.S. Horizontal Merger Guidelines, section 5.3.

    Unconcentrated below 1,500, moderately concentrated 1,500 to 2,500, highly
    concentrated above 2,500; an HHI increase below 100 ordinarily needs no further
    analysis. Boundary values follow the wording: "below", "above", "more than".
    """
    cite = "2010 Horizontal Merger Guidelines, section 5.3 (pp. 18-19)"
    ref = "section 5.3"
    name = "U.S. Horizontal Merger Guidelines 2010"
    post, delta, _ = _compared(c)
    if delta < 100:
        return GuidelineResult(
            "us2010",
            name,
            "unlikely_concerns",
            f"Small change in concentration (increase {c.delta_hhi:,.0f} < 100): unlikely "
            "to have adverse competitive effects, ordinarily no further analysis.",
            cite,
            ref,
        )
    if post < 1500:
        return GuidelineResult(
            "us2010",
            name,
            "unlikely_concerns",
            f"Post-merger HHI {level} is below 1,500 (unconcentrated): unlikely "
            "to have adverse competitive effects.",
            cite,
            ref,
        )
    if post <= 2500:
        if delta > 100:
            return GuidelineResult(
                "us2010",
                name,
                "warrants_scrutiny",
                f"Moderately concentrated (post-merger HHI {level}) with an increase "
                f"of {c.delta_hhi:,.0f} > 100: potentially raises significant competitive "
                "concerns and often warrants scrutiny.",
                cite,
                ref,
            )
        return GuidelineResult(
            "us2010",
            name,
            "unlikely_concerns",
            f"Moderately concentrated (post-merger HHI {level}) with an increase of "
            f"exactly {c.delta_hhi:,.0f}: neither below nor more than 100, so the guidelines' "
            "concern threshold for this band (more than 100) is not crossed.",
            cite,
            ref,
        )
    if delta > 200:
        return GuidelineResult(
            "us2010",
            name,
            "presumed_harmful",
            f"Highly concentrated (post-merger HHI {level}) with an increase of "
            f"{c.delta_hhi:,.0f} > 200: presumed likely to enhance market power (rebuttable).",
            cite,
            ref,
        )
    return GuidelineResult(
        "us2010",
        name,
        "warrants_scrutiny",
        f"Highly concentrated (post-merger HHI {level}) with an increase of "
        f"{c.delta_hhi:,.0f} between 100 and 200: potentially raises significant "
        "competitive concerns and often warrants scrutiny.",
        cite,
        ref,
    )


@_at_both_ends
def screen_eu2004(c: Concentration, level: str) -> GuidelineResult:
    """EU Horizontal Merger Guidelines (2004), paragraphs 17 to 21.

    Indicators that concerns are unlikely: combined share not above 25% (paragraph 18),
    post-merger HHI below 1,000 (paragraph 19), HHI 1,000 to 2,000 with a delta below 250,
    or HHI above 2,000 with a delta below 150 (paragraph 20, subject to special
    circumstances that no number can capture). A combined share of 50% or more may in
    itself indicate dominance (paragraph 17) and is reported as ``possible_dominance``.
    Paragraph 21 says of the HHI levels that they create no presumption either way; no status
    here is a presumption of harm.
    """
    cite = "EU Horizontal Merger Guidelines 2004, paragraphs 17-21"
    ref = "paras 17-21"
    name = "EU Horizontal Merger Guidelines 2004"
    post, delta, share = _compared(c)
    if share >= 0.50:
        return GuidelineResult(
            "eu2004",
            name,
            "possible_dominance",
            f"Combined share {c.merged_share:.1%} is 50% or more: may in itself be evidence "
            "of a dominant position (paragraph 17); this is not a presumption of harm.",
            cite,
            ref,
        )
    safe = []
    if 0 < share <= 0.25:
        safe.append(f"combined share {c.merged_share:.1%} does not exceed 25% (paragraph 18)")
    if post < 1000:
        safe.append(f"post-merger HHI {level} is below 1,000 (paragraph 19)")
    elif post <= 2000 and delta < 250:
        safe.append(
            f"post-merger HHI {level} is between 1,000 and 2,000 with a delta of "
            f"{c.delta_hhi:,.0f} < 250 (paragraph 20)"
        )
    elif post > 2000 and delta < 150:
        safe.append(
            f"post-merger HHI {level} is above 2,000 with a delta of "
            f"{c.delta_hhi:,.0f} < 150 (paragraph 20)"
        )
    if safe:
        return GuidelineResult(
            "eu2004",
            name,
            "unlikely_concerns",
            "Initial indicator that horizontal concerns are unlikely: " + "; ".join(safe) + ".",
            cite,
            ref,
        )
    extra = (
        " Share of 40% to 50% has led to dominance findings (paragraph 17)."
        if (0.40 <= share < 0.50)
        else ""
    )
    return GuidelineResult(
        "eu2004",
        name,
        "warrants_scrutiny",
        f"No HHI or share indicator of absence of concerns applies (post-merger HHI "
        f"{level}, delta {c.delta_hhi:,.0f}, combined share {c.merged_share:.1%}); "
        "further analysis needed." + extra,
        cite,
        ref,
    )


@_at_both_ends
def screen_eu2026(c: Concentration, level: str) -> GuidelineResult:
    """EU merger guidelines of 7 December 2026, C(2026) 8802 final.

    Paragraph 133 lists market structures "indicative that a merger between competitors does
    not give rise to anticompetitive effects": (a) combined share below 25%; (b) combined
    share below 50% and delta below 150; (c) post-merger HHI below 1,000; (d) post-merger HHI
    between 1,000 and 2,000 and delta below 250. Exceptions remain possible (footnote 197).
    Outside that list the text sets no presumption of harm, so the reading is
    ``no_indicator``. For high combined shares (40% or more, paragraph 67) and for highly
    concentrated markets (HHI above 2,000) the Commission relies on substantial evidence
    pointing away from anticompetitive effects (paragraph 131). Shares of 50% or more held
    over a sustained period are, save in exceptional circumstances, evidence of dominance
    (paragraph 116), reported as ``possible_dominance``; a screen of current shares cannot
    tell whether they have been sustained.
    """
    cite = "EU merger guidelines 2026, C(2026) 8802 final, paragraphs 67, 116, 131 and 133"
    ref = "para 133"
    name = "EU Merger Guidelines 2026"
    post, delta, share = _compared(c)
    if share >= 0.50:
        return GuidelineResult(
            "eu2026",
            name,
            "possible_dominance",
            f"Combined share {c.merged_share:.1%} is 50% or more: if held over a sustained period, "
            "evidence of a dominant position save in exceptional circumstances (paragraph 116); "
            "this is not a presumption of harm.",
            cite,
            "para 116",
        )
    safe = []
    if 0 < share < 0.25:
        safe.append(f"combined share {c.merged_share:.1%} is below 25% (point a)")
    if 0 < share < 0.50 and delta < 150:
        safe.append(
            f"combined share {c.merged_share:.1%} is below 50% with a delta of "
            f"{c.delta_hhi:,.0f} < 150 (point b)"
        )
    if post < 1000:
        safe.append(f"post-merger HHI {level} is below 1,000 (point c)")
    elif post <= 2000 and delta < 250:
        safe.append(
            f"post-merger HHI {level} is between 1,000 and 2,000 with a delta of "
            f"{c.delta_hhi:,.0f} < 250 (point d)"
        )
    if safe:
        return GuidelineResult(
            "eu2026",
            name,
            "unlikely_concerns",
            "Market structure indicative of no anticompetitive effects between competitors "
            "(paragraph 133): " + "; ".join(safe) + ".",
            cite,
            ref,
        )
    high = []
    if share >= 0.40:
        high.append(f"a high combined share ({c.merged_share:.1%})")
    if post > 2000:
        high.append(f"a highly concentrated market (HHI above 2,000, delta {c.delta_hhi:,.0f})")
    extra = (
        " With "
        + " and ".join(high)
        + ", clearance rests on substantial evidence pointing away from anticompetitive effects "
        "(paragraph 131)."
        if high
        else ""
    )
    return GuidelineResult(
        "eu2026",
        name,
        "no_indicator",
        f"None of the structures of paragraph 133 applies (post-merger HHI {level}, "
        f"delta {c.delta_hhi:,.0f}, combined share {c.merged_share:.1%}): no indicator of absence "
        "of concerns, and no presumption of harm." + extra,
        cite,
        ref,
    )


def screen(c: Concentration, rulesets: tuple[str, ...] = RULESETS) -> list[GuidelineResult]:
    """Apply the requested rule sets (``us2023``, ``us2010``, ``eu2026``, ``eu2004``)."""
    fns = {
        "us2023": screen_us2023,
        "us2010": screen_us2010,
        "eu2026": screen_eu2026,
        "eu2004": screen_eu2004,
    }
    out = []
    for r in rulesets:
        if r not in fns:
            raise ValueError(f"unknown rule set {r!r}; choose from {ALL_RULESETS}")
        out.append(fns[r](c))
    return out
