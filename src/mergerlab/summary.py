"""Derived, display-ready numbers shared by the terminal output and the HTML memo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .case import Analysis
from .formatting import pct
from .metrics import HMTest
from .simulate import ModelOutcome


@dataclass(frozen=True)
class ModelRow:
    """One demand form: point estimates, Monte Carlo band and remedies."""

    kind: str
    label: str
    status: str
    message: str | None
    party_changes: tuple[float, ...] = ()
    average_change: float | None = None
    first_order_average: float | None = None
    band: tuple[float, float, float] | None = None
    cmcr_average: float | None = None
    cmcr_band: tuple[float, float, float] | None = None
    synergy_total: float | None = None
    consumer_harm: float | None = None
    consumer_harm_share: float | None = None
    party_surplus_change: float | None = None
    outsider_changes: tuple[float, ...] = ()
    residual: float | None = None
    parameters: dict[str, float] | None = None
    margin_residual: float | None = None
    notes: tuple[str, ...] = ()
    hm: HMTest | None = None
    cmcr: tuple[float, ...] = ()
    market_elasticity: float | None = None
    meets_market_elasticity: bool | None = None


FAR_FROM_DATA = 0.5
"""Average price increase from which a result is marked as far outside the calibrated range."""


@dataclass(frozen=True)
class Summary:
    rows: list[ModelRow]
    ensemble_band: tuple[float, float, float] | None
    ensemble_cmcr_band: tuple[float, float, float] | None
    point_range: tuple[float, float] | None
    cmcr_range: tuple[float, float] | None
    synergy_range: tuple[float, float] | None
    harm_range: tuple[float, float] | None
    failure_share: float | None
    mc_draws: int
    absolute_scale: bool


def _weighted(values: np.ndarray, weights: np.ndarray, idx: list[int]) -> float:
    w = weights[idx]
    return float(np.sum(w * values[idx]) / w.sum())


def _row(an: Analysis, o: ModelOutcome) -> ModelRow:
    sim = an.simulation
    idx = list(sim.parties)
    weights = sim.weights
    mc = an.monte_carlo
    kind = o.spec.kind
    band = cmcr_band = None
    if mc is not None and kind in mc.party_change:
        b = mc.bands(kind)
        band = (float(b[0]), float(b[1]), float(b[2])) if np.all(np.isfinite(b)) else None
        cb = mc.cmcr_bands(kind)
        cmcr_band = (float(cb[0]), float(cb[1]), float(cb[2])) if np.all(np.isfinite(cb)) else None
    if not o.ok or o.price_change is None or o.cmcr is None or o.calibration is None:
        return ModelRow(
            kind,
            o.spec.label,
            o.status,
            o.message,
            band=band,
            cmcr_band=cmcr_band,
            hm=an.hypothetical_monopolist.get(kind),
            market_elasticity=o.implied_market_elasticity,
            meets_market_elasticity=o.meets_market_elasticity,
        )
    outsiders = [i for i in range(len(o.price_change)) if i not in idx]
    harm_share = (
        o.consumer_harm / sim.market.inside_revenue if o.consumer_harm is not None else None
    )
    params = {k: float(v) for k, v in o.calibration.parameters.items()}
    return ModelRow(
        kind,
        o.spec.label,
        "ok",
        None,
        tuple(float(o.price_change[i]) for i in idx),
        _weighted(o.price_change, weights, idx),
        _weighted(o.first_order_change, weights, idx) if o.first_order_change is not None else None,
        band,
        _weighted(o.cmcr.relative, weights, idx),
        cmcr_band,
        o.required_synergy_total,
        o.consumer_harm,
        harm_share,
        o.parties_surplus_change,
        tuple(float(o.price_change[i]) for i in outsiders),
        o.residual,
        params,
        o.calibration.max_margin_residual,
        o.calibration.notes,
        an.hypothetical_monopolist.get(kind),
        tuple(float(o.cmcr.relative[i]) for i in idx),
        o.implied_market_elasticity,
        o.meets_market_elasticity,
    )


def far_from_data(s: Summary) -> str | None:
    """A warning if a predicted price increase is far beyond the prices used for calibration."""
    if s.point_range is None or s.point_range[1] <= FAR_FROM_DATA:
        return None
    return (
        f"Increases above {FAR_FROM_DATA:.0%} lie far outside the range of prices for which the "
        "demand forms are calibrated: read them as very large, not as a forecast."
    )


def fixed_others(an: Analysis) -> str | None:
    """The direction in which sellers with fixed prices move the result, if there are any."""
    if an.case.market.shares.others is None:
        return None
    changes = [
        np.round(o.price_change, 3)
        for o in an.simulation.outcomes
        if o.ok and o.price_change is not None
    ]
    low, high = min(map(np.min, changes), default=0.0), max(map(np.max, changes), default=0.0)
    if not changes or low < 0 < high:
        return "Other sellers keep their prices; their response to the merger is not simulated."
    verb, further = ("lowered", "fall") if low < 0 else ("raised", "rise")
    return (
        f"Other sellers keep their prices, which understates the price effect: if they {verb} "
        f"them as well, prices would {further} further."
    )


def savings_text(cmcr_range: tuple[float, float]) -> str:
    """The marginal-cost saving that keeps prices flat, as a range over the demand forms.

    A saving of 100% or more cannot be achieved, so no such percentage is given.
    """
    lo, hi = (pct(x, signed=False) for x in cmcr_range)
    if cmcr_range[0] >= 1:
        return "none, it would exceed 100%"
    if cmcr_range[1] >= 1:
        return f"{lo} to above 100%"
    return lo if lo == hi else f"{lo} to {hi}"


MISSES = {
    "linear": ("linear demand", "fits every stated margin"),
    "logit_alm": (
        "the logit with the outside share from margins",
        "finds that share from the margins",
    ),
}
"""Demand forms that can miss the stated market elasticity: name in a sentence, and the reason."""


def missed_elasticity(rows: list[ModelRow]) -> list[str]:
    """The kinds of the demand forms that do not have the market elasticity stated."""
    return [r.kind for r in rows if r.meets_market_elasticity is False]


def elasticity_sentence(an: Analysis, rows: list[ModelRow]) -> str | None:
    """What the demand forms imply for the market as a whole, in one or two sentences."""
    market = an.case.market
    found = [(r.label, r.market_elasticity) for r in rows if r.market_elasticity is not None]
    if not found:
        return None
    others = market.shares.others is not None
    what = "the units all listed products sell if their prices rise together by 1%" + (
        " while other sellers keep theirs" if others else ""
    )
    missed = missed_elasticity(rows)
    if missed:
        values = ", ".join(f"{k} {v:.2f}" for k, v in found)
        reasons = " and ".join(" ".join(MISSES[kind]) for kind in missed)
        so = "its market elasticity differs" if len(missed) == 1 else "their elasticities differ"
        return (
            f"Market elasticity{' of the listed products alone' if others else ''}: {values}. "
            f"{reasons[0].upper()}{reasons[1:]}, so {so} from the stated "
            f"{market.market_elasticity:.4g}."
        )
    if market.market_elasticity is not None:
        text = f"Market elasticity: {market.market_elasticity:.4g} under every demand form"
        if not others:
            return text + "."
        distinct = {f"{v:.2f}" for _, v in found}
        shown = (
            distinct.pop() if len(distinct) == 1 else ", ".join(f"{k} {v:.2f}" for k, v in found)
        )
        return f"{text}, other sellers included. For the listed products alone: {shown}."
    shown = ", ".join(f"{k} {v:.2f}" for k, v in found)
    return f"Implied market elasticity: {shown} (change in % of {what})."


def summarize(an: Analysis) -> Summary:
    """Collect rows per demand form and ranges across forms."""
    rows = [_row(an, o) for o in an.simulation.outcomes]
    ok = [r for r in rows if r.status == "ok"]
    mc = an.monte_carlo
    ens = ens_c = None
    if mc is not None:
        b = mc.bands()
        if np.all(np.isfinite(b)):
            ens = (float(b[0]), float(b[1]), float(b[2]))
        cb = mc.cmcr_bands()
        if np.all(np.isfinite(cb)):
            ens_c = (float(cb[0]), float(cb[1]), float(cb[2]))

    def rng(vals: list[float]) -> tuple[float, float] | None:
        return (min(vals), max(vals)) if vals else None

    return Summary(
        rows,
        ens,
        ens_c,
        rng([r.average_change for r in ok if r.average_change is not None]),
        rng([r.cmcr_average for r in ok if r.cmcr_average is not None]),
        rng([r.synergy_total for r in ok if r.synergy_total is not None]),
        rng([r.consumer_harm for r in ok if r.consumer_harm is not None]),
        mc.failure_share() if mc is not None else None,
        mc.draws if mc is not None else 0,
        an.case.market.revenue is not None,
    )
