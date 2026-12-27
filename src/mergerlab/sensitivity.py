"""Which assumption drives the predicted price effect, and which cost saving offsets it.

:func:`sensitivity_analysis` moves one uncertain input at a time to the two ends of its stated
range, with the other inputs at their base values, recalibrates each demand form that uses the
input and solves the post-merger equilibrium under the solver gate. Ends that no demand system
can be calibrated to are reported with the reason and with the last value that still works.

:func:`breakeven_efficiency` finds the uniform marginal-cost saving on the merging products at
which their average price does not rise. It differs from the compensating marginal cost reduction
(CMCR, Werden 1996) in two ways:

* The CMCR is one saving *per product*, chosen so that *every* price stays where it was. It
  depends on margins and diversion ratios at the pre-merger prices only.
* The break-even efficiency is *one* percentage for all merging products, chosen so that their
  pre-merger-revenue-weighted *average* price stays where it was. Single prices may rise or fall
  and rivals re-price, so it is solved with the full equilibrium and depends on the curvature of
  demand as well.

The two coincide when the CMCR is the same percentage for every merging product, for example in a
symmetric merger.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ._numeric import bracketed_root
from .case import Case
from .errors import CalibrationError, EquilibriumNotFound
from .market import Market
from .metrics import cmcr_from_demand
from .simulate import MODEL_LABELS, ModelSpec, calibrate, failure
from .supply import DEFAULT_GATE, solve_bertrand
from .uncertainty import MARGIN_BOUNDS, Priors, default_diversion
from .units import Diversion, FloatArray, Margins, Ownership

__all__ = [
    "BreakEven",
    "SensitivityEnd",
    "SensitivityReport",
    "SensitivityRow",
    "breakeven_efficiency",
    "case_sensitivity",
    "sensitivity_analysis",
]

DIVERSION_QUANTILES = (0.05, 0.95)
_MAX_SAVING = 0.999
_FLAT = 1e-12  # average price change that counts as none


@dataclass(frozen=True)
class SensitivityEnd:
    """Average price change of the merging products with one input at one end of its range.

    If the end cannot be calibrated or solved, ``average_change`` is ``None``, ``message`` says
    why, and ``limit_value`` with ``limit_change`` give the last value on the way from the base
    case to this end that still works.
    """

    value: float
    average_change: float | None
    status: str = "ok"
    message: str | None = None
    limit_value: float | None = None
    limit_change: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def reached(self) -> float | None:
        """The effect at this end or, failing that, at the last value that still works."""
        return self.average_change if self.ok else self.limit_change


@dataclass(frozen=True)
class SensitivityRow:
    """One uncertain input moved across its range under one demand form."""

    input: str
    label: str
    kind: str
    form: str
    base_value: float
    base_change: float
    low: SensitivityEnd
    high: SensitivityEnd

    @property
    def is_share(self) -> bool:
        """Whether the input is a fraction to be shown in percent."""
        return self.input.startswith("margin") or self.input in ("diversion", "outside_share")

    @property
    def effects(self) -> tuple[float, float]:
        """Smallest and largest effect along the row, base case included."""
        values = [self.base_change]
        values += [v for v in (self.low.reached, self.high.reached) if v is not None]
        return min(values), max(values)

    @property
    def swing(self) -> float:
        lo, hi = self.effects
        return hi - lo


@dataclass(frozen=True)
class BreakEven:
    """Uniform marginal-cost saving that keeps the merging products' average price flat."""

    kind: str
    form: str
    status: str
    message: str | None = None
    saving: float | None = None
    saving_amount: float | None = None
    price_change: FloatArray | None = None
    average_change_without: float | None = None
    cmcr: FloatArray | None = None
    cmcr_average: float | None = None
    cmcr_amount: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True)
class SensitivityReport:
    """Tornado rows (largest swing first), base cases and break-even savings by demand form."""

    parties: tuple[int, ...]
    rows: tuple[SensitivityRow, ...]
    base: dict[str, float]
    failed: dict[str, str]
    breakeven: tuple[BreakEven, ...]
    not_varied: tuple[str, ...]
    efficiency: float = 0.0

    @property
    def form_range(self) -> tuple[tuple[str, float], tuple[str, float]] | None:
        """Demand forms with the smallest and the largest base-case effect."""
        if not self.base:
            return None
        lo = min(self.base, key=lambda k: self.base[k])
        hi = max(self.base, key=lambda k: self.base[k])
        return (MODEL_LABELS[lo], self.base[lo]), (MODEL_LABELS[hi], self.base[hi])


@dataclass(frozen=True)
class _Problem:
    market: Market
    post: Ownership
    parties: tuple[int, ...]
    weights: FloatArray
    efficiency: float
    tol: float

    def average(self, change: FloatArray) -> float:
        idx = list(self.parties)
        w = self.weights[idx]
        return float(np.sum(w * change[idx]) / w.sum())

    def effect(self, spec: ModelSpec, market: Market) -> tuple[str, str | None, float | None]:
        """Status, message and average price change of one calibration and equilibrium."""
        try:
            cal = calibrate(spec, market)
        except (CalibrationError, ValueError) as exc:
            return "calibration_failed", str(exc), None
        saving = np.zeros(market.n_products)
        saving[list(self.parties)] = self.efficiency
        try:
            eq = solve_bertrand(
                cal.demand, cal.costs * (1.0 - saving), self.post, market.prices, tol=self.tol
            )
        except EquilibriumNotFound as exc:
            return *failure(exc, market), None
        return "ok", None, self.average(eq.prices / market.prices - 1.0)


@dataclass(frozen=True)
class _Input:
    """An uncertain input: its range and how a value changes the specification and market."""

    key: str
    label: str
    base: float
    ends: tuple[float, float]
    applies: Callable[[ModelSpec], bool]
    apply: Callable[[ModelSpec, Market, float], tuple[ModelSpec, Market]]


def _end(
    problem: _Problem, spec: ModelSpec, market: Market, item: _Input, value: float
) -> SensitivityEnd:
    def at(x: float) -> tuple[str, str | None, float | None]:
        return problem.effect(*item.apply(spec, market, x))

    status, message, change = at(value)
    if status == "ok":
        return SensitivityEnd(value, change)
    good, bad = item.base, value
    limit_change = None
    for _ in range(24):
        mid = 0.5 * (good + bad)
        ok, _, mid_change = at(mid)
        if ok == "ok":
            good, limit_change = mid, mid_change
        else:
            bad = mid
    if limit_change is None:
        return SensitivityEnd(value, None, status, message)
    return SensitivityEnd(value, None, status, message, good, limit_change)


def _margin_inputs(market: Market, halfwidth: float) -> list[_Input]:
    lerner = market.lerner
    out = []
    for i in np.flatnonzero(np.isfinite(lerner)).tolist():

        def apply(
            spec: ModelSpec, mk: Market, value: float, i: int = i
        ) -> tuple[ModelSpec, Market]:
            m = mk.lerner
            m[i] = value
            return spec, replace(mk, margins=Margins.lerner(m))

        def applies(spec: ModelSpec, i: int = i) -> bool:
            if spec.kind == "pcaids":
                return spec.own_elasticity is None and spec.known_index == i
            return True

        lo, hi = np.clip([lerner[i] - halfwidth, lerner[i] + halfwidth], *MARGIN_BOUNDS)
        out.append(
            _Input(
                f"margin:{market.labels[i]}",
                f"Margin of {market.labels[i]}",
                float(lerner[i]),
                (float(lo), float(hi)),
                applies,
                apply,
            )
        )
    return out


def _diversion_input(problem: _Problem, concentration: float) -> _Input | None:
    """Diversion between the merging parties, moved between quantiles of the Dirichlet draw.

    Under a Dirichlet distribution with concentration ``c`` the diversion from a product to a
    set of others with base value ``T`` has a Beta(cT, c(1 - T)) distribution. The ends are its
    5th and 95th percentile, for every merging product at once; the diversion to all other
    destinations is scaled so that totals are unchanged.
    """
    from scipy.special import betaincinv

    market, post = problem.market, problem.post
    try:
        base = default_diversion(market)
    except ValueError:
        return None  # no quantity shares or no outside share: linear demand fails as well
    partner = (post.matrix - market.ownership.matrix) > 0
    idx = list(problem.parties)
    to_partner = np.where(partner, base, 0.0).sum(axis=1)[idx]
    if np.any(to_partner >= 1.0 - 1e-9) or np.any(to_partner <= 0):
        return None
    c = concentration
    ends = [betaincinv(c * to_partner, c * (1.0 - to_partner), q) for q in DIVERSION_QUANTILES]
    w = problem.weights[idx] / problem.weights[idx].sum()

    def level(total: FloatArray) -> float:
        return float(w @ total)

    lo, mid, hi = level(ends[0]), level(to_partner), level(ends[1])

    def apply(spec: ModelSpec, mk: Market, value: float) -> tuple[ModelSpec, Market]:
        end, reach = (ends[0], lo) if value < mid else (ends[1], hi)
        share = 0.0 if reach == mid else (value - mid) / (reach - mid)
        total = to_partner + share * (end - to_partner)
        d = base.copy()
        for k, i in enumerate(idx):
            scale = np.where(
                partner[i], total[k] / to_partner[k], (1.0 - total[k]) / (1.0 - to_partner[k])
            )
            d[i] = base[i] * scale
        return replace(spec, diversion=Diversion.quantity(d)), mk

    return _Input(
        "diversion",
        "Diversion between the parties",
        mid,
        (lo, hi),
        lambda spec: spec.kind == "linear" and spec.diversion is None,
        apply,
    )


def _inputs(problem: _Problem, specs: Sequence[ModelSpec], priors: Priors) -> list[_Input]:
    market = problem.market
    out: list[_Input] = []
    if priors.margin_halfwidth > 0:
        out += _margin_inputs(market, priors.margin_halfwidth)
    kinds = {s.kind: s for s in specs}
    nested, pcaids = kinds.get("nested_logit"), kinds.get("pcaids")
    if nested is not None and nested.sigma is not None and priors.sigma_range is not None:
        out.append(
            _Input(
                "sigma",
                "Nesting parameter",
                nested.sigma,
                priors.sigma_range,
                lambda s: s.kind == "nested_logit",
                lambda s, mk, v: (replace(s, sigma=v), mk),
            )
        )
    if market.market_elasticity is not None and priors.market_elasticity_range is not None:
        out.append(
            _Input(
                "market_elasticity",
                "Market elasticity",
                market.market_elasticity,
                priors.market_elasticity_range,
                lambda s: s.kind != "logit_alm",
                lambda s, mk, v: (s, replace(mk, market_elasticity=v)),
            )
        )
    elif pcaids is not None and priors.market_elasticity_range is not None:
        out.append(
            _Input(
                "market_elasticity",
                "Market elasticity",
                pcaids.market_elasticity,
                priors.market_elasticity_range,
                lambda s: s.kind == "pcaids",
                lambda s, mk, v: (replace(s, market_elasticity=v), mk),
            )
        )
    if priors.outside_share_range is not None and market.shares.outside is not None:
        out.append(
            _Input(
                "outside_share",
                "Outside share",
                market.shares.outside,
                priors.outside_share_range,
                lambda s: s.kind in ("logit", "nested_logit", "ces", "linear"),
                lambda s, mk, v: (s, mk.with_outside_share(v)),
            )
        )
    if priors.diversion_concentration is not None and "linear" in kinds:
        item = _diversion_input(problem, priors.diversion_concentration)
        if item is not None:
            out.append(item)
    return out


def _not_varied(market: Market, specs: Sequence[ModelSpec], priors: Priors) -> tuple[str, ...]:
    """Assumptions that enter the result but have no stated range."""
    kinds = {s.kind: s for s in specs}
    out = []
    if priors.margin_halfwidth == 0:
        out.append("margins (margin_halfwidth is 0)")
    if "nested_logit" in kinds and priors.sigma_range is None:
        out.append("nesting parameter (no sigma_range)")
    if priors.market_elasticity_range is None:
        if market.market_elasticity is not None:
            out.append("market elasticity (no market_elasticity_range)")
        elif "pcaids" in kinds:
            out.append("PCAIDS market elasticity (no market_elasticity_range)")
    if "pcaids" in kinds and kinds["pcaids"].own_elasticity is not None:
        out.append("PCAIDS own-price elasticity (given directly)")
    if "linear" in kinds and priors.diversion_concentration is None:
        out.append("linear-demand diversion ratios (no diversion_concentration)")
    uses_outside = {"logit", "nested_logit", "ces", "linear"} & set(kinds)
    if uses_outside and market.shares.has_outside and priors.outside_share_range is None:
        out.append("outside share (no outside_share_range)")
    if market.shares.others is not None:
        out.append("share of other sellers (taken as given)")
    return tuple(out)


def breakeven_efficiency(
    spec: ModelSpec,
    market: Market,
    post: Ownership,
    tol: float = DEFAULT_GATE,
) -> BreakEven:
    """Uniform marginal-cost saving at which the merging products' average price does not rise.

    The average weights each merging product's percentage price change by its pre-merger
    revenue. Every trial saving is a full post-merger equilibrium under the solver gate. The
    search starts between the smallest and the largest CMCR of the merging products: a uniform
    saving below the first leaves every cost above the level that keeps prices flat, one above
    the second pushes every cost below it. The result also carries the CMCR of each merging
    product and its average, for comparison.

    ``average_change_without`` is ``None``, with the reason in ``message``, if the merger without
    a saving has no equilibrium that can be computed.
    """
    problem = _problem(market, post, 0.0, tol)
    try:
        cal = calibrate(spec, market)
    except (CalibrationError, ValueError) as exc:
        return BreakEven(spec.kind, spec.label, "calibration_failed", str(exc))
    p0, idx = market.prices, list(problem.parties)
    q0 = cal.demand.quantities(p0)
    cm = cmcr_from_demand(cal.demand, p0, cal.costs, post)
    guess = problem.average(cm.relative)
    result = BreakEven(
        spec.kind,
        spec.label,
        "ok",
        cmcr=cm.relative[idx],
        cmcr_average=guess,
        cmcr_amount=float(np.sum(cm.level[idx] * q0[idx])),
    )
    party = np.zeros(p0.size)
    party[idx] = 1.0
    without: float | None = None
    message: str | None = None

    def change(saving: float) -> FloatArray:
        eq = solve_bertrand(cal.demand, cal.costs * (1.0 - saving * party), post, p0, tol=tol)
        return eq.prices / p0 - 1.0

    def average(saving: float) -> float:
        return problem.average(change(saving))

    try:
        without = average(0.0)
    except EquilibriumNotFound as exc:
        message = f"without a saving there is no result: {failure(exc, market)[1]}"
    result = replace(result, message=message, average_change_without=without)
    try:
        found: float | None = None
        if without is not None and without <= _FLAT:
            found = 0.0
        elif float(np.min(cm.relative[idx])) < _MAX_SAVING:
            found = _flat_saving(average, cm.relative[idx], without)
        if found is None:
            reason = "no saving below 100% of marginal cost keeps the average price flat"
            return replace(
                result,
                status="not_reachable",
                message=f"{message}; {reason}" if message else reason,
            )
        saving = found
        final = change(saving)
    except EquilibriumNotFound as exc:
        status, reason = failure(exc, market)
        return replace(result, status=status, message=reason)
    return replace(
        result,
        saving=saving,
        saving_amount=float(saving * np.sum(cal.costs[idx] * q0[idx])),
        price_change=final[idx],
    )


def _flat_saving(
    average: Callable[[float], float], cmcr: FloatArray, without: float | None
) -> float | None:
    """Root of ``average`` in the uniform saving, or ``None`` if none below 100% is enough."""
    lo, hi = (float(np.clip(x, 0.0, _MAX_SAVING)) for x in (np.min(cmcr), np.max(cmcr)))
    try:
        f_lo = average(lo)
    except EquilibriumNotFound as exc:
        found = _above_failure(average, lo, hi)
        if found is None:
            raise exc
        lo, f_lo, hi = found
    if abs(f_lo) <= _FLAT:
        return lo
    if f_lo < 0:  # prices already fall at the smallest CMCR: look between zero and there
        if without is None:
            without = average(0.0)
        return bracketed_root(average, 0.0, lo, without, f_lo, tol=1e-12)
    f_hi = average(hi) if hi > lo else f_lo
    while f_hi > _FLAT:
        if hi >= _MAX_SAVING:
            return None
        lo, f_lo = hi, f_hi
        hi = min(0.5 * (1.0 + hi), _MAX_SAVING)
        f_hi = average(hi)
    return hi if abs(f_hi) <= _FLAT else bracketed_root(average, lo, hi, f_lo, f_hi, tol=1e-12)


def _above_failure(
    average: Callable[[float], float], bad: float, hi: float
) -> tuple[float, float, float] | None:
    """A saving with an equilibrium and rising prices, when there is none at ``bad``.

    Returned with its price change and with a larger saving at which prices do not rise.
    """
    if average(hi) > 0:
        return hi, average(hi), hi
    for _ in range(40):
        mid = 0.5 * (bad + hi)
        try:
            f_mid = average(mid)
        except EquilibriumNotFound:
            bad = mid
            continue
        if f_mid > 0:
            return mid, f_mid, hi
        hi = mid
    return None


def _problem(market: Market, post: Ownership, efficiency: float, tol: float) -> _Problem:
    changed = market.ownership.merging_products(post)
    if not changed.any():
        raise ValueError("the post-merger ownership does not differ from the pre-merger one")
    parties = tuple(int(i) for i in np.flatnonzero(changed))
    return _Problem(market, post, parties, market.prices * market.quantities(), efficiency, tol)


def sensitivity_analysis(
    market: Market,
    post: Ownership,
    specs: Sequence[ModelSpec],
    priors: Priors | None = None,
    efficiency: float = 0.0,
    tol: float = DEFAULT_GATE,
) -> SensitivityReport:
    """One-at-a-time sensitivity of the average price effect, and break-even savings.

    The ranges are those of ``priors``, the same that the Monte Carlo bands draw from: margins
    within plus or minus ``margin_halfwidth``, and the stated ranges of the nesting parameter,
    the market elasticity and the outside share. Diversion ratios have a distribution
    rather than a range; they move between its 5th and 95th percentile.
    """
    priors = priors or Priors()
    problem = _problem(market, post, efficiency, tol)
    base: dict[str, float] = {}
    failed: dict[str, str] = {}
    for spec in specs:
        _, message, change = problem.effect(spec, market)
        if change is None:
            failed[spec.kind] = message or "failed"
        else:
            base[spec.kind] = change
    rows = []
    for item in _inputs(problem, specs, priors):
        for spec in specs:
            if spec.kind not in base or not item.applies(spec):
                continue
            rows.append(
                SensitivityRow(
                    item.key,
                    item.label,
                    spec.kind,
                    spec.label,
                    item.base,
                    base[spec.kind],
                    _end(problem, spec, market, item, item.ends[0]),
                    _end(problem, spec, market, item, item.ends[1]),
                )
            )
    rows.sort(key=lambda r: -r.swing)
    return SensitivityReport(
        problem.parties,
        tuple(rows),
        base,
        failed,
        tuple(breakeven_efficiency(s, market, post, tol) for s in specs),
        _not_varied(market, specs, priors),
        efficiency,
    )


def case_sensitivity(case: Case) -> SensitivityReport:
    """:func:`sensitivity_analysis` for a case file."""
    return sensitivity_analysis(
        case.market, case.post, case.models, case.priors, efficiency=case.efficiency
    )
