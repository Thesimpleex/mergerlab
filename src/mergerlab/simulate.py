"""Merger simulation across demand systems: calibration, equilibrium and metrics in one call."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .demand import (
    Calibration,
    calibrate_ces,
    calibrate_linear,
    calibrate_logit,
    calibrate_logit_alm,
    calibrate_nested_logit,
    calibrate_pcaids,
    calibrate_two_level_ces,
    implied_outside_share,
)
from .errors import CalibrationError, EquilibriumNotFound
from .market import Market
from .metrics import (
    CMCR,
    aggregate_elasticity,
    cmcr_from_demand,
    compensating_variation,
    first_order_price_effects,
    guppi,
    producer_surplus,
)
from .screens import RULESETS, Concentration, GuidelineResult, concentration, screen
from .supply import DEFAULT_GATE, solve_bertrand
from .units import Diversion, FloatArray, Margins, Ownership, ShareBasis

MODEL_KINDS = ("logit", "logit_alm", "nested_logit", "ces", "linear", "pcaids")
MODEL_LABELS = {
    "logit": "Logit",
    "logit_alm": "Logit (outside share from margins)",
    "nested_logit": "Nested logit",
    "ces": "CES",
    "linear": "Linear",
    "pcaids": "PCAIDS",
}


@dataclass(frozen=True)
class ModelSpec:
    """Which demand system to calibrate, and its parameters beyond shares, prices, margins.

    ``nested_logit`` needs ``nests`` (one label per product) and ``sigma``. ``pcaids`` takes
    ``own_elasticity`` of the anchor product ``known_index`` (default: ``-1 / margin`` of that
    product, valid when it is a single-product firm) and ``market_elasticity``, which counts
    unless the market states one; the anchor is reported in the calibration notes. ``linear``
    accepts a quantity ``diversion`` (default: proportional to shares) and, as an explicit opt-in,
    ``fill_margins_from="logit"`` to take margins that are not supplied from a logit
    calibration (the linear system needs a margin for every product).
    """

    kind: str
    nests: tuple[int, ...] | None = None
    sigma: float | None = None
    own_elasticity: float | None = None
    market_elasticity: float = -1.0
    known_index: int = 0
    diversion: Diversion | None = None
    fill_margins_from: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"unknown demand form {self.kind!r}; choose from {MODEL_KINDS}")
        if self.kind == "nested_logit" and (self.nests is None or self.sigma is None):
            raise ValueError("nested_logit needs nests and sigma")

    @property
    def label(self) -> str:
        return MODEL_LABELS[self.kind]


def calibrate(spec: ModelSpec, market: Market) -> Calibration:
    """Calibrate ``spec`` to ``market``, converting share conventions where that is exact.

    The conversions are the ones each system's definition requires: logit systems use
    quantity shares, CES and PCAIDS revenue shares; shares with an outside good are
    converted with ``market.outside_price``.

    How customers can leave the listed products is pinned down in one of two ways. With a
    known outside share, logit, nested logit, CES and linear demand are calibrated to it and
    their market elasticities differ. With ``market.market_elasticity`` they are calibrated to
    that elasticity: logit, nested logit and linear demand through the outside share it
    implies, CES and PCAIDS directly. ``logit_alm`` uses neither, because it finds the outside
    share from the margins.
    """
    try:
        return _calibrate(spec, market)
    except CalibrationError as exc:
        if not exc.implied_margins:
            raise
        implied = ", ".join(f"{market.labels[i]} {m:.0%}" for i, m in exc.implied_margins.items())
        raise CalibrationError(
            f"the inputs imply Lerner margins outside (0, 1), {implied}, which "
            "profit-maximising Bertrand pricing under this demand form rules out",
            exc.implied_margins,
        ) from exc


def with_implied_outside(market: Market, spec: ModelSpec | None = None) -> Market:
    """``market`` with the outside share that its market elasticity implies.

    The share is that of a logit calibrated to the margins, or of a nested logit if ``spec``
    is one. A market without a market elasticity is returned unchanged.
    """
    if market.market_elasticity is None:
        return market
    if spec is not None and spec.kind == "nested_logit" and spec.sigma is not None:
        outside = implied_outside_share(market, spec.nests, spec.sigma)
    else:
        outside = implied_outside_share(market)
    return market.as_basis(ShareBasis.QUANTITY).with_outside_share(outside)


def _calibrate(spec: ModelSpec, market: Market) -> Calibration:
    kind, shares, anchor_elasticity = spec.kind, market.shares, market.market_elasticity
    can_leave = shares.has_outside or shares.others is not None or anchor_elasticity is not None
    if kind in ("logit", "nested_logit", "ces") and not can_leave:
        raise ValueError(
            f"{MODEL_LABELS[kind]} needs to know how many customers leave the market; set "
            "outside_share or market_elasticity in [market] (or use logit_alm, which takes the "
            "outside share from two margins)"
        )
    if kind == "logit_alm":
        return calibrate_logit_alm(market.within().as_basis(ShareBasis.QUANTITY))
    if kind == "ces":
        if anchor_elasticity is not None:
            return calibrate_two_level_ces(market.as_basis(ShareBasis.REVENUE), anchor_elasticity)
        return calibrate_ces(market.as_basis(ShareBasis.REVENUE).with_one_alternative())
    if kind in ("logit", "nested_logit"):
        full = with_implied_outside(market, spec)
        base = full.as_basis(ShareBasis.QUANTITY).with_one_alternative()
        if kind == "logit":
            cal = calibrate_logit(base)
        elif spec.nests is not None and spec.sigma is not None:
            cal = calibrate_nested_logit(base, spec.nests, spec.sigma)
        else:
            raise ValueError("nested_logit needs nests and sigma")
        if anchor_elasticity is None:
            return cal
        derived = float(full.shares.outside)  # type: ignore[arg-type]
        return replace(
            cal,
            parameters={**cal.parameters, "outside_good_share": derived},
            notes=(
                f"outside good of {derived:.1%} of all units, derived from the market "
                f"elasticity {anchor_elasticity:g}",
            ),
        )
    if kind == "linear":
        m = with_implied_outside(market)
        if m.shares.has_outside or m.shares.others is not None:
            m = m.as_basis(ShareBasis.QUANTITY).with_one_alternative()
        notes: tuple[str, ...] = ()
        if spec.fill_margins_from is not None and not np.all(np.isfinite(m.lerner)):
            if spec.fill_margins_from != "logit":
                raise ValueError("fill_margins_from must be 'logit' or None")
            logit = calibrate(ModelSpec("logit"), market)
            missing = ~np.isfinite(m.lerner)
            filled = np.where(missing, logit.fitted_margins, m.lerner)
            m = replace(m, margins=Margins.lerner(filled))
            names = ", ".join(market.labels[i] for i in np.flatnonzero(missing))
            notes = (f"margins of {names} taken from the logit calibration",)
        return replace(calibrate_linear(m, spec.diversion), market=market, notes=notes)
    own = spec.own_elasticity
    basis = "given"
    if own is None:
        margin = market.lerner[spec.known_index]
        if not np.isfinite(margin):
            raise CalibrationError(
                "PCAIDS needs own_elasticity in [models.pcaids], or a margin for its anchor "
                "product to derive it"
            )
        if market.ownership.matrix[spec.known_index].sum() != 1:
            raise CalibrationError(
                "-1 / margin is the own elasticity only for a single-product firm; "
                "set own_elasticity in [models.pcaids]"
            )
        own = -1.0 / float(margin)
        basis = f"-1 divided by its Lerner margin of {float(margin):.1%}"
    of_market = spec.market_elasticity if anchor_elasticity is None else anchor_elasticity
    cal = calibrate_pcaids(
        market.within().as_basis(ShareBasis.REVENUE), own, of_market, spec.known_index
    )
    anchor = (
        f"anchored on {market.labels[spec.known_index]}, own-price elasticity {own:.3g} "
        f"({basis}), market elasticity {of_market:g}"
    )
    notes = (*cal.notes, anchor, "the other slopes follow from proportional diversion")
    return replace(cal, market=market, notes=notes)


@dataclass(frozen=True)
class ModelOutcome:
    """Result of one demand system for one merger (or why it failed)."""

    spec: ModelSpec
    status: str
    message: str | None = None
    calibration: Calibration | None = None
    prices_post: FloatArray | None = None
    price_change: FloatArray | None = None
    quantity_change: FloatArray | None = None
    cmcr: CMCR | None = None
    first_order_change: FloatArray | None = None
    guppi: FloatArray | None = None
    consumer_harm: float | None = None
    producer_surplus_change: float | None = None
    parties_surplus_change: float | None = None
    required_synergy_total: float | None = None
    residual: float | None = None
    method: str | None = None
    implied_market_elasticity: float | None = None
    meets_market_elasticity: bool | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _meets_market_elasticity(spec: ModelSpec, market: Market, implied: float) -> bool | None:
    """Whether the calibrated form has the market elasticity that ``market`` states.

    Linear demand fits every stated margin exactly and has no parameter left for the market
    elasticity; ``logit_alm`` finds its outside share from the margins. Either meets the stated
    value only if the margins agree with the logit that is calibrated to it. The comparison is
    made at the two decimals shown in the output.
    """
    if market.market_elasticity is None:
        return None
    if spec.kind not in ("linear", "logit_alm"):
        return True
    try:
        logit = calibrate(ModelSpec("logit"), market)
    except CalibrationError:
        return False
    return f"{implied:.2f}" == f"{aggregate_elasticity(logit.demand, market.prices):.2f}"


def failure(exc: EquilibriumNotFound, market: Market) -> tuple[str, str]:
    """Status and message of an equilibrium that was not found, with product names."""
    withdrawn = exc.diagnostics.get("withdrawn")
    if not isinstance(withdrawn, tuple):
        return "solver_failed", str(exc)
    names = ", ".join(market.labels[i] for i in withdrawn)
    return (
        "corner_solution",
        f"{names} would be withdrawn from sale: with every product on sale the first-order "
        "conditions hold only at negative sales. Prices after a withdrawal are not computed",
    )


@dataclass(frozen=True)
class SimulationResult:
    """All results of :func:`simulate_merger`."""

    market: Market
    post: Ownership
    parties: tuple[int, ...]
    concentration: Concentration
    screens: list[GuidelineResult]
    outcomes: list[ModelOutcome]
    efficiency: float
    weights: FloatArray = field(repr=False, default_factory=lambda: np.empty(0))

    def party_price_change(self, outcome: ModelOutcome) -> float | None:
        """Pre-merger-revenue-weighted average price change of the merging firms' products."""
        if outcome.price_change is None:
            return None
        idx = list(self.parties)
        w = self.weights[idx]
        return float(np.sum(w * outcome.price_change[idx]) / w.sum())

    def price_effect_range(self) -> tuple[float, float] | None:
        changes = [self.party_price_change(o) for o in self.outcomes if o.ok]
        vals = [v for v in changes if v is not None]
        return (min(vals), max(vals)) if vals else None


def simulate_one(
    spec: ModelSpec,
    market: Market,
    post: Ownership,
    efficiency: float | FloatArray = 0.0,
    tol: float = DEFAULT_GATE,
) -> ModelOutcome:
    """Calibrate one demand system, solve the post-merger equilibrium and compute metrics.

    Failures are returned as outcomes with a ``status`` and a message, never silently dropped:
    ``"calibration_failed"``, ``"solver_failed"`` (no prices below the solver gate),
    ``"corner_solution"`` (a product would be withdrawn from sale) or ``"metrics_failed"``,
    which still carries the solved prices.
    """
    try:
        cal = calibrate(spec, market)
    except (CalibrationError, ValueError) as exc:
        return ModelOutcome(spec, "calibration_failed", str(exc))
    demand, p0, c0 = cal.demand, market.prices, cal.costs
    of_market = aggregate_elasticity(demand, p0)
    meets = _meets_market_elasticity(spec, market, of_market)
    changed = market.ownership.merging_products(post)
    eff = np.zeros(p0.size)
    eff[changed] = np.broadcast_to(np.asarray(efficiency, dtype=float), p0.shape)[changed]
    c1 = c0 * (1.0 - eff)
    try:
        eq = solve_bertrand(demand, c1, post, p0, tol=tol)
    except EquilibriumNotFound as exc:
        status, message = failure(exc, market)
        return ModelOutcome(
            spec,
            status,
            message,
            calibration=cal,
            implied_market_elasticity=of_market,
            meets_market_elasticity=meets,
        )
    try:
        q0 = demand.quantities(p0)
        cm = cmcr_from_demand(demand, p0, c0, post)
        div = Diversion.from_demand(demand.diversion_quantity(p0))
        g = guppi(p0, Margins.lerner(cal.fitted_margins), div, market.ownership, post)
        foa = first_order_price_effects(
            demand, p0, c0, market.ownership, post, cost_change=-eff * c0
        )
        ps0 = producer_surplus(demand, p0, c0)
        ps1 = producer_surplus(demand, eq.prices, c1)
        harm = compensating_variation(demand, p0, eq.prices)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return ModelOutcome(
            spec,
            "metrics_failed",
            f"the merger was solved but its metrics could not be computed: {exc}",
            calibration=cal,
            prices_post=eq.prices,
            price_change=eq.prices / p0 - 1.0,
            quantity_change=eq.quantities / demand.quantities(p0) - 1.0,
            residual=eq.residual,
            method=eq.method,
            implied_market_elasticity=of_market,
            meets_market_elasticity=meets,
        )
    return ModelOutcome(
        spec,
        "ok",
        None,
        cal,
        eq.prices,
        eq.prices / p0 - 1.0,
        eq.quantities / q0 - 1.0,
        cm,
        foa / p0,
        g,
        harm,
        float(ps1.sum() - ps0.sum()),
        float(ps1[changed].sum() - ps0[changed].sum()),
        float(np.sum(cm.level[changed] * q0[changed])),
        eq.residual,
        eq.method,
        of_market,
        meets,
    )


def _with_fringe_hint(o: ModelOutcome, market: Market) -> ModelOutcome:
    """Point out that PCAIDS leaves out an outside share that the screens count as sellers."""
    if o.spec.kind != "pcaids" or o.calibration is None:
        return o
    hint = (
        f"leaves the outside share of {market.shares.outside:.1%} out of the market and rescales "
        "the listed shares to 100%; if it stands for sellers in the market, state it as "
        "other_sellers"
    )
    return replace(o, calibration=replace(o.calibration, notes=(*o.calibration.notes, hint)))


def simulate_merger(
    market: Market,
    post: Ownership,
    models: Sequence[ModelSpec],
    efficiency: float | FloatArray = 0.0,
    rulesets: tuple[str, ...] = RULESETS,
    outside: str = "atomistic",
    tol: float = DEFAULT_GATE,
) -> SimulationResult:
    """Screen a merger and simulate it under each demand system in ``models``.

    ``efficiency`` is the proportional marginal-cost saving on the merging firms' products
    (a scalar or one value per product). Each demand system is calibrated to the same
    prices, shares and margins. With ``market.market_elasticity`` they share the market
    elasticity as well (linear demand and ``logit_alm`` only if the margins allow it,
    ``meets_market_elasticity`` of the outcome), so that at equal prices differences in the
    predicted price effect are due to the demand form. With a known outside share each form
    implies its own market elasticity (``implied_market_elasticity`` of the outcome), which is a
    second source of differences.
    """
    if market.ownership.n_products != post.n_products:
        raise ValueError("post-merger ownership must cover the same products")
    changed = market.ownership.merging_products(post)
    if not changed.any():
        raise ValueError("the post-merger ownership does not differ from the pre-merger one")
    conc = concentration(market.shares, market.ownership, post, outside=outside)  # type: ignore[arg-type]
    outcomes = [simulate_one(m, market, post, efficiency, tol) for m in models]
    if market.shares.has_outside and outside == "atomistic":
        outcomes = [_with_fringe_hint(o, market) for o in outcomes]
    weights = market.prices * market.quantities()
    return SimulationResult(
        market,
        post,
        tuple(int(i) for i in np.flatnonzero(changed)),
        conc,
        screen(conc, rulesets),
        outcomes,
        float(np.max(np.broadcast_to(np.asarray(efficiency, dtype=float), changed.shape)[changed])),
        weights,
    )
