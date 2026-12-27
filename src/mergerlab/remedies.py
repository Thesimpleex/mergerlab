"""Single-product divestiture screening.

For every product of the merging parties, transfer it to an independent owner, recompute the
post-merger equilibrium under the same demand system and calibration, and rank the options by
the consumer harm that remains. This evaluates one product at a time; it is not a remedy
optimiser (the buyer's costs and pricing are those of an independent single-product firm that
inherits the product's marginal cost). A cost saving from the merger applies to the products the
merged firm keeps, not to the divested one.

:func:`evaluate_divestitures` ranks the options under one demand form,
:func:`compare_divestitures` under all demand forms of a case, with the concentration measures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .market import Market
from .screens import Concentration, concentration
from .simulate import ModelOutcome, ModelSpec, simulate_one
from .supply import DEFAULT_GATE
from .units import FloatArray, Ownership

__all__ = [
    "DivestitureOption",
    "DivestitureReport",
    "RemedyOption",
    "RemedyReport",
    "compare_divestitures",
    "evaluate_divestitures",
]


@dataclass(frozen=True)
class DivestitureOption:
    """Outcome when product ``product`` is divested to an independent owner."""

    product: int
    label: str
    outcome: ModelOutcome
    consumer_harm: float | None
    max_price_change: float | None

    @property
    def ok(self) -> bool:
        return self.outcome.ok


@dataclass(frozen=True)
class DivestitureReport:
    """Baseline merger and the divestiture options, best (least remaining harm) first."""

    baseline: ModelOutcome
    options: list[DivestitureOption]

    @property
    def best(self) -> DivestitureOption | None:
        usable = [o for o in self.options if o.ok]
        return usable[0] if usable else None


def _divest(post: Ownership, product: int, market: Market) -> Ownership:
    """Post-merger ownership with one product moved to an independent owner."""
    if post.owners is None:
        raise ValueError("divestitures need an ownership built with Ownership.from_owners")
    owners = list(post.owners)
    owners[product] = f"divested:{market.labels[product]}"
    return Ownership.from_owners(owners)


def evaluate_divestitures(
    spec: ModelSpec,
    market: Market,
    post: Ownership,
    efficiency: float | FloatArray = 0.0,
    candidates: list[int] | None = None,
    tol: float = DEFAULT_GATE,
) -> DivestitureReport:
    """Rank single-product divestitures by the consumer harm that remains.

    Parameters
    ----------
    candidates
        Product indices that may be divested; by default every product whose ownership
        changes in the merger.
    """
    if post.owners is None:
        raise ValueError("divestitures need an ownership built with Ownership.from_owners")
    changed = market.ownership.merging_products(post)
    if not changed.any():
        raise ValueError("the post-merger ownership does not differ from the pre-merger one")
    pool = [int(i) for i in np.flatnonzero(changed)] if candidates is None else list(candidates)
    if any(i not in set(np.flatnonzero(changed).tolist()) for i in pool):
        raise ValueError("candidates must be products of the merging parties")
    baseline = simulate_one(spec, market, post, efficiency, tol)
    p0 = market.prices
    options = []
    for i in pool:
        saving = np.array(np.broadcast_to(np.asarray(efficiency, dtype=float), p0.shape))
        saving[i] = 0.0  # the buyer inherits the product's marginal cost
        outcome = simulate_one(spec, market, _divest(post, i, market), saving, tol)
        top = None if outcome.prices_post is None else float(np.max(outcome.prices_post / p0 - 1))
        options.append(
            DivestitureOption(
                i,
                market.labels[i],
                outcome,
                outcome.consumer_harm,
                top,
            )
        )
    options.sort(key=lambda o: (not o.ok, o.consumer_harm if o.consumer_harm is not None else 0.0))
    return DivestitureReport(baseline, options)


@dataclass(frozen=True)
class RemedyOption:
    """One divestiture under every demand form."""

    product: int
    label: str
    owner: str
    undoes_merger: bool
    concentration: Concentration
    outcomes: dict[str, ModelOutcome]
    remaining: dict[str, float | None]
    average_change: dict[str, float | None]

    @property
    def mean_remaining(self) -> float | None:
        """Remaining share of consumer harm, averaged over the demand forms."""
        values = [v for v in self.remaining.values() if v is not None]
        return float(np.mean(values)) if values else None


@dataclass(frozen=True)
class RemedyReport:
    """The merger without remedy and every single-product divestiture, best first."""

    parties: tuple[int, ...]
    concentration: Concentration
    baseline: dict[str, ModelOutcome]
    average_change: dict[str, float | None]
    options: tuple[RemedyOption, ...]

    @property
    def usable(self) -> tuple[RemedyOption, ...]:
        """Options that change the merger without undoing it."""
        return tuple(o for o in self.options if not o.undoes_merger)

    def best(self, kind: str) -> RemedyOption | None:
        """Usable option with the least remaining harm under one demand form."""
        ranked = [(o.outcomes[kind].consumer_harm, k) for k, o in enumerate(self.usable)]
        found = [(h, k) for h, k in ranked if h is not None]
        return self.usable[min(found)[1]] if found else None


def compare_divestitures(
    specs: Sequence[ModelSpec],
    market: Market,
    post: Ownership,
    efficiency: float = 0.0,
    outside: Literal["atomistic", "exclude"] = "atomistic",
    tol: float = DEFAULT_GATE,
) -> RemedyReport:
    """Every single-product divestiture under every demand form in ``specs``.

    ``remaining`` is the consumer harm left after the divestiture as a share of the harm of the
    merger without remedy; options are ordered by its average over the demand forms. It is
    ``None`` where the merger without remedy does no harm (large efficiencies). Options that
    merely restore the pre-merger ownership are marked ``undoes_merger``.
    """
    pre = market.ownership
    changed = pre.merging_products(post)
    reports = {s.kind: evaluate_divestitures(s, market, post, efficiency, None, tol) for s in specs}
    parties = tuple(int(i) for i in np.flatnonzero(changed))
    idx = list(parties)
    weights = (market.prices * market.quantities())[idx]

    def average(outcome: ModelOutcome) -> float | None:
        if outcome.price_change is None:
            return None
        return float(np.sum(weights * outcome.price_change[idx]) / weights.sum())

    options = []
    for i in parties:
        owner = _divest(post, i, market)
        outcomes = {
            k: next(o.outcome for o in r.options if o.product == i) for k, r in reports.items()
        }
        remaining: dict[str, float | None] = {}
        for k, r in reports.items():
            before, after = r.baseline.consumer_harm, outcomes[k].consumer_harm
            usable = before is not None and after is not None and before > 0
            remaining[k] = after / before if usable else None  # type: ignore[operator]
        options.append(
            RemedyOption(
                i,
                market.labels[i],
                (pre.owners or market.labels)[i],
                bool(np.array_equal(owner.matrix, pre.matrix)),
                concentration(market.shares, pre, owner, outside),
                outcomes,
                remaining,
                {k: average(o) for k, o in outcomes.items()},
            )
        )

    def order(o: RemedyOption) -> tuple[bool, float]:
        if o.mean_remaining is not None:
            return False, o.mean_remaining
        harms = [x.consumer_harm for x in o.outcomes.values() if x.consumer_harm is not None]
        return True, float(np.mean(harms)) if harms else np.inf

    options.sort(key=order)
    return RemedyReport(
        parties,
        concentration(market.shares, pre, post, outside),
        {k: r.baseline for k, r in reports.items()},
        {k: average(r.baseline) for k, r in reports.items()},
        tuple(options),
    )
