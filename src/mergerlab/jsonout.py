"""Machine-readable results. The format is documented in ``docs/json.md``.

Every document is one JSON object with ``schema`` (``mergerlab.<command>.v1``), ``version`` of
the package and ``command``. Shares, margins, price changes and savings are fractions of one,
HHI values are points on the 0 to 10,000 scale, money is in ``case.currency`` times
``case.revenue_unit`` and ``null`` if the case states no revenue (shares of sales are always
given), and missing values are ``null``. Within one schema version keys are only
added, never renamed or removed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

from . import __version__
from .case import Analysis, Case
from .market import Market
from .quick import QuickCase
from .remedies import RemedyReport
from .screens import Concentration, GuidelineResult
from .sensitivity import BreakEven, SensitivityEnd, SensitivityReport
from .simulate import MODEL_LABELS
from .summary import Summary, summarize

SCHEMA_VERSION = 1


def _clean(value: Any) -> Any:
    """Plain Python values; ``nan`` and infinities become ``None``."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps(document: dict[str, Any], ascii_only: bool = False) -> str:
    """The document as indented JSON text; ``ascii_only`` escapes all other characters."""
    return json.dumps(_clean(document), indent=2, ensure_ascii=ascii_only, allow_nan=False)


def _head(command: str) -> dict[str, Any]:
    return {
        "schema": f"mergerlab.{command}.v{SCHEMA_VERSION}",
        "version": __version__,
        "command": command,
    }


def _case(case: Case) -> dict[str, Any]:
    return {
        "name": case.name,
        "currency": case.currency,
        "revenue_unit": case.revenue_unit,
        "period": case.period,
        "parties": list(case.parties),
        "efficiency": case.efficiency,
        "disclaimer": case.disclaimer,
    }


def _market(m: Market, parties: Iterable[int]) -> dict[str, Any]:
    merging = set(parties)
    owners = m.ownership.owners or m.labels
    lerner = m.lerner
    return {
        "share_basis": m.shares.basis.value,
        "other_sellers": m.shares.others,
        "outside_share": m.shares.outside,
        "outside_price": m.outside_price,
        "market_elasticity": m.market_elasticity,
        "revenue": m.revenue,
        "products": [
            {
                "name": m.labels[i],
                "owner": owners[i],
                "price": m.prices[i],
                "share": m.shares.values[i],
                "margin": lerner[i],
                "merging": i in merging,
            }
            for i in range(m.n_products)
        ],
    }


def _money(value: float | None, market: Market) -> float | None:
    """Money only where the case has an absolute scale; the share of sales is always given."""
    return value if market.revenue is not None else None


def _of_sales(value: float | None, market: Market) -> float | None:
    return None if value is None else value / market.inside_revenue


def _concentration(c: Concentration) -> dict[str, Any]:
    return {
        "hhi_pre": c.hhi_pre,
        "hhi_post": c.hhi_post,
        "hhi_pre_upper_bound": c.hhi_pre_upper,
        "hhi_post_upper_bound": c.hhi_post_upper,
        "delta_hhi": c.delta_hhi,
        "merged_share": c.merged_share,
        "firms_pre": c.n_firms_pre,
        "firms_post": c.n_firms_post,
    }


def _screens(results: Iterable[GuidelineResult]) -> list[dict[str, Any]]:
    return [
        {
            "ruleset": r.ruleset,
            "name": r.name,
            "status": r.status,
            "status_at_lower_bound": r.bounds[0] if r.bounds else r.status,
            "status_at_upper_bound": r.bounds[1] if r.bounds else r.status,
            "summary": r.summary,
            "citation": r.citation,
        }
        for r in results
    ]


def _band(b: tuple[float, float, float] | None) -> dict[str, Any] | None:
    return None if b is None else {"p05": b[0], "p50": b[1], "p95": b[2]}


def screen_document(
    shares: list[float], merge: list[int], c: Concentration, results: list[GuidelineResult]
) -> dict[str, Any]:
    """Result of ``mergerlab screen``."""
    return {
        **_head("screen"),
        "shares": shares,
        "merge": merge,
        "other_sellers": max(0.0, 1.0 - sum(shares)) if sum(shares) < 1 - 1e-9 else None,
        "concentration": _concentration(c),
        "screens": _screens(results),
    }


def _simulation(an: Analysis, s: Summary) -> dict[str, Any]:
    case, sim, mc = an.case, an.simulation, an.monte_carlo
    labels = case.market.labels
    outcomes = {o.spec.kind: o for o in sim.outcomes}
    forms = []
    for r in s.rows:
        o = outcomes[r.kind]
        cal = o.calibration
        forms.append(
            {
                "kind": r.kind,
                "label": r.label,
                "status": r.status,
                "message": r.message,
                "average_price_change": r.average_change,
                "price_change": None
                if o.price_change is None
                else dict(zip(labels, o.price_change, strict=True)),
                "implied_market_elasticity": r.market_elasticity,
                "first_order_average": r.first_order_average,
                "price_band": _band(r.band),
                "cmcr_average": r.cmcr_average,
                "cmcr": None
                if o.cmcr is None
                else {labels[i]: o.cmcr.relative[i] for i in sim.parties},
                "cmcr_band": _band(r.cmcr_band),
                "synergies": _money(r.synergy_total, case.market),
                "synergies_share_of_sales": _of_sales(r.synergy_total, case.market),
                "consumer_harm": _money(r.consumer_harm, case.market),
                "consumer_harm_share_of_sales": _of_sales(r.consumer_harm, case.market),
                "parties_variable_profit_change": _money(r.party_surplus_change, case.market),
                "parties_variable_profit_change_share_of_sales": _of_sales(
                    r.party_surplus_change, case.market
                ),
                "implied_margins": None
                if cal is None
                else dict(zip(labels, cal.fitted_margins, strict=True)),
                "parameters": r.parameters,
                "foc_residual": o.residual,
                "monte_carlo": None if mc is None else mc.counts(r.kind),
                "hypothetical_monopolist": None
                if r.hm is None
                else {
                    "status": r.hm.status,
                    "message": r.hm.message,
                    "passes": r.hm.passes,
                    "max_price_increase": "unbounded"
                    if r.hm.status == "unbounded"
                    else r.hm.max_increase,
                },
                "notes": list(r.notes),
            }
        )
    return {
        "case": _case(case),
        "market": _market(case.market, sim.parties),
        "concentration": _concentration(sim.concentration),
        "screens": _screens(sim.screens),
        "forms": forms,
        "ensemble": {
            "price_band": _band(s.ensemble_band),
            "cmcr_band": _band(s.ensemble_cmcr_band),
        },
        "monte_carlo": None
        if mc is None
        else {
            "draws": mc.draws,
            "seed": mc.seed,
            "failure_share": mc.failure_share(),
            "margin_halfwidth": case.priors.margin_halfwidth,
        },
        "hypothetical_monopolist": None
        if case.hm_products is None
        else {"products": [labels[i] for i in case.hm_products], "ssnip": case.ssnip},
    }


def simulate_document(an: Analysis, s: Summary | None = None) -> dict[str, Any]:
    """Result of ``mergerlab simulate`` and ``mergerlab demo``."""
    return {**_head("simulate"), **_simulation(an, s or summarize(an))}


def quick_document(q: QuickCase, an: Analysis, s: Summary | None = None) -> dict[str, Any]:
    """Result of ``mergerlab quick``: a simulation plus the assumptions that were filled in."""
    return {
        **_head("quick"),
        **_simulation(an, s or summarize(an)),
        "assumptions": [{"topic": k, "text": v} for k, v in q.assumptions],
        "needs_assumption": [{"forms": k, "what": v} for k, v in q.needs_assumption],
    }


def _end(e: SensitivityEnd) -> dict[str, Any]:
    return {
        "value": e.value,
        "average_price_change": e.average_change,
        "status": e.status,
        "message": e.message,
        "limit_value": e.limit_value,
        "limit_average_price_change": e.limit_change,
    }


def _breakeven(b: BreakEven, names: list[str], market: Market) -> dict[str, Any]:
    def by_name(values: Any) -> dict[str, float] | None:
        return None if values is None else dict(zip(names, values, strict=True))

    return {
        "kind": b.kind,
        "label": b.form,
        "status": b.status,
        "message": b.message,
        "average_price_change_without_saving": b.average_change_without,
        "uniform_saving": b.saving,
        "uniform_saving_amount": _money(b.saving_amount, market),
        "uniform_saving_share_of_sales": _of_sales(b.saving_amount, market),
        "price_change_at_break_even": by_name(b.price_change),
        "cmcr": by_name(b.cmcr),
        "cmcr_average": b.cmcr_average,
        "cmcr_amount": _money(b.cmcr_amount, market),
        "cmcr_share_of_sales": _of_sales(b.cmcr_amount, market),
    }


def sensitivity_document(case: Case, r: SensitivityReport) -> dict[str, Any]:
    """Result of ``mergerlab sensitivity``."""
    names = [case.market.labels[i] for i in r.parties]
    return {
        **_head("sensitivity"),
        "case": _case(case),
        "base": [
            {
                "kind": s.kind,
                "label": s.label,
                "average_price_change": r.base.get(s.kind),
                "message": r.failed.get(s.kind),
            }
            for s in case.models
        ],
        "rows": [
            {
                "input": x.input,
                "label": x.label,
                "kind": x.kind,
                "form": x.form,
                "base_value": x.base_value,
                "base_average_price_change": x.base_change,
                "low": _end(x.low),
                "high": _end(x.high),
                "swing": x.swing,
            }
            for x in r.rows
        ],
        "break_even": [_breakeven(b, names, case.market) for b in r.breakeven],
        "not_varied": list(r.not_varied),
    }


def remedies_document(case: Case, r: RemedyReport) -> dict[str, Any]:
    """Result of ``mergerlab remedies``."""

    def forms(
        outcomes: dict[str, Any], average: dict[str, Any], remaining: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        return [
            {
                "kind": k,
                "label": MODEL_LABELS[k],
                "status": o.status,
                "message": o.message,
                "consumer_harm": _money(o.consumer_harm, case.market),
                "consumer_harm_share_of_sales": _of_sales(o.consumer_harm, case.market),
                "remaining_share_of_harm": None if remaining is None else remaining[k],
                "average_price_change": average[k],
                "max_price_change": None if o.price_change is None else max(o.price_change),
            }
            for k, o in outcomes.items()
        ]

    return {
        **_head("remedies"),
        "case": _case(case),
        "no_remedy": {
            "concentration": _concentration(r.concentration),
            "forms": forms(r.baseline, r.average_change, None),
        },
        "options": [
            {
                "product": o.label,
                "owner": o.owner,
                "undoes_merger": o.undoes_merger,
                "mean_remaining_share_of_harm": o.mean_remaining,
                "concentration": _concentration(o.concentration),
                "forms": forms(o.outcomes, o.average_change, o.remaining),
            }
            for o in r.options
        ],
        "nothing_to_divest": not r.usable,
    }
