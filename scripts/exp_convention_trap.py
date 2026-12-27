"""The convention trap: revenue diversion fed into Werden's quantity formula.

Epstein-Rubinfeld three-firm PCAIDS example (revenue shares 20/30/50, prices 2.9/3.4/2.2,
own elasticity -3, market elasticity -1); firms A and B merge. The AIDS-type revenue
diversion ratio (A to B: 0.375) differs from the quantity diversion ratio (0.213). Plugging
the former into the quantity-based CMCR formula doubles the answer for A.

R's AIDS diversion is a ratio of budget-share slopes. It coincides with the revenue-change
ratio only at a market elasticity of -1; the second part of ``run`` repeats the example at -1.5
to show that converting it as a revenue ratio then gives a wrong CMCR.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from mergerlab import (
    Diversion,
    DiversionBasis,
    Margins,
    Market,
    Shares,
    calibrate_pcaids,
    cmcr_from_demand,
    cmcr_from_diversion,
    cmcr_two_product,
    concentration,
    diversion_from_demand,
)
from mergerlab.viz import exhibit, save_figure

ROOT = Path(__file__).resolve().parents[1]


def run() -> dict[str, Any]:
    p = np.array([2.9, 3.4, 2.2])
    market = Market.build(
        p, Shares.within([0.2, 0.3, 0.5], "revenue"), Margins.lerner([np.nan] * 3), list("ABC")
    )
    cal = calibrate_pcaids(market, own_elasticity=-3.0, market_elasticity=-1.0)
    post = market.ownership.merged(["A", "B"])
    margins = cal.fitted_margins
    conc = concentration(market.shares, market.ownership, post)
    revenue_div = diversion_from_demand(cal.demand, p, DiversionBasis.REVENUE)
    quantity_div = diversion_from_demand(cal.demand, p, DiversionBasis.QUANTITY)
    own_elasticity = np.diag(cal.demand.elasticities(p))
    model = cmcr_from_demand(cal.demand, p, cal.costs, post)
    typed = cmcr_from_diversion(p, Margins.lerner(margins), quantity_div, market.ownership, post)
    r_ab, r_ba = revenue_div.matrix[0, 1], revenue_div.matrix[1, 0]
    wrong_a = cmcr_two_product(margins[0], margins[1], r_ab, r_ba, p[1] / p[0])
    wrong_b = cmcr_two_product(margins[1], margins[0], r_ba, r_ab, p[0] / p[1])
    refused = ""
    try:
        cmcr_from_diversion(p, Margins.lerner(margins), revenue_div, market.ownership, post)
    except ValueError as exc:
        refused = str(exc)
    roundtrip = revenue_div.to_quantity(p, own_elasticity)
    off_unit = _market_elasticity_minus_one_and_a_half(p, market)
    return {
        "prices": p.tolist(),
        "lerner_margins": margins.tolist(),
        "own_elasticities": own_elasticity.tolist(),
        "revenue_diversion_ab": float(r_ab),
        "revenue_diversion_ba": float(r_ba),
        "quantity_diversion_ab": float(quantity_div.matrix[0, 1]),
        "quantity_diversion_ba": float(quantity_div.matrix[1, 0]),
        "cmcr_correct_a": float(model.relative[0]),
        "cmcr_correct_b": float(model.relative[1]),
        "cmcr_from_typed_quantity_diversion_a": float(typed.relative[0]),
        "cmcr_wrong_a": float(wrong_a),
        "cmcr_wrong_b": float(wrong_b),
        "conversion_roundtrip_error": float(np.max(np.abs(roundtrip.matrix - quantity_div.matrix))),
        "typed_api_error_message": refused,
        "hhi_pre": conc.hhi_pre,
        "hhi_post": conc.hhi_post,
        "market_elasticity_minus_1_5": off_unit,
    }


def _market_elasticity_minus_one_and_a_half(p: np.ndarray, market: Market) -> dict[str, Any]:
    """The same example at market elasticity -1.5, where share and revenue diversions differ."""
    eps_m = -1.5
    cal = calibrate_pcaids(market, own_elasticity=-3.0, market_elasticity=eps_m)
    post = market.ownership.merged(["A", "B"])
    margins = Margins.lerner(cal.fitted_margins)
    own = np.diag(cal.demand.elasticities(p))
    w = market.shares.values
    r_style = diversion_from_demand(cal.demand, p, DiversionBasis.SHARE)
    true_q = diversion_from_demand(cal.demand, p, DiversionBasis.QUANTITY)
    via_share = r_style.to_quantity(p, own, shares=w, market_elasticity=eps_m)
    via_revenue = Diversion.revenue(r_style.matrix).to_quantity(p, own)
    true_cmcr = cmcr_from_demand(cal.demand, p, cal.costs, post)
    cm_share = cmcr_from_diversion(p, margins, via_share, market.ownership, post)
    cm_revenue = cmcr_from_diversion(p, margins, via_revenue, market.ownership, post)
    return {
        "market_elasticity": eps_m,
        "r_style_share_diversion_ab": float(r_style.matrix[0, 1]),
        "revenue_convention_ab": float(
            true_q.to_revenue(p, own).matrix[0, 1],
        ),
        "quantity_diversion_ab_true": float(true_q.matrix[0, 1]),
        "quantity_diversion_ab_via_share_conversion": float(via_share.matrix[0, 1]),
        "quantity_diversion_ab_via_revenue_conversion": float(via_revenue.matrix[0, 1]),
        "cmcr_true": [float(x) for x in true_cmcr.relative[:2]],
        "cmcr_via_share_conversion": [float(x) for x in cm_share.relative[:2]],
        "cmcr_via_revenue_conversion": [float(x) for x in cm_revenue.relative[:2]],
    }


EXHIBIT = 3


def plot(res: dict[str, Any]) -> list[Path]:
    """CMCR with the correct quantity diversion and with revenue diversion plugged in."""
    bars = [
        ("Product A", "quantity diversion", res["cmcr_correct_a"], False),
        ("Product A", "revenue diversion", res["cmcr_wrong_a"], True),
        ("Product B", "quantity diversion", res["cmcr_correct_b"], False),
        ("Product B", "revenue diversion", res["cmcr_wrong_b"], True),
    ]
    ys = [4.1, 3.3, 1.8, 1.0]

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(9.0, 4.9))
        for y, (_, _, value, wrong) in zip(ys, bars, strict=True):
            colour = p["accent"] if wrong else p["context_strong"]
            ax.barh(y, 100 * value, 0.62, color=colour, zorder=3)
            ax.annotate(
                f"{100 * value:.1f}%",
                (100 * value, y),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                fontweight="medium" if wrong else "regular",
                color=p["accent"] if wrong else p["ink"],
            )
        ax.set_yticks(ys)
        ax.set_yticklabels(
            [f"{product}, {basis}" for product, basis, _, _ in bars],
            fontsize=9.5,
            color=p["ink_secondary"],
        )
        for tick, (_, _, _, wrong) in zip(ax.get_yticklabels(), bars, strict=True):
            if wrong:
                tick.set_color(p["accent"])
        ax.set_ylim(0.4, 4.7)
        ax.set_xlim(0, 40)
        ax.set_xticks(range(0, 41, 10))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.set_xlabel("Compensating marginal cost reduction (CMCR), % of marginal cost")
        exhibit(
            fig,
            p,
            kicker=f"Exhibit {EXHIBIT} · Convention trap",
            title=(
                "A revenue diversion ratio fed into the quantity formula nearly doubles the "
                "cost saving required for product A"
            ),
            subtitle=(
                "Cost saving that keeps prices flat after A and B merge, by the diversion ratio "
                "used in Werden's formula"
            ),
            source=(
                "Source: mergerlab; Epstein and Rubinfeld (2002) three-firm example, prices "
                "2.9 / 3.4 / 2.2, revenue shares 20 / 30 / 50%."
            ),
            wrap=72,
            right_in=0.45,
        )
        fig.subplots_adjust(left=2.35 / 9.0)
        return fig

    return save_figure(build, ROOT / "docs" / "figures" / "convention_trap")


if __name__ == "__main__":
    out = run()
    plot(out)
    print(out)
