"""One deal, several demand curves: Heinz / Beech-Nut calibrated five ways.

Runs ``examples/heinz_beech_nut.toml`` (illustrative research on public shares and stated
assumptions), writes the headline numbers and the figure ``docs/figures/demand_forms``.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from mergerlab import analyze, load_case
from mergerlab.summary import summarize
from mergerlab.viz import exhibit, save_figure

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples" / "heinz_beech_nut.toml"


def run() -> dict[str, Any]:
    case = load_case(CASE)
    an = analyze(case)
    s = summarize(an)
    sim = an.simulation
    mc = an.monte_carlo
    assert mc is not None
    forms: dict[str, Any] = {}
    outcomes = {o.spec.kind: o for o in sim.outcomes}
    for r in s.rows:
        entry: dict[str, Any] = {"label": r.label, "status": r.status}
        if r.status == "ok":
            entry.update(
                price_change_heinz=r.party_changes[0],
                price_change_beech_nut=r.party_changes[1],
                price_change_average=r.average_change,
                first_order_average=r.first_order_average,
                band_p05=r.band[0] if r.band else None,
                band_p50=r.band[1] if r.band else None,
                band_p95=r.band[2] if r.band else None,
                cmcr_average=r.cmcr_average,
                cmcr_p05=r.cmcr_band[0] if r.cmcr_band else None,
                cmcr_p50=r.cmcr_band[1] if r.cmcr_band else None,
                cmcr_p95=r.cmcr_band[2] if r.cmcr_band else None,
                synergies_musd=r.synergy_total,
                consumer_harm_musd=r.consumer_harm,
                consumer_harm_share=r.consumer_harm_share,
                gerber_price_change=r.outsider_changes[0] if r.outsider_changes else None,
                foc_residual=r.residual,
                parameters=r.parameters,
                implied_margins=dict(
                    zip(
                        case.market.labels,
                        outcomes[r.kind].calibration.fitted_margins.tolist(),
                        strict=True,
                    )
                ),
            )
        mc_counts = mc.counts(r.kind)
        entry["monte_carlo"] = mc_counts
        entry["monte_carlo_successful_draws"] = mc_counts["ok"]
        sigma_cover = mc.covered_range(r.kind, "sigma") if r.kind == "nested_logit" else None
        if sigma_cover is not None:
            sig = mc.parameter_draws["sigma"]
            ok = np.array([st == "ok" for st in mc.status[r.kind]])
            edges = np.linspace(mc.priors.sigma_range[0], mc.priors.sigma_range[1], 5)
            entry["nesting_parameter_prior_range"] = list(mc.priors.sigma_range)
            entry["nesting_parameter_range_of_successful_draws"] = list(sigma_cover)
            entry["nesting_parameter_mean_successful"] = float(sig[ok].mean())
            entry["nesting_parameter_mean_failed"] = float(sig[~ok].mean())
            entry["failure_share_by_nesting_parameter_quartile"] = [
                float(1.0 - ok[(sig >= lo) & (sig <= hi)].mean()) for lo, hi in pairwise(edges)
            ]
        entry["monte_carlo_failure_share"] = mc.failure_share(r.kind)
        if r.hm is not None:
            entry["hm_passes"] = r.hm.passes
            entry["hm_max_increase"] = r.hm.max_increase
        forms[r.kind] = entry
    ens = s.ensemble_band
    c = sim.concentration
    return {
        "case": case.name,
        "draws": mc.draws,
        "seed": mc.seed,
        "hhi_pre": c.hhi_pre,
        "hhi_post": c.hhi_post,
        "delta_hhi": c.delta_hhi,
        "merged_share": c.merged_share,
        "screens": {r.ruleset: r.status for r in sim.screens},
        "forms": forms,
        "point_range": list(s.point_range) if s.point_range else None,
        "cmcr_range": list(s.cmcr_range) if s.cmcr_range else None,
        "synergy_range_musd": list(s.synergy_range) if s.synergy_range else None,
        "harm_range_musd": list(s.harm_range) if s.harm_range else None,
        "ensemble_p05_p50_p95": list(ens) if ens else None,
        "ensemble_cmcr_p05_p50_p95": list(s.ensemble_cmcr_band) if s.ensemble_cmcr_band else None,
        "failure_share_overall": mc.failure_share(),
        "hm_candidate": [case.market.labels[i] for i in (case.hm_products or ())],
    }


EXHIBIT = 1
HIGHLIGHT = "nested_logit"
FIGURES = ROOT / "docs" / "figures"


def _ranked(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Calibrated forms, largest predicted price increase first (same order in every exhibit)."""
    rows = [{"kind": k, **f} for k, f in res["forms"].items() if f["status"] == "ok"]
    return sorted(rows, key=lambda f: -f["price_change_average"])


def draw_forms(
    ax: Axes,
    p: dict[str, str],
    rows: list[dict[str, Any]],
    *,
    point: str,
    band: str,
    xmax: float,
    step: float = 5,
    ensemble: list[float] | None = None,
    band_width: float = 10.0,
    dot_size: float = 7.5,
    label_size: float = 9.5,
) -> None:
    """Point estimate, 5th to 95th percentile band and median per demand form.

    The highlighted form is red. ``ensemble`` (5th, 50th and 95th percentile over all forms) adds
    a last row below a hairline; it has no point estimate, so its label is the median.
    """
    labels = [f["label"] for f in rows]
    positions = [float(len(rows) - i) for i in range(len(rows))]

    def bar(y: float, lo: float, mid: float, hi: float, soft: str, strong: str) -> None:
        ax.plot([lo, hi], [y, y], color=soft, lw=band_width, solid_capstyle="butt", zorder=2)
        ax.plot([mid], [y], "|", color=strong, ms=band_width, mew=1.4, zorder=3)

    def label(x: float, y: float, colour: str, weight: str = "regular") -> None:
        ax.annotate(
            f"{x:.1f}%",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=colour,
            fontweight=weight,
        )

    for f, y in zip(rows, positions, strict=True):
        hot = f["kind"] == HIGHLIGHT
        strong = p["accent"] if hot else p["ink_secondary"]
        lo, mid, hi = (100 * f[f"{band}_{q}"] for q in ("p05", "p50", "p95"))
        bar(y, lo, mid, hi, p["accent_soft"] if hot else p["rule"], strong)
        value = 100 * f[point]
        ax.plot(value, y, "o", ms=dot_size, color=strong, mec=p["surface"], mew=1.4, zorder=5)
        label(value, y, p["accent"] if hot else p["ink"], "medium" if hot else "regular")
    if ensemble is not None:
        labels.append("All forms")
        positions.append(-0.25)
        lo, mid, hi = (100 * v for v in ensemble)
        bar(-0.25, lo, mid, hi, p["rule"], p["ink_secondary"])
        label(mid, -0.25, p["ink"])
        ax.axhline(0.5, color=p["rule"], lw=0.8, zorder=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=label_size, color=p["ink_secondary"])
    for tick, f in zip(ax.get_yticklabels(), rows, strict=False):
        if f["kind"] == HIGHLIGHT:
            tick.set_color(p["accent"])
            tick.set_fontweight("medium")
    ax.set_ylim(min(positions) - 0.5, len(rows) + 0.7)
    ax.set_xlim(0, xmax)
    ax.set_xticks(np.arange(0, xmax + 0.1, step))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))


def plot(res: dict[str, Any]) -> list[Path]:
    """Exhibit 1: price effect and offsetting cost saving, by demand form."""
    rows = _ranked(res)
    lo, hi = res["point_range"]
    c_lo, c_hi = res["cmcr_range"]

    def build(p: dict[str, str]):
        fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(9.0, 6.3))
        draw_forms(
            left,
            p,
            rows,
            point="price_change_average",
            band="band",
            xmax=25,
            ensemble=res["ensemble_p05_p50_p95"],
        )
        draw_forms(
            right,
            p,
            rows,
            point="cmcr_average",
            band="cmcr",
            xmax=35,
            ensemble=res["ensemble_cmcr_p05_p50_p95"],
        )
        left.set_xlabel("Average price increase of Heinz and Beech-Nut, %")
        right.set_xlabel("Marginal-cost saving, % of marginal cost")
        for ax, title in (
            (left, "Predicted price increase"),
            (right, "Cost saving that keeps prices flat"),
        ):
            ax.set_title(title, loc="left", color=p["ink"], fontsize=10, pad=8)
        exhibit(
            fig,
            p,
            kicker=f"Exhibit {EXHIBIT} · Demand forms",
            title=(
                f"One deal, five demand curves: prices rise by {100 * lo:.1f}% to {100 * hi:.1f}%, "
                f"and it takes cost savings of {100 * c_lo:.1f}% to {100 * c_hi:.1f}% to prevent it"
            ),
            subtitle=(
                "Dot and number: point estimate. Bar: 5th to 95th percentile of the Monte Carlo "
                "draws, line at the median (number for all forms)"
            ),
            source=(
                "Source: mergerlab, Heinz / Beech-Nut case file (public shares, assumed margin); "
                f"{res['draws']:,} draws per form, seed {res['seed']}."
            ),
            wrap=72,
            right_in=0.45,
        )
        fig.subplots_adjust(left=1.25 / 9.0, wspace=0.17, top=fig.subplotpars.top - 0.26 / 6.3)
        return fig

    return save_figure(build, FIGURES / "demand_forms")


def banner_chart(res: dict[str, Any], stem: str | Path) -> list[Path]:
    """Minimal version of Exhibit 1 for the README banner (no exhibit text)."""
    rows = _ranked(res)

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(5.6, 4.3))
        draw_forms(
            ax,
            p,
            rows,
            point="price_change_average",
            band="band",
            xmax=25,
            band_width=7.5,
            dot_size=6.5,
            label_size=9,
        )
        ax.set_title(
            "Average price increase of Heinz and Beech-Nut, by demand form",
            loc="left",
            color=p["muted"],
            fontsize=9,
            pad=14,
        )
        fig.subplots_adjust(left=0.2, right=0.97, top=0.88, bottom=0.1)
        return fig

    return save_figure(build, stem)


if __name__ == "__main__":
    out = run()
    plot(out)
    print(f"point range {out['point_range']}, ensemble {out['ensemble_p05_p50_p95']}")
