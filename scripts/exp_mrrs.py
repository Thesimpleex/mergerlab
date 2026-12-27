"""Reduced reproduction of Miller, Remer, Ryan and Sheu (2017) on first-order pricing pressure.

Simulates 4,500 six-firm markets with logit-rationalisable shares and a margin for firm 1, merges
firms 1 and 2, and compares the upward pricing pressure ``D_12 m_2`` (GUPPI scale, prices
normalised to one) and the Jaffe-Weyl first-order approximation with the full merger simulation
under logit and linear demand. The order statistics are compared with the paper's Table 1 and the
median absolute prediction errors with its Table 2.

The first-order approximation is evaluated with the pass-through of the demand system that
generated the truth, which pricing pressure (a shortcut that needs no curvature information)
does not have, so its small error is not a like-for-like comparison with pricing pressure. The
comparable benchmarks for pricing pressure are the first-order approximation computed from a
*misspecified* pass-through (linear when logit is the truth, and the reverse) and, equivalently
for the logit-truth case, a simulation under the wrong demand form: under linear demand the
first-order approximation is exact, so the two coincide.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from mergerlab.mrrs import simulate_markets
from mergerlab.viz import exhibit, save_figure

ROOT = Path(__file__).resolve().parents[1]
N_MARKETS = 4500
SEED = 2017

# Table 1 (medians) and Table 2 (UPP and logit-simulation rows) of the paper.
PUBLISHED = {
    "share1": 0.15,
    "margin1": 0.49,
    "diversion12": 0.17,
    "hhi_pre": 1562.0,
    "hhi_post": 1931.0,
    "delta_hhi": 317.0,
    "upp": 0.07,
    "effect_logit": 0.06,
    "effect_linear": 0.05,
}
PUBLISHED_MAPE = {
    "upp_vs_logit": 0.006,
    "upp_vs_linear": 0.022,
    "logit_simulation_vs_linear": 0.014,
    "linear_simulation_vs_logit": 0.014,
}


def _mape(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.median(np.abs(a - b)))


def run(n_markets: int = N_MARKETS, seed: int = SEED) -> dict[str, Any]:
    d = simulate_markets(n_markets, seed=seed)
    ours = {k: float(np.median(getattr(d, k))) for k in PUBLISHED}
    mape = {
        "upp_vs_logit": _mape(d.upp, d.effect_logit),
        "upp_vs_linear": _mape(d.upp, d.effect_linear),
        "foa_vs_logit": _mape(d.foa_logit, d.effect_logit),
        "foa_vs_linear": _mape(d.foa_linear, d.effect_linear),
        "foa_linear_passthrough_vs_logit_truth": _mape(d.foa_linear, d.effect_logit),
        "foa_logit_passthrough_vs_linear_truth": _mape(d.foa_logit, d.effect_linear),
        "logit_simulation_vs_linear": _mape(d.effect_logit, d.effect_linear),
        "linear_simulation_vs_logit": _mape(d.effect_linear, d.effect_logit),
    }
    return {
        "markets": n_markets,
        "seed": seed,
        "redrawn_not_rationalisable": d.redraws,
        "solver_failures": d.solver_failures,
        "medians_ours": ours,
        "medians_published": PUBLISHED,
        "share_delta_hhi_above_200": float(np.mean(d.delta_hhi > 200)),
        "share_delta_hhi_100_to_200": float(np.mean((d.delta_hhi >= 100) & (d.delta_hhi <= 200))),
        "share_delta_hhi_below_100": float(np.mean(d.delta_hhi < 100)),
        "published_share_delta_hhi": {"above_200": 0.65, "100_to_200": 0.15, "below_100": 0.19},
        "mape": mape,
        "mape_published": PUBLISHED_MAPE,
        "correlation_upp_logit_effect": float(np.corrcoef(d.upp, d.effect_logit)[0, 1]),
        "correlation_upp_delta_hhi": float(np.corrcoef(d.upp, d.delta_hhi)[0, 1]),
        "correlation_logit_effect_delta_hhi": float(np.corrcoef(d.effect_logit, d.delta_hhi)[0, 1]),
        "share_upp_overstates_logit_effect": float(np.mean(d.upp > d.effect_logit)),
        "logit_effect_quantiles_5_50_95": np.quantile(d.effect_logit, [0.05, 0.5, 0.95]).tolist(),
        "linear_effect_quantiles_5_50_95": np.quantile(d.effect_linear, [0.05, 0.5, 0.95]).tolist(),
        "_draws": d,
    }


EXHIBIT = 6


def plot(res: dict[str, Any]) -> list[Path]:
    """Median absolute prediction errors of this reproduction against the paper."""
    m = res["mape"]
    pub = res["mape_published"]
    # (label, error if logit is the truth, error if linear is the truth, computed here, in red)
    rows = [
        ("Pricing pressure,\nthis repository", m["upp_vs_logit"], m["upp_vs_linear"], True, True),
        ("Pricing pressure,\npaper", pub["upp_vs_logit"], pub["upp_vs_linear"], False, False),
        (
            "Wrong demand form,\nthis repository",
            m["linear_simulation_vs_logit"],
            m["logit_simulation_vs_linear"],
            True,
            False,
        ),
        (
            "Wrong demand form,\npaper",
            pub["linear_simulation_vs_logit"],
            pub["logit_simulation_vs_linear"],
            False,
            False,
        ),
        (
            "First-order approximation,\ntrue pass-through",
            m["foa_vs_logit"],
            m["foa_vs_linear"],
            True,
            False,
        ),
    ]
    n = len(rows)

    def build(p: dict[str, str]):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.0, 5.6))
        titles = ("If logit demand is the truth", "If linear demand is the truth")
        for k, (ax, title) in enumerate(zip(axes, titles, strict=True)):
            for i, (_, logit_err, linear_err, ours, hot) in enumerate(rows):
                y = n - i
                value = 100 * (logit_err, linear_err)[k]
                colour = p["accent"] if hot else p["context_strong"] if ours else p["context"]
                ax.barh(y, value, 0.52, color=colour, zorder=3)
                ax.annotate(
                    f"{value:.2f}" if ours else f"{value:.1f}",  # the paper prints one decimal
                    (value, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.5,
                    color=p["accent"] if hot else p["ink"],
                    fontweight="medium" if hot else "regular",
                )
            ax.set_title(title, loc="left", color=p["ink"], fontsize=10, pad=8)
            ax.set_xlim(0, 2.5)
            ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5])
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", visible=True)
            ax.set_xlabel("Median absolute error, percentage points")
        axes[0].set_yticks(range(n, 0, -1))
        axes[0].set_yticklabels([r[0] for r in rows], fontsize=9.5, color=p["ink_secondary"])
        axes[0].get_yticklabels()[0].set_color(p["accent"])
        axes[0].set_ylim(0.45, n + 0.55)
        exhibit(
            fig,
            p,
            kicker=f"Exhibit {EXHIBIT} · Reproduction of Miller et al. (2017)",
            title=(
                f"Pricing pressure misses by {100 * m['upp_vs_logit']:.2f} points under logit and "
                f"{100 * m['upp_vs_linear']:.2f} under linear demand; the paper reports "
                f"{100 * pub['upp_vs_logit']:.1f} and {100 * pub['upp_vs_linear']:.1f}"
            ),
            subtitle=(
                "Error of the predicted price effect against the full simulation, by prediction "
                "method and true demand form"
            ),
            source=(
                f"Source: mergerlab, {res['markets']:,} simulated six-firm markets "
                f"(seed {res['seed']}), design of Miller et al. (2017)."
            ),
            wrap=72,
            right_in=0.45,
        )
        fig.subplots_adjust(
            left=2.05 / 9.0, wspace=0.14, top=fig.subplotpars.top - 0.26 / fig.get_figheight()
        )
        return fig

    return save_figure(build, ROOT / "docs" / "figures" / "miller_reproduction")


def public(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


if __name__ == "__main__":
    out = run()
    plot(out)
    import json

    print(json.dumps(public(out), indent=1))
