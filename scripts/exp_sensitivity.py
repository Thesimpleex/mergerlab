"""Which assumption drives the Heinz / Beech-Nut result: one input at a time, by demand form.

Runs the sensitivity analysis of ``examples/heinz_beech_nut.toml`` (the ranges are those of its
``[uncertainty]`` section) with the break-even savings, and draws ``docs/figures/sensitivity``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke

from mergerlab import case_sensitivity, load_case
from mergerlab.formatting import in_sentence
from mergerlab.jsonout import sensitivity_document
from mergerlab.viz import exhibit, save_figure

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples" / "heinz_beech_nut.toml"
EXHIBIT = 2


def _value(row: dict[str, Any], x: float) -> str:
    share = row["input"].startswith("margin") or row["input"] in ("diversion", "outside_share")
    return f"{100 * x:.0f}%" if share else f"{x:.2f}"


def run() -> dict[str, Any]:
    case = load_case(CASE)
    document = sensitivity_document(case, case_sensitivity(case))
    return {k: document[k] for k in ("base", "rows", "break_even", "not_varied")}


def _entries(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Bars of the tornado, largest swing first; the choice of demand form is one of them."""
    out = []
    for r in res["rows"]:
        ends = []
        for side in ("low", "high"):
            e = r[side]
            cut = e["status"] != "ok"
            effect = e["limit_average_price_change"] if cut else e["average_price_change"]
            note = f" (limit, {_value(r, e['limit_value'])})" if cut else ""
            ends.append((100 * effect, note))
        out.append(
            {
                "label": r["label"],
                "detail": f"{_value(r, r['low']['value'])} to {_value(r, r['high']['value'])}, "
                f"{r['form']}",
                "form": r["form"],
                "ends": sorted(ends),
                "base": 100 * r["base_average_price_change"],
            }
        )
    base = sorted(res["base"], key=lambda f: f["average_price_change"])
    out.append(
        {
            "label": "Choice of demand form",
            "detail": f"{base[0]['label']} to {in_sentence(base[-1]['label'])}",
            "ends": [(100 * f["average_price_change"], "") for f in (base[0], base[-1])],
            "base": None,
        }
    )
    return sorted(out, key=lambda e: e["ends"][0][0] - e["ends"][1][0])


def plot(res: dict[str, Any]) -> list[Path]:
    """Exhibit 2: tornado of the average price effect."""
    entries = _entries(res)
    n = len(entries)
    (lo, _), (hi, _) = entries[0]["ends"]
    rest = [
        100 * f["average_price_change"] for f in res["base"] if f["label"] != entries[0]["form"]
    ]

    def build(p: dict[str, str]):
        fig, ax = plt.subplots(figsize=(9.0, 6.4))
        for i, e in enumerate(entries):
            y, hot = n - i, i == 0
            (left, left_note), (right, right_note) = e["ends"]
            ax.barh(
                y,
                right - left,
                0.46,
                left=left,
                color=p["accent"] if hot else p["context"],
                zorder=3,
            )
            if e["base"] is not None:
                ax.plot([e["base"]] * 2, [y - 0.33, y + 0.33], color=p["ink"], lw=1.8, zorder=5)
            for x, text, offset, ha in (
                (left, f"{left:.1f}%{left_note}", -5, "right"),
                (right, f"{right:.1f}%{right_note}", 5, "left"),
            ):
                ax.annotate(
                    text,
                    (x, y),
                    xytext=(offset, 0),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=9,
                    color=p["ink"],
                    path_effects=[withStroke(linewidth=3, foreground=p["surface"])],
                    zorder=6,
                )
            for text, dy, colour, size in (
                (e["label"], 6, p["accent"] if hot else p["ink"], 9.5),
                (e["detail"], -7, p["muted"], 8.5),
            ):
                ax.annotate(
                    text,
                    (0, y),
                    xytext=(-14, dy),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=size,
                    color=colour,
                    fontweight="medium" if hot and dy > 0 else "regular",
                    annotation_clip=False,
                )
        ax.set_yticks([])
        ax.set_ylim(0.4, n + 0.6)
        ax.set_xlim(0, 30)
        ax.set_xticks(range(0, 31, 5))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.grid(axis="x", visible=True)
        # labels of small effects sit where the grid line at zero would be
        ax.xaxis.get_gridlines()[0].set_visible(False)
        ax.set_xlabel("Average price increase of Heinz and Beech-Nut, %")
        exhibit(
            fig,
            p,
            kicker=f"Exhibit {EXHIBIT} · Sensitivity",
            title=(
                f"Within nested logit the nesting parameter moves the price effect from {lo:.1f}% "
                f"to {hi:.1f}%; the other four forms give {min(rest):.1f}% to {max(rest):.1f}%"
            ),
            subtitle=(
                "Effect at both ends of each range, other inputs at base values. Vertical line: "
                "base case. Limit: last value that can be calibrated"
            ),
            source=(
                "Source: mergerlab sensitivity, Heinz / Beech-Nut case file (public shares, "
                "assumed margin). Diversion: 5th to 95th percentile."
            ),
            wrap=72,
            right_in=0.45,
        )
        fig.subplots_adjust(left=2.45 / 9.0)
        return fig

    return save_figure(build, ROOT / "docs" / "figures" / "sensitivity")


if __name__ == "__main__":
    import json

    out = run()
    plot(out)
    print(json.dumps(out, indent=1))
