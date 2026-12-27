"""Self-contained HTML merger memo (inline CSS and SVG, no external resources).

The layout follows the exhibit format of strategy consultancies: a row of key figures, findings
as titles, hairline rules instead of boxes, black and grey type in Helvetica Neue and a single
red accent for the one message of each chart.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path

from . import __version__
from .case import Analysis, Case
from .formatting import (
    amount,
    hhi_ends,
    in_sentence,
    join_names,
    money,
    pct,
    points,
    status_words,
)
from .screens import READINGS
from .sensitivity import SensitivityReport, SensitivityRow, case_sensitivity
from .summary import (
    MISSES,
    ModelRow,
    Summary,
    elasticity_sentence,
    far_from_data,
    fixed_others,
    missed_elasticity,
    savings_text,
    summarize,
)
from .terminal import IMPOSSIBLE, end_notes, input_value, nice_ticks

_CSS = """
:root { --ink:#111111; --ink2:#3d3d3d; --muted:#6b6b6b; --grid:#e8e8e8; --rule:#d9d9d9;
  --accent:#c8102e; --soft:#f3d0d6; }
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin:0; background:#fff; color:var(--ink); -webkit-font-smoothing:antialiased;
  font:15px/1.55 "Helvetica Neue", Helvetica, Arial, sans-serif; }
main { max-width:980px; margin:0 auto; padding:72px 56px 88px; }
b { font-weight:500; }
.mark { width:32px; height:3px; background:var(--accent); }
.eyebrow, .kicker { font-size:12px; font-weight:500; letter-spacing:.09em; text-transform:uppercase;
  color:var(--muted); }
.eyebrow { margin-top:18px; }
h1 { font-size:46px; line-height:1.06; font-weight:300; letter-spacing:-.035em; margin:18px 0;
  max-width:840px; }
.lede { font-size:19px; line-height:1.45; color:var(--ink2); margin:0 0 14px; max-width:760px;
  text-wrap:balance; }
.meta { font-size:13px; color:var(--muted); margin:0; }
section { margin-top:64px; }
h2 { font-size:26px; line-height:1.2; font-weight:400; letter-spacing:-.018em; margin:8px 0 10px;
  max-width:820px; text-wrap:balance; }
h3 { font-size:12px; font-weight:500; letter-spacing:.09em; text-transform:uppercase;
  color:var(--muted); margin:34px 0 10px; }
p { margin:0 0 12px; max-width:760px; }
.sub { font-size:14px; color:var(--ink2); margin:0 0 18px; }
.keyfigs { display:grid; column-gap:32px; margin:44px 0 0; border-top:1px solid var(--ink); }
.kf { padding:24px 0 6px; min-width:0; }
.kf .v { font-size:30px; font-weight:300; letter-spacing:-.035em; line-height:1.05;
  font-variant-numeric:tabular-nums; white-space:nowrap; }
.kf .v.hot { color:var(--accent); }
.kf .v.long { font-size:23px; line-height:1.37; }
.kf .l { font-size:13.5px; line-height:1.45; color:var(--ink2); margin-top:12px; max-width:230px; }
.findings { margin:20px 0 0; border-top:1px solid var(--ink); }
.findings .row { display:grid; grid-template-columns:190px 1fr; gap:24px; padding:15px 0;
  border-bottom:1px solid var(--grid); }
.findings dt { font-size:12px; font-weight:500; letter-spacing:.09em; text-transform:uppercase;
  color:var(--muted); padding-top:3px; }
.findings dd { margin:0; }
table { width:100%; border-collapse:collapse; font-size:14px; font-variant-numeric:tabular-nums; }
th { text-align:left; font-size:11.5px; font-weight:500; letter-spacing:.06em;
  text-transform:uppercase; color:var(--muted); padding:0 0 10px 18px; vertical-align:bottom;
  border-bottom:1px solid var(--ink); }
td { padding:12px 0 12px 18px; border-bottom:1px solid var(--grid); vertical-align:top; }
th:first-child, td:first-child { padding-left:0; }
th.n, td.n { text-align:right; white-space:nowrap; }
table.fit th:first-child, table.fit td:first-child { white-space:nowrap; }
tr.total td { font-weight:500; border-top:1px solid var(--ink); border-bottom:0; }
.tag { display:inline-flex; align-items:center; gap:8px; font-size:13px; font-weight:500;
  white-space:nowrap; }
.tag::before { content:""; width:8px; height:8px; background:var(--ink); }
.tag.red { color:var(--accent); } .tag.red::before { background:var(--accent); }
.tag.grey { color:var(--muted); font-weight:400; }
.tag.grey::before { background:none; border:1.5px solid var(--muted); }
.small { font-size:13px; color:var(--ink2); } .dim { color:var(--muted); }
.exh { margin-top:64px; }
.exh .chart { display:block; margin:6px 0 0; } .chart text { font-family:inherit; }
.exh .chart.narrow { display:none; }
.chart .halo { paint-order:stroke; stroke:#fff; stroke-width:4px; stroke-linejoin:round; }
.scroll { overflow-x:auto; }
.src { border-top:1px solid var(--rule); margin-top:14px; padding-top:10px; font-size:12px;
  color:var(--muted); }
.note { font-size:12.5px; color:var(--muted); margin-top:10px; max-width:none; }
ul.plain.note { margin-top:12px; max-width:none; }
ul.plain { margin:0 0 12px; padding-left:20px; max-width:760px; } ul.plain li { margin:0 0 6px; }
footer { margin-top:72px; padding-top:16px; border-top:1px solid var(--rule); font-size:12.5px;
  color:var(--muted); }
footer p { max-width:none; margin:0 0 4px; }
@media print { main { padding:24px 0; } section, .exh { break-inside:avoid; }
  h2 { break-after:avoid; } }
@media (max-width: 760px) { main { padding:40px 22px 56px; } h1 { font-size:34px; }
  .keyfigs { grid-template-columns:1fr 1fr !important; }
  .kf .v { font-size:25px; } h2 { font-size:22px; }
  .exh .chart.wide { display:none; } .exh .chart.narrow { display:block; }
  .scroll table { min-width:560px; } .scroll table.wrap { min-width:0; }
  table.wrap thead { display:none; } table.wrap, table.wrap tbody { display:block; }
  table.wrap tr { display:block; padding:12px 0; border-bottom:1px solid var(--grid); }
  table.wrap td { display:block; padding:2px 0; border:0; }
  table.wrap tr td:first-child { font-weight:500; }
  .findings .row { grid-template-columns:1fr; gap:4px; } }
"""

_INK, _INK2, _MUTED, _GRID, _RULE = "#111111", "#3d3d3d", "#6b6b6b", "#e8e8e8", "#d9d9d9"
_ACCENT, _SOFT, _BAR = "#c8102e", "#f3d0d6", "#bdbdbd"

_TAG = {
    "presumed_harmful": ("red", "Presumption triggered"),
    "possible_dominance": ("red", "May indicate dominance"),
    "warrants_scrutiny": ("ink", "Warrants scrutiny"),
    "unlikely_concerns": ("grey", "Concerns unlikely"),
    "no_presumption": ("grey", "No presumption"),
    "no_indicator": ("ink", "No all-clear"),
    "depends_on_others": ("ink", "Depends on the other sellers"),
}


def _amount(case: Case, x: float | None) -> str:
    m = case.market
    return amount(x, m.inside_revenue, m.revenue is not None, case.currency, case.revenue_unit)


def _unit(case: Case) -> str:
    if case.market.revenue is None:
        return "% of the listed products' sales"
    return " ".join(f"{case.currency} {case.revenue_unit} {case.period}".split())


def _range_text(r: tuple[float, float] | None, fmt) -> str:
    if r is None:
        return "-"
    lo, hi = r
    return fmt(lo) if _same(lo, hi) else f"{fmt(lo)} to {fmt(hi)}"


def _same(a: float, b: float) -> bool:
    """Whether two values are equal at the precision shown."""
    return abs(a - b) < 5e-4 * max(1.0, abs(b))


def _short_range(lo: float, hi: float, fmt) -> str:
    """Key-figure range such as ``3.9-15.2%`` or ``$20.1-96.3m`` with an en dash."""
    first, last = fmt(lo), fmt(hi)
    if first == last:
        return first
    i = 0
    while i < min(len(first), len(last)) and not first[i].isdigit() and first[i] == last[i]:
        i += 1
    j = 0
    while (
        j < min(len(first), len(last)) - i
        and not first[-1 - j].isdigit()
        and (first[-1 - j] == last[-1 - j])
    ):
        j += 1
    return first[: len(first) - j] + "\u2013" + last[i:]


def _join_short(r: tuple[float, float], fmt) -> str:
    return _short_range(*r, fmt)


def _avg(r: ModelRow) -> float:
    assert r.average_change is not None
    return r.average_change


_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
}


def _count(n: int) -> str:
    """Small counts as words in running text."""
    return _WORDS.get(n, str(n))


class _Canvas:
    """SVG canvas with a percentage axis: grid lines, tick labels and an axis title."""

    def __init__(
        self,
        size: str,
        left: int,
        plot_height: float,
        lo: float,
        hi: float,
        title: str,
        aria: str,
        zero_line: bool = True,
    ) -> None:
        self.narrow = size == "narrow"
        self.width = 380 if self.narrow else 880
        self.left, self.right, self.top = left, 26 if self.narrow else 30, 12
        self.bottom = self.top + plot_height
        self.ticks = nice_ticks(lo, hi, 4 if self.narrow else 8)
        self.height = self.bottom + 48
        self.out = [
            f'<svg class="chart {size}" viewBox="0 0 {self.width} {self.height:.0f}" width="100%" '
            f'role="img" aria-label="{escape(aria)}">'
        ]
        for t in self.ticks:
            x = self.x(t)
            if zero_line or abs(t) > 1e-12:
                self.line(x, self.top, x, self.bottom, _GRID)
            self.line(x, self.bottom, x, self.bottom + 5, _INK)
            self.text(x, self.bottom + 20, f"{100 * t:g}%", 12, _MUTED, "middle")
        self.line(left, self.bottom, self.width - self.right, self.bottom, _INK)
        self.text(
            (left + self.width - self.right) / 2, self.bottom + 40, title, 12, _INK2, "middle"
        )

    def x(self, v: float) -> float:
        lo, hi = self.ticks[0], self.ticks[-1]
        return self.left + (self.width - self.left - self.right) * (v - lo) / (hi - lo)

    def line(
        self, x1: float, y1: float, x2: float, y2: float, colour: str, width: float = 1
    ) -> None:
        self.out.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
            f'stroke-width="{width:g}"/>'
        )

    def rect(self, x1: float, x2: float, y: float, h: float, colour: str) -> None:
        self.out.append(
            f'<rect x="{x1:.1f}" y="{y - h / 2:.1f}" width="{max(x2 - x1, 1):.1f}" '
            f'height="{h:g}" fill="{colour}"/>'
        )

    def dot(self, x: float, y: float, colour: str) -> None:
        self.out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{colour}" stroke="#fff" '
            'stroke-width="1.5"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        text: str,
        size: float,
        colour: str,
        anchor: str = "start",
        weight: int = 400,
        halo: bool = False,
    ) -> None:
        cls = ' class="halo"' if halo else ""
        self.out.append(
            f'<text{cls} x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" fill="{colour}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(text)}</text>'
        )

    def svg(self) -> str:
        return "".join([*self.out, "</svg>"])


def _forms_chart(
    rows: Sequence[tuple[str, float, tuple[float, float, float] | None]],
    ensemble: tuple[float, float, float] | None,
    axis: str,
    aria: str,
) -> str:
    """Point estimate, median and 5th to 95th percentile band per demand form.

    Every value is printed above its point; the form with the largest point estimate is red, unless
    another one is as large. The
    ensemble of all forms sits below a hairline. Returned twice, for wide and narrow windows.
    """
    if not rows:
        return ""
    values = [v for _, v, _ in rows]
    bands = [b for _, _, b in rows if b] + ([ensemble] if ensemble else [])
    lo = min(values + [b[0] for b in bands])
    hi = max(values + [b[2] for b in bands])
    hot: int | None = max(range(len(rows)), key=lambda i: rows[i][1])
    if any(_same(values[i], max(values)) for i in range(len(rows)) if i != hot):
        hot = None

    def draw(size: str) -> str:
        rh, gap = 50, 14
        plot = rh * len(rows) + (gap + rh if ensemble else 0)
        c = _Canvas(size, 104 if size == "narrow" else 150, plot, lo, max(hi, 0.02), axis, aria)

        def row(
            y: float,
            label: str,
            value: float | None,
            band: tuple[float, float, float] | None,
            red: bool,
        ) -> None:
            strong = _ACCENT if red else _INK2
            c.text(c.left - 14, y + 4.5, label, 13, strong, "end", 500 if red else 400)
            if band:
                c.rect(c.x(band[0]), c.x(band[2]), y, 12, _SOFT if red else _RULE)
                c.line(c.x(band[1]), y - 10, c.x(band[1]), y + 10, strong, 1.5)
            if value is not None:
                c.dot(c.x(value), y, strong)
            shown = value if value is not None else band[1] if band else None
            if shown is not None:
                c.text(
                    c.x(shown),
                    y - 15,
                    pct(shown, signed=False),
                    12.5,
                    _ACCENT if red else _INK,
                    "middle",
                    500 if red else 400,
                )

        for i, (label, value, band) in enumerate(rows):
            row(c.top + rh * i + rh * 0.62, label, value, band, i == hot)
        if ensemble:
            y = c.top + rh * len(rows)
            c.line(0 if c.narrow else 20, y + gap / 2, c.width - c.right, y + gap / 2, _RULE)
            row(y + gap + rh * 0.62, "All forms", None, ensemble, False)
        return c.svg()

    return draw("wide") + draw("narrow")


_CHART_ROWS = 12


def _tornado_chart(r: SensitivityReport, axis: str) -> str:
    """Average price effect at both ends of every input's range, largest swing first."""
    entries: list[tuple[str, str, float, float, float | None, str, str]] = []

    def ends(row: SensitivityRow) -> tuple[str, str]:
        lo, hi = row.effects
        left, right = pct(lo, signed=False), pct(hi, signed=False)
        for end in (row.low, row.high):
            if not end.ok and end.limit_change is not None and end.limit_value is not None:
                note = (
                    f"{pct(end.limit_change, signed=False)} "
                    f"(limit, {input_value(row, end.limit_value)})"
                )
                if end.limit_change >= row.base_change:
                    right = note
                else:
                    left = note
        return left, right

    for row in r.rows[:_CHART_ROWS]:
        lo, hi = row.effects
        rng = f"{input_value(row, row.low.value)} to {input_value(row, row.high.value)}"
        entries.append((row.label, f"{rng}, {row.form}", lo, hi, row.base_change, *ends(row)))
    if r.form_range is not None and len(r.base) > 1:
        (lo_form, lo_v), (hi_form, hi_v) = r.form_range
        what = f"{lo_form} to {in_sentence(hi_form)}"
        entries.append(
            (
                "Choice of demand form",
                what,
                lo_v,
                hi_v,
                None,
                pct(lo_v, signed=False),
                pct(hi_v, signed=False),
            )
        )
    entries.sort(key=lambda e: e[2] - e[3])
    lows, highs = min(e[2] for e in entries), max(e[3] for e in entries)
    aria = "Average price change at the low and high end of each assumption's range"

    def draw(size: str) -> str:
        narrow = size == "narrow"
        rh = 58 if narrow else 44
        left_edge, height = 34 if narrow else 250, rh * len(entries)
        # labels of small effects sit where the grid line at zero would be
        c = _Canvas(size, left_edge, height, lows, highs * 1.16, axis, aria, zero_line=lows < 0)
        for i, (label, detail, lo, hi, base, left, right) in enumerate(entries):
            red = i == 0
            y = c.top + rh * i + rh * (0.72 if narrow else 0.5)
            colour = _ACCENT if red else _INK
            if narrow:
                weight = 500 if red else 400
                c.text(4, y - 16, f"{label}: {detail}", 12, colour, "start", weight, halo=True)
            else:
                c.text(c.left - 48, y - 2, label, 13, colour, "end", 500 if red else 400)
                c.text(c.left - 48, y + 14, detail, 12, _MUTED, "end")
            c.rect(c.x(lo), c.x(hi), y, 16, _ACCENT if red else _BAR)
            if base is not None:
                c.line(c.x(base), y - 11, c.x(base), y + 11, _INK, 2)
            room = c.width - c.x(hi) - 8 > 6.2 * len(right)
            c.text(c.x(lo) - 7, y + 4.5, left, 12, _INK, "end", halo=True)
            if room:
                c.text(c.x(hi) + 7, y + 4.5, right, 12, _INK)
            else:
                c.text(c.x(hi) + 7, y + 4.5, right.split(" (")[0], 12, _INK)
        return c.svg()

    return draw("wide") + draw("narrow")


def _exhibit(number: int, topic: str, title: str, subtitle: str, chart: str, source: str) -> str:
    return (
        f'<section class="exh" id="exhibit-{number}"><div class="kicker">Exhibit {number} '
        f"&middot; {escape(topic)}</div><h2>{escape(title)}</h2>"
        f'<p class="sub">{escape(subtitle)}</p>{chart}<div class="src">{escape(source)}</div>'
        "</section>"
    )


def _move(r: tuple[float, float], bold: bool = False) -> str:
    """``rise by 3.9% to 15.2%``, ``fall by ...``, ``stay unchanged`` or ``change by ...``."""
    lo, hi = r
    if round(lo, 3) == round(hi, 3) == 0:
        return "stay <b>unchanged</b>" if bold else "stay unchanged"
    if round(lo, 3) >= 0:
        verb, text = "rise by", _range_text(r, lambda v: pct(v, signed=False))
    elif round(hi, 3) <= 0:
        verb, text = "fall by", _range_text((-hi, -lo), lambda v: pct(v, signed=False))
    else:
        verb, text = "change by", _range_text(r, pct)
    return f"{verb} <b>{text}</b>" if bold else f"{verb} {text}"


def _across_forms(s: Summary) -> str:
    """``across four demand forms`` or ``under one demand form``: the forms with a result."""
    n = sum(1 for r in s.rows if r.status == "ok")
    return f"across {_count(n)} demand forms" if n > 1 else "under one demand form"


def _saving_clause(case: Case) -> str:
    """Whether amounts are before or after a cost saving assumed in the case."""
    if case.efficiency > 0:
        return f"after the assumed {case.efficiency:.1%} cost saving"
    return "before any efficiencies"


def _gain_note(s: Summary) -> str:
    return "; a negative value is a gain" if s.harm_range and s.harm_range[0] < 0 else ""


def _key_figures(an: Analysis, s: Summary) -> str:
    case = an.case
    sim = an.simulation
    c = sim.concentration
    hits = sum(1 for r in sim.screens if r.status == "presumed_harmful")
    open_ = sum(1 for r in sim.screens if r.status == "depends_on_others")
    cards = [
        (
            f"+{points(c.delta_hhi)}",
            f"change in HHI, to {'at least ' if c.others else ''}{points(c.hhi_post)}; {hits} of "
            f"{len(sim.screens)} rule sets raise a presumption"
            + (
                f", {open_} depend{'s' if open_ == 1 else ''} on the other sellers" if open_ else ""
            ),
            False,
        )
    ]
    if s.point_range:
        falls = round(s.point_range[0], 3) < 0
        saving = f", {_saving_clause(case)}" if case.efficiency > 0 else ""
        cards.append(
            (
                _range_text(s.point_range, pct)
                if falls
                else _short_range(*s.point_range, lambda v: pct(v, signed=False)),
                f"predicted price {'change' if falls else 'increase'} of the merging firms on "
                f"average, {_across_forms(s)}{saving}",
                True,
            )
        )
    if s.cmcr_range:
        value = _short_range(*s.cmcr_range, lambda v: pct(v, signed=False))
        label = "marginal-cost savings, on average, that would keep prices flat"
        if s.cmcr_range[0] >= 1:
            value = "none"
            label = "marginal-cost saving that keeps prices flat: it would exceed 100%"
        elif s.cmcr_range[1] >= 1:
            value = f"from {pct(s.cmcr_range[0], signed=False)}"
            label = f"to above 100%: {label}"
        elif s.synergy_range and case.market.revenue is not None:
            money_range = _range_text(
                s.synergy_range, lambda v: money(v, case.currency, case.revenue_unit)
            )
            label += f", or {money_range} {case.period}"
        cards.append((value, label, False))
    if s.harm_range and case.market.revenue is not None:
        cards.append(
            (
                (_range_text if s.harm_range[0] < 0 else _join_short)(
                    s.harm_range, lambda v: money(v, case.currency, case.revenue_unit)
                ),
                f"consumer harm (compensating variation) {case.period}, {_saving_clause(case)}"
                f"{_gain_note(s)}",
                False,
            )
        )
    html = "".join(
        f'<div class="kf"><div class="v{" hot" if hot else ""}{" long" if len(v) > 13 else ""}">'
        f"{escape(v)}</div>"
        f'<div class="l">{escape(label)}</div></div>'
        for v, label, hot in cards
    )
    cols = f"grid-template-columns:repeat({len(cards)},1fr)"
    return f'<div class="keyfigs" style="{cols}">{html}</div>'


def _hhi_move(an: Analysis) -> str:
    """The rise in the HHI, as a range where the sizes of other sellers decide a reading."""
    c = an.simulation.concentration
    if any(r.bounds for r in an.simulation.screens):
        lower, upper = hhi_ends(c.hhi_post, c.hhi_post_upper)
        return f"rises to between {lower} and {upper}"
    return f"rises from {points(c.hhi_pre)} to {points(c.hhi_post)}"


def _screens_section(an: Analysis) -> str:
    sim = an.simulation
    c = sim.concentration
    rows = []
    for r in sim.screens:
        cls, word = _TAG[r.status]
        rows.append(
            f"<tr><td>{escape(r.name)}</td><td><span class='tag {cls}'>{word}</span></td>"
            f"<td>{escape(r.summary)}<div class='dim small'>{escape(r.citation)}</div></td></tr>"
        )
    head = f"HHI {_hhi_move(an)} and the merged firm holds {c.merged_share:.1%}"
    applied = {r.ruleset for r in sim.screens}
    eu = ""
    if "eu2026" in applied:
        eu += (
            "Paragraph 133 of the 2026 EU guidelines, which apply to mergers notified from 1 "
            "January 2027, lists structures that are indicative of no anticompetitive effects, with "
            "exceptions (footnote 197); outside that list they set no presumption of harm. "
        )
    if "eu2004" in applied:
        eu += (
            "Paragraph 21 of the 2004 EU guidelines states that their HHI levels give rise to no "
            "presumption in either direction. "
        )
    shares = an.case.market.shares
    low, high = hhi_ends(c.hhi_post, c.hhi_post_upper)
    lower = (
        "Other sellers count in the market, but their sizes are unknown, so the HHI level is a "
        f"lower bound: {low} after the merger if they are many and small, {high} if they are one "
        "firm. "
        if c.others
        else ""
    )
    outside = (
        "The outside good is no part of the market and is left out of the shares used here."
        if shares.has_outside and an.case.outside == "exclude"
        else ""
    )
    return (
        '<section id="screens"><div class="kicker">Structural screens</div>'
        f"<h2>{escape(head)}</h2>"
        "<table class='wrap'><thead><tr><th>Rule set</th><th>Reading</th><th>Basis</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        "<p class='note'>Screens are first indicators, not findings. The 2023 U.S. presumption "
        f"is rebuttable and not meeting it is no safe harbour. {eu}{lower}{outside}</p></section>"
    )


def _market_section(an: Analysis) -> str:
    case = an.case
    m = case.market
    parties = set(an.simulation.parties)
    owners = m.ownership.owners or m.labels
    lerner = m.lerner
    body = []
    for i, name in enumerate(m.labels):
        body.append(
            f"<tr><td>{escape(name)}{' <span class=dim>&middot; merging party</span>' if i in parties else ''}</td>"
            f"<td>{escape(owners[i])}</td><td class='n'>{m.prices[i]:.2f}</td>"
            f"<td class='n'>{m.shares.values[i]:.1%}</td>"
            f"<td class='n'>{'-' if lerner[i] != lerner[i] else f'{lerner[i]:.1%}'}</td></tr>"
        )
    if m.shares.others is not None:
        price = "" if m.others_price is None else f"{m.others_price:.2f}"
        body.append(
            f"<tr><td class='dim'>Other sellers</td><td></td><td class='n dim'>{price}</td>"
            f"<td class='n dim'>{m.shares.others:.1%}</td><td></td></tr>"
        )
    if m.shares.has_outside:
        body.append(
            f"<tr><td class='dim'>Outside good</td><td></td><td class='n dim'>"
            f"{'' if m.outside_price is None else f'{m.outside_price:.2f}'}</td>"
            f"<td class='n dim'>{m.shares.outside:.1%}</td><td></td></tr>"
        )
    scale = (
        f"Total sales of the products shown: {money(m.revenue, case.currency, case.revenue_unit)} "
        f"{escape(case.period)}."
        if m.revenue is not None
        else "No revenue given: amounts are percentages of the sales of the products shown."
    )
    src = f"<p class='note'>{escape(case.source)}</p>" if case.source else ""
    return (
        '<section id="market"><div class="kicker">Transaction and market</div>'
        "<h2>Products, prices, shares and margins as given</h2>"
        "<table><thead><tr><th>Product</th><th>Owner</th>"
        f"<th class='n'>Price</th><th class='n'>{m.shares.basis.value.capitalize()} share</th>"
        "<th class='n'>Lerner margin</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
        f"<p class='note'>{scale}</p>{src}</section>"
    )


def _mc_source(an: Analysis, s: Summary, what: str) -> str:
    if s.mc_draws:
        key = (
            f"Dot and number: point estimate; bar: 5th to 95th percentile of {s.mc_draws:,} Monte "
            "Carlo draws per form; line: their median"
        )
        key += (
            "; all forms: equal weight per form, number at the median. "
            if s.ensemble_band
            else ". "
        )
    else:
        key = "Dot: point estimate. "
    return f"{key}Source: mergerlab {__version__}, {an.case.name}. {what}"


def _price_exhibit(an: Analysis, s: Summary) -> str:
    case = an.case
    sim = an.simulation
    ok = [r for r in s.rows if r.status == "ok" and r.average_change is not None]
    if not ok or not s.point_range:
        return ""
    ranked = sorted(ok, key=lambda r: -_avg(r))
    names = join_names([case.market.labels[i] for i in sim.parties])
    chart = _forms_chart(
        [(r.label, _avg(r), r.band) for r in ranked],
        s.ensemble_band,
        "Average price change of the merging firms, %",
        "Predicted price change by demand form with Monte Carlo bands",
    )
    title = (
        f"The merging firms' prices {_move(s.point_range)} on average, depending on the demand form"
        if len(ok) > 1 and not _same(*s.point_range)
        else f"The merging firms' prices {_move(s.point_range)} on average"
    )
    return _exhibit(
        1,
        "Price effects",
        title,
        f"Average price change of {names} by demand form, %"
        + (f", {_saving_clause(case)}" if case.efficiency > 0 else ""),
        chart,
        _mc_source(an, s, "The spread between demand forms is model risk."),
    )


def _drawn_inputs(case: Case) -> str:
    """The inputs that the Monte Carlo draws vary for the demand forms of this case."""
    priors, kinds = case.priors, {m.kind for m in case.models}
    out = []
    if priors.margin_halfwidth > 0:
        out.append(f"margins (+/-{100 * priors.margin_halfwidth:.0f} percentage points)")
    if priors.sigma_range is not None and "nested_logit" in kinds:
        lo, hi = priors.sigma_range
        out.append(f"the nesting parameter ({lo:g} to {hi:g})")
    if priors.market_elasticity_range is not None:
        lo, hi = priors.market_elasticity_range
        if case.market.market_elasticity is not None:
            out.append(f"the market elasticity ({lo:.3g} to {hi:.3g})")
        elif "pcaids" in kinds:
            out.append(f"the PCAIDS market elasticity ({lo:.3g} to {hi:.3g})")
    if priors.outside_share_range is not None and kinds - {"pcaids", "logit_alm"}:
        lo, hi = priors.outside_share_range
        out.append(f"the outside share ({lo:.1%} to {hi:.1%})")
    if priors.diversion_concentration is not None and "linear" in kinds:
        out.append("the diversion ratios of linear demand")
    return f" over {join_names(out)}" if out else ", with every input at its base value"


def _effects_section(an: Analysis, s: Summary) -> str:
    case = an.case
    sim = an.simulation
    party_names = [case.market.labels[i] for i in sim.parties]
    if not any(r.status == "ok" for r in s.rows):
        failed = "".join(
            f"<tr><td>{escape(r.label)}</td><td class='dim'>{escape(status_words(r.status))}: "
            f"{escape(r.message or '')}</td></tr>"
            for r in s.rows
        )
        return (
            '<section id="effects"><div class="kicker">Price effects</div>'
            "<h2>No demand form could be calibrated and solved</h2><p>There is no price effect, "
            "synergy or surplus result to report for these inputs. Reasons by demand form:</p>"
            "<table><thead><tr><th>Demand form</th><th>Reason</th></tr></thead>"
            f"<tbody>{failed}</tbody></table></section>"
        )
    head = "".join(f"<th class='n'>{escape(n)}</th>" for n in party_names)
    body = []
    for r in s.rows:
        if r.status != "ok":
            body.append(
                f"<tr><td>{escape(r.label)}</td><td colspan='{len(party_names) + 3}' "
                f"class='dim'>{escape(status_words(r.status))}: {escape(r.message or '')}</td></tr>"
            )
            continue
        cells = "".join(f"<td class='n'>{pct(x)}</td>" for x in r.party_changes)
        band = (
            "-"
            if r.band is None
            else f"{100 * r.band[0]:.1f} to {100 * r.band[2]:.1f}% (median {100 * r.band[1]:.1f}%)"
        )
        body.append(
            f"<tr><td>{escape(r.label)}</td>{cells}<td class='n'><b>{pct(r.average_change)}</b></td>"
            f"<td class='n'>{pct(r.first_order_average)}</td><td class='n'>{band}</td></tr>"
        )
    if s.ensemble_band:
        b = s.ensemble_band
        body.append(
            f"<tr class='total'><td>All forms (equal weight)</td>"
            f"<td colspan='{len(party_names) + 2}'></td>"
            f"<td class='n'>{100 * b[0]:.1f} to {100 * b[2]:.1f}% (median {100 * b[1]:.1f}%)</td></tr>"
        )
    sentence = elasticity_sentence(an, s.rows)
    mc_note = ""
    if s.mc_draws:
        share = s.failure_share or 0.0
        mc_note = (
            f"<p class='note'>Bands: {s.mc_draws:,} Monte Carlo draws per demand form"
            f"{_drawn_inputs(case)}. {share:.1%} of draws could not be calibrated or failed the solver "
            "gate (first-order-condition residual below 1e-10); they are counted and excluded, so "
            "the bands are conditional on inputs that can be calibrated. Counts by form are listed "
            "under diagnostics.</p>"
        )
    return (
        '<section id="effects" style="margin-top:40px"><h3>Price effects by demand form</h3>'
        '<table class="fit"><thead><tr><th>Demand form</th>'
        + head
        + "<th class='n'>Average</th><th class='n'>First-order approx.</th>"
        "<th class='n'>Monte Carlo 5-95%</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
        + mc_note
        + (f"<p class='note'>{escape(sentence)}</p>" if sentence else "")
        + "</section>"
    )


def _synergy_exhibit(an: Analysis, s: Summary) -> str:
    case = an.case
    sim = an.simulation
    ok = [r for r in s.rows if r.status == "ok" and r.cmcr_average is not None]
    if not ok or not s.cmcr_range:
        return ""
    ranked = sorted(ok, key=lambda r: -_avg(r))
    top = max(ranked, key=lambda r: r.cmcr_average or 0.0)
    names = join_names([case.market.labels[i] for i in sim.parties])
    chart = _forms_chart(
        [(r.label, r.cmcr_average or 0.0, r.cmcr_band) for r in ranked],
        s.ensemble_cmcr_band,
        "Marginal-cost saving, % of marginal cost",
        "Compensating marginal cost reduction by demand form with Monte Carlo bands",
    )
    if s.cmcr_range[0] >= 1:
        title = "No marginal-cost saving keeps prices flat: it would have to exceed 100%"
    elif len(ok) > 1 and not _same(*s.cmcr_range):
        title = (
            f"Keeping prices flat takes average marginal-cost savings of "
            f"{savings_text(s.cmcr_range)}, depending on the demand form"
        )
    else:
        title = (
            "Keeping prices flat takes average marginal-cost savings of "
            f"{pct(top.cmcr_average, signed=False)}"
        )
    return _exhibit(
        2,
        "Synergies",
        title,
        f"Compensating marginal cost reduction (CMCR) of {names}, % of marginal cost",
        chart,
        _mc_source(an, s, "CMCR after Werden (1996)."),
    )


def _synergy_section(an: Analysis, s: Summary) -> str:
    case = an.case
    if not any(r.status == "ok" for r in s.rows):
        return ""
    body = []
    for r in s.rows:
        if r.status != "ok":
            continue
        band = (
            "-"
            if r.cmcr_band is None
            else f"{100 * r.cmcr_band[0]:.1f} to {100 * r.cmcr_band[2]:.1f}%"
        )
        each = "".join(f"<td class='n'>{pct(x, signed=False)}</td>" for x in r.cmcr)
        body.append(
            f"<tr><td>{escape(r.label)}</td>{each}"
            f"<td class='n'><b>{pct(r.cmcr_average, signed=False)}</b></td>"
            f"<td class='n'>{band}</td>"
            f"<td class='n'>{_amount(case, r.synergy_total)}</td></tr>"
        )
    unit = _unit(case)
    heads = "".join(
        f"<th class='n'>{escape(case.market.labels[i])}</th>" for i in an.simulation.parties
    )
    rng_c = _range_text(s.cmcr_range, lambda v: pct(v, signed=False))
    rng_s = _range_text(s.synergy_range, lambda v: _amount(case, v))
    absolute = case.market.revenue is not None
    of_what = f" {escape(case.period)}" if absolute else " of the listed products' sales"
    return (
        '<section id="synergies" style="margin-top:40px"><h3>Synergies by demand form</h3>'
        "<p>The compensating marginal cost reduction (CMCR, Werden 1996) is the cost saving on the "
        "merging products that makes the pre-merger prices again a post-merger equilibrium. "
        f"Averaged over the merging products by sales it is <b>{rng_c}</b> of marginal cost "
        f"{_across_forms(s)}, equivalent to <b>{rng_s}</b>{of_what}.</p>"
        f'<table class="fit"><thead><tr><th>Demand form</th>{heads}'
        "<th class='n'>Average CMCR</th>"
        "<th class='n'>Monte Carlo 5-95%</th>"
        f"<th class='n'>Synergies, {escape(unit)}</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
        "<p class='note'>Synergies are the sum of the per-unit cost reductions times the "
        "pre-merger quantities of the merging products. They must be merger-specific, verifiable "
        "and pass through to marginal cost to count; this memo takes no view on that."
        f"{IMPOSSIBLE if s.cmcr_range and s.cmcr_range[1] >= 1 else ''}</p></section>"
    )


def _sensitivity_exhibit(an: Analysis, r: SensitivityReport) -> str:
    case = an.case
    if not r.rows:
        return ""
    names = join_names([case.market.labels[i] for i in r.parties])
    top = r.rows[0]
    lo, hi = top.effects
    form = in_sentence(top.form)
    title = (
        f"The {in_sentence(top.label)} matters most: under {form} demand the price effect "
        f"runs from {pct(lo, signed=False)} to {pct(hi, signed=False)}"
    )
    if r.form_range is not None and len(r.base) > 1:
        (_, a), (_, b) = r.form_range
        if b - a > hi - lo:
            title = (
                f"The choice of demand form matters most: {pct(a, signed=False)} to "
                f"{pct(b, signed=False)} with every input at its base value"
            )
    source = (
        "Bar: effect at the two ends of the range, other inputs at base values; black line: base "
        "case. "
    )
    if any(not e.ok for x in r.rows for e in (x.low, x.high)):
        source += "Limit: last value of the input that can be calibrated. "
    if any(x.input == "diversion" for x in r.rows):
        source += "Diversion moves between the 5th and 95th percentile of its distribution. "
    if len(r.rows) > _CHART_ROWS:
        source += f"{len(r.rows) - _CHART_ROWS} rows with smaller swings are not shown. "
    source += f"Source: mergerlab {__version__}, {case.name}."
    exhibit = _exhibit(
        3,
        "Sensitivity",
        title,
        f"Average price change of {names} when one assumption moves across its range",
        _tornado_chart(r, "Average price change of the merging firms, %"),
        source,
    )
    notes = "".join(f"<li>{escape(n)}</li>" for n in end_notes(r))
    if r.not_varied:
        notes += f"<li>Not varied: {escape('; '.join(r.not_varied))}.</li>"
    return exhibit + (f"<ul class='plain note'>{notes}</ul>" if notes else "")


def _breakeven_section(an: Analysis, r: SensitivityReport) -> str:
    case = an.case
    names = [case.market.labels[i] for i in r.parties]
    body = []
    for b in r.breakeven:
        if b.status == "calibration_failed":
            continue
        saving = pct(b.saving, signed=False) if b.ok else status_words(b.status)
        prices = (
            "-"
            if b.price_change is None
            else "<br>".join(
                f"{escape(n)} {pct(float(c), 2)}"
                for n, c in zip(names, b.price_change, strict=True)
            )
        )
        body.append(
            f"<tr><td>{escape(b.form)}</td><td class='n'>{pct(b.average_change_without)}</td>"
            f"<td class='n'><b>{saving}</b></td><td class='n'>{_amount(case, b.saving_amount)}</td>"
            f"<td class='n'>{pct(b.cmcr_average, signed=False)}</td><td class='n'>{prices}</td></tr>"
        )
    if not body:
        return ""
    reasons = "".join(
        f"<p class='note'>{escape(b.form)}: {escape(b.message)}.</p>"
        for b in r.breakeven
        if b.message and b.status != "calibration_failed"
    )
    return (
        '<section id="breakeven" style="margin-top:40px"><h3>Break-even efficiency</h3>'
        "<p>One marginal-cost saving for all merging products at which their average price does "
        "not rise, solved with the full post-merger equilibrium. The CMCR beside it is a separate "
        "saving per product that leaves every single price unchanged; the two agree when that "
        "saving is the same percentage for each merging product.</p>"
        '<table class="fit"><thead><tr><th>Demand form</th>'
        "<th class='n'>Without saving</th><th class='n'>Break-even saving</th>"
        f"<th class='n'>{escape(_unit(case)) if case.market.revenue is not None else '% of sales'}"
        "</th><th class='n'>CMCR (average)</th>"
        "<th class='n'>Prices at break-even</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>{reasons}</section>"
    )


def _welfare_section(an: Analysis, s: Summary) -> str:
    case = an.case
    if not any(r.status == "ok" for r in s.rows):
        return ""
    absolute = case.market.revenue is not None
    body = []
    for r in s.rows:
        if r.status != "ok":
            continue
        share = f"<td class='n'>{pct(r.consumer_harm_share, signed=False)}</td>"
        body.append(
            f"<tr><td>{escape(r.label)}</td>"
            f"<td class='n'>{_amount(case, r.consumer_harm)}</td>{share if absolute else ''}"
            f"<td class='n'>{_amount(case, r.party_surplus_change)}</td></tr>"
        )
    harm = ""
    if s.harm_range:
        rng = _range_text(s.harm_range, lambda v: _amount(case, v))
        of_what = escape(case.period) if absolute else "of the listed products&#x27; sales"
        harm = f"Consumer harm is {rng} {of_what}, {_saving_clause(case)}"
    amounts = "" if absolute else ", % of sales"
    return (
        '<section id="welfare"><div class="kicker">Consumer and producer surplus</div>'
        f"<h2>{harm or 'Welfare by demand form'}</h2>"
        f"<table class=\"fit\"><thead><tr><th>Demand form</th><th class='n'>Consumer harm (CV){amounts}"
        f"</th>{'<th class=n>Share of pre-merger sales</th>' if absolute else ''}"
        f"<th class='n'>Change in variable profit of the parties{amounts}</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table>"
        "<p class='note'>Consumer harm is the compensating variation of the post-merger price "
        f"change{_gain_note(s)}. It is exact for logit, nested logit and CES with an outside good; "
        "for linear demand, PCAIDS and CES with a market elasticity it is exact if income effects "
        "are absent and approximate otherwise. Variable profit is (p - c) q with the demand form's "
        "own implied costs.</p></section>"
    )


def _hm_section(an: Analysis, s: Summary) -> str:
    case = an.case
    rows = [r for r in s.rows if r.hm is not None]
    if not rows or case.hm_products is None:
        return ""
    body = []
    for r in rows:
        hm = r.hm
        assert hm is not None
        cls, word = {
            True: ("ink", "Passes"),
            False: ("grey", "Fails"),
            None: ("grey", "Not determined"),
        }[hm.passes]
        rise = {"ok": pct(hm.max_increase), "unbounded": "without bound"}.get(hm.status, "-")
        body.append(
            f"<tr><td>{escape(r.label)}</td><td class='n'>{rise}</td>"
            f"<td><span class='tag {cls}'>{word}</span></td>"
            f"<td class='n'>{hm.actual_loss:.1%} vs {hm.critical_loss:.1%}</td></tr>"
        )
    passes = sum(1 for r in rows if r.hm and r.hm.passes)
    unknown = [r for r in rows if r.hm and r.hm.passes is None]
    extra = "".join(
        f" {escape(r.label)}: not determined, because {escape(r.hm.message or '')}."
        for r in unknown
        if r.hm
    )
    if any(r.hm and r.hm.status == "unbounded" for r in rows):
        extra += (
            " Without bound: the monopolist would serve the whole market and too few customers "
            "leave it to limit its prices."
        )
    market = join_names([case.market.labels[i] for i in case.hm_products])
    if passes == len(rows):
        head = f"Every demand form supports {market} as a relevant market"
    elif passes == 0:
        which_forms = "demand form that could be solved" if unknown else "demand form"
        head = f"No {which_forms} supports {market} as a relevant market"
    else:
        of = f"of {_count(len(rows))} demand forms"
        head = (
            f"{_count(passes).capitalize()} {of} support {market} as a relevant market"
            if passes > 1
            else f"Only one {of} supports {market} as a relevant market"
        )
    tested = [case.market.labels[i] for i in case.hm_products if i in an.simulation.parties]
    which = escape(tested[0]) if len(tested) == 1 else f"{' or '.join(map(escape, tested))}"
    return (
        '<section id="hm"><div class="kicker">Hypothetical monopolist test</div>'
        f"<h2>{escape(head)}</h2>"
        f"<p>Would a hypothetical monopolist of {escape(market)} together profitably raise the "
        f"price of {which} by {pct(case.ssnip, 0, signed=False)} (other prices held fixed)?</p>"
        '<table class="fit"><thead><tr><th>Demand form</th>'
        "<th class='n'>Profit-maximising increase</th>"
        "<th>Candidate market</th><th class='n'>Actual vs critical loss (uniform SSNIP)</th></tr>"
        f"</thead><tbody>{''.join(body)}</tbody></table>"
        "<p class='note'>The test is that of section 4.1.1 of the 2010 U.S. guidelines: a small but "
        "significant price increase on at least one product in the market, including at least one "
        "product sold by one of the merging firms. The increase shown is the largest among the "
        f"products of the merging firms.{extra}</p></section>"
    )


def _diagnostics_section(an: Analysis, s: Summary) -> str:
    mc = an.monte_carlo
    body = []
    for r in s.rows:
        notes = ""
        if r.status == "ok" and r.parameters is not None:
            params = ", ".join(f"{k.replace('_', ' ')} {v:.4g}" for k, v in r.parameters.items())
            notes = "".join(
                f"<div class='dim small'>{escape(n[:1].upper() + n[1:])}.</div>" for n in r.notes
            )
            resid = f"{r.margin_residual:.1e}" if r.margin_residual is not None else "-"
            res = f"{r.residual:.1e}" if r.residual is not None else "-"
        else:
            params, resid, res = "-", "-", "-"
        counts = "-"
        if mc is not None and r.kind in mc.status:
            c = mc.counts(r.kind)
            counts = f"{c['ok']:,} ok, {c['calibration_failed']:,} not calibrated, {c['solver_failed']:,} gate"
        body.append(
            f"<tr><td>{escape(r.label)}</td><td>{escape(params)}{notes}</td>"
            f"<td class='n'>{resid}</td><td class='n'>{res}</td><td class='n'>{counts}</td></tr>"
        )
    return (
        '<section id="diagnostics"><div class="kicker">Diagnostics</div>'
        "<h2>Calibration and solver checks by demand form</h2>"
        '<table class="fit"><thead><tr><th>Demand form</th><th>Calibrated parameters</th>'
        "<th class='n'>Max margin residual</th><th class='n'>FOC residual</th>"
        "<th class='n'>Monte Carlo draws</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></section>"
    )


def _assumptions_section(an: Analysis, s: Summary) -> str:
    case = an.case
    if case.market.market_elasticity is None:
        calibrated = (
            ". They agree on the pre-merger point, but imply different market elasticities and "
            "differ in curvature"
        )
    elif missed := missed_elasticity(s.rows):
        names = " and ".join(MISSES[kind][0] for kind in missed)
        calibrated = (
            f" and, except for {names}, to the same market elasticity. They differ in curvature"
        )
    else:
        calibrated = " and to the same market elasticity. They differ in curvature"
    fixed = fixed_others(an) or "The outside good keeps its price."
    notes = "".join(f"<li>{escape(n)}</li>" for n in case.notes)
    notes_html = f"<h3>Inputs and assumptions</h3><ul class='plain'>{notes}</ul>" if notes else ""
    return (
        '<section id="assumptions"><div class="kicker">Assumptions and limitations</div>'
        "<h2>What the results depend on</h2>" + notes_html + "<h3>Method</h3><ul class='plain'>"
        "<li>Static Nash-Bertrand pricing by multi-product firms with constant marginal cost; "
        "marginal costs are recovered from pre-merger first-order conditions. Post-merger prices "
        "are accepted only if the first-order conditions hold to a residual below 1e-10.</li>"
        "<li>Each demand form is calibrated to the same prices, shares and margins"
        + calibrated
        + " and substitution patterns, so the spread is functional-form risk, not sampling "
        "error.</li>"
        "<li>Without nests, customers who leave a product spread over the others in proportion to "
        f"market shares. {fixed}</li>"
        "<li>Predictions are model-based. They exclude entry, repositioning, coordinated effects, "
        "bargaining and dynamic or non-price effects, and they are sensitive to the definition of "
        "the outside good and to the margins.</li>"
        "<li>Accounting margins are not incremental margins; margins here are inputs to be "
        "challenged, which is what the bands are for.</li></ul></section>"
    )


def _summary_section(an: Analysis, s: Summary) -> str:
    case = an.case
    sim = an.simulation
    c = sim.concentration
    pr, cr, sr = s.point_range, s.cmcr_range, s.synergy_range
    screen_txt = "; ".join(f"{r.name}: {READINGS[r.status]}" for r in sim.screens)
    rows = [
        (
            "Structure",
            f"HHI {_hhi_move(an)} (+{points(c.delta_hhi)}); the merged firm holds {c.merged_share:.1%}. {escape(screen_txt)}.",
        )
    ]
    warning = far_from_data(s)
    if pr:
        band = (
            f" Allowing for unobserved inputs, the 5th to 95th percentile of all forms is "
            f"{pct(s.ensemble_band[0])} to {pct(s.ensemble_band[2])} (median {pct(s.ensemble_band[1])})."
            if s.ensemble_band
            else ""
        )
        rows.append(
            (
                "Price effect",
                f"The merging firms' prices {_move(pr, bold=True)} on average "
                f"{_across_forms(s)} calibrated to the same data"
                f"{', ' + _saving_clause(case) if case.efficiency > 0 else ''}.{band}"
                f"{' ' + warning if warning else ''}",
            )
        )
    if cr:
        syn = (
            f", or {_range_text(sr, lambda v: money(v, case.currency, case.revenue_unit))} "
            f"{escape(case.period)}"
            if sr and cr[1] < 1 and case.market.revenue is not None
            else ""
        )
        rows.append(
            (
                "Synergies to offset",
                "<b>No</b> marginal-cost saving keeps prices flat: it would have to exceed 100% on "
                "average over the merging products."
                if cr[0] >= 1
                else "Keeping prices flat requires marginal-cost savings of "
                f"<b>{savings_text(cr)}</b> on average over the merging products{syn}.",
            )
        )
    if s.harm_range and case.market.revenue is not None:
        rows.append(
            (
                "Consumer harm",
                "Compensating variation of "
                f"<b>{_range_text(s.harm_range, lambda v: money(v, case.currency, case.revenue_unit))}</b> "
                f"{escape(case.period)}, {_saving_clause(case)}{_gain_note(s)}.",
            )
        )
    items = "".join(
        f'<div class="row"><dt>{label}</dt><dd>{text}</dd></div>' for label, text in rows
    )
    return (
        f'<section id="summary" style="margin-top:56px"><dl class="findings">{items}</dl></section>'
    )


def render_report(an: Analysis, sensitivity: SensitivityReport | None = None) -> str:
    """Render the analysis as one self-contained HTML document.

    The sensitivity analysis of the case is computed here unless it is passed in.
    """
    case = an.case
    s = summarize(an)
    sens = sensitivity if sensitivity is not None else case_sensitivity(case)
    eff = (
        f" &middot; {case.efficiency:.1%} cost saving on the merging products simulated"
        if case.efficiency > 0
        else ""
    )
    disclaimer = f"<p>{escape(case.disclaimer)}</p>" if case.disclaimer else ""
    sections = [
        _market_section(an),
        _screens_section(an),
        f'<div id="price-block">{_price_exhibit(an, s)}{_effects_section(an, s)}</div>',
        _synergy_exhibit(an, s),
        _synergy_section(an, s),
        f'<div id="sensitivity-block">{_sensitivity_exhibit(an, sens)}{_breakeven_section(an, sens)}</div>',
        _welfare_section(an, s),
        _hm_section(an, s),
        _diagnostics_section(an, s),
        _assumptions_section(an, s),
    ]
    body = "".join(sections).replace("<table", '<div class="scroll"><table')
    body = body.replace("</table>", "</table></div>")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(case.name)} - merger memo</title>
<style>{_CSS}</style></head>
<body><main>
<div id="front"><header><div class="mark"></div><div class="eyebrow">Merger screening memo</div>
<h1>{escape(case.name)}</h1>
<p class="lede">{escape(case.description)}</p>
<p class="meta">mergerlab {__version__} &middot; {case.market.shares.basis.value} shares
&middot; parties: {escape(", ".join(case.parties))}{eff}</p></header>
{_key_figures(an, s)}
{_summary_section(an, s)}</div>
{body}
<footer>{disclaimer}<p>Produced with mergerlab {__version__}. Calibrated model output, not an estimate.</p></footer>
</main></body></html>
"""
    return html


def write_report(an: Analysis, path: str | Path) -> Path:
    """Write the HTML memo to ``path`` and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(an), encoding="utf-8")
    return out
