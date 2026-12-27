"""Terminal output: tables, the sensitivity tornado and the start screen."""

from __future__ import annotations

import os
from collections.abc import Sequence

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from . import __version__
from .case import Analysis, Case
from .formatting import (
    amount,
    in_sentence,
    join_names,
    pct,
    points,
    sentence,
    status_words,
)
from .quick import QuickCase
from .remedies import RemedyReport
from .screens import READINGS, Concentration, GuidelineResult
from .sensitivity import SensitivityEnd, SensitivityReport, SensitivityRow
from .simulate import MODEL_LABELS
from .summary import Summary, elasticity_sentence, far_from_data, fixed_others, summarize
from .supply import DEFAULT_GATE

_MIN_PIPED_WIDTH = 120
_WIDE = 104  # columns from which the tornado puts every row on one line
IMPOSSIBLE = " A CMCR of 100% or more cannot be achieved: no cost saving keeps prices flat."
_CUT = "\u00d7"  # marks an end of a range that cannot be calibrated

STATUS_STYLE = {
    "presumed_harmful": ("red", "presumption"),
    "possible_dominance": ("red", "may indicate dominance"),
    "warrants_scrutiny": ("yellow", "scrutiny"),
    "unlikely_concerns": ("green", "unlikely"),
    "no_presumption": ("default", "no presumption"),
    "no_indicator": ("yellow", "no all-clear"),
    "depends_on_others": ("yellow", "depends on other sellers"),
}
_WIDER = "a wider terminal or --json shows them."


def make_console() -> Console:
    """A console that does not squeeze tables to 80 columns when output is piped."""
    console = Console(highlight=False)
    if not console.is_terminal and "COLUMNS" not in os.environ:
        return Console(highlight=False, width=max(console.width, _MIN_PIPED_WIDTH))
    return console


def _table() -> Table:
    return Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold")


def _title(console: Console, title: str, detail: str = "") -> None:
    """Section title with a dim remark, on the next line if both do not fit on one."""
    if detail and len(title) + 3 + len(detail) > console.width:
        console.print(Text(title, style="bold"))
        console.print(Text(detail, style="dim"))
    else:
        parts = [(title, "bold")] + ([("   " + detail, "dim")] if detail else [])
        console.print(Text.assemble(*parts))


def _band(b: tuple[float, float, float]) -> str:
    return f"{100 * b[1]:.1f}% [{100 * b[0]:.1f}, {100 * b[2]:.1f}]"


def _header(console: Console, case: Case, meta: str) -> None:
    console.print(
        Text.assemble((f"mergerlab {__version__}", "bold"), ("  ", ""), (case.name, "bold"))
    )
    console.print(Text(meta, style="dim"))
    console.print()


def _money_unit(case: Case) -> str:
    return f"{case.currency} {case.revenue_unit}".strip()


# ----------------------------------------------------------------- screens and simulation


def screens_table(
    console: Console,
    results: Sequence[GuidelineResult],
    conc: Concentration,
    remark: str = "",
) -> None:
    _title(
        console,
        "Concentration screens",
        f"HHI {points(conc.hhi_pre)} -> {points(conc.hhi_post)} "
        f"(+{points(conc.delta_hhi)}), merged share {conc.merged_share:.1%}{remark}",
    )
    table = _table()
    table.add_column("Rule set", overflow="fold")
    table.add_column("Reading", no_wrap=True)
    table.add_column("Reference", overflow="fold")
    for r in results:
        colour, word = STATUS_STYLE[r.status]
        table.add_row(r.name, Text(word, style=colour), Text(r.reference, style="dim"))
    console.print(table)
    if not conc.others:
        return
    lower, upper = points(conc.hhi_post), points(conc.hhi_post_upper)
    console.print(
        Text(
            f"The sizes of the other sellers ({conc.others:.1%}) are unknown, so the HHI level is "
            f"a lower bound: {lower} after the merger if they are many and small, {upper} if they "
            "are one firm.",
            style="dim",
        )
    )
    for r in results:
        if r.bounds is not None:
            low, high = (READINGS[b] for b in r.bounds)
            console.print(Text(f"{r.name}: {low} at {lower}, {high} at {upper}.", style="dim"))


def _screens_remark(case: Case) -> str:
    """What the shares behind the screens leave out, if anything."""
    if case.market.shares.has_outside and case.outside == "exclude":
        return ", outside good not counted"
    return ""


def _market_table(console: Console, an: Analysis) -> None:
    m = an.case.market
    parties = set(an.simulation.parties)
    table = _table()
    table.add_column("Product", overflow="fold")
    table.add_column("Owner", overflow="fold")
    table.add_column("Price", justify="right")
    table.add_column(f"{m.shares.basis.value.capitalize()} share", justify="right")
    table.add_column("Lerner margin", justify="right")
    lerner = m.lerner
    owners = m.ownership.owners or m.labels
    for i, name in enumerate(m.labels):
        table.add_row(
            Text(name + (" *" if i in parties else "")),
            Text(owners[i]),
            f"{m.prices[i]:.2f}",
            f"{m.shares.values[i]:.1%}",
            "-" if lerner[i] != lerner[i] else f"{lerner[i]:.1%}",
        )
    if m.shares.others is not None:
        table.add_row("Other sellers", "", "", f"{m.shares.others:.1%}", "")
    if m.shares.has_outside:
        table.add_row("Outside good", "", "", f"{m.shares.outside:.1%}", "")
    _title(console, "Market", "* merging parties")
    console.print(table)


def _answer(console: Console, an: Analysis, s: Summary) -> None:
    """The result in one sentence."""
    if s.point_range is None or s.cmcr_range is None:
        return

    def span(r: tuple[float, float], signed: bool) -> str:
        lo, hi = pct(r[0], signed=signed), pct(r[1], signed=signed)
        return lo if lo == hi else f"{lo} to {hi}"

    low = s.cmcr_range[0]
    above = f"{pct(low, signed=False)} to above 100%" if low < 1 else "none, it would exceed 100%"
    forms = [r.label for r in s.rows if r.status == "ok"]
    basis = f" across {len(forms)} demand forms" if len(forms) > 1 else f" under {forms[0]} demand"
    names = join_names([an.case.market.labels[i] for i in an.simulation.parties])
    console.print(
        Text.assemble(
            f"Average price change of {names}: ",
            (span(s.point_range, True), "bold red"),
            f"{basis}. Marginal-cost saving that keeps prices flat: ",
            (span(s.cmcr_range, False) if s.cmcr_range[1] < 1 else above, "bold"),
            " on average." if low < 1 and s.cmcr_range[1] < 1 else ".",
        )
    )
    warning = far_from_data(s)
    if warning:
        console.print(Text(warning, style="yellow"))
    console.print()


def _effects_table(console: Console, an: Analysis, s: Summary, notes: bool = True) -> None:
    case = an.case
    detail = "average over the merging firms' products"
    if case.efficiency > 0:
        detail += f", after a {case.efficiency:.1%} marginal-cost saving"
    detail += (
        f"; money in {_money_unit(case)} {case.period}"
        if s.absolute_scale
        else "; amounts in % of the listed products' sales"
    )
    _title(console, "Price effects by demand form", detail)
    # the values of single products are dropped first; then prices and savings go into two tables
    dropped = ""
    for groups, left_out in (
        (_FORM + _PARTIES + _PRICES + _PARTY_SAVINGS + _SAVINGS, ""),
        (_FORM + _PARTIES + _PRICES + _SAVINGS, "CMCR of each product"),
        (_FORM + _PRICES + _SAVINGS, "Price change and CMCR of each product"),
    ):
        tables, dropped = [_effects_rows(an, s, groups)], left_out
        if _natural_width(console, tables[0]) <= console.width:
            break
    else:
        tables = [_effects_rows(an, s, _FORM + _PRICES), _effects_rows(an, s, _FORM + _SAVINGS)]
    for i, table in enumerate(tables):
        if i:
            console.print()
        console.print(table)
    if dropped:
        console.print(Text(f"{dropped}: {_WIDER}", style="dim"))
    for r in s.rows:
        if r.status != "ok":
            console.print(
                Text.assemble(
                    (f"{r.label}: ", "red"),
                    (f"{status_words(r.status)}. {sentence(r.message)}", "dim"),
                )
            )
        for note in r.notes if notes else ():
            console.print(Text(f"{r.label}: {note}", style="dim"))
    console.print(
        Text(
            "CMCR: compensating marginal cost reduction, the saving on each merging product that "
            "would keep all prices flat, averaged by sales. Synergies: the same as an amount."
            + (IMPOSSIBLE if s.cmcr_range is not None and s.cmcr_range[1] >= 1 else ""),
            style="dim",
        )
    )
    elasticities = elasticity_sentence(an, s.rows)
    if elasticities:
        console.print(Text(elasticities, style="dim"))
    others = fixed_others(an)
    if others and notes:
        console.print(Text(others, style="dim"))


_FORM, _PARTIES, _PRICES, _SAVINGS = ("form",), ("party",), ("average", "band"), ("saving",)
_PARTY_SAVINGS = ("party saving",)


def _natural_width(console: Console, table: Table) -> int:
    """Width the table takes if no cell is wrapped or cut."""
    return console.measure(table, options=console.options.update_width(10_000)).maximum


def _effects_rows(an: Analysis, s: Summary, groups: Sequence[str]) -> Table:
    """The effects table, restricted to some groups of columns."""
    case = an.case
    sales = case.market.inside_revenue

    def value(x: float | None) -> str:
        return amount(x, sales, s.absolute_scale, case.currency, case.revenue_unit)

    labels = case.market.labels
    columns: list[tuple[str, str]] = [("form", "Demand form")]
    columns += [("party", labels[i]) for i in an.simulation.parties]
    columns.append(("average", "Average"))
    if s.mc_draws:
        columns.append(("band", "MC median [5%, 95%]"))
    if len(an.simulation.parties) > 1:
        columns += [("party saving", f"CMCR {labels[i]}") for i in an.simulation.parties]
    columns += [("saving", "CMCR"), ("saving", "Synergies"), ("saving", "Consumer harm")]
    keep = [k for k, (group, _) in enumerate(columns) if group in groups]
    table = _table()
    for k in keep:
        group, header = columns[k]
        table.add_column(
            Text(header),
            justify="left" if group == "form" else "right",
            no_wrap=group in ("form", "band") or header == "Consumer harm",
        )

    n_parties = len(an.simulation.parties)
    for r in s.rows:
        cells: list[str | Text]
        if r.status != "ok":
            failed = Text(status_words(r.status), style="red")
            cells = [r.label, *[""] * n_parties, failed if "average" in groups else ""]
            cells += [""] * (len(columns) - len(cells))
        else:
            cells = [r.label, *[pct(x) for x in r.party_changes]]
            cells.append(Text(pct(r.average_change), style="bold"))
            if s.mc_draws:
                cells.append("-" if r.band is None else _band(r.band))
            cells += [pct(x, signed=False) for x in r.cmcr]
            cells += [
                pct(r.cmcr_average, signed=False),
                value(r.synergy_total),
                value(r.consumer_harm),
            ]
        table.add_row(*[cells[k] for k in keep])
    if s.ensemble_band is not None:
        label = "All forms (equal weight)" if "party" in groups else "All forms"
        saving = pct(s.ensemble_cmcr_band[1], signed=False) if s.ensemble_cmcr_band else "-"
        total = [label, *[""] * (n_parties + 1), _band(s.ensemble_band)]
        total += [*[""] * n_parties, saving, "", ""]
        table.add_row(*[Text(total[k], style="dim") for k in keep])
    return table


def _footer(console: Console, an: Analysis, s: Summary) -> None:
    if s.mc_draws:
        share = s.failure_share or 0.0
        colour = "green" if share == 0 else "yellow"
        console.print(
            Text.assemble(
                ("Monte Carlo  ", "bold"),
                (f"{s.mc_draws:,} draws x {len(s.rows)} demand forms; ", "dim"),
                (f"{share:.1%} not calibrated or failed the solver gate", colour),
                (f"; margins +/-{100 * an.case.priors.margin_halfwidth:.0f} pp", "dim"),
            )
        )
    hm_rows = [r for r in s.rows if r.hm is not None]
    if hm_rows and an.case.hm_products is not None:
        names = ", ".join(an.case.market.labels[i] for i in an.case.hm_products)
        passes = sum(1 for r in hm_rows if r.hm and r.hm.passes)
        free = [r.label for r in hm_rows if r.hm and r.hm.status == "unbounded"]
        unknown = [r.label for r in hm_rows if r.hm and r.hm.passes is None]
        console.print(
            Text.assemble(
                ("Hypothetical monopolist  ", "bold"),
                (
                    f"{{{names}}}: {passes} of {len(hm_rows)} demand forms pass the "
                    f"{pct(an.case.ssnip, 0, signed=False)} SSNIP test"
                    + (
                        f"; prices would rise without bound under {join_names(free)}"
                        if free
                        else ""
                    )
                    + (f"; not determined for {join_names(unknown)}" if unknown else ""),
                    "dim",
                ),
            )
        )
    if an.case.disclaimer:
        console.print(Text(an.case.disclaimer, style="dim"))


def render_analysis(console: Console, an: Analysis, s: Summary | None = None) -> None:
    """Print the terminal summary of an analysis."""
    s = s or summarize(an)
    case = an.case
    meta = f"{case.market.shares.basis.value} shares"
    if case.market.market_elasticity is not None:
        meta += f" · market elasticity {case.market.market_elasticity:.4g}"
    if s.mc_draws:
        seed = an.monte_carlo.seed if an.monte_carlo is not None else case.seed
        meta += f" · {s.mc_draws:,} Monte Carlo draws · seed {seed}"
    meta += f" · solver gate {DEFAULT_GATE:g}"
    if case.efficiency > 0:
        meta += f" · {case.efficiency:.1%} cost saving on the merging products"
    _header(console, case, meta)
    _answer(console, an, s)
    _market_table(console, an)
    console.print()
    screens_table(
        console, an.simulation.screens, an.simulation.concentration, _screens_remark(case)
    )
    console.print()
    _effects_table(console, an, s)
    console.print()
    _footer(console, an, s)


def render_quick(console: Console, q: QuickCase, an: Analysis, s: Summary | None = None) -> None:
    """Screens and price effects of a one-line case, then every assumption behind them."""
    s = s or summarize(an)
    _header(console, q.case, f"{q.case.market.shares.basis.value} shares, one margin")
    _answer(console, an, s)
    screens_table(
        console, an.simulation.screens, an.simulation.concentration, _screens_remark(q.case)
    )
    console.print()
    _effects_table(console, an, s, notes=False)
    console.print()
    _title(console, "Assumptions behind these numbers")
    _pairs(console, q.assumptions)
    console.print()
    _title(console, "Needs one more assumption")
    _pairs(console, q.needs_assumption)


def _pairs(console: Console, pairs: Sequence[tuple[str, str]]) -> None:
    table = Table(box=None, show_header=False, pad_edge=False, padding=(0, 2, 0, 0))
    table.add_column(no_wrap=True)
    table.add_column(style="dim", overflow="fold")
    for key, value in pairs:
        table.add_row(key, Text(value))
    console.print(table)


# --------------------------------------------------------------------------- sensitivity


def nice_ticks(lo: float, hi: float, most: int = 8) -> list[float]:
    """Round axis ticks that cover ``lo`` to ``hi``, zero included."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = max(hi - lo, 1e-6)
    steps = [m * 10.0**e for e in range(-5, 3) for m in (1, 2, 2.5, 5)]
    step = next((t for t in steps if span / t <= most), steps[-1])
    first = int(-(-lo // step)) if lo >= 0 else -int(-(lo // step))
    last = int(-(-(hi - 1e-9 * span) // step))
    return [k * step for k in range(min(first, 0), max(last, 1) + 1)]


class _Axis:
    def __init__(self, ticks: Sequence[float], width: int) -> None:
        self.ticks, self.width = ticks, width

    def cell(self, v: float) -> int:
        lo, hi = self.ticks[0], self.ticks[-1]
        return round((v - lo) / (hi - lo) * (self.width - 1))

    def bar(
        self, lo: float, hi: float, base: float | None, cut: Sequence[float], style: str
    ) -> Text:
        chars = [" "] * self.width
        styles = [""] * self.width
        for t in self.ticks:
            chars[self.cell(t)], styles[self.cell(t)] = "┊", "dim"
        for k in range(self.cell(lo), self.cell(hi) + 1):
            chars[k], styles[k] = "━", style
        for v in cut:
            chars[self.cell(v)], styles[self.cell(v)] = _CUT, style
        if base is not None:
            chars[self.cell(base)], styles[self.cell(base)] = "●", style
        out = Text()
        for c, s in zip(chars, styles, strict=True):
            out.append(c, style=s)
        return out

    def labels(self) -> Text:
        line = [" "] * (self.width + 6)
        end = -2
        for t in self.ticks:
            word = f"{100 * t:g}%"
            start = max(0, self.cell(t) - (len(word) - 1) // 2)
            if start <= end + 1:
                continue
            line[start : start + len(word)] = word
            end = start + len(word)
        return Text("".join(line).rstrip(), style="dim")


def input_value(row: SensitivityRow, value: float) -> str:
    """An input value as text: a percentage for shares and margins, a number otherwise."""
    return f"{100 * value:.0f}%" if row.is_share else f"{value:.2f}"


def _end_text(end: SensitivityEnd) -> str:
    if end.ok:
        return pct(end.average_change)
    return f"{_CUT} {pct(end.limit_change)}" if end.limit_change is not None else f"{_CUT} none"


def end_notes(r: SensitivityReport) -> list[str]:
    """One sentence for every end of a range that cannot be calibrated or solved."""
    out = []
    for row in r.rows:
        for end in (row.low, row.high):
            if end.ok:
                continue
            what = f"{row.label} at {input_value(row, end.value)}, {row.form}: "
            last = (
                f" The bar stops at {_limit_value(row, end)}, the last value that works."
                if end.limit_value is not None
                else ""
            )
            out.append(f"{what}{end.message}.{last}")
    return out


def _limit_value(row: SensitivityRow, end: SensitivityEnd) -> str:
    assert end.limit_value is not None
    return f"{100 * end.limit_value:.1f}%" if row.is_share else f"{end.limit_value:.2f}"


def headline(r: SensitivityReport) -> str:
    """The input with the largest swing and the spread across demand forms, in one sentence."""
    parts = []
    if r.rows:
        top = r.rows[0]
        lo, hi = top.effects
        parts.append(
            f"Largest driver: {in_sentence(top.label)} under {in_sentence(top.form)}, "
            f"{pct(lo)} to {pct(hi)}"
        )
    if r.form_range is not None and len(r.base) > 1:
        (lo_form, lo_v), (hi_form, hi_v) = r.form_range
        parts.append(f"choice of demand form: {pct(lo_v)} ({lo_form}) to {pct(hi_v)} ({hi_form})")
    return "; ".join(parts) + "." if parts else "No input of this case has a stated range."


def _tornado(console: Console, r: SensitivityReport) -> None:
    lows = [x.effects[0] for x in r.rows] + list(r.base.values())
    highs = [x.effects[1] for x in r.rows] + list(r.base.values())
    entries: list[tuple[str, str, str, float, float, float | None, list[float], str, str]] = []
    for x in r.rows:
        cut = [e.limit_change for e in (x.low, x.high) if not e.ok and e.limit_change is not None]
        lo, hi = x.effects
        entries.append(
            (
                x.label,
                f"{input_value(x, x.low.value)} to {input_value(x, x.high.value)}",
                x.form,
                lo,
                hi,
                x.base_change,
                cut,
                _end_text(x.low),
                _end_text(x.high),
            )
        )
    if r.form_range is not None and len(r.base) > 1:
        (_, lo_v), (_, hi_v) = r.form_range
        entries.append(
            (
                "Choice of demand form",
                f"{len(r.base)} forms",
                "",
                lo_v,
                hi_v,
                None,
                [],
                pct(lo_v),
                pct(hi_v),
            )
        )
    entries.sort(key=lambda e: e[3] - e[4])
    if console.width >= _WIDE:
        used = sum(max(len(str(e[k])) for e in entries) for k in (0, 1, 2)) + 9 + 9 + 5 * 3
        width = min(max(console.width - used, 24), 60)
        axis = _Axis(nice_ticks(min(lows), max(highs), width // 8), width)
        table = _table()
        table.add_column("Assumption", overflow="fold")
        table.add_column("Range", overflow="fold")
        table.add_column("Demand form", no_wrap=True)
        table.add_column("Average price change", no_wrap=True)
        table.add_column("Low end", justify="right", no_wrap=True)
        table.add_column("High end", justify="right", no_wrap=True)
        for k, (label, rng, form, lo, hi, base, cut, low, high) in enumerate(entries):
            table.add_row(
                Text(label), rng, form, axis.bar(lo, hi, base, cut, _bar_style(k)), low, high
            )
        table.add_row("", "", "", axis.labels(), "", "")
        console.print(table)
        return
    width = max(min(console.width - 24, 60), 20)
    axis = _Axis(nice_ticks(min(lows), max(highs), width // 8), width)
    for k, (label, rng, form, lo, hi, base, cut, low, high) in enumerate(entries):
        console.print(Text.assemble((label, "bold"), (f"  {rng}{form and ', ' + form}", "dim")))
        bar = axis.bar(lo, hi, base, cut, _bar_style(k))
        console.print(Text.assemble(bar, f"  {low} to {high}"))
    console.print(axis.labels())


def _bar_style(rank: int) -> str:
    return "red" if rank == 0 else ""


def render_sensitivity(console: Console, case: Case, r: SensitivityReport) -> None:
    """Tornado of the average price effect and the break-even cost savings."""
    names = join_names([case.market.labels[i] for i in r.parties])
    meta = f"average price change of {names}; one input moved at a time, the others at base values"
    if r.efficiency > 0:
        meta += f"; after the {r.efficiency:.1%} cost saving in the case file"
    _header(console, case, meta)
    for kind, message in r.failed.items():
        console.print(Text.assemble((f"{MODEL_LABELS[kind]}: ", "red"), (message, "dim")))
    if not r.base:
        return
    _title(console, "Which assumption drives the answer")
    console.print(Text(headline(r)))
    console.print()
    _tornado(console, r)
    console.print()
    legend = "● base case, all inputs at their stated values"
    if any(not e.ok for x in r.rows for e in (x.low, x.high)):
        legend += f"; {_CUT} the end of the range cannot be calibrated"
    console.print(Text(legend, style="dim"))
    for note in end_notes(r):
        console.print(Text(f"{_CUT} {note}", style="dim"))
    if any(x.input == "diversion" for x in r.rows):
        console.print(
            Text(
                "Diversion has a distribution, not a range: its ends are the 5th and 95th "
                "percentile.",
                style="dim",
            )
        )
    if r.not_varied:
        console.print(Text("Not varied: " + "; ".join(r.not_varied) + ".", style="dim"))
    console.print()
    _breakeven_table(console, case, r)


def _breakeven_table(console: Console, case: Case, r: SensitivityReport) -> None:
    absolute = case.market.revenue is not None
    sales = case.market.inside_revenue

    def value(x: float | None) -> str:
        return amount(x, sales, absolute, case.currency, case.revenue_unit)

    names = [case.market.labels[i] for i in r.parties]
    _title(
        console,
        "Break-even efficiency",
        "marginal-cost saving that offsets the price increase, % of marginal cost",
    )

    def build(with_amounts: bool, with_prices: bool) -> Table:
        table = _table()
        table.add_column("Demand form", no_wrap=True)
        for header in ("No saving", "Break-even", "Amount", "CMCR", "Amount"):
            if with_amounts or header != "Amount":
                table.add_column(header, justify="right", no_wrap=True)
        if with_prices:
            table.add_column("Prices at break-even", overflow="fold")
        for b in r.breakeven:
            if b.status == "calibration_failed":
                continue
            row = [
                b.form,
                pct(b.average_change_without),
                pct(b.saving, signed=False) if b.ok else status_words(b.status),
                *([value(b.saving_amount)] if with_amounts else []),
                pct(b.cmcr_average, signed=False),
                *([value(b.cmcr_amount)] if with_amounts else []),
            ]
            if with_prices:
                row.append(
                    ""
                    if b.price_change is None
                    else ", ".join(
                        f"{n} {pct(float(c) + 0.0, 2)}"
                        for n, c in zip(names, b.price_change, strict=True)
                    )
                )
            table.add_row(*[Text(x) for x in row])
        return table

    for layout in ((True, True), (True, False), (False, False)):
        table = build(*layout)
        if _natural_width(console, table) <= console.width:
            break
    console.print(table)
    left_out = [
        name
        for name, shown in zip(("Prices at break-even", "Amounts"), reversed(layout), strict=True)
        if not shown
    ]
    if left_out:
        console.print(Text(f"{join_names(left_out)}: {_WIDER}", style="dim"))
    for b in r.breakeven:
        if b.message and b.status != "calibration_failed":
            console.print(Text(f"{b.form}: {sentence(b.message)}", style="dim"))
    console.print(
        Text(
            "Break-even: one saving for all merging products that leaves their average price "
            "unchanged, rivals' reactions included; single prices may still move. CMCR (average "
            "shown): a separate saving per product that leaves every price unchanged.",
            style="dim",
        )
    )
    if case.disclaimer:
        console.print(Text(case.disclaimer, style="dim"))


# ------------------------------------------------------------------------------ remedies


def render_remedies(console: Console, case: Case, r: RemedyReport) -> None:
    """Ranking of single-product divestitures, best first."""
    _header(
        console,
        case,
        "each option moves one product of the merging firms to an independent owner",
    )
    kinds = [k for k, o in r.baseline.items() if o.ok]
    failed = {k: o for k, o in r.baseline.items() if not o.ok}
    _title(
        console,
        "Divestitures, least remaining harm first",
        "consumer harm left, % of the harm without a remedy",
    )

    def span(values: Sequence[float | None]) -> str:
        found = [v for v in values if v is not None]
        if not found:
            return "-"
        lo, hi = pct(min(found)), pct(max(found))
        return lo if lo == hi else f"{lo} to {hi}"

    def share(x: float | None) -> str:
        return "-" if x is None else f"{100 * x + 0.0:.0f}%"

    has_harm = any(v is not None for o in r.options for v in o.remaining.values())

    def build(with_owner: bool, shown: Sequence[str]) -> Table:
        table = _table()
        table.add_column("Divested product", overflow="fold")
        if with_owner:
            table.add_column("Owner", overflow="fold")
        for k in shown:
            table.add_column(MODEL_LABELS[k], justify="right", overflow="fold")
        table.add_column("Mean", justify="right", no_wrap=True)
        table.add_column("Price change", justify="right", no_wrap=True)
        table.add_column("HHI change", justify="right", overflow="fold")
        full = "100%" if has_harm else "-"
        table.add_row(
            Text("none", style="dim"),
            *([""] if with_owner else []),
            *[full] * (len(shown) + 1),
            span([r.average_change[k] for k in kinds]),
            f"+{points(r.concentration.delta_hhi)}",
        )
        for rank, o in enumerate(r.options):
            name = o.label + (" (undoes the merger)" if o.undoes_merger else "")
            table.add_row(
                Text(name, style="bold" if rank == 0 else ""),
                *([Text(o.owner)] if with_owner else []),
                *[share(o.remaining[k]) for k in shown],
                Text(share(o.mean_remaining), style="bold"),
                span([o.average_change[k] for k in kinds]),
                f"{o.concentration.delta_hhi:+,.0f}",
            )
        return table

    left_out = ""
    for with_owner, shown, missing in (
        (True, kinds, ""),
        (False, kinds, "Owners"),
        (False, [], "Owners and the harm left under each demand form"),
    ):
        table, left_out = build(with_owner, shown), missing
        if _natural_width(console, table) <= console.width:
            break
    console.print(table)
    if left_out:
        console.print(Text(f"{left_out}: {_WIDER}", style="dim"))
    console.print(
        Text(
            "Mean: average over the demand forms, the ranking criterion. Price change: average of "
            "all products of the merging firms, range over the demand forms.",
            style="dim",
        )
    )
    for k, out in failed.items():
        console.print(Text.assemble((f"{MODEL_LABELS[k]}: ", "red"), (out.message or "", "dim")))
    best = {k: r.best(k) for k in kinds}
    named = {k: o.label for k, o in best.items() if o is not None}
    if len(set(named.values())) > 1:
        groups: dict[str, list[str]] = {}
        for k, label in named.items():
            groups.setdefault(label, []).append(MODEL_LABELS[k])
        console.print(
            Text(
                "The demand forms disagree on the best option: "
                + "; ".join(f"{label} under {join_names(f)}" for label, f in groups.items())
                + "."
            )
        )
    elif named:
        console.print(Text(f"Best option under every demand form: {next(iter(named.values()))}."))
    console.print(
        Text(
            "One product at a time, sold to an independent owner at its existing marginal cost; "
            "packages of several products are not searched.",
            style="dim",
        )
    )
    if case.disclaimer:
        console.print(Text(case.disclaimer, style="dim"))


# -------------------------------------------------------------------------- start screen


def render_start(console: Console) -> None:
    """What the tool does and commands that work without any file."""
    console.print(
        Text.assemble(
            (f"mergerlab {__version__}", "bold"),
            "  what a merger does to prices, from shares, prices and one margin",
        )
    )
    console.print()
    first = [
        ("mergerlab demo", "a worked case: Heinz / Beech-Nut, 2001"),
        ("mergerlab quick --shares 30 25 25 20 --merge 1 2 --margin 40", "your numbers, one line"),
        ("mergerlab screen --shares 30 25 25 20 --merge 1 2", "guideline screens only"),
    ]
    then = [
        ("mergerlab init my_case.toml", "write a commented case file to edit"),
        ("mergerlab simulate my_case.toml --report memo.html", "price effects, with a memo"),
        ("mergerlab sensitivity my_case.toml", "which assumption drives the answer"),
    ]
    brands = [
        ("mergerlab init brands.toml --template multi-product", "firms with several brands each"),
        ("mergerlab remedies brands.toml", "which brand to divest"),
    ]
    groups = (("Start here", first), ("With a case file", then), ("Remedies", brands))
    listed = [pair for _, commands in groups for pair in commands]
    width = max(len(c) for c, _ in listed)
    for title, commands in groups:
        console.print(Text(title, style="bold"))
        for command, what in commands:
            if width + 4 + max(len(w) for _, w in listed) <= console.width:
                console.print(Text.assemble(f"  {command:<{width}}  ", (what, "dim")))
            else:
                console.print(Text.assemble(f"  {command}\n", (f"      {what}", "dim")))
        console.print()
    console.print(Text("mergerlab <command> --help explains a command.", style="dim"))
