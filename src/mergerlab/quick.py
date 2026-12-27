"""From shares and one margin to a complete case, with every filled-in assumption stated.

Which demand forms are identified by shares and one Lerner margin:

* **PCAIDS** always: the margin of a single-product firm gives its own-price elasticity
  (``-1 / margin``). The market elasticity is not observed and is an assumption (default -1).
* **Logit** and **CES** if an outside good with a known share exists: the margin then fixes the
  price coefficient or the elasticity of substitution. Shares that sum to 100% say nothing about
  the outside good, and the share cannot be recovered from a single margin, so these forms are
  left out unless an outside share is stated explicitly.
* **Linear** needs a margin and diversion ratios for every product. It runs with two further
  assumptions, margins of the other firms taken from the logit fit and diversion proportional to
  shares, and therefore only where logit does.
* **Nested logit** is never identified: nests and the nesting parameter are not in the inputs.

The case is written as TOML text first and read back with the ordinary case loader, so the saved
file and the printed result cannot differ.
"""

from __future__ import annotations

import json
import textwrap
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass

from . import __version__
from .case import Case, parse_case

__all__ = ["QuickCase", "quick_case"]

ROUNDING = 0.5  # percentage points by which shares may miss 100 and still count as rounded


@dataclass(frozen=True)
class QuickCase:
    """A case built from one line of input."""

    case: Case
    toml: str
    assumptions: tuple[tuple[str, str], ...]
    not_identified: tuple[tuple[str, str], ...]


def _tidy(x: float) -> float:
    return float(f"{x:.12g}")


def _text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _check_percent(name: str, value: float, upper: float = 100.0) -> float:
    if not 0 < value < upper:
        raise ValueError(f"{name} is a percentage between 0 and {upper:g} (got {value:g})")
    return value


def quick_case(
    shares: Sequence[float],
    merge: Sequence[int],
    margin: float,
    *,
    names: Sequence[str] | None = None,
    prices: Sequence[float] | None = None,
    revenue: float | None = None,
    efficiency: float = 0.0,
    share_basis: str = "revenue",
    outside_share: float | None = None,
    margin_of: int | None = None,
    market_elasticity: float = -1.0,
    currency: str = "USD",
    revenue_unit: str = "",
    command: str = "",
) -> QuickCase:
    """Build a case from firm shares, the merging positions and one Lerner margin.

    ``shares``, ``margin``, ``efficiency`` and ``outside_share`` are percentages; ``merge`` and
    ``margin_of`` are 1-based positions in ``shares``. The margin belongs to the first merging
    firm unless ``margin_of`` says otherwise.
    """
    n = len(shares)
    labels = list(names) if names is not None else [f"Firm {i + 1}" for i in range(n)]
    if len(labels) != n:
        raise ValueError(f"--names lists {len(labels)} names for {n} shares")
    if not all(x.strip() and x.isprintable() for x in labels):
        raise ValueError("--names must be printable and not empty")
    if len(set(labels)) != n:
        raise ValueError("--names must be different from each other")
    if prices is not None and len(prices) != n:
        raise ValueError(f"--prices lists {len(prices)} prices for {n} shares")
    if prices is not None and any(not p > 0 for p in prices):
        raise ValueError("--prices must be positive")
    if revenue is not None and not revenue > 0:
        raise ValueError("--revenue must be positive")
    if 0 < margin < 1:
        raise ValueError(
            f"--margin is a percentage and {margin:g} looks like a fraction; "
            f"did you mean {100 * margin:g}?"
        )
    _check_percent("--margin", margin)
    if not 0 <= efficiency < 100:
        raise ValueError(f"--efficiency is a percentage between 0 and 100 (got {efficiency:g})")
    if not market_elasticity < 0:
        raise ValueError("--market-elasticity must be negative")
    anchor = merge[0] if margin_of is None else margin_of
    if not 1 <= anchor <= n:
        raise ValueError(f"--margin-of must lie between 1 and {n} (got {anchor})")
    parties = [labels[i - 1] for i in dict.fromkeys(merge)]
    anchor_name = labels[anchor - 1]

    total = sum(shares)
    observed_outside = total < 100 - ROUNDING
    notes: list[tuple[str, str]] = [
        ("Products", "each firm is treated as selling one product"),
        (
            "Margin",
            f"{margin:g}% is the Lerner margin, (price - marginal cost) / price, of {anchor_name}"
            + (", the first merging firm" if margin_of is None else "")
            + "; the other margins follow from the demand form",
        ),
    ]
    if observed_outside:
        if outside_share is not None and abs(outside_share - (100 - total)) > 1e-9:
            raise ValueError(
                f"--outside-share {outside_share:g} contradicts --shares, which leave "
                f"{100 - total:g}% to other sellers; drop --outside-share or make them sum to 100"
            )
        outside = 100.0 - total
        inside = [x / 100.0 for x in shares]
        notes.append(
            (
                "Outside good",
                f"the {outside:.4g}% not covered by --shares is what customers turn to instead; "
                "small sellers in the HHI screens, a single alternative in logit, CES and linear",
            )
        )
    else:
        if abs(total - 100) > 1e-9:
            notes.append(("Rounding", f"shares sum to {total:g}% and are rescaled to 100%"))
        outside = 0.0 if outside_share is None else _check_percent("--outside-share", outside_share)
        inside = [x / total * (1 - outside / 100.0) for x in shares]
        if outside:
            notes.append(
                (
                    "Outside good",
                    f"{outside:g}% assumed with --outside-share; the shares are rescaled to "
                    f"{100 - outside:g}% for the simulation, the HHI screens use them as given",
                )
            )
    has_outside = outside > 0
    values = [_tidy(x) for x in inside]
    outside_value = _tidy(1.0 - sum(values)) if has_outside else 0.0

    p = [1.0] * n if prices is None else [float(x) for x in prices]
    units = [v / x for v, x in zip(values, p, strict=True)] if share_basis == "revenue" else values
    mean_price = _tidy(sum(u * x for u, x in zip(units, p, strict=True)) / sum(units))
    equal_prices = max(p) == min(p)
    if prices is None:
        notes.append(
            ("Prices", "none given, so all are set to 1; revenue and quantity shares then coincide")
        )
    elif has_outside and not equal_prices:
        notes.append(
            (
                "Outside price",
                f"{mean_price:.4g}, the average price per unit sold, so that the outside share is "
                "the same in revenue and in units",
            )
        )
    models = ["logit", "ces", "linear", "pcaids"] if has_outside else ["pcaids"]
    if has_outside:
        notes.append(
            (
                "Linear",
                "margins of the other firms come from the logit fit, diversion is proportional to "
                "shares",
            )
        )
    notes.append(
        (
            "PCAIDS",
            "has no outside good; how far the whole market shrinks when prices rise is set by the "
            f"market elasticity, {market_elasticity:g} here (--market-elasticity). The own-price "
            f"elasticity of {anchor_name} is {-100 / margin:.3g}, minus one over its margin",
        )
    )

    missing: list[tuple[str, str]] = []
    if not has_outside:
        missing.append(
            (
                "Logit, CES, linear",
                "the shares sum to 100% and leave no outside good; state one with "
                "--outside-share, for example --outside-share 10",
            )
        )
    missing.append(
        (
            "Nested logit",
            "needs nests and a nesting parameter; add them to a case file written with --save",
        )
    )

    out = [
        f"# Merger case written by `mergerlab quick` (mergerlab {__version__}).",
        *([f"# {command}"] if command else []),
        "# Shares, prices and the margin are the inputs of that command. Lines marked (assumption)",
        "# were filled in; the ranges under [uncertainty] are generic starting values.",
        "",
        "[case]",
        f"name = {_text(' / '.join(parties))}",
        f"currency = {_text(currency)}",
    ]
    if revenue_unit:
        out.append(f"revenue_unit = {_text(revenue_unit)}")
    out += ["", "[market]", f"share_basis = {_text(share_basis)}"]
    if revenue is not None:
        out.append(f"revenue = {float(revenue)!r}  # sales of the listed firms")
    if has_outside:
        origin = "not covered by the shares" if observed_outside else "(assumption)"
        out.append(f"outside_share = {outside_value!r}  # {origin}")
        out.append(f"outside_price = {mean_price!r}  # (assumption) average price per unit sold")
    for i in range(n):
        out += ["", "[[products]]", f"name = {_text(labels[i])}"]
        out.append(f"price = {p[i]!r}" + ("  # (assumption)" if prices is None else ""))
        out.append(f"share = {values[i]!r}")
        if i == anchor - 1:
            out.append(f"margin = {_tidy(margin / 100.0)!r}  # Lerner margin")
    quoted = ", ".join(_text(x) for x in parties)
    out += ["", "[merger]", f"parties = [{quoted}]", f"efficiency = {_tidy(efficiency / 100.0)!r}"]
    out += ["", "[models]", f"include = [{', '.join(_text(m) for m in models)}]"]
    if has_outside:
        out += [
            "",
            "[models.linear]",
            'fill_margins = "logit"  # (assumption) other margins from the logit fit',
        ]
    out += [
        "",
        "[models.pcaids]",
        f"product = {_text(anchor_name)}  # own-price elasticity = -1 / margin",
        f"market_elasticity = {float(market_elasticity)!r}  # (assumption)",
        "",
        "[uncertainty]",
        "draws = 500",
        "seed = 1",
        "margin_halfwidth = 0.1",
        f"market_elasticity_range = [{_tidy(1.5 * market_elasticity)!r}, "
        f"{_tidy(0.5 * market_elasticity)!r}]",
    ]
    if has_outside:
        hi = min(2 * outside_value, 0.5 * (1 + outside_value))
        out.append(f"outside_share_range = [{_tidy(0.5 * outside_value)!r}, {_tidy(hi)!r}]")
        out.append("diversion_concentration = 30.0")
    if has_outside and not observed_outside:
        out += ["", "[screens]", 'outside = "exclude"  # HHI from the shares as given']
    out += ["", "[assumptions]", "notes = ["]
    out += [f"  {_text(f'{k}: {v}.')}," for k, v in notes]
    out += ["]", ""]
    toml = "\n".join(out)
    return QuickCase(parse_case(tomllib.loads(toml)), toml, tuple(notes), tuple(missing))


def wrap_command(argv: Sequence[str], width: int = 88) -> str:
    """The command line as comment lines for the header of a saved case."""
    import shlex

    return "\n#   ".join(textwrap.wrap(shlex.join(["mergerlab", *argv]), width))
