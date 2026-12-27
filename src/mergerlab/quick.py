"""From shares and one margin to a complete case, with every filled-in assumption stated.

Shares and one Lerner margin say how customers split between the firms, but not how many of them
leave the market when all prices rise. One more number settles that, and it can be given in two
ways:

* The **market elasticity** (default -1). Every demand form is calibrated to it: logit and linear
  demand through the outside share it implies, CES and PCAIDS directly. The forms then share
  prices, shares, margin and market elasticity, and at equal prices the spread between them is
  the demand form.
* An **outside share**, stated explicitly. Logit, CES and linear demand are calibrated to it, and
  each implies its own market elasticity; PCAIDS keeps the market elasticity.

Linear demand also needs the margins of the other firms, taken from the logit fit. Nested logit
needs one more assumption, nests and a nesting parameter, and is left out.

Shares that sum to less than 100% leave the rest to other sellers. They belong to the market,
unlike the outside good, and their prices are held fixed.

The case is written as TOML text first and read back with the ordinary case loader, so the saved
file and the printed result cannot differ.
"""

from __future__ import annotations

import json
import math
import textwrap
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass

from . import __version__
from .case import Case, parse_case
from .errors import InputError, market_too_elastic

__all__ = ["QuickCase", "quick_case"]

ROUNDING = 0.5  # percentage points by which shares may miss 100 and still count as rounded


@dataclass(frozen=True)
class QuickCase:
    """A case built from one line of input."""

    case: Case
    toml: str
    assumptions: tuple[tuple[str, str], ...]
    needs_assumption: tuple[tuple[str, str], ...]


def _tidy(x: float) -> float:
    return float(f"{x:.12g}")


def _text(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _check_percent(name: str, value: float, upper: float = 100.0) -> float:
    if not 0 < value < upper:
        raise InputError(f"<{name}> is a percentage between 0 and {upper:g} (got {value:g})")
    return value


def check_shares(shares: Sequence[float], merge: Sequence[int], rounding: float = 0.0) -> None:
    """Refuse percent shares and 1-based merging positions that make no sense.

    ``rounding`` is the number of points by which the shares may exceed 100.
    """
    if len(shares) < 2:
        raise InputError("<shares> needs at least two firms")
    if any(not (x > 0 and math.isfinite(x)) for x in shares):
        raise InputError("<shares> must be positive numbers")
    total = sum(shares)
    if total < 10:
        hint = (
            f"; did you mean {' '.join(f'{100 * x:g}' for x in shares)}?"
            if all(x <= 1 for x in shares)
            else ""
        )
        raise InputError(
            f"<shares> are percentages but these sum to {total:g}, which looks like fractions "
            f"or a unit mix-up{hint}"
        )
    if total > 100 + rounding + 1e-9:
        raise InputError(f"<shares> are percentages and must sum to at most 100 (got {total:g})")
    bad = [i for i in merge if not 1 <= i <= len(shares)]
    if bad:
        raise InputError(
            f"<merge> positions are 1-based and must lie between 1 and {len(shares)} (got {bad[0]})"
        )
    if len(set(merge)) < 2:
        raise InputError("<merge> needs at least two different firms")


def _check_rest(
    n: int,
    labels: Sequence[str],
    prices: Sequence[float] | None,
    revenue: float | None,
    margin: float,
    margin_of: int | None,
    efficiency: float,
    market_elasticity: float,
    share_basis: str,
) -> None:
    if len(labels) != n:
        raise InputError(f"<names> lists {len(labels)} names for {n} shares")
    if not all(x.strip() and x.isprintable() for x in labels):
        raise InputError("<names> must be printable and not empty")
    if len(set(labels)) != n:
        raise InputError("<names> must be different from each other")
    if prices is not None and len(prices) != n:
        raise InputError(f"<prices> lists {len(prices)} prices for {n} shares")
    if prices is not None and any(not (p > 0 and math.isfinite(p)) for p in prices):
        raise InputError("<prices> must be positive")
    if revenue is not None and not (revenue > 0 and math.isfinite(revenue)):
        raise InputError("<revenue> must be positive")
    if 0 < margin < 1:
        raise InputError(
            f"<margin> is a percentage and {margin:g} looks like a fraction; "
            f"did you mean {100 * margin:g}?"
        )
    _check_percent("margin", margin)
    if not 0 <= efficiency < 100:
        raise InputError(f"<efficiency> is a percentage between 0 and 100 (got {efficiency:g})")
    if not (market_elasticity < 0 and math.isfinite(market_elasticity)):
        raise InputError(f"<market_elasticity> must be negative (got {market_elasticity:g})")
    if -market_elasticity >= 100.0 / margin:
        raise InputError(
            f"<market_elasticity>: {market_too_elastic(market_elasticity, 100.0 / margin)}"
        )
    if margin_of is not None and not 1 <= margin_of <= n:
        raise InputError(f"<margin_of> must lie between 1 and {n} (got {margin_of})")
    if share_basis not in ("revenue", "quantity"):
        raise InputError(f"<share_basis> must be 'revenue' or 'quantity' (got '{share_basis}')")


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
    firm unless ``margin_of`` says otherwise. Shares below 100% leave the rest to other sellers
    in the market. Every demand form is calibrated to ``market_elasticity`` unless
    ``outside_share``, the share of an outside good in all sales including its own, is given.

    Raises :class:`~mergerlab.errors.InputError` for input that makes no sense.
    """
    check_shares(shares, merge, ROUNDING)
    n = len(shares)
    labels = list(names) if names is not None else [f"Firm {i + 1}" for i in range(n)]
    _check_rest(
        n, labels, prices, revenue, margin, margin_of, efficiency, market_elasticity, share_basis
    )
    anchor = merge[0] if margin_of is None else margin_of
    parties = [labels[i - 1] for i in dict.fromkeys(merge)]
    anchor_name = labels[anchor - 1]

    total = sum(shares)
    listed_all = total >= 100 - ROUNDING
    outside = 0.0 if outside_share is None else _check_percent("outside_share", outside_share) / 100
    scale = (1.0 - outside) / (total if listed_all else 100.0)
    values = [_tidy(x * scale) for x in shares]
    outside = _tidy(outside)
    others = 0.0 if listed_all else _tidy(1.0 - sum(values) - outside)

    p = [1.0] * n if prices is None else [float(x) for x in prices]
    units = [v / x for v, x in zip(values, p, strict=True)] if share_basis == "revenue" else values
    mean_price = _tidy(sum(u * x for u, x in zip(units, p, strict=True)) / sum(units))
    same_price = max(p) == min(p)

    notes: list[tuple[str, str]] = [
        (
            "Competition",
            "each firm sells one product and sets its price on its own (Bertrand); the cost of one "
            "more unit does not depend on output",
        ),
        (
            "Margin",
            f"{margin:g}% is (price - cost of one more unit) / price of {anchor_name}"
            + (", the first merging firm" if margin_of is None else "")
            + f". Its own-price elasticity is therefore {-100 / margin:.3g}; the other margins "
            "follow from the demand form, for linear demand from the logit fit",
        ),
    ]
    if outside:
        notes += [
            (
                "Outside good",
                f"{100 * outside:.4g}% of all sales go to alternatives outside the market. Logit, "
                "CES and linear demand are calibrated to it and imply different market "
                "elasticities. It does not enter the HHI",
            ),
            ("Market elasticity", f"{market_elasticity:g} for PCAIDS, which has no outside good"),
        ]
    else:
        notes.append(
            (
                "Market elasticity",
                f"{market_elasticity:g}: if all sellers raise prices by 1%, the market sells "
                f"{-market_elasticity:g}% fewer units. Every demand form is calibrated to it. "
                "Logit and linear demand take their outside share from it, which does not enter "
                "the HHI",
            )
        )
    notes.append(
        (
            "Switching",
            "customers who leave a firm spread over the others in proportion to market shares; no "
            "firm is a closer rival than its share suggests"
            + (
                ""
                if same_price
                else ". Logit and linear demand apply this to units, CES and PCAIDS to sales. With "
                "different prices the CMCR therefore differs between the two pairs"
            ),
        )
    )
    if others:
        notes.append(
            (
                "Other sellers",
                f"{100 - total:.4g}% of the market is not covered by the shares. These sellers "
                "keep their prices"
                + ("" if same_price else ", assumed to be the average price per unit")
                + ", which understates the price effect: "
                + (
                    "they would move theirs in the same direction"
                    if efficiency
                    else "if they raised them as well, prices would rise further"
                )
                + ". Their sizes are unknown, so the HHI level is a lower bound; its change is not "
                "affected",
            )
        )
    if abs(total - 100) > 1e-9 and listed_all:
        notes.append(("Rounding", f"shares sum to {total:g}% and are rescaled to 100%"))
    if prices is None:
        notes.append(("Prices", "none given, so all are set to 1"))
    elif outside and not same_price:
        notes.append(("Outside price", f"{mean_price:.4g}, the average price per unit sold"))

    missing = (
        (
            "Nested logit",
            "nests, that is which products are close substitutes, and a nesting parameter; add "
            "both to a saved case file",
        ),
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
    if others:
        out.append(f"other_sellers = {others!r}  # sellers in the market that are not listed")
    if outside:
        out.append(f"outside_share = {outside!r}  # (assumption) not part of the market")
        out.append(f"outside_price = {mean_price!r}  # (assumption) average price per unit sold")
    else:
        out.append(
            f"market_elasticity = {float(market_elasticity)!r}  "
            "# (assumption) for every demand form"
        )
    for i in range(n):
        out += ["", "[[products]]", f"name = {_text(labels[i])}"]
        out.append(f"price = {p[i]!r}" + ("  # (assumption)" if prices is None else ""))
        out.append(f"share = {values[i]!r}")
        if i == anchor - 1:
            out.append(f"margin = {_tidy(margin / 100.0)!r}  # Lerner margin")
    quoted = ", ".join(_text(x) for x in parties)
    out += ["", "[merger]", f"parties = [{quoted}]", f"efficiency = {_tidy(efficiency / 100.0)!r}"]
    out += [
        "",
        "[models]",
        f"include = [{', '.join(_text(m) for m in ('logit', 'ces', 'linear', 'pcaids'))}]",
        "",
        "[models.linear]",
        'fill_margins = "logit"  # (assumption) other margins from the logit fit',
        "",
        "[models.pcaids]",
        f"product = {_text(anchor_name)}  # own-price elasticity = -1 / margin",
    ]
    if outside:
        out.append(f"market_elasticity = {float(market_elasticity)!r}  # (assumption)")
    # a range that reaches the elasticity of the firm itself could not be calibrated
    strong = min(-1.5 * market_elasticity, 0.5 * (100.0 / margin - market_elasticity))
    out += [
        "",
        "[uncertainty]",
        "draws = 500",
        "seed = 1",
        "margin_halfwidth = 0.1",
        f"market_elasticity_range = [{_tidy(-strong)!r}, {_tidy(0.5 * market_elasticity)!r}]",
    ]
    if outside:
        hi = min(2 * outside, 0.5 * (1 + outside))
        out.append(f"outside_share_range = [{_tidy(0.5 * outside)!r}, {_tidy(hi)!r}]")
    out.append("diversion_concentration = 30.0")
    if outside:
        out += ["", "[screens]", 'outside = "exclude"  # the outside good is no part of the market']
    out += ["", "[assumptions]", "notes = ["]
    out += [f"  {_text(f'{k}: {v}.')}," for k, v in notes]
    out += ["]", ""]
    toml = "\n".join(out)
    return QuickCase(parse_case(tomllib.loads(toml)), toml, tuple(notes), missing)


def wrap_command(argv: Sequence[str], width: int = 88) -> str:
    """The command line as comment lines for the header of a saved case."""
    import shlex

    return "\n#   ".join(textwrap.wrap(shlex.join(["mergerlab", *argv]), width))
