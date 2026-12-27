"""Number formatting shared by the terminal output and the HTML memo."""

from __future__ import annotations

from collections.abc import Sequence

_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "CHF": "CHF "}
_SUFFIX = {"million": "m", "billion": "bn", "thousand": "k", "": ""}


def pct(x: float | None, digits: int = 1, signed: bool = True) -> str:
    """Fraction as a percentage string; ``-`` for missing values."""
    if x is None:
        return "-"
    return f"{100 * x:+.{digits}f}%" if signed else f"{100 * x:.{digits}f}%"


def money(x: float | None, currency: str = "USD", unit: str = "", digits: int = 1) -> str:
    """Amount with currency symbol and unit suffix, for example ``$14.1m``."""
    if x is None:
        return "-"
    sym = _SYMBOLS.get(currency, f"{currency} ")
    suffix = _SUFFIX.get(unit, f" {unit}")
    sign = "-" if x < 0 else ""
    return f"{sign}{sym}{abs(x):,.{digits}f}{suffix}"


def amount(
    x: float | None, sales: float, absolute: bool, currency: str = "USD", unit: str = ""
) -> str:
    """Money if the case has an absolute scale, otherwise a percentage of ``sales``."""
    if x is None:
        return "-"
    return money(x, currency, unit) if absolute else pct(x / sales, signed=False)


def points(x: float) -> str:
    """HHI points with thousands separator."""
    return f"{x:,.0f}"


def join_names(names: Sequence[str]) -> str:
    """``A``, ``A and B`` or ``A, B and C``."""
    return " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]


def in_sentence(label: str) -> str:
    """A label inside a sentence: lower case unless it is an acronym such as PCAIDS."""
    return label if label.isupper() else label[:1].lower() + label[1:]
