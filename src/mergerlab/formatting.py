"""Number formatting shared by the terminal output and the HTML memo."""

from __future__ import annotations

from collections.abc import Sequence

_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "CHF": "CHF "}
_SUFFIX = {"million": "m", "billion": "bn", "thousand": "k", "": ""}


def pct(x: float | None, digits: int = 1, signed: bool = True) -> str:
    """Fraction as a percentage string; ``-`` for missing values."""
    if x is None:
        return "-"
    x = 100 * x if round(100 * x, digits) else 0.0  # no negative zero
    return f"{x:+.{digits}f}%" if signed and x else f"{x:.{digits}f}%"


def money(x: float | None, currency: str = "USD", unit: str = "", digits: int = 1) -> str:
    """Amount with currency symbol and unit suffix, for example ``$14.1m``."""
    if x is None:
        return "-"
    sym = _SYMBOLS.get(currency, f"{currency} ")
    suffix = _SUFFIX.get(unit, f" {unit}")
    sign = "-" if round(x, digits) < 0 else ""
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


def hhi_ends(lower: float, upper: float) -> tuple[str, str]:
    """Two HHI values with as many decimals as it takes to tell them apart."""
    digits = 0
    while digits < 9 and f"{lower:.{digits}f}" == f"{upper:.{digits}f}" and lower != upper:
        digits += 1
    return f"{lower:,.{digits}f}", f"{upper:,.{digits}f}"


def join_names(names: Sequence[str]) -> str:
    """``A``, ``A and B`` or ``A, B and C``."""
    return " and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]


def status_words(status: str) -> str:
    """A status such as ``solver_failed`` as words."""
    return status.replace("_", " ")


def sentence(text: str | None) -> str:
    """``text`` with a capital first letter and a full stop."""
    text = (text or "").rstrip(".")
    return f"{text[:1].upper()}{text[1:]}." if text else ""


def in_sentence(label: str) -> str:
    """A label inside a sentence: lower case unless it is an acronym such as PCAIDS."""
    return label if label.isupper() else label[:1].lower() + label[1:]
