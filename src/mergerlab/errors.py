"""Exceptions raised by mergerlab."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable


def did_you_mean(name: str, options: Iterable[str]) -> str:
    """``"; did you mean 'x'?"`` for the closest option, or an empty string."""
    by_lower = {str(o).lower(): str(o) for o in options}
    close = difflib.get_close_matches(str(name).lower(), list(by_lower), n=1, cutoff=0.6)
    return f"; did you mean '{by_lower[close[0]]}'?" if close else ""


def market_too_elastic(market_elasticity: float, limit: float) -> str:
    """Why a market elasticity contradicts a margin, with the largest value that would fit."""
    return (
        f"a market elasticity of {market_elasticity:.3g} does not fit the margin: customers of one "
        "firm react at least as strongly as the market as a whole, so with this margin the market "
        f"elasticity must be weaker than -{limit:.3g}"
    )


class CalibrationError(ValueError):
    """Inputs cannot be rationalised by the demand system (message carries diagnostics).

    ``implied_margins`` maps product indices to the Lerner margins outside (0, 1) that the
    calibrated demand would need, when that is the reason.
    """

    def __init__(self, message: str, implied_margins: dict[int, float] | None = None) -> None:
        super().__init__(message)
        self.implied_margins = implied_margins or {}


class InputError(ValueError):
    """A wrong argument of :func:`~mergerlab.quick.quick_case`.

    ``<shares>`` in the text stands for the argument ``shares``. It reads as the parameter name
    in Python and as the option ``--shares`` on the command line.
    """

    _ARGUMENT = re.compile(
        "<(shares|merge|margin|margin_of|names|prices|revenue|efficiency|outside_share"
        "|market_elasticity|share_basis)>"
    )

    def __init__(self, text: str) -> None:
        super().__init__(self._ARGUMENT.sub(r"\1", text))
        self._text = text

    def for_command_line(self) -> str:
        """The message with command line options in place of parameter names."""
        return self._ARGUMENT.sub(lambda m: "--" + m[1].replace("_", "-"), self._text)


class EquilibriumNotFound(RuntimeError):
    """No price vector satisfied the first-order conditions within the residual gate."""

    def __init__(self, message: str, diagnostics: dict[str, object]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics
