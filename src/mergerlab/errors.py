"""Exceptions raised by mergerlab."""

from __future__ import annotations

import difflib
from collections.abc import Iterable


def did_you_mean(name: str, options: Iterable[str]) -> str:
    """``"; did you mean 'x'?"`` for the closest option, or an empty string."""
    by_lower = {str(o).lower(): str(o) for o in options}
    close = difflib.get_close_matches(str(name).lower(), list(by_lower), n=1, cutoff=0.6)
    return f"; did you mean '{by_lower[close[0]]}'?" if close else ""


class CalibrationError(ValueError):
    """Inputs cannot be rationalised by the demand system (message carries diagnostics).

    ``implied_margins`` maps product indices to the Lerner margins outside (0, 1) that the
    calibrated demand would need, when that is the reason.
    """

    def __init__(self, message: str, implied_margins: dict[int, float] | None = None) -> None:
        super().__init__(message)
        self.implied_margins = implied_margins or {}


class EquilibriumNotFound(RuntimeError):
    """No price vector satisfied the first-order conditions within the residual gate."""

    def __init__(self, message: str, diagnostics: dict[str, object]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics
