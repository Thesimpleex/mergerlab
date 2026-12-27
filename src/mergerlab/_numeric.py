"""Small numerical helpers that do not need scipy."""

from __future__ import annotations

from collections.abc import Callable


def bracketed_root(
    f: Callable[[float], float],
    lo: float,
    hi: float,
    f_lo: float | None = None,
    f_hi: float | None = None,
    *,
    tol: float = 1e-15,
    max_iter: int = 200,
) -> float:
    """Root of ``f`` between ``lo`` and ``hi``, where it must change sign.

    Secant steps through the bracket ends alternate with bisection, so the bracket shrinks at
    least as fast as every third step halves it. ``tol`` is relative to the larger end.
    """
    a = f(lo) if f_lo is None else f_lo
    b = f(hi) if f_hi is None else f_hi
    if a == 0.0:
        return lo
    if b == 0.0:
        return hi
    if (a > 0) == (b > 0):
        raise ValueError("the function does not change sign on the bracket")
    for k in range(max_iter):
        x = 0.5 * (lo + hi)
        if k % 3:
            secant = hi - b * (hi - lo) / (b - a)
            x = secant if lo < secant < hi else x
        fx = f(x)
        if fx == 0.0:
            return x
        if (fx > 0) == (a > 0):
            lo, a = x, fx
        else:
            hi, b = x, fx
        if hi - lo <= tol * max(abs(lo), abs(hi)):
            break
    return 0.5 * (lo + hi)
