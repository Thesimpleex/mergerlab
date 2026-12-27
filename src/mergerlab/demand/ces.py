"""CES demand (revenue shares) with an outside good."""

from __future__ import annotations

import numpy as np

from ..errors import CalibrationError
from ..market import Market
from ..supply import recover_costs
from ..units import FloatArray, ShareBasis
from .base import Calibration, Demand


class CES(Demand):
    """CES demand with a numeraire outside good.

    Consumers with income ``Y`` spend revenue shares

        w_j = beta_j p_j^(1-sigma) / (1 + sum_k beta_k p_k^(1-sigma)),   q_j = Y w_j / p_j,

    and the remainder ``w_0 = 1 - sum_j w_j`` on the outside good, whose price is the
    numeraire. ``sigma > 1`` is the elasticity of substitution. The money-metric
    compensating variation of a move from ``p`` to ``p'`` is closed form,

        CV = Y [ (w_0(p') / w_0(p))^(1/(sigma-1)) - 1 ].
    """

    name = "CES"

    def __init__(
        self, beta: FloatArray, sigma: float, income: float, ref_prices: FloatArray
    ) -> None:
        if not sigma > 1:
            raise ValueError("the CES elasticity of substitution sigma must exceed 1")
        if not income > 0:
            raise ValueError("income must be positive")
        self.beta = np.asarray(beta, dtype=float)
        self.sigma = float(sigma)
        self.income = float(income)
        self.ref_prices = np.asarray(ref_prices, dtype=float)
        self._w0_ref = float(self.outside_share(self.ref_prices))

    @property
    def n_products(self) -> int:
        return self.beta.size

    def revenue_shares(self, p: FloatArray) -> FloatArray:
        t = self.beta * p ** (1.0 - self.sigma)
        return t / (1.0 + t.sum())

    def outside_share(self, p: FloatArray) -> float:
        return 1.0 / (1.0 + (self.beta * p ** (1.0 - self.sigma)).sum())

    def quantities(self, p: FloatArray) -> FloatArray:
        return self.income * self.revenue_shares(p) / p

    def jacobian(self, p: FloatArray) -> FloatArray:
        return self.quantities_and_jacobian(p)[1]

    def quantities_and_jacobian(self, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        w = self.revenue_shares(p)
        q = self.income * w / p
        eps = (self.sigma - 1.0) * w - self.sigma * np.eye(p.size)
        return q, q[:, None] * eps / p

    def consumer_surplus(self, p: FloatArray) -> float:
        """Money-metric welfare ``-Y (w_0(p)/w_0(p_ref))^(1/(sigma-1))``.

        Differences equal minus the compensating variation.
        """
        kappa = 1.0 / (self.sigma - 1.0)
        return float(-self.income * (self.outside_share(p) / self._w0_ref) ** kappa)


def _implied_margins(sigma: float, w: FloatArray, p: FloatArray, omega: FloatArray) -> FloatArray:
    """Lerner margins that the Bertrand conditions imply for CES revenue shares ``w``."""
    n = w.size
    w0 = 1.0 - w.sum()
    beta = w / (w0 * p ** (1.0 - sigma))
    model = CES(beta, sigma, 1.0, p)
    q = model.quantities(p)
    delta = omega * model.jacobian(p).T
    try:
        markup = -np.linalg.solve(delta, q)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    return markup / p


_LOG_SIGMA_BOUNDS = (-14.0, 10.0)


def _sigma_from_margins(
    margins: FloatArray, firm_shares: FloatArray, tol: float = 1e-15
) -> float | None:
    """Elasticity of substitution that fits Lerner margins under block ownership.

    A firm with revenue share ``W`` sets the common margin ``1 / (sigma (1 - W) + W)`` on all
    its products, so one margin gives ``sigma = (1 / m - W) / (1 - W)``. With several margins
    the least-squares ``sigma`` lies between the smallest and the largest of these values; the
    derivative of the sum of squares is non-positive at the first and non-negative at the
    second, which brackets the root found here by safeguarded secant and bisection steps.
    """
    single = (1.0 / margins - firm_shares) / (1.0 - firm_shares)
    lo, hi = float(np.min(single)), float(np.max(single))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo > 1.0):
        return None
    if hi - lo <= tol * hi:
        return 0.5 * (lo + hi)
    slope = 1.0 - firm_shares

    def gradient(sigma: float) -> float:
        fitted = 1.0 / (sigma * slope + firm_shares)
        return -float(np.sum((fitted - margins) * fitted**2 * slope))

    f_lo, f_hi = gradient(lo), gradient(hi)
    for k in range(200):
        x = 0.5 * (lo + hi)
        if k % 3 and f_hi != f_lo:
            secant = hi - f_hi * (hi - lo) / (f_hi - f_lo)
            x = secant if lo < secant < hi else x
        f = gradient(x)
        if f == 0.0:
            return x
        if f < 0:
            lo, f_lo = x, f
        else:
            hi, f_hi = x, f
        if hi - lo <= tol * hi:
            break
    return 0.5 * (lo + hi)


def _sigma_by_least_squares(
    market: Market, w: FloatArray, m_obs: FloatArray, known: np.ndarray
) -> float:
    """``sigma`` for fractional ownership, where margins have no closed form."""
    from scipy import optimize

    p, omega = market.prices, market.ownership.matrix

    def resid(t: FloatArray) -> FloatArray:
        m = _implied_margins(1.0 + float(np.exp(t[0])), w, p, omega)
        r = (m - m_obs)[known]
        return np.where(np.isfinite(r), r, 1e3)

    lo, hi = _LOG_SIGMA_BOUNDS
    sol = optimize.least_squares(
        resid, np.array([0.0]), bounds=([lo], [hi]), xtol=1e-15, ftol=1e-15, gtol=1e-15
    )
    return 1.0 + float(np.exp(sol.x[0]))


def calibrate_ces(market: Market) -> Calibration:
    """CES with known outside share; ``sigma`` from the margins.

    Needs revenue shares of a market with an outside good and at least one Lerner
    margin. The Bertrand conditions make every margin a decreasing function of
    ``sigma`` (for a firm with revenue share ``W``, ``m = 1 / (sigma - (sigma - 1) W)``); with
    several margins ``sigma`` is the least-squares fit on Lerner margins.
    """
    market.shares.require(ShareBasis.REVENUE, True, "CES")
    w = market.shares.values
    w0 = float(market.shares.outside)  # type: ignore[arg-type]
    p = market.prices
    omega = market.ownership.matrix
    m_obs = market.lerner
    known = np.isfinite(m_obs)
    if not known.any():
        raise CalibrationError("at least one margin is required to calibrate sigma")
    if market.ownership.is_partition:
        fit = _sigma_from_margins(m_obs[known], (omega @ w)[known])
        sigma = float("nan") if fit is None else fit
    else:
        sigma = _sigma_by_least_squares(market, w, m_obs, known)
    lo, hi = _LOG_SIGMA_BOUNDS
    if not lo + 0.1 < (np.log(sigma - 1.0) if sigma > 1.0 else -np.inf) < hi - 0.1:
        raise CalibrationError(
            f"margins imply an elasticity of substitution at the search boundary ({sigma:.4g}); "
            "they are not compatible with CES demand and these shares"
        )
    beta = w / (w0 * p ** (1.0 - sigma))
    income = market.inside_revenue / (1.0 - w0)
    demand = CES(beta, sigma, income, p)
    costs = recover_costs(demand, p, omega)
    fitted = (p - costs) / p
    resid_full = np.full(m_obs.shape, np.nan)
    resid_full[known] = (fitted - m_obs)[known]
    return Calibration(
        demand, market, costs, fitted, resid_full, {"sigma": sigma, "outside_share": w0}
    )
