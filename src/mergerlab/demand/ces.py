"""CES demand in revenue shares: with an outside good, or with a given market elasticity."""

from __future__ import annotations

import numpy as np

from .._numeric import bracketed_root
from ..errors import CalibrationError, market_too_elastic
from ..market import Market
from ..supply import recover_costs
from ..units import FloatArray, ShareBasis
from .base import Calibration, Demand, price_index_harm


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


class TwoLevelCES(Demand):
    """CES demand within a market whose total demand has a constant price elasticity.

    With ``r_j = p_j / p_ref_j``, revenue shares ``w_ref`` of the market and its price index
    ``P = [w_other + sum_j w_ref_j r_j^(1-sigma)]^(1/(1-sigma))``,

        w_j = w_ref_j r_j^(1-sigma) / P^(1-sigma),   Y = Y_ref P^(1 + eps_m),   q_j = Y w_j / p_j.

    ``w_other = 1 - sum(w_ref)`` is the share of sellers that are not listed and whose prices
    stay fixed. ``sigma`` is the elasticity of substitution between the products of the market
    and ``eps_m < 0`` the elasticity of the market; ``eps_m = -1`` is a Cobb-Douglas upper level
    with constant spending. Elasticities are ``e_jk = (sigma + eps_m) w_k - sigma delta_jk``.
    """

    name = "CES"

    def __init__(
        self,
        w_ref: FloatArray,
        sigma: float,
        market_elasticity: float,
        expenditure: float,
        ref_prices: FloatArray,
    ) -> None:
        if not sigma > 1:
            raise ValueError("the CES elasticity of substitution sigma must exceed 1")
        if not market_elasticity < 0:
            raise ValueError("market_elasticity must be negative")
        if not expenditure > 0:
            raise ValueError("expenditure must be positive")
        self.w_ref = np.asarray(w_ref, dtype=float)
        self.sigma = float(sigma)
        self.market_elasticity = float(market_elasticity)
        self.expenditure = float(expenditure)
        self.ref_prices = np.asarray(ref_prices, dtype=float)
        self._w_other = max(1.0 - float(self.w_ref.sum()), 0.0)

    @property
    def n_products(self) -> int:
        return self.w_ref.size

    def _terms(self, p: FloatArray) -> tuple[FloatArray, float]:
        t = self.w_ref * (p / self.ref_prices) ** (1.0 - self.sigma)
        return t, self._w_other + t.sum()

    def revenue_shares(self, p: FloatArray) -> FloatArray:
        t, total = self._terms(p)
        return t / total

    def quantities(self, p: FloatArray) -> FloatArray:
        t, total = self._terms(p)
        spending = self.expenditure * total ** ((1.0 + self.market_elasticity) / (1.0 - self.sigma))
        return spending * t / total / p

    def jacobian(self, p: FloatArray) -> FloatArray:
        return self.quantities_and_jacobian(p)[1]

    def quantities_and_jacobian(self, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        q = self.quantities(p)
        w = self.revenue_shares(p)
        eps = (self.sigma + self.market_elasticity) * w - self.sigma * np.eye(p.size)
        return q, q[:, None] * eps / p

    def consumer_surplus(self, p: FloatArray) -> float:
        """``-Y_ref (P^(1 + eps_m) - 1) / (1 + eps_m)``, and ``-Y_ref ln P`` at ``eps_m = -1``.

        Differences equal minus the compensating variation if spending on the market does not
        depend on income.
        """
        log_index = float(np.log(self._terms(p)[1]) / (1.0 - self.sigma))
        return -self.expenditure * price_index_harm(log_index, 1.0 + self.market_elasticity)


def _implied_margins(
    sigma: float,
    w: FloatArray,
    p: FloatArray,
    omega: FloatArray,
    market_elasticity: float | None = None,
) -> FloatArray:
    """Lerner margins that the Bertrand conditions imply for CES revenue shares ``w``."""
    n = w.size
    model: Demand
    if market_elasticity is None:
        model = CES(w / ((1.0 - w.sum()) * p ** (1.0 - sigma)), sigma, 1.0, p)
    else:
        model = TwoLevelCES(w, sigma, market_elasticity, 1.0, p)
    q = model.quantities(p)
    delta = omega * model.jacobian(p).T
    try:
        markup = -np.linalg.solve(delta, q)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    return markup / p


_LOG_SIGMA_BOUNDS = (-14.0, 10.0)


def _sigma_from_margins(
    margins: FloatArray, firm_shares: FloatArray, outer: float = 1.0
) -> float | None:
    """Elasticity of substitution that fits Lerner margins under block ownership.

    A firm with revenue share ``W`` sets the common margin ``1 / (sigma (1 - W) + E W)`` on all
    its products, where ``E`` (``outer``) is the elasticity one level up: the market elasticity
    in absolute value, or one for the spending shares of a CES with an outside good. One margin
    gives ``sigma = (1 / m - E W) / (1 - W)``. With several margins the least-squares ``sigma``
    lies between the smallest and the largest of these values: the derivative of the sum of
    squares is non-positive at the first and non-negative at the second.
    """
    single = (1.0 / margins - outer * firm_shares) / (1.0 - firm_shares)
    lo, hi = float(np.min(single)), float(np.max(single))
    if not (np.isfinite(lo) and np.isfinite(hi) and lo > 1.0):
        return None
    if hi - lo <= 1e-15 * hi:
        return 0.5 * (lo + hi)
    slope = 1.0 - firm_shares

    def gradient(sigma: float) -> float:
        fitted = 1.0 / (sigma * slope + outer * firm_shares)
        return -float(np.sum((fitted - margins) * fitted**2 * slope))

    return bracketed_root(gradient, lo, hi)


def _sigma_by_least_squares(
    market: Market,
    w: FloatArray,
    m_obs: FloatArray,
    known: np.ndarray,
    market_elasticity: float | None = None,
) -> float:
    """``sigma`` for fractional ownership, where margins have no closed form."""
    from scipy import optimize

    p, omega = market.prices, market.ownership.matrix

    def resid(t: FloatArray) -> FloatArray:
        m = _implied_margins(1.0 + float(np.exp(t[0])), w, p, omega, market_elasticity)
        r = (m - m_obs)[known]
        return np.where(np.isfinite(r), r, 1e3)

    lo, hi = _LOG_SIGMA_BOUNDS
    sol = optimize.least_squares(
        resid, np.array([0.0]), bounds=([lo], [hi]), xtol=1e-15, ftol=1e-15, gtol=1e-15
    )
    return 1.0 + float(np.exp(sol.x[0]))


def _fit_sigma(
    market: Market, w: FloatArray, m_obs: FloatArray, market_elasticity: float | None = None
) -> float:
    """``sigma`` from the known margins, refused where no CES demand can produce them."""
    known = np.isfinite(m_obs)
    if not known.any():
        raise CalibrationError("at least one margin is required to calibrate sigma")
    outer = 1.0 if market_elasticity is None else -market_elasticity
    if market.ownership.is_partition:
        fit = _sigma_from_margins(m_obs[known], (market.ownership.matrix @ w)[known], outer)
        sigma = float("nan") if fit is None else fit
    else:
        sigma = _sigma_by_least_squares(market, w, m_obs, known, market_elasticity)
    lo, hi = _LOG_SIGMA_BOUNDS
    if not lo + 0.1 < (np.log(sigma - 1.0) if sigma > 1.0 else -np.inf) < hi - 0.1:
        raise CalibrationError(
            f"margins imply an elasticity of substitution at the search boundary ({sigma:.4g}); "
            "they are not compatible with CES demand and these shares"
        )
    return sigma


def _calibration(
    demand: Demand, market: Market, m_obs: FloatArray, parameters: dict[str, float]
) -> Calibration:
    p = market.prices
    costs = recover_costs(demand, p, market.ownership.matrix)
    fitted = (p - costs) / p
    resid = np.where(np.isfinite(m_obs), fitted - m_obs, np.nan)
    return Calibration(demand, market, costs, fitted, resid, parameters)


def calibrate_two_level_ces(market: Market, market_elasticity: float) -> Calibration:
    """CES within the market, calibrated to a market elasticity instead of an outside share.

    ``sigma`` follows from the margins, ``m = 1 / (sigma (1 - W) + E W)`` for a firm with share
    ``W`` of the market and market elasticity ``-E``. Other sellers keep their share at fixed
    prices.
    """
    market.shares.require(ShareBasis.REVENUE, False, "CES with a market elasticity")
    w = market.shares.values
    m_obs = market.lerner
    known = np.isfinite(m_obs)
    if known.any() and np.any(-market_elasticity * m_obs[known] >= 1.0):
        raise CalibrationError(market_too_elastic(market_elasticity, 1.0 / np.nanmax(m_obs)))
    sigma = _fit_sigma(market, w, m_obs, market_elasticity)
    spending = market.inside_revenue / float(w.sum())
    demand = TwoLevelCES(w, sigma, market_elasticity, spending, market.prices)
    return _calibration(
        demand, market, m_obs, {"sigma": sigma, "market_elasticity": float(market_elasticity)}
    )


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
    m_obs = market.lerner
    sigma = _fit_sigma(market, w, m_obs)
    beta = w / (w0 * p ** (1.0 - sigma))
    income = market.inside_revenue / (1.0 - w0)
    demand = CES(beta, sigma, income, p)
    return _calibration(demand, market, m_obs, {"sigma": sigma, "outside_share": w0})
