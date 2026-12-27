"""The outside share that a market elasticity implies under logit and nested-logit demand.

If all sellers of the market raise their prices by the same percentage, the elasticity of its
unit sales under logit and nested logit is ``-alpha s0 p_bar``, with ``s0`` the share of the
outside good and ``p_bar`` the average price per unit sold in the market. The margins give
``alpha`` for every ``s0``, so a market elasticity ``-E`` fixes both. With one margin ``m_j`` and
plain logit the solution is closed form,

    alpha = [1 / (m_j p_j) - E S_f / p_bar] / (1 - S_f),   s0 = E / (alpha p_bar),

where ``S_f`` is the share of product j's firm within the market. It exists for
``E < p_bar / (m_j p_j)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._numeric import bracketed_root
from ..errors import CalibrationError, market_too_elastic
from ..market import Market
from ..units import ShareBasis
from .logit import _fit_inverse_scale
from .nested_logit import _nest_matrix


def implied_outside_share(
    market: Market, nests: Sequence[int] | None = None, sigma: float = 0.0
) -> float:
    """Outside share in units that reproduces ``market.market_elasticity``.

    The shares of ``market`` must describe the market without an outside good; other sellers
    count as part of it. With several margins ``alpha`` is the least-squares fit at every trial
    share, as in :func:`~mergerlab.demand.logit.calibrate_logit`.
    """
    if market.market_elasticity is None:
        raise ValueError("the market states no market_elasticity")
    p, omega, margins = market.prices, market.ownership.matrix, market.lerner
    v = market.as_basis(ShareBasis.QUANTITY).shares.values
    size, target = market.average_price, -market.market_elasticity
    if nests is None:
        within = np.zeros((v.size, v.size))
    else:
        g = _nest_matrix(nests)
        if g.shape[0] != v.size:
            raise ValueError("nests must have one entry per product")
        within = sigma / (1.0 - sigma) * (g @ g.T) * (v / (g @ (g.T @ v)))[None, :]
    eye = np.eye(v.size) / (1.0 - sigma)
    ones = np.ones(v.size)

    def elasticity(outside: float) -> float:
        """Market elasticity in absolute value, per unit of outside share."""
        system = eye - omega * (within + (1.0 - outside) * v[None, :])
        try:
            markups = np.asarray(np.linalg.solve(system, ones), dtype=np.float64)
        except np.linalg.LinAlgError as exc:
            raise CalibrationError("singular multi-product markup system") from exc
        return size / _fit_inverse_scale(markups / p, margins)[0]

    limit = elasticity(1.0)
    if not target < limit:
        raise CalibrationError(market_too_elastic(market.market_elasticity, limit))
    return bracketed_root(lambda s: s * elasticity(s) - target, 0.0, 1.0, -target, limit - target)
