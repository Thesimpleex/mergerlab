"""Multi-product Bertrand-Nash supply side: first-order conditions and equilibrium.

With unit sales ``q(p)``, demand Jacobian ``J[j, k] = dq_j/dp_k``, marginal costs
``c`` and ownership matrix ``Omega``, firm profits ``sum_k (p_k - c_k) q_k`` give

    F(p) = q(p) + (Omega * J(p)') (p - c) = 0,

where ``*`` is the elementwise product. Pre-merger this identifies ``c`` from
observed prices; post-merger it is solved for ``p``.

Solutions are accepted only if the scaled residual ``max_j |F_j| / q_j`` is below a
gate (default 1e-10); otherwise :class:`EquilibriumNotFound` is raised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from .errors import CalibrationError, EquilibriumNotFound
from .units import FloatArray, Ownership

if TYPE_CHECKING:
    from .demand.base import Demand

__all__ = [
    "DEFAULT_GATE",
    "Equilibrium",
    "EquilibriumNotFound",
    "foc",
    "foc_jacobian",
    "markup_matrix",
    "recover_costs",
    "scaled_residual",
    "solve_bertrand",
]

DEFAULT_GATE = 1e-10
_COMPLEX_STEP = 1e-30
_ZETA_SWITCH = 1e-4  # relative price change at which the fixed point hands over to Newton
_CHORD_RATE = 1e-2  # residual reduction per step that justifies keeping an old Jacobian
_FAR = 10.0  # price ratio to the start above which a solution is checked for divergence


@dataclass(frozen=True)
class Equilibrium:
    """A Bertrand-Nash price vector that passed the solver gate."""

    prices: FloatArray
    quantities: FloatArray
    residual: float
    method: str
    iterations: int
    starts_tried: int
    attempts: list[dict[str, object]] = field(default_factory=list)


def _omega(ownership: Ownership | FloatArray) -> FloatArray:
    return ownership.matrix if isinstance(ownership, Ownership) else np.asarray(ownership)


def foc(demand: Demand, p: FloatArray, costs: FloatArray, omega: FloatArray) -> FloatArray:
    """First-order conditions ``q + (Omega * J') (p - c)`` (complex-safe)."""
    q, jac = demand.quantities_and_jacobian(p)
    return q + (omega * jac.T) @ (p - costs)


def scaled_residual(
    demand: Demand, p: FloatArray, costs: FloatArray, ownership: Ownership | FloatArray
) -> float:
    """``max_j |F_j(p)| / q_j``: first-order-condition residual in units of own sales."""
    omega = _omega(ownership)
    q = demand.quantities(p)
    f = foc(demand, p, costs, omega)
    return float(np.max(np.abs(f) / np.abs(q)))


def foc_jacobian(
    demand: Demand, p: FloatArray, costs: FloatArray, ownership: Ownership | FloatArray
) -> FloatArray:
    """``dF/dp`` to machine precision by complex-step differentiation."""
    omega = _omega(ownership)
    n = p.size
    jac = np.empty((n, n))
    pc = p.astype(complex)
    for k in range(n):
        step = np.zeros(n, dtype=complex)
        step[k] = 1j * _COMPLEX_STEP
        jac[:, k] = foc(demand, pc + step, costs, omega).imag / _COMPLEX_STEP
    return jac


def markup_matrix(demand: Demand, p: FloatArray, ownership: Ownership | FloatArray) -> FloatArray:
    """``Delta = Omega * J'`` so that the first-order condition reads ``q + Delta (p - c) = 0``."""
    return _omega(ownership) * demand.jacobian(p).T


def recover_costs(demand: Demand, p: FloatArray, ownership: Ownership | FloatArray) -> FloatArray:
    """Marginal costs that rationalise ``p`` as a Bertrand-Nash outcome of ``demand``.

    Raises :class:`CalibrationError` if the implied margins are not in (0, 1).
    """
    q, jac = demand.quantities_and_jacobian(p)
    delta = _omega(ownership) * jac.T
    try:
        markup = -np.linalg.solve(delta, q)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError(
            "the first-order conditions are singular at the observed prices"
        ) from exc
    costs = p - markup
    margins = markup / p
    if not np.all(np.isfinite(costs)):
        raise CalibrationError("implied marginal costs are not finite")
    if np.any(margins <= 0) or np.any(margins >= 1):
        bad = np.flatnonzero((margins <= 0) | (margins >= 1))
        raise CalibrationError(
            "the calibrated demand implies Lerner margins outside (0, 1) for products "
            f"{bad.tolist()} (margins {np.round(margins[bad], 4).tolist()}); "
            "the inputs are not consistent with profit-maximising Bertrand pricing",
            {int(i): float(margins[i]) for i in bad},
        )
    return costs


def _zeta_iterate(
    demand: Demand,
    p: FloatArray,
    costs: FloatArray,
    omega: FloatArray,
    max_iter: int,
    tol: float = 1e-13,
) -> tuple[FloatArray, int]:
    """Morrow-Skerlos (2011) markup fixed point.

    With ``J = Gamma - diag(lam)`` the first-order condition rearranges to
    ``p = c + [q + (Omega * Gamma') (p - c)] / lam``, iterated here until the largest
    relative price change is below ``tol``.
    """
    for it in range(1, max_iter + 1):
        lam, gamma = demand.zeta_terms(p)
        q = demand.quantities(p)
        p_new = costs + (q + (omega * gamma.T) @ (p - costs)) / lam
        if not np.all(np.isfinite(p_new)) or np.any(p_new <= 0):
            return p, it
        if np.max(np.abs(p_new - p) / p) < tol:
            return p_new, it
        p = p_new
    return p, max_iter


def _newton(
    demand: Demand,
    p: FloatArray,
    costs: FloatArray,
    omega: FloatArray,
    tol: float,
    max_iter: int = 80,
) -> tuple[FloatArray, float, int]:
    """Damped Newton iteration on ``F(p) = 0`` with an exact complex-step Jacobian.

    A Jacobian is reused for the next step as long as each step cuts the residual by a factor
    of ``1 / _CHORD_RATE``; otherwise it is evaluated afresh at the current prices.
    """

    def evaluate(x: FloatArray) -> tuple[FloatArray, float]:
        if not demand.is_valid(x):
            return x, np.inf
        q, jac = demand.quantities_and_jacobian(x)
        f = q + (omega * jac.T) @ (x - costs)
        return f, float(np.max(np.abs(f) / q))

    f, r = evaluate(p)
    iterations = 0
    jac: FloatArray | None = None
    while iterations < max_iter:
        if r < tol * 1e-3:
            break
        iterations += 1
        reused = jac is not None
        if jac is None:
            jac = foc_jacobian(demand, p, costs, omega)
        try:
            step = -np.linalg.solve(jac, f)
        except np.linalg.LinAlgError:
            break
        lam = 1.0
        improved = False
        for _ in range(1 if reused else 40):
            cand = p + lam * step
            f_new, r_new = evaluate(cand)
            if r_new < r:
                fast = r_new < _CHORD_RATE * r
                p, f, r, improved = cand, f_new, r_new, True
                if not fast:
                    jac = None
                break
            lam *= 0.5
        if not improved:
            if not reused:
                break
            jac = None
    return p, r, iterations


def _is_finite_solution(
    demand: Demand, p: FloatArray, costs: FloatArray, omega: FloatArray, start: FloatArray
) -> bool:
    """Whether ``p`` is an equilibrium rather than a point on a path to infinite prices.

    A monopolist of a market with unit-elastic demand earns the same revenue at every price and
    saves cost by selling less, so ``F_j / q_j`` tends to zero as prices grow. There the Newton
    step stays of the order of the prices themselves, while at a solution it is negligible.
    """
    if np.max(p / start) <= _FAR:
        return True
    step = np.linalg.solve(foc_jacobian(demand, p, costs, omega), foc(demand, p, costs, omega))
    return bool(np.max(np.abs(step) / p) < 1e-3)


def _profit_grows_without_bound(
    demand: Demand, costs: FloatArray, omega: FloatArray, start: FloatArray
) -> bool:
    """Whether some firm gains from raising all its prices together, however high they are.

    This is so for a firm that serves a whole market whose elasticity is -1 or weaker: its
    revenue does not fall, and it saves the cost of the units it no longer sells.
    """
    for row in np.unique(omega, axis=0):
        profits = []
        for factor in (1.0, 1e2, 1e4, 1e6):
            p = np.where(row > 0, factor * start, start)
            if not demand.is_valid(p):
                break
            profits.append(float(row @ ((p - costs) * demand.quantities(p))))
        if len(profits) == 4 and all(a < b for a, b in pairwise(profits)):
            return True
    return False


@np.errstate(divide="ignore", over="ignore", invalid="ignore")
def solve_bertrand(
    demand: Demand,
    costs: FloatArray,
    ownership: Ownership | FloatArray,
    start: FloatArray,
    *,
    tol: float = DEFAULT_GATE,
    extra_starts: list[FloatArray] | None = None,
    zeta_iterations: int = 500,
) -> Equilibrium:
    """Solve the Bertrand-Nash first-order conditions and enforce the residual gate.

    Strategy: for each start (the supplied one first, then perturbations of it) run
    the Morrow-Skerlos markup fixed point, when the demand system supports it, until
    prices settle to four digits; polish with damped Newton steps using an exact Jacobian;
    fall back to a hybrid Powell solver. A candidate is accepted only if
    ``max_j |F_j| / q_j < tol`` and the prices lie where the demand system is valid.
    Candidates far above the start must also be a fixed point of a Newton step: if prices can
    rise without bound, the residual tends to zero although no equilibrium exists.

    Raises
    ------
    EquilibriumNotFound
        If no start produced a solution below the gate. ``diagnostics`` lists the
        residual reached from each start and by which method; ``unbounded`` in it is true if
        prices rise without bound, and ``withdrawn`` lists the products that would have negative
        sales, if one of these is the reason.
    """
    omega = _omega(ownership)
    costs = np.asarray(costs, dtype=float)
    start = np.asarray(start, dtype=float)
    markup = np.maximum(start - costs, 1e-6 * start)
    starts = [
        start,
        costs + 1.5 * markup,
        1.1 * start,
        costs + 0.5 * markup,
        costs + 3.0 * markup,
    ]
    if extra_starts:
        starts.extend(np.asarray(s, dtype=float) for s in extra_starts)

    attempts: list[dict[str, object]] = []
    unbounded = False
    for idx, p0 in enumerate(starts):
        if not demand.is_valid(p0):
            attempts.append({"start": idx, "method": "skipped", "residual": None})
            continue
        p = p0
        total_iter = 0
        method = "newton"
        if demand.supports_zeta:
            p, n_zeta = _zeta_iterate(demand, p, costs, omega, zeta_iterations, _ZETA_SWITCH)
            total_iter += n_zeta
            method = "zeta+newton"
            if not demand.is_valid(p):
                p = p0
        p, r, n_newton = _newton(demand, p, costs, omega, tol)
        total_iter += n_newton
        attempts.append({"start": idx, "method": method, "residual": r})
        if r < tol:
            if _is_finite_solution(demand, p, costs, omega, p0):
                q = demand.quantities(p)
                return Equilibrium(p, q, r, method, total_iter, idx + 1, attempts)
            unbounded = True
            continue

        from scipy import optimize

        def fun(x: FloatArray) -> FloatArray:
            q = demand.quantities(x)
            return foc(demand, x, costs, omega) / q

        try:
            sol = optimize.root(fun, p0, method="hybr", tol=1e-14)
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            continue
        cand, _, _ = _newton(demand, np.asarray(sol.x, dtype=float), costs, omega, tol)
        r2 = (
            float(np.max(np.abs(foc(demand, cand, costs, omega)) / demand.quantities(cand)))
            if demand.is_valid(cand)
            else np.inf
        )
        attempts.append({"start": idx, "method": "hybr+newton", "residual": r2})
        if r2 < tol:
            if not _is_finite_solution(demand, cand, costs, omega, p0):
                unbounded = True
                continue
            return Equilibrium(
                cand, demand.quantities(cand), r2, "hybr+newton", total_iter, idx + 1, attempts
            )

    if unbounded or _profit_grows_without_bound(demand, costs, omega, start):
        raise EquilibriumNotFound(
            "prices rise without bound: no finite price vector satisfies the first-order "
            "conditions, because too few customers leave when the firm that serves the whole "
            "market raises prices",
            {"gate": tol, "unbounded": True, "attempts": attempts, "demand": demand.name},
        )
    withdrawn = demand.withdrawn_products(costs, omega)
    if withdrawn:
        names = ", ".join(f"product {i + 1}" for i in withdrawn)
        raise EquilibriumNotFound(
            f"corner solution: the first-order conditions of all products hold only with negative "
            f"sales of {names}",
            {"gate": tol, "withdrawn": withdrawn, "attempts": attempts, "demand": demand.name},
        )
    best = min((a["residual"] for a in attempts if isinstance(a["residual"], float)), default=None)
    reached = f"{best:.1e}" if best is not None and np.isfinite(best) else "none"
    raise EquilibriumNotFound(
        f"no price vector satisfied the first-order conditions below {tol:g} (best scaled "
        f"residual: {reached}); the result would not be a Bertrand-Nash equilibrium",
        {"gate": tol, "best_residual": best, "attempts": attempts, "demand": demand.name},
    )
