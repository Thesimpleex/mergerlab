"""Observed pre-merger market data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .units import FloatArray, Margins, Ownership, ShareBasis, Shares, check_prices


@dataclass(frozen=True)
class Market:
    """Pre-merger prices, shares, margins and ownership of the products in a market.

    Parameters
    ----------
    prices
        Pre-merger prices (strictly positive, one currency unit per unit sold).
    shares
        Typed shares; see :class:`mergerlab.units.Shares`.
    margins
        Typed margins with ``nan`` for unknown entries.
    ownership
        Pre-merger ownership.
    labels
        Product names.
    revenue
        Optional total sales revenue of the inside products at pre-merger prices, in
        currency units. It fixes the absolute scale (units sold, dollar synergies,
        consumer surplus in currency). If omitted the sales of the inside products are
        normalised to one, so that every amount is a fraction of these sales.
    outside_price
        Price of the outside good. Needed only to translate shares that include an
        outside good between quantity and revenue bases (:meth:`as_basis`).
    others_price
        Price of sellers that belong to the market but are not listed; by default the
        average price per unit of the listed products. Used for the same translation.
    market_elasticity
        Price elasticity of demand for the whole market, a negative number. It takes the
        place of an outside share that is not known: the demand forms are then calibrated
        so that a uniform 1% price increase of all sellers in the market lowers its
        demand by this percentage.
    """

    prices: FloatArray
    shares: Shares
    margins: Margins
    ownership: Ownership
    labels: tuple[str, ...]
    revenue: float | None = None
    outside_price: float | None = None
    others_price: float | None = None
    market_elasticity: float | None = None

    def __post_init__(self) -> None:
        p = check_prices(self.prices)
        n = p.size
        if self.shares.values.size != n:
            raise ValueError("shares and prices must have the same length")
        if self.margins.values.size != n:
            raise ValueError("margins and prices must have the same length")
        if self.ownership.n_products != n:
            raise ValueError("ownership and prices must have the same length")
        if len(self.labels) != n:
            raise ValueError("labels and prices must have the same length")
        if self.revenue is not None and not self.revenue > 0:
            raise ValueError("revenue must be positive")
        if self.outside_price is not None and not self.outside_price > 0:
            raise ValueError("outside_price must be positive")
        if self.others_price is not None and not self.others_price > 0:
            raise ValueError("others_price must be positive")
        if self.market_elasticity is not None:
            if not self.market_elasticity < 0:
                raise ValueError("market_elasticity must be negative")
            if self.shares.has_outside:
                raise ValueError(
                    "give either an outside share or a market elasticity: with shares, prices "
                    "and a margin, each of the two determines the other"
                )
        object.__setattr__(self, "prices", p)
        object.__setattr__(self, "labels", tuple(self.labels))

    @classmethod
    def build(
        cls,
        prices: Sequence[float],
        shares: Shares,
        margins: Margins,
        owners: Sequence[str],
        labels: Sequence[str] | None = None,
        revenue: float | None = None,
        outside_price: float | None = None,
        others_price: float | None = None,
        market_elasticity: float | None = None,
    ) -> Market:
        n = len(prices)
        names = tuple(labels) if labels is not None else tuple(f"P{i + 1}" for i in range(n))
        return cls(
            np.asarray(prices, dtype=float),
            shares,
            margins,
            Ownership.from_owners(owners),
            names,
            revenue,
            outside_price,
            others_price,
            market_elasticity,
        )

    @property
    def n_products(self) -> int:
        return self.prices.size

    @property
    def lerner(self) -> FloatArray:
        """Lerner margins, ``nan`` where unknown."""
        return self.margins.as_lerner(self.prices)

    def quantity_shares_within(self) -> FloatArray:
        """Quantity shares of the inside products, summing to one."""
        v = self.shares.within_values()
        if self.shares.basis is ShareBasis.QUANTITY:
            return v
        v = v / self.prices
        return v / v.sum()

    def revenue_shares_within(self) -> FloatArray:
        """Revenue shares of the inside products, summing to one."""
        v = self.shares.within_values()
        if self.shares.basis is ShareBasis.REVENUE:
            return v
        v = v * self.prices
        return v / v.sum()

    def as_basis(self, basis: ShareBasis) -> Market:
        """The same market with shares expressed on ``basis``.

        Shares that include an outside good need ``outside_price`` for the conversion.
        """
        shares = (
            self.shares.to_quantity(self.prices, self.outside_price, self.others_price)
            if basis is ShareBasis.QUANTITY
            else self.shares.to_revenue(self.prices, self.outside_price, self.others_price)
        )
        return replace(self, shares=shares)

    def within(self) -> Market:
        """The same market without its outside good; other sellers stay in."""
        if not self.shares.has_outside:
            return self
        return replace(self, shares=self.shares.in_market())

    def with_one_alternative(self) -> Market:
        """The same market with other sellers and the outside good as one alternative.

        This is what demand systems with a fixed outside option see: neither price moves.
        """
        if self.shares.others is None:
            return self
        return replace(self, shares=self.shares.with_one_alternative(), market_elasticity=None)

    def with_outside_share(self, outside: float) -> Market:
        """The same market with another outside share; all other shares are rescaled."""
        shares = self.shares.in_market().with_outside(outside)
        return replace(self, shares=shares, market_elasticity=None)

    @property
    def average_price(self) -> float:
        """Average price per unit sold in the market, other sellers included."""
        s = self.within().as_basis(ShareBasis.QUANTITY).shares
        listed = float(s.values @ self.prices)
        if s.others is None:
            return listed
        price = listed / float(s.values.sum()) if self.others_price is None else self.others_price
        return listed + s.others * price

    def quantities(self) -> FloatArray:
        """Units sold of each inside product at pre-merger prices."""
        s = self.shares
        sales = 1.0 if self.revenue is None else self.revenue
        v = s.within_values()
        if s.basis is ShareBasis.QUANTITY:
            return sales / float(self.prices @ v) * v
        return sales * v / self.prices

    @property
    def inside_revenue(self) -> float:
        """Total sales value of the listed products at pre-merger prices."""
        return float(self.prices @ self.quantities())
