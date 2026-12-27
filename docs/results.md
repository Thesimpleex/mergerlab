# Results in detail

Every number on this page comes from [`results.json`](results.json), written by
`scripts/reproduce_all.py`. Derivations are in [`methodology.md`](methodology.md).

- [One deal, five demand curves](#one-deal-five-demand-curves)
- [Which assumption drives the answer](#which-assumption-drives-the-answer)
- [The convention trap](#the-convention-trap)
- [Why the solver gate exists](#why-the-solver-gate-exists)
- [Reduced reproduction of Miller, Remer, Ryan and Sheu (2017)](#reduced-reproduction-of-miller-remer-ryan-and-sheu-2017)
- [Concentration-based harm: Koh (2025)](#concentration-based-harm-koh-2025)
- [What is standard and what is new](#what-is-standard-and-what-is-new)
- [Validation in detail](#validation-in-detail)

## One deal, five demand curves

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/demand_forms-dark.png">
  <img alt="Two panels by demand form: average price increase of Heinz and Beech-Nut, and the marginal-cost saving that keeps prices flat, with Monte Carlo bands" src="figures/demand_forms-light.png" width="900">
</picture>

*Dot: point estimate. Bar: 5th to 95th percentile over the successful Monte Carlo draws of each form (of 1,000; nested logit: 716), line at the median. Left: revenue-weighted average price increase of Heinz and Beech-Nut. Right: compensating marginal cost reduction (CMCR).*

Heinz / Beech-Nut (FTC v. H.J. Heinz Co., D.C. Cir. 2001), using the public revenue shares 65.0 / 17.4 / 15.4% and annual sales of 865 million USD. The 865 million USD is treated as the sales of the three firms (the inside products); the 2.2% of other sellers come on top, so if 865 were the whole market, every dollar figure would scale by 0.978. Other sellers keep their prices and are the only alternative to the three brands. Only Heinz's Lerner margin (25%) is assumed, and every demand form is calibrated to the same prices, shares and margin.

The forms differ in more than curvature: they also imply different market elasticities, that is, reactions of total sales when all three brands become 1% dearer. The elasticity is -0.11 for logit and linear demand, -0.08 for nested logit and -1.08 for CES and PCAIDS. `mergerlab quick` instead calibrates every form to one market elasticity, so that at equal prices the spread is due to curvature alone. Illustrative research on public figures and stated assumptions, not legal or investment advice.

- The merger triggers the U.S. structural presumptions: HHI rises from 4,765 to 5,301 (+536), the merged share is 32.8%. The 2023 U.S. guidelines and the 2010 U.S. guidelines both give a presumption; under the 2026 EU guidelines the structure is none of those listed as indicative of no anticompetitive effects, and they set no presumption of harm.
- Average price increases of the merging firms: logit 5.0%, CES 5.1%, PCAIDS 4.0%, linear 3.9%, nested logit 15.2%. Over the Monte Carlo draws of all forms (equal weight per form) the median is 4.9% and the 5th to 95th percentile range 2.5% to 16.7%.
- Keeping prices flat requires marginal-cost savings of 5.7% (CES) to 23.8% (nested logit), or 12.4 to 52.1 million USD per year. Logit and linear demand give the same CMCR (8.0%, 17.4 million USD) because both use the same diversion ratios and margins; the CMCR depends on demand only through them.
- Consumer harm (compensating variation) ranges from 18.8 (PCAIDS) to 96.3 (nested logit) million USD per year.
- The nested-logit result is the outlier because it rests on an assumption the data cannot check: Heinz and Beech-Nut in one nest with nesting parameter 0.4, Gerber alone. It also implies a Gerber margin of 81%, against 59% for logit and 44% for CES, a sign that this nest structure is in tension with the 25% Heinz margin. 28.4% of its Monte Carlo draws cannot be calibrated because the implied Lerner margins leave the interval (0, 1); these draws are counted and excluded from the bands, so the bands are conditional on inputs that can be calibrated. The failures concentrate at high nesting parameters: the failure share rises from 0% to 10%, 34% and 65% across the four quarters of the prior range 0.1 to 0.7, and the mean nesting parameter is 0.34 among successful draws against 0.57 among failed ones. The successful draws still span 0.10 to 0.70, but the effective prior is tilted towards low values. Across all five forms 5.7% of the 5,000 draw-and-form combinations were not calibrated or failed the solver gate.

## Which assumption drives the answer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sensitivity-dark.png">
  <img alt="Tornado chart: average price effect at both ends of the range of each assumption, by demand form" src="figures/sensitivity-light.png" width="900">
</picture>

`mergerlab sensitivity` moves one input at a time to the two ends of its range in the case file, recalibrates every demand form that uses it and solves the post-merger equilibrium again.

- Within nested logit the nesting parameter is the largest driver: the average price increase runs from 6.8% at 0.10 to 23.7% at 0.55. Above 0.55 nested logit cannot be calibrated to a 25% Heinz margin, because Gerber's implied Lerner margin exceeds one; the stated range ends at 0.70.
- The choice of demand form moves the effect from 3.9% (linear) to 15.2% (nested logit) with every input at its base value. Without nested logit the range is 3.9% to 5.1%.
- The Heinz margin, 15% to 35%, moves the effect from 3.0% to 7.1% under logit and from 9.1% to 18.7% under nested logit, where 30.7% is the last margin that can be calibrated.
- The diversion between Heinz and Beech-Nut has a distribution rather than a range. Between its 5th and 95th percentile (9% to 32%) the effect under linear demand runs from 1.6% to 7.6%.
- The share of other sellers is taken as given and not varied.

One input moves at a time, so the bars do not show interactions; the Monte Carlo bands above draw all inputs jointly.

The same analysis in the terminal:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/sensitivity-dark.png">
  <img alt="Terminal output of mergerlab sensitivity: a tornado of the price effect by assumption and the break-even efficiency by demand form" src="screenshots/sensitivity-light.png" width="900">
</picture>

**Break-even efficiency.** The uniform marginal-cost saving at which the average price of Heinz and Beech-Nut does not rise is 8.0% under logit and linear, 23.8% under nested logit, 5.7% under CES and 5.7% under PCAIDS. To one decimal it equals the average CMCR, although the two answer different questions. The CMCR is one saving per product (logit: 7.6% for Heinz, 8.4% for Beech-Nut) that leaves every price unchanged. The break-even efficiency is one percentage for both that leaves only their average unchanged: under logit the Heinz price falls by 0.26% and the Beech-Nut price rises by 0.29%. The definitions are compared in [`methodology.md`](methodology.md#break-even-efficiency-and-cmcr).

## The convention trap

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/convention_trap-dark.png">
  <img alt="Compensating marginal cost reduction of products A and B with the correct quantity diversion and with the revenue diversion plugged into the quantity formula" src="figures/convention_trap-light.png" width="900">
</picture>

In the Epstein-Rubinfeld three-firm example (prices 2.9 / 3.4 / 2.2, revenue shares 20 / 30 / 50%, own elasticity -3, market elasticity -1; A and B merge) the AIDS-type diversion from A to B (R's `antitrust` reports it as a ratio of budget-share slopes) is 0.375. Plugging it into Werden's quantity formula gives a CMCR of 32.9% for A instead of the correct 16.7% (B: 21.2% instead of 12.7%). The typed API makes this impossible: `cmcr_from_diversion` raises "CMCR requires quantity diversion ratios but received revenue diversions; convert with Diversion.to_quantity(prices, own_elasticity) first (share diversions also need shares and market_elasticity)".

Away from a market elasticity of -1 the share-slope ratio is no longer the ratio of revenue changes, and converting it as one is wrong too. At a market elasticity of -1.5 the R-style diversion from A to B is still 0.375, but the quantity diversion is 0.160, not the 0.213 that the revenue-ratio conversion gives; the CMCR is 11.5% and 8.5% for A and B, against 16.4% and 12.6% via the wrong conversion. `Diversion.share(...).to_quantity(prices, own_elasticity, shares=..., market_elasticity=...)` converts exactly, and the result reproduces R's own CMCR to 1e-10 (the tests use R's output at market elasticities -0.7, -1.5 and -2.5).

As code:

```python
import numpy as np

from mergerlab import (
    Margins,
    Market,
    Shares,
    calibrate_pcaids,
    cmcr_from_diversion,
    diversion_from_demand,
)
from mergerlab.units import DiversionBasis

prices = np.array([2.9, 3.4, 2.2])
market = Market.build(
    prices, Shares.within([0.2, 0.3, 0.5], "revenue"), Margins.lerner([np.nan] * 3), ["A", "B", "C"]
)
cal = calibrate_pcaids(market, own_elasticity=-3.0, market_elasticity=-1.0)
post = market.ownership.merged(["A", "B"])
margins = Margins.lerner(cal.fitted_margins)

revenue_div = diversion_from_demand(cal.demand, prices, DiversionBasis.REVENUE)
print(revenue_div.matrix[0, 1])  # 0.375, what AIDS-type output reports
quantity_div = revenue_div.to_quantity(prices, np.diag(cal.demand.elasticities(prices)))
print(cmcr_from_diversion(prices, margins, quantity_div, market.ownership, post).relative[:2])
# [0.16666667 0.12698413]; passing revenue_div instead raises ValueError
```

## Why the solver gate exists

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="animations/solver_iteration-dark.gif">
  <img alt="Largest price increase per iteration: the textbook iteration cycles between 149% and 187% while the Morrow-Skerlos fixed point converges to the pyblp equilibrium of 43.5%" src="animations/solver_iteration-light.gif" width="900">
</picture>

On the pyblp nested-logit scenario with nesting parameter 0.6 the textbook iteration cycles between +148.9% and +187.1% and never satisfies the first-order conditions; the equilibrium is +43.5%, which pyblp and `mergerlab` both find. On 400 random nested-logit mergers (six single-product firms, firms 0 and 1 merge; price coefficient U(1, 3), nesting parameter U(0, 0.9), three nests drawn uniformly, mean utilities U(0.5, 2.5), costs U(0.4, 1.0)) the plain undamped iteration (10,000 iterations) fails the residual gate in 131 (33%); the gated solver finds an equilibrium in all 400. The figure is specific to the undamped baseline: a damped iteration (step 0.5, same iteration count) fails in 5 of the 400 (1.2%). The point of the gate is the check, not the claim that every fixed-point scheme fails.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/solver_gate-dark.png">
  <img alt="Largest price increase in five pyblp scenarios: the gated solver matches pyblp, the textbook iteration ends elsewhere in three" src="figures/solver_gate-light.png" width="900">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="screenshots/solver_gate-dark.png">
  <img alt="Terminal table comparing the textbook iteration with the gated solver on the pyblp scenarios and on 400 random nested-logit mergers" src="screenshots/solver_gate-light.png" width="720">
</picture>

## Reduced reproduction of Miller, Remer, Ryan and Sheu (2017)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/miller_reproduction-dark.png">
  <img alt="Median absolute prediction errors of pricing pressure, of a simulation under the wrong demand form and of the first-order approximation, here and in the paper" src="figures/miller_reproduction-light.png" width="900">
</picture>

4,500 simulated six-firm markets, firms 1 and 2 merge. Medians against the paper's Table 1: HHI 1,566 / 1,931 / change 326 (paper 1,562 / 1,931 / 317), upward pricing pressure 0.072 (0.07), logit price effect 0.064 (0.06), linear 0.048 (0.05). Median absolute error of pricing pressure against the simulated logit effect 0.64 percentage points (paper 0.6) and against linear demand 2.12 (paper 2.2). The first-order approximation with the merger pass-through matrix has a median error of 0.05 percentage points under logit demand and is exact under linear demand. That comparison uses the pass-through of the demand form that generated the truth, which pricing pressure (a shortcut that needs no curvature information) does not have, so it is not like for like. With a misspecified pass-through (linear pass-through when logit is the truth, and the reverse) the median error is 1.31 and 1.35 percentage points, the same order as the 1.4 the paper reports for a simulation under the wrong demand form. The paper does not state how shares are drawn; independent uniform draws for the six firms and the outside good, normalised, reproduce its order statistics and are used here (91 non-rationalisable markets were redrawn).

## Concentration-based harm: Koh (2025)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/koh_first_order-dark.png">
  <img alt="First-order consumer harm, exact harm with rivals' prices fixed and the full simulated harm for Heinz / Beech-Nut at four CES elasticities of substitution" src="figures/koh_first_order-light.png" width="900">
</picture>

`koh_decomposition` reproduces Table 1 of Koh (2025) to its printed precision, with two exceptions: consumer harm 37.68, 28.48, 22.87 and 19.10 million USD for sigma = 1.5, 2, 2.5 and 3 (rho1 = 0.373, 0.593, 0.738, 0.840; rho2 = 1.09, 1.04, 1.00, 0.98). The exceptions are rho1 at sigma = 2.5, printed as 0.73, while the formula gives 0.738, which rounds to 0.74, and V0 at sigma = 3, printed as 432.00, while Y/(sigma-1) = 432.50. The text of the paper also says 36.68 million where its table says 37.68.

The formula is a first-order statement about the merging products with the rivals' prices held fixed, so the like-for-like benchmark is the exact compensating variation of that same price change. `harm_comparison` computes it: the formula is within 6% of it (ratios 0.94, 0.98, 1.00 and 1.01), so curvature of CES demand explains only 2.4 million USD of the gap at sigma = 1.5 and less beyond. The full simulation (58.8, 50.9, 44.3 and 38.9 million USD) also lets Gerber re-price (+3.0% to +3.4%); that rival response accounts for 32% to 52% of the full harm, and the formula captures 49% to 64% of the full simulated harm. The margins in this comparison are implied by sigma under CES Bertrand pricing (Heinz 71% at sigma = 1.5 down to 38% at sigma = 3); they are not the 25% margin of the case file above.

## What is standard and what is new

Related tools: the reference toolkits are the R package `antitrust` and the Stata package `mergersim`. In Python, pyblp is estimation-first and offers no calibration from shares, prices and margins, no UPP, GUPPI or CMCR and no guideline logic. The package `mergeron` (PyPI) covers HHI and diversion thresholds, GUPPI, CMCR and an illustrative price rise, but is built for simulating enforcement rates on synthetic markets, not for screening a given deal.

Standard: every demand form, the Bertrand supply side, the Morrow-Skerlos iteration, HHI screens, GUPPI/UPP, CMCR, the first-order approach, critical loss, Koh's formula. `antitrust` and `mergersim` implement much of this; `mergerlab` is a Python implementation, not a new method. It is validated against `antitrust` and pyblp; no comparison with `mergersim` has been made.

What this repository adds is engineering and discipline, not economics: typed conventions for shares, margins and diversion that turn the common mix-ups into errors; a solver gate that raises instead of returning a non-equilibrium; failure accounting in the Monte Carlo bands; the comparison across demand forms with the synergy break-even in one deliverable; an implementation of Koh's log-price merger pass-through (his footnote 7); and tests against independent references.

## Validation in detail

Measured on the committed fixtures (`scripts/exp_oracles.py`):

- pyblp 1.2.0, five logit and nested-logit scenarios (pre- and post-merger prices): maximum relative deviation 2.2e-14.
- R `antitrust` 0.99.33 (R 4.6.0), Epstein-Rubinfeld example (price effects 13.76, 10.75 and 4.06%, CMCR 16.67% and 12.70%): deviation 7.2e-09 percentage points; Werden's CMCR grid (20 cells, 3.51% to 77.78%): 7.1e-14 percentage points; logit with a known outside share: 1.4e-05 percentage points (R solves for alpha numerically).
- R `antitrust` at market elasticities -0.7, -1.5 and -2.5 (PCAIDS expenditure equation, margins, elasticities, price effects and CMCR): deviation 9.9e-07 percentage points; R's AIDS share-slope diversion converted with `Diversion.share(...).to_quantity(...)` reproduces R's CMCR to 7.3e-14 percentage points.
- Closed forms: common logit markup, Lambert-W monopoly price, Werden's two-product CMCR, logit consumer surplus, the HHI increase of a merger, Koh's Table 1 (two entries differ from the printed values, see above).
- Invariants: unchanged ownership gives zero effects; divesting all overlaps restores pre-merger prices; CMCR-adjusted costs reproduce pre-merger prices exactly; symmetric mergers give symmetric effects; every returned solution is below the residual gate.
- Sensitivity, break-even efficiency, divestitures and `mergerlab quick`: checked against direct simulations, against equilibria written out by hand and solved with scipy, and against the closed forms of a symmetric merger, where the break-even efficiency equals the CMCR.
- Calibration to a market elasticity and other sellers: price effects, consumer harm and outside share under logit, linear, CES and PCAIDS demand against equilibria computed only from written-out demand functions with complex-step derivatives, with other sellers as an explicit product at a fixed price.
- Guideline screens: readings for all pairs of integer percentage shares in several markets against exact integer arithmetic, at both ends of the HHI range that sellers of unknown size allow.
