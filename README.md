# mergerlab

Estimates what a horizontal merger does to prices, and how large cost savings must be to offset it, from market shares and one profit margin.

For competition economists, deal teams and students who need a first-day screen of a merger with every assumption in view.

[![CI](https://github.com/Thesimpleex/mergerlab/actions/workflows/ci.yml/badge.svg)](https://github.com/Thesimpleex/mergerlab/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Try it in one minute

```bash
pip install git+https://github.com/Thesimpleex/mergerlab
mergerlab quick --shares 30 25 25 20 --merge 1 2 --margin 40
```

Four firms with 30, 25, 25 and 20% of sales; the first two merge, and the first earns a margin of 40% (hypothetical numbers). The margin is (price - cost of one more unit) / price. Shortened output:

```text
Average price change of Firm 1 and Firm 2: +6.2% to +17.1% across 4 demand forms.
Marginal-cost saving that keeps prices flat: 19.2% on average.

Concentration screens   HHI 2,550 -> 4,050 (+1,500), merged share 55.0%
U.S. Merger Guidelines 2023              presumption              Guideline 1

Price effects by demand form            amounts in % of the listed products' sales
Demand form   Firm 1   Firm 2   Average    CMCR   Synergies   Consumer harm
Logit          +6.9%    +8.6%     +7.7%   19.2%        6.4%            4.2%
CES           +14.1%   +17.2%    +15.5%   19.2%        6.4%            8.3%
Linear         +5.8%    +6.6%     +6.2%   19.2%        6.4%            3.9%
PCAIDS        +16.2%   +18.1%    +17.1%   19.2%        6.4%           10.5%
```

- **Demand form**: the assumed shape of the demand curve. It cannot be read off market shares, so the result is a range. Here all forms share the same shares, margin and market elasticity (prices 1% higher everywhere lower the units sold by 1%), so the spread comes from the shape alone. CES keeps the ease of substitution constant; PCAIDS lets market shares move with the logarithm of prices.
- **HHI**: the usual concentration index. **Presumption**: the guideline presumes harm unless the firms rebut it.
- **CMCR**: the cost saving on each merging product that would keep all prices flat, averaged by sales. **Synergies**: the same saving as an amount.

The full output also lists every assumption that was filled in.

The same exercise for a real deal, with public shares and an assumed margin (`mergerlab demo`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/demand_forms-dark.png">
  <img alt="Heinz / Beech-Nut under five demand forms: prices rise by 3.9% to 15.2%, and cost savings of 5.7% to 23.8% would prevent it" src="docs/figures/demand_forms-light.png" width="900">
</picture>

## What you can do with it

- Run the bundled Heinz / Beech-Nut case: `mergerlab demo`
- Get price effects from shares and one margin: `mergerlab quick --shares 30 25 20 15 --merge 1 2 --margin 40` (what is missing to 100% is treated as other sellers in the market)
- Start a case file of your own: `mergerlab init my_case.toml`, or add `--save my_case.toml` to `quick`
- Simulate a case with uncertainty bands and write a memo: `mergerlab simulate my_case.toml --report memo.html`
- See which assumption drives the answer: `mergerlab sensitivity my_case.toml`
- Rank divestitures when the merging firms sell several products: `mergerlab remedies brands.toml` (`mergerlab init brands.toml --template multi-product` writes an example)
- Check the guideline concentration thresholds only: `mergerlab screen --shares 65 17.4 15.4 --merge 2 3`
- Get machine-readable output from any of these except `init`: add `--json` ([format](docs/json.md))

`mergerlab <command> --help` shows the options and examples. The [case file reference](docs/case-file.md) lists every key.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/animations/demo-dark.svg">
  <img alt="Terminal session: mergerlab demo prints the market, the guideline screens and the price effects of five demand forms" src="docs/animations/demo-light.svg" width="900">
</picture>

The memo is one self-contained HTML file. To read [the one for this case](docs/examples/heinz_beech_nut_memo.html), download it and open it in a browser; GitHub shows only its source code. It begins like this:

<img alt="First page of the merger memo: change in concentration, predicted price increase, required cost savings and consumer harm" src="docs/screenshots/memo-summary-light.png" width="700">

## Key results

All numbers come from [`docs/results.json`](docs/results.json). Details and the other figures are in [`docs/results.md`](docs/results.md).

**One deal, five demand curves.** Heinz / Beech-Nut (FTC v. H.J. Heinz Co., 2001) with public revenue shares of 65.0 / 17.4 / 15.4% and an assumed Heinz margin of 25%. All five forms are calibrated to the same shares, prices and margin. They differ in curvature and in the market elasticity they imply: -0.11 for logit and linear demand, -0.08 for nested logit, -1.08 for CES and PCAIDS.

- The average price of the merging firms rises by 3.9% (linear) to 15.2% (nested logit). Allowing for uncertain inputs, the 5th to 95th percentile across all forms is 2.5% to 16.7%, with a median of 4.9%.
- Keeping prices flat takes marginal-cost savings of 5.7% (CES) to 23.8% (nested logit), or 12.4 to 52.1 million USD per year.
- The nested-logit result rests on an assumption the data cannot check, that Heinz and Beech-Nut are close substitutes in one nest. 28.4% of its Monte Carlo draws cannot be calibrated and are excluded from the band.

**Which assumption drives the answer.** Within nested logit it is the nesting parameter, which measures how close the substitutes within a nest are: it moves the price effect from 6.8% to 23.7%. Above 0.55 nested logit cannot be calibrated to the 25% margin. Without nested logit the choice of demand form matters little: the other four give 3.9% to 5.1%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sensitivity-dark.png">
  <img alt="Tornado chart: average price effect of Heinz / Beech-Nut at both ends of the range of each assumption" src="docs/figures/sensitivity-light.png" width="900">
</picture>

**The convention trap.** Diversion ratios (the share of lost customers who switch to a given rival) come in quantity and revenue versions. Feeding the revenue version into the quantity formula turns a required saving of 16.7% into 32.9% in a published example; `mergerlab` raises an error instead ([details](docs/results.md#the-convention-trap)).

**The solver gate.** The textbook price iteration misses the equilibrium in 3 of 5 reference scenarios and in 131 of 400 random nested-logit mergers. `mergerlab` returns only prices that satisfy the first-order conditions, and found them in all of these cases ([details](docs/results.md#why-the-solver-gate-exists)).

**Miller et al. (2017), reproduced in reduced form.** Over 4,500 simulated markets pricing pressure misses the simulated price effect by a median 0.64 percentage points under logit demand (paper 0.6) and 2.12 under linear demand (paper 2.2) ([details](docs/results.md#reduced-reproduction-of-miller-remer-ryan-and-sheu-2017)).

**Koh (2025), concentration-based harm.** The published table is reproduced to its printed precision except for two entries, 0.738 against 0.73 and 432.50 against 432.00. The formula leaves out the price response of the rival Gerber, which is 32% to 52% of the simulated harm ([details](docs/results.md#concentration-based-harm-koh-2025)).

## Use from Python

```python
import numpy as np

from mergerlab import Margins, Market, ModelSpec, Shares, simulate_merger

market = Market.build(
    prices=[1.0, 1.0, 1.0],
    shares=Shares.within([0.65, 0.174, 0.154], "revenue", others=0.022),  # 2.2% other sellers
    margins=Margins.lerner([np.nan, 0.25, np.nan]),  # only Heinz's margin is assumed
    owners=["Gerber", "Heinz", "Beech-Nut"],
    revenue=865.0,  # million USD per year
)
post = market.ownership.merged(["Heinz", "Beech-Nut"])
result = simulate_merger(market, post, [ModelSpec("logit"), ModelSpec("ces")])

print(f"HHI {result.concentration.hhi_pre:,.0f} -> {result.concentration.hhi_post:,.0f}")
for screen in result.screens:
    print(f"{screen.name}: {screen.status}")
for out in result.outcomes:
    avg = result.party_price_change(out)
    print(
        f"{out.spec.label}: price {avg:+.1%}, CMCR {out.cmcr.relative[1]:.1%}, "
        f"synergies ${out.required_synergy_total:.1f}m"
    )
```

```text
HHI 4,765 -> 5,301
U.S. Merger Guidelines 2023: presumed_harmful
U.S. Horizontal Merger Guidelines 2010: presumed_harmful
EU Merger Guidelines 2026: no_indicator
Logit: price +5.0%, CMCR 7.6%, synergies $17.4m
CES: price +5.1%, CMCR 5.4%, synergies $12.4m
```

The CMCR printed here is that of Heinz, the second product. A calibration or solver failure is returned as an outcome with `status` and `message`, never dropped. `quick_case`, `case_sensitivity`, `breakeven_efficiency` and `compare_divestitures` are the functions behind the commands; `koh_decomposition` has no command.

## Method

- **Supply.** Firms set prices as in Bertrand-Nash competition. Observed prices identify marginal costs; the merger changes who owns what, and the first-order conditions are solved again. A solution counts only if the scaled residual is below 1e-10.
- **Demand.** Logit, nested logit, CES, linear and PCAIDS, each calibrated from shares, prices and as few as one margin, with either a known outside share or a market elasticity that all forms have in common (linear demand can miss it if several margins are stated).
- **Measures.** HHI screens of the U.S. merger guidelines of 2023 and 2010 and the EU guidelines of 2026 and 2004, GUPPI, CMCR, first-order approximation, hypothetical monopolist test, consumer harm and divestiture ranking.
- **Uncertainty.** Monte Carlo draws over margins, nesting parameter, market elasticity, outside share and diversion ratios. Draws that cannot be calibrated are counted, reported and excluded.

Derivations are in [`docs/methodology.md`](docs/methodology.md). The economics is standard; what this repository adds is typed conventions, the solver gate, failure accounting and the comparison across demand forms ([related tools](docs/results.md#what-is-standard-and-what-is-new)).

## Validation

- pyblp 1.2.0, five logit and nested-logit scenarios: largest relative price deviation 2.2e-14.
- R `antitrust` 0.99.33: Epstein-Rubinfeld example within 7.2e-09 percentage points, Werden's CMCR grid within 7.1e-14, logit with a known outside share within 1.4e-05.
- Closed forms, hand-written equilibria and invariants, such as zero effects without a change of ownership ([full list](docs/results.md#validation-in-detail)).

## Limitations

- **A screen, not an estimate.** Effects follow from the demand form, the calibrated margins and Bertrand pricing; no demand is estimated, and the spread across forms is model risk.
- **Unobserved inputs.** In the case study only shares and market size are public. The margin, the nesting parameter, the market elasticity and the diversion ratios are assumptions. Accounting margins are not incremental margins.
- **Outside good and other sellers.** Results depend on how many customers leave the market when prices rise. `quick` derives this from a market elasticity, by default -1, which is an assumption. Sellers that are not listed keep their prices, which understates the price effect: listed as one firm that can respond, they raise it. In the case study these 2.2% are the only alternative to the three brands. Their sizes are unknown, so the HHI level is a lower bound, and a guideline reading that depends on them is reported as such.
- **Bands.** They reflect the stated ranges, are not a posterior, and are conditional on inputs that can be calibrated. This tilts nested logit towards low nesting parameters.
- **Sensitivity.** One input moves at a time, so interactions do not show.
- **Welfare.** Consumer harm is exact for logit, nested logit and CES with an outside good; for linear demand, PCAIDS and CES with a market elasticity it is exact only without income effects.
- **Scope.** Unilateral effects with static pricing: no coordinated effects, entry, repositioning, bargaining, auctions or random-coefficient demand. Divestitures are ranked one product at a time.
- **Guidelines.** Thresholds are those of the texts as published; later changes are not tracked. The output is not legal, antitrust or investment advice.

## Reproducing

```bash
git clone https://github.com/Thesimpleex/mergerlab && cd mergerlab
pip install -e ".[dev,docs]"
pytest
python scripts/reproduce_all.py                 # figures and docs/results.json
python scripts/reproduce_all.py --screenshots   # also terminal pictures, memo and animation (needs Google Chrome)
```

No external data are downloaded. The reference values from pyblp and R are committed in `tests/data`; the scripts in `scripts/oracles` regenerate them (extra `oracle` for pyblp, R for the others).

## References

- Berry, S. (1994). Estimating discrete-choice models of product differentiation. *RAND Journal of Economics* 25(2), 242-262.
- Bjornerstedt, J. and Verboven, F. (2016). Does merger simulation work? Evidence from the Swedish analgesics market. *American Economic Journal: Applied Economics* 8(3), 125-164.
- Epstein, R. and Rubinfeld, D. (2002). Merger simulation: a simplified approach with new applications. *Antitrust Law Journal* 69(3), 883-919.
- Farrell, J. and Shapiro, C. (2010). Antitrust evaluation of horizontal mergers: an economic alternative to market definition. *B.E. Journal of Theoretical Economics* 10(1).
- Jaffe, S. and Weyl, E. G. (2013). The first-order approach to merger analysis. *American Economic Journal: Microeconomics* 5(4), 188-218.
- Koh, P. S. (2025). Concentration-based inference for evaluating horizontal mergers. arXiv:2407.12924 (v5).
- Miller, N., Remer, M., Ryan, C. and Sheu, G. (2017). Upward pricing pressure as a predictor of merger price effects. *International Journal of Industrial Organization* 52, 216-247.
- Morrow, W. R. and Skerlos, S. J. (2011). Fixed-point approaches to computing Bertrand-Nash equilibrium prices under mixed-logit demand. *Operations Research* 59(2), 328-345.
- Werden, G. (1996). A robust test for consumer welfare enhancing mergers among sellers of differentiated products. *Journal of Industrial Economics* 44(4), 409-413.
- U.S. Department of Justice and Federal Trade Commission (2023). *Merger Guidelines*; (2010). *Horizontal Merger Guidelines*.
- European Commission (2026). *Guidelines on the assessment of mergers under Council Regulation (EC) No 139/2004*, C(2026) 8802 final, 7.12.2026, for mergers notified from 1 January 2027.
- European Commission (2004). *Guidelines on the assessment of horizontal mergers under the Council Regulation on the control of concentrations between undertakings*, OJ C 31, 5.2.2004, p. 5.
- Conlon, C. and Gortmaker, J. (2020). Best practices for differentiated products demand estimation with PyBLP. *RAND Journal of Economics* 51(4), 1108-1161.
- Taragin, C. and Sandfort, M. R package `antitrust` (CRAN).

Licence: MIT.
