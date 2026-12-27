# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] - Unreleased

### Added

- `mergerlab demo` runs the bundled Heinz / Beech-Nut case; `mergerlab init` writes a commented case
  file that runs unchanged (templates `starter`, `multi-product` and `heinz`).
- `mergerlab quick` gives screens, price effects by demand form and required cost savings from shares
  and one margin. It lists every assumption it fills in and writes the equivalent case file with
  `--save`.
- Calibration to a market elasticity (`market_elasticity` in `[market]`, `Market.market_elasticity`) as
  an alternative to a known outside share. Logit, nested logit and linear demand derive their outside
  share from it, CES becomes a two-level CES (`TwoLevelCES`), PCAIDS uses it directly. `quick` uses it by
  default (-1), so that at equal prices its demand forms differ in shape only. Linear demand with several
  stated margins and the logit that finds its outside share from the margins can miss it; the output then
  lists the elasticity of each form and names those that miss it.
- Other sellers (`other_sellers` in a case file, `Shares.within(..., others=...)`): sellers in the market
  that are not listed. They keep their prices, which understates the price effect, and count in every
  market share, but not in the HHI.
- Rule set `eu2026` for the EU merger guidelines of 7 December 2026, C(2026) 8802 final, which apply to
  mergers notified from 1 January 2027.
- The market elasticity each demand form implies, and the CMCR of every merging product, in the
  terminal, the memo and the JSON output.
- `mergerlab sensitivity` moves each uncertain input across its stated range, reports ends that cannot
  be calibrated with the last value that works, and gives the break-even efficiency next to the CMCR.
  The HTML memo contains the same exhibit.
- `mergerlab remedies` ranks single-product divestitures under every demand form of a case.
- `--json` for `demo`, `quick`, `simulate`, `sensitivity`, `remedies` and `screen`, with a versioned
  schema documented in `docs/json.md`.
- `outside_share_range` in the `[uncertainty]` section of a case file and in `Priors`.
- Python functions `quick_case`, `sensitivity_analysis`, `case_sensitivity`, `breakeven_efficiency`,
  `compare_divestitures`, `aggregate_elasticity` and `implied_outside_share`.
- A CI job on Windows.
- `docs/results.md`, `docs/case-file.md` and `docs/json.md`.

### Changed

- The default rule sets are `us2023`, `us2010` and `eu2026`. `eu2004` remains available for earlier
  cases.
- Consumer harm under PCAIDS is computed in closed form instead of by numerical integration; the values
  are the same.
- A linear-demand merger after which a product could only be sold in negative quantities is reported as a
  corner solution that names the product, not as a failure of the solver.
- `mergerlab` without arguments prints commands to try and exits with code 0.
- Unknown sections and keys in a case file are errors with a suggestion; they were ignored before.
  Error messages name file, line and key.
- Without `product` and `own_elasticity`, PCAIDS is anchored on the first single-product firm with a
  margin. Before, it was anchored on the first product and failed if that had no margin.
- Without `revenue`, money amounts are printed as a percentage of the sales of the listed products.
- Tables fit the width of the terminal, and the HTML memo has a layout for narrow windows.
- The source archive contains the figures and pictures of the documentation.
- `simulate` needs less than half the processor time: CES is calibrated in closed form or by a
  one-dimensional search, and the solver switches to Newton steps earlier. The solver gate is
  unchanged at 1e-10, and these changes leave published results the same within solver tolerance. scipy
  is loaded only when it is needed, which shortens the start of every command.

### Corrected

- PCAIDS left sellers that are not among the listed products out of the market and rescaled the listed
  shares to 100%. They now keep their share. In the Heinz / Beech-Nut case, with 2.2% other sellers, the
  published PCAIDS values change: average price increase 4.2% to 4.0%, CMCR 5.9% to 5.7%, synergies 12.8
  to 12.4 million USD, consumer harm 20.1 to 18.8 million USD, Monte Carlo band of the price increase 2.6
  to 6.5% (median 4.1%) to 2.5 to 6.1% (median 3.9%). The lower end of the consumer harm across all forms
  is therefore 18.8 instead of 20.1 million USD, and the 5th percentile of the price increase across all
  forms 2.5% instead of 2.6%. The other four forms do not change.
  **Existing case files need one edit**: a file written for 0.1.0 gives the old PCAIDS values until
  `outside_share` is renamed to `other_sellers` and `outside_price` to `other_sellers_price`, where the
  outside share stands for sellers in the market. PCAIDS prints a hint in this case. The HHI treatment of
  existing files is unchanged.
- `screen` treated the part of the market not covered by the shares as many small sellers. With shares of 20
  and 10% it reported no concerns at an HHI of 900, although the HHI is 5,800 if the other 70% are one firm.
  Every rule set is now applied at both ends of this range, and a reading that differs is reported as
  "depends on the other sellers". The readings for Heinz / Beech-Nut do not change.
- The hypothetical monopolist test left out demand forms under which the monopolist's prices rise without
  bound, for example CES and PCAIDS for a candidate market of all firms. This is now a passed test, and a
  test without a solution is listed as not determined. It also left out demand forms under which the merger
  itself has no equilibrium, although the test does not need one; it now covers every calibrated form.
- The documentation said that the five Heinz / Beech-Nut results differ through the demand form alone. The
  forms also imply different market elasticities, from -0.08 (nested logit) to -1.08 (CES, PCAIDS).
- Without a stated revenue and with prices other than one, amounts depended on the unit of prices and on
  the share basis. They now refer to sales of one in every case.
- Guideline thresholds were compared without rounding, so that shares of 16% and 14% exceeded 30% by
  binary rounding. HHI, change and share are rounded to nine decimals before the comparison. Published
  readings do not change.
- The hypothetical monopolist test cites section 4.1.1 of the 2010 guidelines, which asks for a price
  increase on at least one product of the merging firms, but accepted any product of the candidate
  market. It now looks at the products of the merging firms. Published results do not change.
- With an assumed cost saving, the memo described amounts as "before any efficiencies" and lower prices as
  a rise by a negative percentage.
- Where the CMCR is 100% or more, the memo presented it as the saving that keeps prices flat. No saving can
  exceed 100%, and the memo now says that none keeps prices flat. With a single demand form it no longer
  reads "across one demand forms".
- GitHub showed some formulas in `docs/methodology.md` garbled or as source text, because it removes
  backslashes and reads underscores as emphasis between plain dollar signs. All formulas now use the
  notation it leaves unchanged.
- The documentation named `mergersim` as an R package that results had been validated against. It is a
  Stata package, and no comparison has been made. It also said that Koh's Table 1 is reproduced to its
  printed precision; two entries are not (rho1 at sigma 2.5: 0.738, printed 0.73; V0 at sigma 3: 432.50,
  printed 432.00).
- If the merged firm serves the whole market and market demand is unit elastic, no finite post-merger
  price exists. The solver accepted a point on the way to infinity, because the scaled residual tends
  to zero there: for two PCAIDS firms with 52.6 and 47.4% and a 30% margin 0.1.0 reported a price
  increase of about 1e15%. This is now a solver failure with the reason, also where demand is less than
  unit elastic. Published results are not affected.
- `evaluate_divestitures` with an efficiency above zero also applied the merger's cost saving to the
  divested product, although the buyer is documented to inherit its pre-merger cost. The remaining
  harm was understated and the ranking could change. In the bundled multi-product example under logit
  with a 5% saving, the harm left after divesting South Premium is EUR 9.76 million instead of 4.01
  million, and the best option is South Value instead of North Premium. Published results use an
  efficiency of zero and do not change.

## [0.1.0] - 2026-10-04

First release: five demand forms calibrated from shares, prices and margins, a gated equilibrium
solver, guideline screens, GUPPI, CMCR, first-order approximation, Monte Carlo bands, the HTML merger
memo, and validation against pyblp and the R package `antitrust`.
