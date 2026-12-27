# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.2.0] - Unreleased

### Added

- `mergerlab demo` runs the bundled Heinz / Beech-Nut case; `mergerlab init` writes a commented case
  file that runs unchanged (templates `starter`, `multi-product` and `heinz`).
- `mergerlab quick` gives screens, price effects by demand form and required cost savings from shares
  and one margin. It runs only the demand forms these inputs identify, lists every assumption it
  fills in and writes the equivalent case file with `--save`.
- `mergerlab sensitivity` moves each uncertain input across its stated range, reports ends that cannot
  be calibrated with the last value that works, and gives the break-even efficiency next to the CMCR.
  The HTML memo contains the same exhibit.
- `mergerlab remedies` ranks single-product divestitures under every demand form of a case.
- `--json` for `demo`, `quick`, `simulate`, `sensitivity`, `remedies` and `screen`, with a versioned
  schema documented in `docs/json.md`.
- `outside_share_range` in the `[uncertainty]` section of a case file and in `Priors`.
- Python functions `quick_case`, `sensitivity_analysis`, `case_sensitivity`, `breakeven_efficiency` and
  `compare_divestitures`.
- `docs/results.md`, `docs/case-file.md` and `docs/json.md`.

### Changed

- `mergerlab` without arguments prints commands to try and exits with code 0.
- Unknown sections and keys in a case file are errors with a suggestion; they were ignored before.
  Error messages name file, line and key.
- Without `product` and `own_elasticity`, PCAIDS is anchored on the first single-product firm with a
  margin. Before, it was anchored on the first product and failed if that had no margin.
- Without `revenue`, money amounts are printed as a percentage of the sales of the listed products.
- Tables fit the width of the terminal, and the HTML memo has a layout for narrow windows.
- `simulate` needs less than half the processor time: CES is calibrated in closed form or by a
  one-dimensional search, and the solver switches to Newton steps earlier. The solver gate is
  unchanged at 1e-10 and published results agree with 0.1.0 within solver tolerance. scipy is loaded
  only when it is needed, which shortens the start of every command.

### Corrected

- If the merged firm serves the whole market and market demand is unit elastic, no finite post-merger
  price exists. The solver accepted a point on the way to infinity, because the scaled residual tends
  to zero there: for two PCAIDS firms with 52.6 and 47.4% and a 30% margin 0.1.0 reported a price
  increase of about 1e15%. This is now a solver failure with the reason. Published results are not
  affected.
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
