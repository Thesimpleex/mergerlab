# Case file reference

A case is a TOML file. `mergerlab init my_case.toml` writes a commented one that runs unchanged;
`mergerlab quick ... --save my_case.toml` writes one from shares and a margin. The bundled cases are
also in [`examples/`](../examples).

Every numeric value must be a TOML number, and `draws`, `seed` and `nest` must be whole numbers.
Shares, margins and savings are fractions (`0.25`, not `25`). Unknown sections and keys are errors;
the message names the file, the line and the nearest valid key.

- `[case]`: `name`, `description`, `currency`, `period`, `revenue_unit`, `source`, `disclaimer`.
- `[market]`: `share_basis` (`"revenue"` or `"quantity"`); `revenue` (sales of the listed products,
  in `revenue_unit`; without it amounts are printed as a percentage of sales); `other_sellers` and
  `other_sellers_price`; `outside_share` and `outside_price`; `market_elasticity`. See below.
- `[[products]]`, one block per product: `name`, `owner` (default: the name), `price` (default 1),
  `share`, `margin` (Lerner) or `margin_absolute`, `nest` (for nested logit).
- `[merger]`: `parties` (owner names), `efficiency` (proportional marginal-cost saving on the merging
  products, default 0).
- `[models]`: `include`, a non-empty list of `logit`, `logit_alm` (outside share calibrated from at
  least two margins), `nested_logit`, `ces`, `linear`, `pcaids`.
- `[models.nested_logit]`: `sigma`, the nesting parameter.
- `[models.linear]`: `fill_margins = "logit"` takes margins that are not supplied from the logit fit.
- `[models.pcaids]`: `product`, `own_elasticity`, `market_elasticity`. PCAIDS is anchored on one
  product with `own_elasticity` or, if that is omitted, `-1 / margin`, which requires a single-product
  firm. The default anchor is the first single-product firm with a margin, or the first product if
  `own_elasticity` is given. The anchor is printed under the results.
- `[uncertainty]`: `draws`, `seed` and the ranges `margin_halfwidth`, `sigma_range`,
  `market_elasticity_range`, `outside_share_range`, `diversion_concentration`. The Monte Carlo bands
  draw from these ranges and `mergerlab sensitivity` moves each input across them.
- `[screens]`: `rulesets` (default `us2023`, `us2010`, `eu2026`; `eu2004` for EU mergers notified
  before 2027); `outside`: `"exclude"` leaves the outside good out of the market shares, `"atomistic"`
  (default) counts it as a fringe of small sellers.
- `[hypothetical_monopolist]`: `products`, at least one of them sold by a merging firm; `ssnip`.
- `[assumptions]`: `notes`, a list of texts printed in the memo.

## Other sellers, outside good, market elasticity

Other sellers compete in the market but are not listed: they count in every market share, and their
prices stay fixed, which understates the price effect. As their sizes are unknown, the HHI level is a
lower bound; a guideline reading that changes if they are one firm is shown as "depends on the other
sellers". The outside good is what customers buy when they leave the market: it belongs to
the demand of logit, nested logit, CES and linear, but not to the market shares and the HHI, so set
`outside = "exclude"` in `[screens]`.

The shares of the products, `other_sellers` and `outside_share` sum to one. How many customers leave
the market is stated in one of two ways:

- `outside_share`: the share of the outside good, if it is known. `outside_price` is needed when the
  shares have to be converted between revenue and units. Each demand form then implies its own market
  elasticity, which is printed; PCAIDS has no outside good and takes `market_elasticity` from
  `[models.pcaids]`.
- `market_elasticity`, for example `-1.0`, if it is not: a price increase of 1% by all sellers lowers
  the units sold in the market by 1%. The demand forms are calibrated to it, with two exceptions:
  linear demand fits all stated margins first and meets it for certain only if one margin is stated,
  and `logit_alm` finds its outside share from the margins. The output names a form that misses the
  value. The elasticity must be weaker than that of a single firm, `1 / margin`. Remove
  `outside_share_range` when switching to it.

A file with `other_sellers` and neither of the two treats these sellers as the only alternative to the
listed products. In files written for 0.1.0, `outside_share` often stands for such sellers: PCAIDS leaves
an outside share out of the market, so rename it to `other_sellers` (and `outside_price` to
`other_sellers_price`). Without `other_sellers_price` they charge the average price per unit.
