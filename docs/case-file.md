# Case file reference

A case is a TOML file. `mergerlab init my_case.toml` writes a commented one that runs unchanged;
`mergerlab quick ... --save my_case.toml` writes one from shares and a margin. The bundled cases are
also in [`examples/`](../examples).

Every numeric value must be a TOML number, and `draws`, `seed` and `nest` must be whole numbers.
Shares, margins and savings are fractions (`0.25`, not `25`). Unknown sections and keys are errors;
the message names the file, the line and the nearest valid key.

- `[case]`: `name`, `description`, `currency`, `period`, `revenue_unit`, `source`, `disclaimer`.
- `[market]`: `share_basis` (`"revenue"` or `"quantity"`); `revenue` (sales of the listed products,
  in `revenue_unit`; without it amounts are printed as a percentage of sales); `outside_share` (omit
  it if the product shares sum to one); `outside_price` (needed to convert shares that include an
  outside good between revenue and quantity).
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
- `[screens]`: `rulesets` (`us2023`, `us2010`, `eu2004`), `outside` (`"atomistic"` or `"exclude"`).
- `[hypothetical_monopolist]`: `products`, `ssnip`.
- `[assumptions]`: `notes`, printed in the memo.
