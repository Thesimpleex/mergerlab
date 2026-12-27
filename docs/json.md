# JSON output

`screen`, `quick`, `simulate`, `demo`, `sensitivity` and `remedies` accept `--json`. Without a file
name (or with `-`) the document goes to standard output and nothing else does; messages go to
standard error. With a file name the document is written there and the normal output is printed.

```
mergerlab quick --shares 30 25 25 20 --merge 1 2 --margin 40 --json
mergerlab simulate my_case.toml --json results.json
```

## Conventions

- **Schema version.** `schema` is `mergerlab.<command>.v1`. Within a version keys are only added.
  Renaming or removing a key, or changing its meaning, raises the version.
- **Units.** Shares, margins, price changes and savings are fractions of one (0.05 is 5%). HHI values
  are points on the 0 to 10,000 scale.
- **Money.** Amounts are in `case.currency` times `case.revenue_unit` per `case.period`. They are
  `null` if the case states no revenue. The matching `_share_of_sales` key, relative to the sales of
  the listed products, is always given.
- **Missing values** are `null`. Anything that could not be computed has a `status` other than `ok`
  and a `message` with the reason.
- **Names as keys.** `{name}` stands for a product name, or in `parameters` for a parameter name.
- **Exit code.** 0: a result was found. 1: the input is valid but there is no result (the document is
  still written). 2: the input is not valid (no document).

## Keys of every document

- `schema`, `version` (of the package), `command`

## screen

- `shares[]`: as given, as fractions
- `merge[]`: positions of the merging firms, counted from 1
- `other_sellers`: remainder of the shares, held by sellers of unknown size; `null` if they sum to
  one
- `concentration`: block **concentration**
- `screens[]`: block **screens**

## simulate

Also the output of `demo`.

- `case`: block **case**
- `market.share_basis` (`revenue` or `quantity`), `market.revenue` (sales of the listed products)
- `market.other_sellers`: share of sellers in the market that are not listed, `null` if there are none
- `market.outside_share`, `market.outside_price`: the outside good, `null` if none is stated
- `market.market_elasticity`: elasticity the demand forms are calibrated to (`logit_alm` is not, linear
  demand only if the margins allow it), `null` if an outside share is used instead
- `market.products[].name`, `market.products[].owner`, `market.products[].price`,
  `market.products[].share`
- `market.products[].margin`: Lerner margin as given, `null` where none was stated
- `market.products[].merging`: whether a merging firm sells it
- `concentration`: block **concentration**
- `screens[]`: block **screens**
- `forms[].kind`, `forms[].label`: demand form, as an identifier and as a name
- `forms[].status`: `ok`; `calibration_failed`, the inputs do not fit the demand form;
  `solver_failed`, no prices satisfy the first-order conditions; `corner_solution`, a product would be
  withdrawn from sale; `metrics_failed`, prices were found but not the measures derived from them
- `forms[].message`: the reason if the status is not `ok`
- `forms[].average_price_change`: merging firms' products, weighted by pre-merger revenue
- `forms[].price_change.{name}`: each product, rivals included
- `forms[].implied_market_elasticity`: change in % of the units all listed products sell if their
  prices rise together by 1% and nobody else's do; the market elasticity if there are no other sellers
- `forms[].first_order_average`: first-order approximation of the average
- `forms[].price_band.p05`, `forms[].price_band.p50`, `forms[].price_band.p95`: quantiles of the
  average over the Monte Carlo draws
- `forms[].cmcr_average`, `forms[].cmcr.{name}`: compensating marginal cost reduction, as a share of
  marginal cost; a value of one or more means that no cost saving keeps prices flat
- `forms[].cmcr_band.p05`, `forms[].cmcr_band.p50`, `forms[].cmcr_band.p95`
- `forms[].synergies`, `forms[].synergies_share_of_sales`: the CMCR as an amount
- `forms[].consumer_harm`, `forms[].consumer_harm_share_of_sales`: compensating variation
- `forms[].parties_variable_profit_change`, `forms[].parties_variable_profit_change_share_of_sales`
- `forms[].implied_margins.{name}`: Lerner margins the calibration implies
- `forms[].parameters.{name}`: calibrated demand parameters
- `forms[].foc_residual`: scaled first-order-condition residual of the solution
- `forms[].monte_carlo.ok`, `forms[].monte_carlo.calibration_failed`,
  `forms[].monte_carlo.solver_failed`: number of draws by outcome
- `forms[].hypothetical_monopolist.status`: `ok`; `unbounded`, the monopolist's profit rises with its
  prices without limit, which passes the test; `corner_solution` or `solver_failed`, the test is not
  determined
- `forms[].hypothetical_monopolist.passes`: `true` or `false`, `null` if not determined
- `forms[].hypothetical_monopolist.max_price_increase`: the largest increase among the products of the
  merging firms, or the text `"unbounded"`
- `forms[].hypothetical_monopolist.message`: the reason if the status is not `ok`
- `forms[].notes[]`: assumptions made in the calibration
- `ensemble.price_band.p05`, `ensemble.price_band.p50`, `ensemble.price_band.p95`: all demand forms
  with equal weight
- `ensemble.cmcr_band.p05`, `ensemble.cmcr_band.p50`, `ensemble.cmcr_band.p95`
- `monte_carlo.draws`, `monte_carlo.seed`, `monte_carlo.failure_share`,
  `monte_carlo.margin_halfwidth`
- `hypothetical_monopolist.products[]`, `hypothetical_monopolist.ssnip`: candidate market and
  threshold of the test

With `--draws 0` the bands and the `monte_carlo` objects are `null`. Without a
`[hypothetical_monopolist]` section in the case file the objects of that name are `null`, and so are
those of demand forms that could not be calibrated.

## quick

Every key of **simulate** (no bands are drawn), and:

- `assumptions[].topic`, `assumptions[].text`: what was filled in
- `needs_assumption[].forms`, `needs_assumption[].what`: demand forms left out, and what they need

## sensitivity

- `case`: block **case**
- `base[].kind`, `base[].label`, `base[].average_price_change`, `base[].message`: every demand form
  with all inputs at their base values
- `rows[].input`: `margin:<product>`, `sigma`, `market_elasticity`, `outside_share` or `diversion`
- `rows[].label`, `rows[].kind`, `rows[].form`
- `rows[].base_value`, `rows[].base_average_price_change`
- `rows[].low.value`, `rows[].low.average_price_change`, `rows[].low.status`, `rows[].low.message`
- `rows[].low.limit_value`, `rows[].low.limit_average_price_change`: if the end cannot be calibrated,
  the last value on the way there that can
- `rows[].high.value`, `rows[].high.average_price_change`, `rows[].high.status`,
  `rows[].high.message`, `rows[].high.limit_value`, `rows[].high.limit_average_price_change`
- `rows[].swing`: largest minus smallest effect; rows are sorted by it
- `break_even[].kind`, `break_even[].label`
- `break_even[].status` (`ok`, `calibration_failed`, `solver_failed`, `corner_solution` or
  `not_reachable`), `break_even[].message`
- `break_even[].average_price_change_without_saving`: `null`, with the reason in `message`, if the
  merger has no result without a saving
- `break_even[].uniform_saving`, `break_even[].uniform_saving_amount`,
  `break_even[].uniform_saving_share_of_sales`: one saving for all merging products that leaves their
  average price unchanged
- `break_even[].price_change_at_break_even.{name}`
- `break_even[].cmcr.{name}`, `break_even[].cmcr_average`, `break_even[].cmcr_amount`,
  `break_even[].cmcr_share_of_sales`
- `not_varied[]`: assumptions without a stated range

## remedies

- `case`: block **case**
- `no_remedy.concentration`: block **concentration**
- `no_remedy.forms[]`: block **outcome**
- `options[].product`, `options[].owner`: product to divest and its present owner; options are sorted
  by the harm that remains
- `options[].undoes_merger`: whether the divestiture restores the pre-merger ownership
- `options[].mean_remaining_share_of_harm`: average over the demand forms
- `options[].concentration`: block **concentration**
- `options[].forms[]`: block **outcome**
- `nothing_to_divest`: true if every option would undo the merger

## Blocks

### case

- `name`, `currency`, `revenue_unit`, `period`
- `parties[]`: merging firms
- `efficiency`: marginal-cost saving assumed for the merging products
- `disclaimer`

### concentration

- `hhi_pre`, `hhi_post`, `delta_hhi`, `merged_share`: sellers that are not listed add nothing to the HHI
- `hhi_pre_upper_bound`, `hhi_post_upper_bound`: HHI if the sellers that are not listed are one firm;
  equal to the values above if there are none
- `firms_pre`, `firms_post`: number of listed firms

### screens

- `ruleset` (`us2023`, `us2010`, `eu2026` or `eu2004`), `name`
- `status`: `presumed_harmful`, `possible_dominance`, `warrants_scrutiny`, `no_presumption`,
  `unlikely_concerns`, `no_indicator` (no indicator of absence of concerns, EU 2026) or
  `depends_on_others`, if the readings at `hhi_post` and `hhi_post_upper_bound` differ
- `status_at_lower_bound`, `status_at_upper_bound`: these two readings
- `summary`, `citation`: reason for the reading, and where the guideline states it

### outcome

- `kind`, `label`, `status`, `message`
- `consumer_harm`, `consumer_harm_share_of_sales`
- `remaining_share_of_harm`: relative to the merger without a remedy; `null` there
- `average_price_change`: merging firms' products, the divested one included
- `max_price_change`: largest increase of any product
