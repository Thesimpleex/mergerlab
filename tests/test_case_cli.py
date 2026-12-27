import re
from pathlib import Path

import pytest
from rich.console import Console

from mergerlab.case import CaseError, analyze, load_case, parse_case
from mergerlab.cli import main, render_analysis
from mergerlab.quick import quick_case
from mergerlab.report import render_report
from mergerlab.summary import summarize

EXAMPLE = Path(__file__).parents[1] / "examples" / "heinz_beech_nut.toml"


def minimal(**over):
    data = {
        "market": {"share_basis": "revenue", "outside_share": 0.1},
        "products": [
            {"name": "A", "share": 0.5, "margin": 0.3},
            {"name": "B", "share": 0.4},
        ],
        "merger": {"parties": ["A", "B"]},
        "models": {"include": ["logit"]},
    }
    data.update(over)
    return data


def test_example_case_loads_and_analyses():
    case = load_case(EXAMPLE)
    assert [m.kind for m in case.models] == ["logit", "nested_logit", "ces", "linear", "pcaids"]
    an = analyze(case, draws=40)
    assert all(o.ok for o in an.simulation.outcomes)
    assert an.monte_carlo is not None and an.monte_carlo.draws == 40
    assert set(an.hypothetical_monopolist) <= {m.kind for m in case.models}
    s = summarize(an)
    assert s.point_range is not None and s.point_range[0] < s.point_range[1]


def test_parse_minimal_case():
    case = parse_case(minimal())
    assert case.market.shares.outside == pytest.approx(0.1)
    assert case.parties == ("A", "B")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.pop("merger"), "missing 'merger'"),
        (lambda d: d["merger"].update(parties=["A", "Z"]), "unknown owner"),
        (lambda d: d["market"].update(share_basis="volume"), "share_basis"),
        (lambda d: d["market"].update(outside_share=0.5), "sum to 1"),
        (lambda d: d["models"].update(include=["translog"]), "unknown demand form"),
        (
            lambda d: d["products"][0].update(margin_absolute=0.2),
            "either margin or margin_absolute",
        ),
        (lambda d: d["merger"].update(efficiency=1.5), "efficiency"),
        (lambda d: d.update(products=[]), "at least one"),
        (lambda d: d.update(screens={"rulesets": ["us1992"]}), "unknown rule set"),
        (lambda d: d.update(uncertainty={"sigma_range": [0.2]}), "two-element"),
    ],
)
def test_case_errors_are_explicit(mutate, message):
    data = minimal()
    mutate(data)
    with pytest.raises(CaseError, match=message):
        parse_case(data)


def test_invalid_toml_is_a_case_error(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("this is = = not toml", encoding="utf-8")
    with pytest.raises(CaseError, match="invalid TOML"):
        load_case(bad)


def test_cli_simulate_prints_summary_and_writes_report(tmp_path, capsys):
    out = tmp_path / "memo.html"
    code = main(["simulate", str(EXAMPLE), "--draws", "30", "--report", str(out)])
    text = capsys.readouterr().out
    assert code == 0
    assert "Heinz / Beech-Nut" in text
    assert "Price effects by demand form" in text
    assert "Nested logit" in text and "PCAIDS" in text
    assert out.exists()


def test_cli_screen(capsys):
    code = main(["screen", "--shares", "30", "20", "15", "15", "10", "10", "--merge", "1", "2"])
    text = capsys.readouterr().out
    assert code == 0
    assert "U.S. Merger Guidelines 2023" in text and "presumption" in text


def test_cli_reports_errors_with_exit_code_2(tmp_path, capsys):
    code = main(["simulate", str(tmp_path / "missing.toml")])
    assert code == 2
    assert "mergerlab:" in capsys.readouterr().err


def test_report_is_self_contained_and_numbers_match_summary():
    an = analyze(load_case(EXAMPLE), draws=40)
    html = render_report(an)
    assert not re.search(r"(src|href)=[\"']https?://", html)
    assert "<script" not in html
    assert "<svg" in html
    s = summarize(an)
    for row in s.rows:
        assert f"{100 * row.average_change:+.1f}%" in html
    assert f"{an.simulation.concentration.hhi_post:,.0f}" in html
    assert "not legal, antitrust or investment advice" in html


def _write_case(tmp_path, text):
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return path


UNEQUAL_PRICES_CASE = """
[market]
share_basis = "revenue"
outside_share = 0.1
outside_price = 1.0

[[products]]
name = "A"
price = 2.0
share = 0.40
margin = 0.30

[[products]]
name = "B"
price = 1.5
share = 0.30

[[products]]
name = "C"
price = 0.8
share = 0.20

[merger]
parties = ["A", "B"]

[models]
include = ["logit", "ces", "linear", "pcaids"]

[models.linear]
fill_margins = "logit"

[models.pcaids]
own_elasticity = -2.5
market_elasticity = -1.3
"""


def test_cli_runs_a_case_with_unequal_prices_under_every_demand_form(tmp_path, capsys):
    path = _write_case(tmp_path, UNEQUAL_PRICES_CASE)
    code = main(["simulate", str(path), "--draws", "0"])
    out = capsys.readouterr()
    assert code == 0, out.err
    assert "Traceback" not in out.err
    for label in ("Logit", "CES", "Linear", "PCAIDS"):
        assert label in out.out
    assert "metrics failed" not in out.out


FAILING_CASE = """
[market]
outside_share = 0.1

[[products]]
name = "A"
share = 0.5
margin = 0.3

[[products]]
name = "B"
share = 0.4

[merger]
parties = ["A", "B"]

[models]
include = ["logit", "linear"]
"""


def test_cli_prints_failure_reasons_and_exits_one_when_no_form_calibrates(tmp_path, capsys):
    path = _write_case(tmp_path, FAILING_CASE)
    memo = tmp_path / "memo.html"
    code = main(["simulate", str(path), "--draws", "0", "--report", str(memo)])
    out = capsys.readouterr()
    assert code == 1
    assert "outside_price" in out.out
    assert "no demand form could be calibrated" in out.err
    html = memo.read_text(encoding="utf-8")
    assert "Across demand forms it is" not in html
    assert "<b>-</b>" not in html


def test_cli_table_is_not_truncated_when_piped(tmp_path, capsys):
    code = main(["simulate", str(EXAMPLE), "--draws", "20"])
    text = capsys.readouterr().out
    assert code == 0
    assert "\u2026" not in text
    assert "MC median [5%, 95%]" in text and "Consumer harm" in text and "CMCR" in text


def test_effects_table_drops_party_columns_before_headline_columns_on_narrow_terminals():
    an = analyze(load_case(EXAMPLE), draws=20)
    console = Console(width=80, force_terminal=True, color_system=None, highlight=False)
    with console.capture() as cap:
        render_analysis(console, an)
    text = cap.get()
    assert "\u2026" not in text
    assert "CMCR" in text and "Synergies" in text
    header = next(line for line in text.splitlines() if "Demand form" in line)
    assert "Gerber" not in header and "Average" in header


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--shares", "0.65", "0.174", "0.154", "--merge", "2", "3"], "did you mean 65 17.4 15.4"),
        (["--shares", "65", "17.4", "15.4", "--merge", "1", "9"], "between 1 and 3"),
        (["--shares", "100", "--merge", "1", "2"], "at least two firms"),
        (["--shares", "60", "30", "--merge", "1", "1"], "two different firms"),
        (["--shares", "70", "50", "--merge", "1", "2"], "at most 100"),
        (["--shares", "5", "3", "--merge", "1", "2"], "percentages"),
    ],
)
def test_cli_screen_rejects_inconsistent_input(argv, message, capsys):
    code = main(["screen", *argv])
    err = capsys.readouterr().err
    assert code == 2
    assert message in err
    assert "list index" not in err


def test_cli_screen_says_when_it_infers_other_sellers(capsys):
    assert main(["screen", "--shares", "40", "30", "20", "--merge", "1", "2"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "remaining 10% are other sellers of unknown size" in out and "lower bound" in out
    assert main(["screen", "--shares", "50", "30", "20", "--merge", "1", "2"]) == 0
    assert "other sellers" not in capsys.readouterr().out


def test_cli_rejects_negative_draws(capsys):
    assert main(["simulate", str(EXAMPLE), "--draws", "-5"]) == 2
    assert "--draws" in capsys.readouterr().err


def test_non_numeric_case_values_are_case_errors_naming_the_key():
    data = minimal()
    data["products"][0]["share"] = "big"
    with pytest.raises(CaseError, match=r"share of A.*number"):
        parse_case(data)
    data = minimal()
    data["uncertainty"] = {"draws": 2.5}
    with pytest.raises(CaseError, match=r"draws.*whole number"):
        parse_case(data)
    data = minimal()
    data["merger"]["efficiency"] = True
    with pytest.raises(CaseError, match="efficiency"):
        parse_case(data)


def test_empty_model_list_is_a_case_error():
    data = minimal()
    data["models"] = {"include": []}
    with pytest.raises(CaseError, match="at least one demand form"):
        parse_case(data)


def test_pcaids_anchor_is_reported_not_silently_defaulted():
    data = minimal()
    data["products"][0]["margin"] = 0.4
    # A and B are the whole market: at an elasticity of -1 there is no finite merger price
    data["models"] = {"include": ["pcaids"], "pcaids": {"market_elasticity": -1.5}}
    out = analyze(parse_case(data), draws=0).simulation.outcomes[0]
    assert out.ok and out.calibration is not None
    assert any(note.startswith("anchored on A") for note in out.calibration.notes)


def test_memo_of_a_quick_case_names_firms_and_forms_correctly():
    q = quick_case([25, 20, 15, 12, 8], [1, 2, 3], 35, names=["A", "B", "C", "D", "E"])
    html = render_report(analyze(q.case, draws=0))
    assert "A, B and C" in html and "A and B and C" not in html
    assert "to PCAIDS" in html and "pcaids" not in html
    assert "border-left" not in html
    assert 'id="sensitivity-block"' in html and "Break-even efficiency" in html
    assert "$0" not in html  # no revenue: amounts are shares of sales, not zero dollars


# ------------------------------------------------------------------------------------- memo


def _memo(text, draws=0):
    import tomllib

    return " ".join(render_report(analyze(parse_case(tomllib.loads(text)), draws=draws)).split())


def test_memo_wording_follows_an_assumed_cost_saving():
    plain = quick_case([40, 35, 25], [2, 3], 30, revenue=100, revenue_unit="million")
    html = _memo(plain.toml)
    assert "before any efficiencies" in html and "prices <b>" not in html
    assert "prices rise by <b>6.8% to 14.9%</b> on average" in html
    some = _memo(
        quick_case([40, 35, 25], [2, 3], 30, revenue=100, efficiency=5).toml,
    )
    assert "before any efficiencies" not in some
    assert "after the assumed 5.0% cost saving" in some
    # a saving above the CMCR lowers prices: no "rise by -..." anywhere
    large = _memo(quick_case([40, 35, 25], [2, 3], 30, revenue=100, efficiency=25).toml)
    assert "prices fall by" in large and "a negative value is a gain" in large
    assert not re.search(r"(rise|increase) (by|of) <?b?>?-", large)
    near = _memo(quick_case([40, 35, 25], [2, 3], 30, efficiency=17.25).toml)
    assert "prices stay <b>unchanged</b> on average" in near
    assert "-0.0" not in near


def test_memo_lists_the_inputs_that_were_drawn():
    heinz = " ".join(render_report(analyze(load_case(EXAMPLE), draws=5)).split())
    assert (
        "over margins (+/-10 percentage points), the nesting parameter (0.1 to 0.7), the PCAIDS "
        "market elasticity (-1.5 to -0.5) and the diversion ratios of linear demand"
    ) in heinz
    quick = _memo(quick_case([40, 35, 25], [2, 3], 30).toml, draws=5)
    assert "over margins (+/-10 percentage points), the market elasticity (-1.5 to -0.5)" in quick
    assert "nesting parameter (" not in quick and "outside share (" not in quick
    outside = _memo(quick_case([40, 35, 25], [2, 3], 30, outside_share=10).toml, draws=5)
    assert (
        "the PCAIDS market elasticity (-1.5 to -0.5), the outside share (5.0% to 20.0%)" in outside
    )


def test_memo_shows_savings_per_product_and_implied_elasticities():
    html = " ".join(render_report(analyze(load_case(EXAMPLE), draws=0)).split())
    assert "Implied market elasticity: Logit -0.11, Nested logit -0.08" in html
    row = re.search(r"<h3>Synergies by demand form.*?<td>Logit</td>(.*?)</tr>", html)
    assert row and "7.6%" in row[1] and "8.4%" in row[1] and "<b>8.0%</b>" in row[1]
    assert "Other sellers" in html and "Outside good</td>" not in html
    assert "including at least one product sold by one of the merging firms" in html


def test_memo_gives_the_reason_where_no_break_even_exists():
    html = _memo(quick_case([60, 40], [1, 2], 30).toml)
    assert "no saving below 100% of marginal cost keeps the average price flat" in html


def test_notes_may_be_one_text():
    assert parse_case(minimal(assumptions={"notes": "one text"})).notes == ("one text",)
    with pytest.raises(CaseError, match="list of texts"):
        parse_case(minimal(assumptions={"notes": [1, 2]}))


@pytest.mark.parametrize(
    ("market", "message"),
    [
        ({"outside_share": 0.1, "market_elasticity": -1.0}, "either outside_share or market_ela"),
        ({"market_elasticity": 1.0, "other_sellers": 0.1}, "must be negative"),
        ({"market_elasticity": -1.0}, r"missing 0\.1 as other_sellers"),
        ({"other_sellers": 0.05}, r"missing 0\.05 as outside_share"),
        ({"other_sellers": 10}, "write 0.1"),
        ({"other_sellers": 0.1, "other_sellers_price": 0}, "must be positive"),
    ],
)
def test_market_shares_must_be_complete_and_consistent(market, message):
    with pytest.raises(CaseError, match=message):
        parse_case(minimal(market={"share_basis": "revenue", **market}))


def test_one_market_elasticity_holds_for_every_demand_form():
    data = minimal(market={"other_sellers": 0.1, "market_elasticity": -1.2})
    data["models"] = {"include": ["logit", "pcaids"]}
    assert parse_case(data).models[1].market_elasticity == -1.2
    data["models"]["pcaids"] = {"market_elasticity": -0.8}
    with pytest.raises(CaseError, match=r"-0\.8 here and -1\.2 in \[market\]"):
        parse_case(data)


def test_memo_highlights_nothing_if_all_forms_need_the_same_saving():
    html = _memo(quick_case([30, 25, 25, 20], [1, 2], 40).toml)
    exhibit = re.search(r'<section class="exh" id="exhibit-2">.*?</section>', html)[0]
    assert "Keeping prices flat takes average marginal-cost savings of 19.2%</h2>" in exhibit
    assert "depending on the demand form" not in exhibit
    assert "#c8102e" not in exhibit.lower() and "#f3d0d6" not in exhibit.lower()
    first = re.search(r'<section class="exh" id="exhibit-1">.*?</section>', html)[0]
    assert "#c8102e" in first.lower()  # price effects differ, the largest is marked


def test_memo_without_revenue_has_no_duplicate_columns_or_headings():
    html = _memo(quick_case([30, 25, 25, 20], [1, 2], 40).toml)
    welfare = re.search(r'<section id="welfare">.*?</section>', html)[0]
    assert "Share of pre-merger sales" not in welfare
    assert welfare.count("Consumer and producer surplus") == 1
    assert (
        "<h2>Consumer harm is 3.9% to 10.5% of the listed products&#x27; sales, before" in welfare
    )
    assert "equivalent to <b>6.4%</b> of the listed products' sales.</p>" in html
    assert "(% of the listed products" not in html
    money = _memo(quick_case([30, 25, 25, 20], [1, 2], 40, revenue=100).toml)
    assert "Share of pre-merger sales" in money


def test_memo_states_the_range_of_the_hhi_where_it_decides_a_reading():
    html = _memo(quick_case([20, 10], [1, 2], 40).toml)
    assert "HHI rises to between 900 and 5,800 and the merged firm holds 30.0%" in html
    assert "0 of 3 rule sets raise a presumption, 3 depend on the other sellers" in html
    assert "HHI rises from 4,765 to 5,301" in " ".join(
        render_report(analyze(load_case(EXAMPLE), draws=0)).split()
    )


def test_memo_quotes_the_eu_guidelines_with_their_exceptions():
    html = _memo(quick_case([40, 35, 25], [2, 3], 30).toml)
    assert "indicative of no anticompetitive effects, with exceptions (footnote 197)" in html
    assert "structures without concerns" not in html
