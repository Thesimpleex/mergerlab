"""The README commands and code run as printed, and all quoted numbers match docs/results.json."""

import contextlib
import io
import json
import re
import shlex
from pathlib import Path

import pytest

from mergerlab.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DETAILS = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
PAGES = ["docs/results.md", "docs/case-file.md", "docs/json.md", "docs/methodology.md"]
RESULTS = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))


def _blocks(lang: str, text: str = README) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", text, flags=re.S)


def test_first_command_prints_the_documented_lines(tmp_path, monkeypatch, capsys):
    command = _blocks("bash")[0].splitlines()[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "100")
    assert main(shlex.split(command)[1:]) == 0
    printed = " ".join(capsys.readouterr().out.split())
    for line in _blocks("text")[0].splitlines():
        for part in re.split(r" {4,}", line) if line.startswith("Price effects") else [line]:
            assert " ".join(part.split()) in printed, line


def test_listed_commands_exist():
    parser = build_parser()
    commands = re.findall(r"`mergerlab ([a-z]+)[^`]*`", README)
    assert set(commands) >= {"demo", "quick", "init", "simulate", "sensitivity", "remedies"}
    known = next(a for a in parser._actions if a.dest == "command").choices
    assert set(commands) <= set(known)


@pytest.mark.parametrize("name", ["README.md", *PAGES])
def test_links_and_pictures_point_to_existing_files_and_headings(name):
    page = ROOT / name
    text = page.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text)
    for target in targets:
        if target.startswith("http"):
            continue
        path, _, anchor = target.partition("#")
        file = (page.parent / path).resolve() if path else page
        assert file.exists(), target
        if anchor:
            headings = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), flags=re.M)
            slugs = [re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in headings]
            assert anchor in slugs, target


@pytest.mark.parametrize("page", ["README.md", "CHANGELOG.md", *PAGES])
def test_formulas_are_written_so_that_github_shows_them_unchanged(page):
    """Between plain dollar signs GitHub drops backslashes and reads underscores as emphasis."""
    text = (ROOT / page).read_text(encoding="utf-8")
    text, blocks = re.subn(r"^```math\n[^`$]+\n```$", "", text, flags=re.M)
    formulas = re.findall(r"\$`([^`]+)`\$", text)
    assert not [f for f in formulas if re.search(r"[<>&]", f)], "use \\lt and \\gt"
    rest = re.sub(r"^```.*?^```$|\$`[^`]+`\$|`[^`\n]+`", "", text, flags=re.S | re.M)
    assert "$" not in rest and "```" not in rest
    if page == "docs/methodology.md":
        assert blocks >= 20 and len(formulas) > 190


def test_quickstart_runs_and_prints_the_documented_output():
    code = _blocks("python")[0]
    expected = _blocks("text")[1]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(code, "README quickstart", "exec"), {})
    assert buffer.getvalue().strip() == expected.strip()


def test_convention_trap_snippet_runs():
    code = _blocks("python", DETAILS)[0]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(code, "convention trap", "exec"), {})
    out = buffer.getvalue()
    assert "0.375" in out
    assert "[0.16666667 0.12698413]" in out


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _other_forms() -> str:
    """Range of the average price change without nested logit."""
    forms = RESULTS["demand_forms"]["forms"]
    rest = [f["price_change_average"] for k, f in forms.items() if k != "nested_logit"]
    return f"{_pct(min(rest))} to {_pct(max(rest))}"


def _elasticities(digits: int = 2) -> dict[str, str]:
    forms = RESULTS["demand_forms"]["forms"]
    return {k: f"{f['implied_market_elasticity']:.{digits}f}" for k, f in forms.items()}


def test_implied_market_elasticities_are_quoted_everywhere():
    e = _elasticities()
    assert e["logit"] == e["linear"] and e["ces"] == e["pcaids"]
    methodology = (ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    quoted = (
        f"{e['logit']} for logit and linear demand, {e['nested_logit']} for nested logit and "
        f"{e['ces']} for CES and PCAIDS"
    )
    assert quoted.replace(" and -1", ", -1") in README
    assert quoted in DETAILS and quoted in " ".join(methodology.split())


def _headline_strings() -> list[str]:
    forms = RESULTS["demand_forms"]["forms"]
    trap = RESULTS["convention_trap"]
    gate = RESULTS["solver_gate"]
    mil = RESULTS["miller_reproduction"]
    koh = RESULTS["koh_first_order"]["rows"]
    orc = RESULTS["oracles"]
    dem = RESULTS["demand_forms"]
    out = [
        f"{dem['hhi_pre']:,.0f} to {dem['hhi_post']:,.0f} (+{dem['delta_hhi']:,.0f})",
        f"merged share is {_pct(dem['merged_share'])}",
        f"logit {_pct(forms['logit']['price_change_average'])}",
        f"CES {_pct(forms['ces']['price_change_average'])}",
        f"PCAIDS {_pct(forms['pcaids']['price_change_average'])}",
        f"linear {_pct(forms['linear']['price_change_average'])}",
        f"nested logit {_pct(forms['nested_logit']['price_change_average'])}",
        f"median is {_pct(dem['ensemble_p05_p50_p95'][1])}",
        f"{_pct(dem['ensemble_p05_p50_p95'][0])} to {_pct(dem['ensemble_p05_p50_p95'][2])}",
        f"{_pct(dem['cmcr_range'][0])} (CES) to {_pct(dem['cmcr_range'][1])} (nested logit)",
        f"{dem['synergy_range_musd'][0]:.1f} to {dem['synergy_range_musd'][1]:.1f} million USD",
        f"from {dem['harm_range_musd'][0]:.1f} (PCAIDS) to {dem['harm_range_musd'][1]:.1f}",
        f"{_pct(forms['nested_logit']['monte_carlo_failure_share'])} of its Monte Carlo",
        f"{_pct(dem['failure_share_overall'])} of the 5,000",
        f"Without nested logit the range is {_other_forms()}",
        f"Gerber margin of {_pct(forms['nested_logit']['implied_margins']['Gerber'], 0)}",
        f"{_pct(trap['cmcr_wrong_a'])} for A instead of the correct {_pct(trap['cmcr_correct_a'])}",
        f"(B: {_pct(trap['cmcr_wrong_b'])} instead of {_pct(trap['cmcr_correct_b'])})",
        f"between +{100 * gate['trace']['naive_max_increase'][-1]:.1f}%",
        f"+{100 * gate['trace']['naive_max_increase'][-2]:.1f}%",
        f"the equilibrium is +{100 * gate['trace']['pyblp_max_increase']:.1f}%",
        f"fails the residual gate in {gate['random']['naive_fails_gate']} "
        f"({_pct(gate['random']['naive_fail_share'], 0)})",
        f"{mil['redrawn_not_rationalisable']} non-rationalisable",
        f"{mil['mape']['upp_vs_logit'] * 100:.2f} percentage points (paper 0.6)",
        f"{mil['mape']['upp_vs_linear'] * 100:.2f} (paper 2.2)",
        f"{mil['mape']['foa_vs_logit'] * 100:.2f} percentage points under logit",
        f"{orc['pyblp']['max_rel_error']:.1e}",
        f"{orc['antitrust']['epstein_rubinfeld_max_abs_error_pct_points']:.1e}",
        f"{orc['antitrust']['werden_table1_max_abs_error_pct_points']:.1e}",
        f"{orc['antitrust']['logit_price_change_max_abs_error_pct_points']:.1e}",
    ]
    m = mil["medians_ours"]
    out += [
        f"HHI {m['hhi_pre']:,.0f} / {m['hhi_post']:,.0f} / change {m['delta_hhi']:,.0f}",
        f"upward pricing pressure {m['upp']:.3f}",
        f"logit price effect {m['effect_logit']:.3f}",
        f"linear {m['effect_linear']:.3f}",
    ]
    out.append(
        "consumer harm "
        + ", ".join(f"{r['harm_first_order_musd']:.2f}" for r in koh[:-1])
        + f" and {koh[-1]['harm_first_order_musd']:.2f} million USD"
    )
    shares = [r["first_order_share_of_simulated"] for r in koh]
    out.append(f"the formula captures {100 * min(shares):.0f}% to {100 * max(shares):.0f}%")
    ratios = [r["first_order_share_of_exact_rivals_fixed"] for r in koh]
    out.append("(ratios " + ", ".join(f"{x:.2f}" for x in ratios[:-1]) + f" and {ratios[-1]:.2f})")
    rs = [r["rival_response_share_of_simulated"] for r in koh]
    out.append(f"accounts for {100 * min(rs):.0f}% to {100 * max(rs):.0f}% of the full harm")
    g = [r["gerber_price_change_simulated"] for r in koh]
    out.append(f"(+{100 * min(g):.1f}% to +{100 * max(g):.1f}%)")
    out.append(f"only {koh[0]['curvature_gap_musd']:.1f} million USD of the gap at sigma = 1.5")
    nl = forms["nested_logit"]
    q = nl["failure_share_by_nesting_parameter_quartile"]
    out.append(
        f"from {100 * q[0]:.0f}% to {100 * q[1]:.0f}%, {100 * q[2]:.0f}% and {100 * q[3]:.0f}%"
    )
    out.append(
        f"{nl['nesting_parameter_mean_successful']:.2f} among successful draws against "
        f"{nl['nesting_parameter_mean_failed']:.2f}"
    )
    out.append(f"nested logit: {nl['monte_carlo_successful_draws']}")
    rnd = gate["random"]
    out.append(
        f"fails in {rnd['damped_fails_gate']} of the {rnd['markets']} "
        f"({_pct(rnd['damped_fail_share'])})"
    )
    cm15 = trap["market_elasticity_minus_1_5"]
    out.append(f"the quantity diversion is {cm15['quantity_diversion_ab_true']:.3f}, not the")
    out.append(f"{cm15['quantity_diversion_ab_via_revenue_conversion']:.3f} that")
    out.append(
        f"the CMCR is {_pct(cm15['cmcr_true'][0])} and {_pct(cm15['cmcr_true'][1])} for A and B, "
        f"against {_pct(cm15['cmcr_via_revenue_conversion'][0])} and "
        f"{_pct(cm15['cmcr_via_revenue_conversion'][1])}"
    )
    out.append(
        f"median error is {100 * mil['mape']['foa_linear_passthrough_vs_logit_truth']:.2f} and "
        f"{100 * mil['mape']['foa_logit_passthrough_vs_linear_truth']:.2f} percentage points"
    )
    ant = orc["antitrust"]
    out.append(f"{ant['pcaids_market_elasticity_max_abs_error_pct_points']:.1e} percentage points")
    out.append(f"{ant['share_diversion_cmcr_max_abs_error_pct_points']:.1e} percentage points")
    out.append(
        "("
        + ", ".join(f"{r['harm_simulated_musd']:.1f}" for r in koh[:-1])
        + f" and {koh[-1]['harm_simulated_musd']:.1f} million USD)"
    )
    return out


@pytest.mark.parametrize("needle", _headline_strings())
def test_details_page_matches_results(needle):
    assert needle in DETAILS


def _sensitivity_strings() -> list[str]:
    sens = RESULTS["sensitivity"]
    rows = {(r["input"], r["kind"]): r for r in sens["rows"]}
    be = {b["kind"]: b for b in sens["break_even"]}
    sigma = rows["sigma", "nested_logit"]
    logit, nested = rows["margin:Heinz", "logit"], rows["margin:Heinz", "nested_logit"]
    div = rows["diversion", "linear"]
    effect, limit = "average_price_change", "limit_average_price_change"
    heinz, beech = (be["logit"]["price_change_at_break_even"][k] for k in ("Heinz", "Beech-Nut"))
    return [
        f"from {_pct(sigma['low'][effect])} at {sigma['low']['value']:.2f} to "
        f"{_pct(sigma['high'][limit])} at {sigma['high']['limit_value']:.2f}",
        f"from {_pct(logit['low'][effect])} to {_pct(logit['high'][effect])} under logit",
        f"from {_pct(nested['low'][effect])} to {_pct(nested['high'][limit])} under nested logit, "
        f"where {_pct(nested['high']['limit_value'])} is the last margin",
        f"({_pct(div['low']['value'], 0)} to {_pct(div['high']['value'], 0)}) the effect under "
        f"linear demand runs from {_pct(div['low'][effect])} to {_pct(div['high'][effect])}",
        f"is {_pct(be['logit']['uniform_saving'])} under logit and linear, "
        f"{_pct(be['nested_logit']['uniform_saving'])} under nested logit, "
        f"{_pct(be['ces']['uniform_saving'])} under CES and {_pct(be['pcaids']['uniform_saving'])}",
        f"(logit: {_pct(be['logit']['cmcr']['Heinz'])} for Heinz, "
        f"{_pct(be['logit']['cmcr']['Beech-Nut'])} for Beech-Nut)",
        f"falls by {_pct(-heinz, 2)} and the Beech-Nut price rises by {_pct(beech, 2)}",
    ]


@pytest.mark.parametrize("needle", _sensitivity_strings())
def test_sensitivity_section_matches_results(needle):
    assert needle in DETAILS


def test_break_even_rounds_to_the_average_cmcr_as_stated():
    for b in RESULTS["sensitivity"]["break_even"]:
        assert _pct(b["uniform_saving"]) == _pct(b["cmcr_average"])


def _readme_strings() -> list[str]:
    dem = RESULTS["demand_forms"]
    forms = dem["forms"]
    trap, gate = RESULTS["convention_trap"], RESULTS["solver_gate"]
    mape = RESULTS["miller_reproduction"]["mape"]
    rival = [r["rival_response_share_of_simulated"] for r in RESULTS["koh_first_order"]["rows"]]
    orc = RESULTS["oracles"]
    lo, mid, hi = dem["ensemble_p05_p50_p95"]
    fails = sum(not s["naive_passes_gate"] for s in gate["scenarios"])
    sigma = next(r for r in RESULTS["sensitivity"]["rows"] if r["input"] == "sigma")
    return [
        f"{_pct(dem['point_range'][0])} (linear) to {_pct(dem['point_range'][1])} (nested logit)",
        f"is {_pct(lo)} to {_pct(hi)}, with a median of {_pct(mid)}",
        f"{_pct(dem['cmcr_range'][0])} (CES) to {_pct(dem['cmcr_range'][1])} (nested logit), or "
        f"{dem['synergy_range_musd'][0]:.1f} to {dem['synergy_range_musd'][1]:.1f} million USD",
        f"{_pct(forms['nested_logit']['monte_carlo_failure_share'])} of its Monte Carlo",
        f"Above {sigma['high']['limit_value']:.2f} nested logit cannot be calibrated",
        f"from {_pct(sigma['low']['average_price_change'])} to "
        f"{_pct(sigma['high']['limit_average_price_change'])}",
        f"the other four give {_other_forms()}",
        f"{_pct(trap['cmcr_correct_a'])} into {_pct(trap['cmcr_wrong_a'])}",
        f"in {fails} of {len(gate['scenarios'])} reference scenarios and in "
        f"{gate['random']['naive_fails_gate']} of {gate['random']['markets']} random",
        f"median {100 * mape['upp_vs_logit']:.2f} percentage points under logit demand",
        f"{100 * mape['upp_vs_linear']:.2f} under linear demand",
        f"{100 * min(rival):.0f}% to {100 * max(rival):.0f}% of the simulated harm",
        f"deviation {orc['pyblp']['max_rel_error']:.1e}",
        f"{orc['antitrust']['epstein_rubinfeld_max_abs_error_pct_points']:.1e} percentage points",
        f"{orc['antitrust']['werden_table1_max_abs_error_pct_points']:.1e}",
        f"{orc['antitrust']['logit_price_change_max_abs_error_pct_points']:.1e}",
    ]


@pytest.mark.parametrize("needle", _readme_strings())
def test_readme_number_matches_results(needle):
    assert needle in README
