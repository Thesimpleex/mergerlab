"""Commands as a user types them: output, exit codes, JSON documents and error messages."""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from mergerlab import __version__
from mergerlab.cli import TEMPLATES, build_parser, bundled_case_text, main

ROOT = Path(__file__).parents[1]
QUICK = "quick --shares 30 25 20 15 --merge 1 2 --margin 40"


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run a command line in an empty directory; return exit code, stdout and stderr."""
    monkeypatch.chdir(tmp_path)

    def call(line, columns=120):
        monkeypatch.setenv("COLUMNS", str(columns))
        try:
            code = main(shlex.split(line))
        except SystemExit as exc:  # raised by argparse
            code = int(exc.code or 0)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return call


# ------------------------------------------------------------------------------ start and help


def test_no_arguments_prints_commands_that_all_work_in_the_order_given(run):
    code, out, err = run("")
    assert code == 0 and err == ""
    commands = [ln.strip() for ln in out.splitlines() if ln.startswith("  mergerlab ")]
    commands = [re.split(r"\s{2,}", c)[0].removeprefix("mergerlab ") for c in commands]
    assert {c.split()[0] for c in commands} == {
        "demo", "quick", "screen", "init", "simulate", "sensitivity", "remedies",
    }  # fmt: skip
    for c in commands:
        extra = " --draws 5" if c.startswith(("demo", "simulate")) else ""
        code, out, err = run(c + extra)
        assert code == 0 and len(out) > 80 and "Traceback" not in err, c


def test_every_command_has_a_description_and_an_example(run):
    parser = build_parser()
    commands = next(a for a in parser._actions if a.dest == "command").choices
    assert set(commands) == {
        "demo", "quick", "init", "simulate", "sensitivity", "remedies", "screen",
    }  # fmt: skip
    for name in commands:
        code, out, _ = run(f"{name} --help")
        assert code == 0
        assert f"mergerlab {name}" in out.split("Examples:")[1], name
        assert len(out.split("\n\n")[1]) > 40, name


def test_version(run):
    code, out, _ = run("--version")
    assert (code, out.strip()) == (0, f"mergerlab {__version__}")


# ------------------------------------------------------------------------------ demo and init


def test_demo_runs_the_bundled_case_from_an_empty_directory(run):
    code, out, err = run("demo --draws 20")
    assert code == 0 and err == ""
    assert "Heinz / Beech-Nut" in out and "+15.2%" in out
    assert list(Path().iterdir()) == []


def test_examples_are_identical_to_the_bundled_cases():
    for name in TEMPLATES:
        text = bundled_case_text(name)
        assert (ROOT / "examples" / TEMPLATES[name]).read_text(encoding="utf-8") == text
    assert {p.name for p in (ROOT / "examples").glob("*.toml")} == set(TEMPLATES.values())


@pytest.mark.parametrize("template", list(TEMPLATES))
def test_init_writes_a_case_that_runs_unchanged(run, template):
    code, out, _ = run(f"init sub/my.toml --template {template}")
    assert code == 0 and f"{Path('sub/my.toml')} written" in out
    if template != "heinz":
        assert "ypothetical" in out
        assert "ypothetical" in Path("sub/my.toml").read_text(encoding="utf-8")
    for line in re.findall(r"^  mergerlab (.*)$", out, flags=re.M):
        extra = " --draws 10" if line.startswith("simulate") else ""
        code, out, err = run(line.replace("\\", "/") + extra)  # shlex drops backslashes
        assert code == 0 and err == "" and len(out) > 500


def test_init_and_save_never_overwrite_without_force(run):
    Path("case.toml").write_text("mine", encoding="utf-8")
    for line in ("init", f"{QUICK} --save case.toml"):
        code, out, err = run(line)
        assert code == 2 and out == ""
        assert "case.toml already exists" in err and "--force" in err
        assert Path("case.toml").read_text(encoding="utf-8") == "mine"
    assert run("init --force")[0] == 0
    assert Path("case.toml").read_text(encoding="utf-8") == bundled_case_text("starter")


# ------------------------------------------------------------------------- terminal output


@pytest.mark.parametrize("columns", [60, 80, 104, 160])
def test_output_stays_within_the_terminal_and_is_not_cut(run, columns):
    run("init brands.toml --template multi-product")
    run("init heinz.toml --template heinz")
    for line in (
        QUICK,
        "demo --draws 10",
        "sensitivity heinz.toml",
        "remedies brands.toml",
        "screen --shares 30 25 20 --merge 1 2",
    ):
        code, out, _ = run(line, columns)
        assert code == 0
        assert "\u2026" not in out, line  # rich marks truncated cells with an ellipsis
        longest = max(len(x.rstrip()) for x in out.splitlines())
        assert longest <= columns, (line, longest)


def test_sensitivity_prints_effects_scale_and_unreachable_ends(run):
    run("init heinz.toml --template heinz")
    code, out, _ = run("sensitivity heinz.toml")
    assert code == 0
    row = next(ln for ln in out.splitlines() if ln.startswith("Nesting parameter"))
    assert "+6.8%" in row and "\u00d7 +23.7%" in row
    assert "cannot be calibrated" in out and "Gerber" in out
    assert re.search(r"0% +10% +20% +30%", out)
    assert "Break-even efficiency" in out and "CMCR" in out


def test_quick_prints_every_assumption_and_the_forms_left_out(run):
    _, out, _ = run("quick --shares 40 35 25 --merge 2 3 --margin 30")
    assert "Assumptions behind these numbers" in out and "Needs one more assumption" in out
    assert "--market-elasticity" in out and "across 4 demand forms" in out
    assert "Market elasticity: -1 under every demand form." in out
    assert "17.2% on average" in out


def test_quick_shows_the_saving_per_product_where_it_fits(run):
    wide = run(QUICK, 120)[1]
    assert "CMCR Firm 1" in wide and "CMCR Firm 2" in wide and "--json shows" not in wide
    narrow = run(QUICK, 80)[1]
    assert "CMCR Firm 1" not in narrow
    assert "CMCR of each product: a wider terminal or --json shows them." in narrow
    d = json.loads(run(f"{QUICK} --json")[1])
    assert set(d["forms"][0]["cmcr"]) == {"Firm 1", "Firm 2"}


def test_implied_market_elasticities_are_printed_where_they_differ(run):
    out = " ".join(run("demo --draws 0")[1].split())
    assert (
        "Implied market elasticity: Logit -0.11, Nested logit -0.08, CES -1.08, Linear -0.11, "
        "PCAIDS -1.08"
    ) in out


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_output_survives_an_encoding_without_the_marks(tmp_path, encoding):
    """As on Windows when output goes to a file."""
    env = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"}

    def call(line):
        command = [sys.executable, "-m", "mergerlab.cli", *shlex.split(line)]
        done = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, check=False)
        assert done.returncode == 0, done.stderr
        return done.stdout.decode(encoding)

    call("init my_case.toml")
    out = call("sensitivity my_case.toml")
    assert "o base case" in out and "=" in out and "EUR" in out.replace("\u20ac", "EUR ")
    call("simulate my_case.toml --draws 5")
    text = call(f"{QUICK} --names \u0141\u00f3d\u017a B C D --json")
    assert text.isascii()
    assert json.loads(text)["market"]["products"][0]["name"] == "\u0141\u00f3d\u017a"


def test_remedies_without_a_choice_explains_and_exits_one(run):
    run("init")
    code, out, err = run("remedies case.toml")
    assert code == 1 and out == ""
    assert "nothing to divest" in err and "--template multi-product" in err
    code, out, err = run("remedies case.toml --json")
    assert code == 1 and json.loads(out)["nothing_to_divest"] is True


# -------------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("line", "parts"),
    [
        ("simulate nope.toml", ["nope.toml: no such file", "mergerlab init nope.toml"]),
        ("simulate cse.toml", ["no such file", "did you mean 'case.toml'"]),
        ("simulate", ["which case file"]),
        ("simulate .", ["is a folder"]),
        ("simulat case.toml", ["unknown command 'simulat'", "did you mean 'simulate'"]),
        ("simulate case.toml --drwas 5", ["unknown argument '--drwas'", "'--draws'"]),
        ("simulate case.toml --draws x", ["--draws", "not a whole number"]),
        ("simulate case.toml --json other.toml", ["would write results over a case file"]),
        ("simulate case.toml --report case.toml/x.html", ["--report", "is a file, not a folder"]),
        ("init new.toml --template startr", ["unknown --template", "did you mean 'starter'"]),
        ("quick --shares 30 25 --merge 1 2", ["required: --margin"]),
        ("quick --shares 30 25 --merge 1 2 --margin 0.4", ["did you mean 40"]),
        ("quick --shares .3 .25 --merge 1 2 --margin 40", ["did you mean 30 25"]),
        ("quick --shares 30 25 --merge 1 3 --margin 40", ["between 1 and 2 (got 3)"]),
        ("quick --shares 80 45 --merge 1 2 --margin 40", ["at most 100 (got 125)"]),
        ("screen --shares 17,4 30 --merge 1 2", ["'17,4' is not a number", "did you mean 17.4"]),
        ("screen --shares 30% 20 --merge 1 2", ["did you mean 30?"]),
        ("screen --shares 30,25,20 --merge 1 2", ["separate values with spaces: 30 25 20"]),
        ("simulate case.toml --seed -1", ["--seed must be 0 or a positive number (got -1)"]),
        ("simulate case.toml --report x --json x", ["--report and --json both write to x"]),
        (f"{QUICK} --market-elasticity -3", ["--market-elasticity", "weaker than -2.5"]),
    ],
)
def test_bad_input_gives_one_line_and_exit_code_two(run, line, parts):
    run("init")
    code, out, err = run(line, columns=60)
    assert code == 2 and out == ""
    assert err.count("\n") == 1 and err.startswith("mergerlab")
    assert "Errno" not in err and "Traceback" not in err
    for part in parts:
        assert part in err


@pytest.mark.parametrize("error", [IsADirectoryError(21, "x"), PermissionError(13, "x")])
def test_a_folder_is_named_as_such_whatever_the_system_raises(run, monkeypatch, error):
    """Windows raises PermissionError when a folder is read, other systems IsADirectoryError."""

    def refuse(path):
        raise error

    run("init")
    monkeypatch.setattr("mergerlab.cli.load_case", refuse)
    assert "is a folder; give the path of a .toml case file" in run("simulate .")[2]
    assert "case.toml: cannot be read (x)" in run("simulate case.toml")[2]


@pytest.mark.parametrize(
    ("old", "new", "parts"),
    [
        ("margin = 0.25", "margn = 0.25", ["unknown key 'margn'", "'Heinz'", "'margin'"]),
        ("[merger]", "[mergr]", ["unknown section 'mergr'", "did you mean 'merger'"]),
        ("share = 0.174", "share = 17.4", ["share of Heinz", "write 0.174"]),
        ('"Beech-Nut"]', '"Beechnut"]', ["unknown owner 'Beechnut'", "'Beech-Nut'"]),
        ("seed = 1", "seed = ", ["invalid TOML"]),
        ("seed = 1", "seed = 1\nmargin = 0.3", ["unknown key 'margin'", "belongs in"]),
        ("seed = 1", "seed = -1", ["seed must be 0 or a positive number"]),
        ("share = 0.174", "share = -0.174", ["share of Heinz is -0.174", "must be positive"]),
        ('period = "per year"', "revenue = 5.0", ["'revenue' belongs in [market]"]),
        ("other_sellers = 0.022", "other_sellers = 0.03", ["other_sellers must sum to 1"]),
        ("other_sellers = 0.022", "market_elasticity = -1.0", ["state the missing 0.022 as"]),
        (
            'products = ["Heinz", "Beech-Nut"]',
            'products = ["Gerbr"]',
            ["not in [[products]]: 'Gerbr'", "did you mean 'Gerber'"],
        ),
        (
            'products = ["Heinz", "Beech-Nut"]',
            'products = ["Gerber"]',
            ["must own a product of a merging firm", "'Heinz', 'Beech-Nut'"],
        ),
    ],
)
def test_case_file_errors_name_file_line_and_remedy(run, old, new, parts):
    text = bundled_case_text("heinz")
    assert text.count(old) >= 1
    broken = text.replace(old, new, 1)
    Path("bad.toml").write_text(broken, encoding="utf-8")
    line = broken[: broken.index(new)].count("\n") + 1 + new.count("\n")
    code, out, err = run("simulate bad.toml")
    assert code == 2 and out == "" and err.count("\n") == 1
    assert err.startswith(f"mergerlab: bad.toml, line {line}: "), err
    for part in parts:
        assert part in err, err


# ---------------------------------------------------------------------------------- JSON

NAMED = {"price_change", "cmcr", "implied_margins", "price_change_at_break_even", "parameters"}


def key_paths(value, path=""):
    """Paths of all leaves; product and parameter names are written as ``{name}``."""
    if isinstance(value, dict):
        named = path.rsplit(".", 1)[-1] in NAMED
        for k, v in value.items():
            yield from key_paths(v, f"{path}.{'{name}' if named else k}".lstrip("."))
    elif isinstance(value, list):
        for v in value:
            yield from key_paths(v, path + "[]")
    else:
        yield path, value


def documented():
    """Key paths of every command in ``docs/json.md``, blocks expanded."""
    text = (ROOT / "docs" / "json.md").read_text(encoding="utf-8")
    text, block_text = text.split("\n## Blocks\n")
    blocks = {
        part.split("\n")[0].strip(): re.findall(r"`([a-z_\[\].{}0-9]+)`", _keys_only(part))
        for part in block_text.split("\n### ")[1:]
    }
    out = {}
    for part in text.split("\n## ")[1:]:
        name, body = part.split("\n", 1)
        keys = []
        for item in re.split(r"\n- ", "\n" + body)[1:]:
            item = item.split("\n\n")[0]
            block = re.search(r"block \*\*(\w+)\*\*", item)
            names = re.findall(r"`([^`]+)`", _keys_only("- " + item))
            if block:
                keys += [f"{names[0]}.{k}" for k in blocks[block.group(1)]]
            else:
                keys += names
        out[name.strip()] = set(keys)
    common = out["Keys of every document"]
    out["quick"] |= out["simulate"]
    return {k: out[k] | common for k in ("screen", "simulate", "quick", "sensitivity", "remedies")}


def _keys_only(markdown):
    """Drop explanations: text after a colon and values in parentheses."""
    items = re.split(r"\n- ", "\n" + markdown)
    return "\n".join(re.sub(r"\([^)]*\)", "", re.split(r":\s", i, maxsplit=1)[0]) for i in items)


def test_json_documents_have_exactly_the_documented_keys(run):
    run("init heinz.toml --template heinz")
    run("init brands.toml --template multi-product")
    lines = {
        "screen": ["screen --shares 30 25 20 --merge 1 2"],
        "simulate": ["simulate heinz.toml --draws 5", "demo --draws 0"],
        "quick": [QUICK, f"{QUICK} --revenue 100"],
        "sensitivity": ["sensitivity heinz.toml"],
        "remedies": ["remedies brands.toml"],
    }
    docs = documented()
    for command, calls in lines.items():
        seen = set()
        for line in calls:
            code, out, err = run(f"{line} --json")
            assert code == 0 and err == "", line
            document = json.loads(out)  # nothing but the document on standard output
            assert document["schema"] == f"mergerlab.{command}.v1"
            assert document["version"] == __version__ and document["command"] == command
            for path, value in key_paths(document):
                if value is None and path not in docs[command]:
                    assert any(k.startswith(path) for k in docs[command]), path  # empty object
                else:
                    assert path in docs[command], f"{command}: {path} is not documented"
                    seen.add(path)
        optional = {k for k in docs[command] if k.split(".")[0] in ("ensemble", "monte_carlo")}
        optional |= {k for k in docs[command] if "_band" in k or "monopolist" in k}
        optional |= {k for k in docs[command] if ".monte_carlo" in k}
        missing = docs[command] - seen - (optional if command == "quick" else set())
        assert missing == set(), f"{command}: documented but absent"


def test_json_values_agree_with_the_terminal_and_the_library(run):
    run("init heinz.toml --template heinz")
    d = json.loads(run("simulate heinz.toml --draws 0 --json")[1])
    logit = next(f for f in d["forms"] if f["kind"] == "logit")
    out = run("simulate heinz.toml --draws 0")[1]
    assert f"{100 * logit['average_price_change']:+.1f}%" in out
    assert f"${logit['consumer_harm']:.1f}m" in out
    assert logit["consumer_harm_share_of_sales"] == pytest.approx(logit["consumer_harm"] / 865)
    q = json.loads(run(f"{QUICK} --json")[1])
    assert q["forms"][0]["consumer_harm"] is None and q["market"]["revenue"] is None
    assert 0 < q["forms"][0]["consumer_harm_share_of_sales"] < 1


def test_json_to_a_file_keeps_the_normal_output(run):
    code, out, err = run(f"{QUICK} --json out/result.json")
    assert code == 0 and "Price effects by demand form" in out
    assert str(Path("out/result.json")) in err
    assert json.loads(Path("out/result.json").read_text(encoding="utf-8"))["command"] == "quick"


def test_json_option_may_stand_before_the_case_file(run):
    run("init")
    code, out, _ = run("simulate --draws 0 --json case.toml")
    assert code == 0 and json.loads(out)["command"] == "simulate"
    assert Path("case.toml").read_text(encoding="utf-8") == bundled_case_text("starter")


def test_a_saving_above_one_hundred_percent_is_called_impossible(run):
    _, out, _ = run("quick --shares 50 40 10 --merge 1 2 --margin 40 --market-elasticity -.6")
    assert "none, it would exceed 100%" in out and "cannot be achieved" in out
    _, out, _ = run("quick --shares 30 25 20 15 --merge 1 2 --margin 95 --outside-share 10")
    assert "to above 100%" in out
    assert "cannot be achieved" not in run(QUICK)[1]


def _memo(run, line):
    """Text of the memo of a ``quick`` case, without charts and tags."""
    assert run(f"{line} --save m.toml --force")[0] == 0
    assert run("simulate m.toml --draws 0 --report m.html")[0] == 0
    html = re.sub(r"<style>.*?</style>|<svg.*?</svg>", "", _read("m.html"), flags=re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", html).split()).replace(" .", ".")


def _read(name):
    return Path(name).read_text(encoding="utf-8")


def test_the_memo_does_not_present_an_impossible_saving_as_an_amount(run):
    memo = _memo(run, "quick --shares 50 40 10 --merge 1 2 --margin 40 --market-elasticity -.6")
    assert "none marginal-cost saving that keeps prices flat: it would exceed 100%" in memo
    assert "No marginal-cost saving keeps prices flat: it would have to exceed 100% on" in memo
    assert "No marginal-cost saving keeps prices flat: it would have to exceed 100% Comp" in memo
    assert "savings of" not in memo
    line = "quick --shares 30 25 20 15 --merge 1 2 --margin 95 --outside-share 10 --revenue 80"
    memo = _memo(run, line)
    low = re.search(r"from ([\d.]+%) to above 100%: marginal-cost savings, on average,", memo)
    assert low is not None
    assert f"requires marginal-cost savings of {low[1]} to above 100% on average" in memo
    assert f"takes average marginal-cost savings of {low[1]} to above 100%, depending" in memo
    assert "would keep prices flat, or" not in memo and "merging products, or" not in memo


def test_the_memo_counts_a_single_demand_form_in_the_singular(run):
    run(f"{QUICK} --save one.toml")
    text = _read("one.toml").replace('"logit", "ces", "linear", "pcaids"', '"logit"')
    Path("one.toml").write_text(text, encoding="utf-8")
    run("simulate one.toml --draws 0 --report one.html")
    assert "one demand forms" not in _read("one.html")
    assert "under one demand form calibrated to the same data" in _read("one.html")


def test_a_merger_to_monopoly_reports_the_forms_without_a_finite_equilibrium(run):
    code, out, _ = run("quick --shares 60 40 --merge 1 2 --margin 30")
    assert code == 0 and "across 2 demand forms" in out
    for form in ("CES", "PCAIDS"):
        assert f"{form}: solver failed. Prices rise without bound" in out
    run("quick --shares 60 40 --merge 1 2 --margin 30 --save case.toml")
    text = (
        Path("case.toml")
        .read_text(encoding="utf-8")
        .replace('"logit", "ces", "linear", "pcaids"', '"pcaids"')
    )
    Path("case.toml").write_text(text, encoding="utf-8")
    code, out, err = run("simulate case.toml --draws 0")
    assert code == 1 and "no demand form could be calibrated and solved" in err


def test_a_product_that_would_be_withdrawn_is_named(run):
    code, out, _ = run("quick --shares 80 4 16 --merge 1 2 --margin 60 --outside-share 10")
    assert code == 0
    assert "Linear: corner solution. Firm 2 would be withdrawn from sale" in " ".join(out.split())


# ----------------------------------------------------- readings that depend on unknown sizes


def test_screen_gives_no_all_clear_if_the_other_sellers_decide(run):
    code, out, _ = run("screen --shares 20 10 --merge 1 2")
    text = " ".join(out.split())
    assert code == 0 and text.count("depends on other sellers") == 3
    assert "900 after the merger if they are many and small, 5,800 if they are one firm" in text
    assert "no presumption at 900, presumption triggered at 5,800" in text
    d = json.loads(run("screen --shares 20 10 --merge 1 2 --json")[1])
    assert d["concentration"]["hhi_post"] == pytest.approx(900)
    assert d["concentration"]["hhi_post_upper_bound"] == pytest.approx(5800)
    us = d["screens"][0]
    assert us["status"] == "depends_on_others"
    assert us["status_at_lower_bound"] == "no_presumption"
    assert us["status_at_upper_bound"] == "presumed_harmful"
    full = json.loads(run("screen --shares 40 35 25 --merge 1 2 --json")[1])
    assert full["concentration"]["hhi_post_upper_bound"] == full["concentration"]["hhi_post"]
    assert {s["status_at_upper_bound"] == s["status"] for s in full["screens"]} == {True}


def test_simulate_and_demo_state_what_other_sellers_do_to_the_result(run):
    out = " ".join(run("demo --draws 0")[1].split())
    assert "Other sellers keep their prices, which understates the price effect" in out
    assert "5,301 after the merger if they are many and small, 5,306 if they are one firm" in out
    out = " ".join(run("quick --shares 30 25 --merge 1 2 --margin 40")[1].split())
    assert "if they raised them as well, prices would rise further" in out


def test_the_direction_for_other_sellers_follows_the_assumed_saving(run):
    line = "quick --shares 30 25 --merge 1 2 --margin 40 --efficiency"
    texts = {}
    for saving in (1, 19, 40):
        out = " ".join(run(f"{line} {saving} --save s{saving}.toml")[1].split())
        assert "they would move theirs in the same direction" in out and "rise further" not in out
        texts[saving] = " ".join(run(f"simulate s{saving}.toml --draws 0")[1].split())
    assert "if they raised them as well, prices would rise further" in texts[1]
    assert "keep their prices; their response to the merger is not simulated" in texts[19]
    assert "if they lowered them as well, prices would fall further" in texts[40]


def test_hhi_bounds_that_round_to_the_same_number_are_told_apart(run):
    out = " ".join(run("screen --shares 13 8 17 16 18 6 21.3 --merge 1 2")[1].split())
    assert "no presumption at 1,799.7, presumption triggered at 1,800.2" in out
    assert "1,799.7 after the merger if they are many and small, 1,800.2 if they are one" in out
    memo = _memo(run, "quick --shares 13 8 17 16 18 6 21.3 --merge 1 2 --margin 30")
    assert "HHI rises to between 1,799.7 and 1,800.2 and the merged firm" in memo
    assert "HHI of 1,799.7 (many small sellers), presumption triggered at 1,800.2" in memo
    assert "Moderately concentrated (post-merger HHI 1,800) with" in memo


MARGINS = """
[market]
market_elasticity = -1.0
[[products]]
name = "A"
share = 0.40
margin = 0.20
[[products]]
name = "B"
share = 0.35
margin = 0.45
[[products]]
name = "C"
share = 0.25
margin = 0.30
[merger]
parties = ["B", "C"]
[models]
include = ["logit", "ces", "linear", "pcaids"]
[models.pcaids]
product = "B"
[hypothetical_monopolist]
products = ["A", "B", "C"]
"""


def test_market_elasticity_is_listed_by_form_where_linear_demand_misses_it(run):
    Path("m.toml").write_text(MARGINS, encoding="utf-8")
    out = " ".join(run("simulate m.toml --draws 0 --report m.html")[1].split())
    assert "Market elasticity: Logit -1.00, CES -1.00, Linear -1.16, PCAIDS -1.00." in out
    assert "under every demand form" not in out
    html = " ".join(Path("m.html").read_text(encoding="utf-8").split())
    assert "and, except for linear demand, to the same market elasticity" in html
    assert "Linear demand fits every stated margin, so its market elasticity differs" in html


def test_the_logit_with_the_outside_share_from_margins_is_named_if_it_misses(run):
    text = MARGINS.replace('"logit", ', '"logit", "logit_alm", ')
    for old, new in (("0.20", "0.3000"), ("0.45", "0.2898"), ("0.30\n", "0.2713\n")):
        assert text.count(f"margin = {old}") == 1
        text = text.replace(f"margin = {old}", f"margin = {new}")
    Path("m.toml").write_text(text.replace('"linear", ', ""), encoding="utf-8")
    out = " ".join(run("simulate m.toml --draws 0 --report m.html")[1].split())
    name = "Logit (outside share from margins)"
    assert f"Market elasticity: Logit -1.00, {name} -1.92, CES -1.00, PCAIDS -1.00. The" in out
    assert "finds that share from the margins, so its market elasticity differs from the" in out
    html = " ".join(_read("m.html").split())
    exception = "except for the logit with the outside share from margins"
    assert f"and, {exception}, to the same market elasticity" in html
    Path("m.toml").write_text(text.replace("0.2898", "0.45"), encoding="utf-8")
    run("simulate m.toml --draws 0 --report m.html")
    assert f"{exception} and linear demand, to" in " ".join(_read("m.html").split())


def test_monopolist_test_keeps_every_demand_form(run):
    Path("m.toml").write_text(MARGINS, encoding="utf-8")
    out = " ".join(run("simulate m.toml --draws 0 --report m.html")[1].split())
    assert "3 of 4 demand forms pass the 5% SSNIP test" in out
    assert "without bound under CES and PCAIDS; not determined for Linear" in out
    html = " ".join(Path("m.html").read_text(encoding="utf-8").split())
    assert "Three of four demand forms support A, B and C as a relevant market" in html
    assert html.count("without bound</td>") == 2 and "Not determined" in html
    d = json.loads(run("simulate m.toml --draws 0 --json")[1])
    tests = {f["kind"]: f["hypothetical_monopolist"] for f in d["forms"]}
    assert all(t is not None for t in tests.values())
    for kind in ("ces", "pcaids"):
        assert tests[kind]["passes"] is True and tests[kind]["status"] == "unbounded"
        assert tests[kind]["max_price_increase"] == "unbounded" and tests[kind]["message"]
    assert tests["linear"]["passes"] is None and tests["linear"]["status"] == "corner_solution"
    assert tests["logit"]["status"] == "ok" and tests["logit"]["message"] is None


def test_monopolist_test_covers_forms_whose_merger_has_no_equilibrium(run):
    run("quick --shares 60 40 --merge 1 2 --margin 30 --market-elasticity -.8 --save m.toml")
    text = _read("m.toml") + '\n[hypothetical_monopolist]\nproducts = ["Firm 1", "Firm 2"]\n'
    Path("m.toml").write_text(text, encoding="utf-8")
    out = " ".join(run("simulate m.toml --draws 0 --report m.html")[1].split())
    assert "4 of 4 demand forms pass the 5% SSNIP test" in out
    assert "without bound under CES and PCAIDS" in out
    assert "Every demand form supports Firm 1 and Firm 2 as a relevant market" in _read("m.html")
    forms = json.loads(run("simulate m.toml --draws 0 --json")[1])["forms"]
    status = {f["kind"]: (f["status"], f["hypothetical_monopolist"]["status"]) for f in forms}
    assert status["logit"] == ("ok", "ok") and status["ces"] == ("solver_failed", "unbounded")


def test_unequal_prices_explain_the_two_pairs_of_savings(run):
    line = "quick --shares 30 25 25 20 --merge 1 2 --margin 40"
    note = "Logit and linear demand apply this to units, CES and PCAIDS to sales."
    assert note not in " ".join(run(line)[1].split())
    assert note in " ".join(run(f"{line} --prices 1 2.5 0.6 1.4")[1].split())
    d = json.loads(run(f"{line} --prices 1 2.5 0.6 1.4 --json")[1])
    cmcr = {f["kind"]: f["cmcr_average"] for f in d["forms"]}
    assert cmcr["logit"] == pytest.approx(cmcr["linear"]) != pytest.approx(cmcr["ces"], rel=0.1)
    assert cmcr["ces"] == pytest.approx(cmcr["pcaids"])


def test_results_far_from_the_data_carry_a_warning(run):
    warning = "Increases above 50% lie far outside the range of prices"
    assert warning in " ".join(run("quick --shares 50 48 --merge 1 2 --margin 40")[1].split())
    assert warning not in " ".join(run(QUICK)[1].split())
    run("quick --shares 50 48 --merge 1 2 --margin 40 --save near.toml")
    run("simulate near.toml --draws 0 --report near.html")
    assert warning in " ".join(Path("near.html").read_text(encoding="utf-8").split())


def test_a_case_file_of_the_first_release_points_to_the_new_key(run):
    """PCAIDS leaves an outside share out of the market; the screens count it as sellers."""
    run("init heinz.toml --template heinz")
    text = Path("heinz.toml").read_text(encoding="utf-8")
    old = text.replace("other_sellers_price", "outside_price").replace(
        "other_sellers = ", "outside_share = "
    )
    Path("old.toml").write_text(old, encoding="utf-8")
    hint = "if it stands for sellers in the market, state it as other_sellers"
    before = " ".join(run("simulate old.toml --draws 0")[1].split())
    after = " ".join(run("simulate heinz.toml --draws 0")[1].split())
    assert hint in before and hint not in after
    assert "HHI 4,765 -> 5,301" in before and "HHI 4,765 -> 5,301" in after
    assert "PCAIDS +4.1% +4.4% +4.2%" in before and "PCAIDS +3.9% +4.2% +4.0%" in after


def test_the_starter_file_can_be_switched_to_a_market_elasticity_as_its_comment_says(run):
    run("init s.toml")
    text = Path("s.toml").read_text(encoding="utf-8")
    text = text.replace("outside_share = 0.20 ", "market_elasticity = -1.0 ")
    for old, new in (("0.22", "0.27"), ("0.18", "0.22"), ("0.25", "0.31"), ("0.15", "0.20")):
        assert text.count(f"\nshare = {old}") == 1
        text = text.replace(f"\nshare = {old}", f"\nshare = {new}")
    Path("s.toml").write_text(text, encoding="utf-8")
    code, _, err = run("simulate s.toml --draws 5")
    assert code == 2 and "outside_share_range" in err
    text = re.sub(r"\noutside_share_range = .*", "", text)
    Path("s.toml").write_text(text, encoding="utf-8")
    code, out, err = run("simulate s.toml --draws 5")
    assert code == 0, err
    assert "Market elasticity: -1 under every demand form." in out
