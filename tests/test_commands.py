"""Commands as a user types them: output, exit codes, JSON documents and error messages."""

import json
import re
import shlex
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


def test_no_arguments_prints_working_commands_and_exits_zero(run):
    code, out, err = run("")
    assert code == 0 and err == ""
    commands = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("mergerlab ")]
    commands = [c for c in commands if c.split()[1] in ("demo", "quick", "init", "simulate")]
    assert len(commands) >= 3
    for c in commands[:3]:
        code, out, err = run(re.split(r"\s{2,}", c)[0].removeprefix("mergerlab "))
        assert code == 0 and "Traceback" not in err, c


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
    assert code == 0 and "sub/my.toml written" in out
    if template != "heinz":
        assert "ypothetical" in out
        assert "ypothetical" in Path("sub/my.toml").read_text()
    for line in re.findall(r"^  mergerlab (.*)$", out, flags=re.M):
        extra = " --draws 10" if line.startswith("simulate") else ""
        code, out, err = run(line + extra)
        assert code == 0 and err == "" and len(out) > 500


def test_init_and_save_never_overwrite_without_force(run):
    Path("case.toml").write_text("mine")
    for line in ("init", f"{QUICK} --save case.toml"):
        code, out, err = run(line)
        assert code == 2 and out == ""
        assert "case.toml already exists" in err and "--force" in err
        assert Path("case.toml").read_text() == "mine"
    assert run("init --force")[0] == 0
    assert Path("case.toml").read_text() == bundled_case_text("starter")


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
    assert "Assumptions behind these numbers" in out and "Not identified by these inputs" in out
    assert "--outside-share" in out and "under PCAIDS demand" in out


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


@pytest.mark.parametrize(
    ("old", "new", "parts"),
    [
        ("margin = 0.25", "margn = 0.25", ["unknown key 'margn'", "'Heinz'", "'margin'"]),
        ("[merger]", "[mergr]", ["unknown section 'mergr'", "did you mean 'merger'"]),
        ("share = 0.174", "share = 17.4", ["share of Heinz", "write 0.174"]),
        ('"Beech-Nut"]', '"Beechnut"]', ["unknown owner 'Beechnut'", "'Beech-Nut'"]),
        ("seed = 1", "seed = ", ["invalid TOML"]),
        ("seed = 1", "seed = 1\nmargin = 0.3", ["unknown key 'margin'", "belongs in"]),
    ],
)
def test_case_file_errors_name_file_line_and_remedy(run, old, new, parts):
    text = bundled_case_text("heinz")
    assert text.count(old) >= 1
    broken = text.replace(old, new, 1)
    Path("bad.toml").write_text(broken)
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
    assert code == 0 and "Price effects by demand form" in out and "out/result.json" in err
    assert json.loads(Path("out/result.json").read_text())["command"] == "quick"


def test_json_option_may_stand_before_the_case_file(run):
    run("init")
    code, out, _ = run("simulate --draws 0 --json case.toml")
    assert code == 0 and json.loads(out)["command"] == "simulate"
    assert Path("case.toml").read_text() == bundled_case_text("starter")


def test_a_saving_above_one_hundred_percent_is_called_impossible(run):
    _, out, _ = run("quick --shares 30 25 20 15 --merge 1 2 --margin 95")
    assert "to above 100%" in out and "cannot be achieved" in out
    assert "cannot be achieved" not in run(QUICK)[1]


def test_a_merger_to_monopoly_reports_that_pcaids_has_no_finite_equilibrium(run):
    code, out, _ = run("quick --shares 50 45 --merge 1 2 --margin 5")
    assert code == 0 and "PCAIDS: solver failed. prices rise without bound" in out
    code, out, err = run("quick --shares 60 40 --merge 1 2 --margin 30")
    assert code == 1 and "no demand form could be calibrated and solved" in err
