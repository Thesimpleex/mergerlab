"""Command line interface: ``mergerlab demo``, ``quick``, ``simulate``, ``sensitivity`` and more."""

from __future__ import annotations

import argparse
import codecs
import os
import re
import sys
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, NoReturn

from rich.console import Console
from rich.text import Text

from . import __version__
from .case import Analysis, Case, CaseError, analyze, load_case
from .errors import InputError, did_you_mean
from .quick import ROUNDING, check_shares
from .screens import ALL_RULESETS, RULESETS, concentration, screen
from .terminal import (
    make_console,
    render_analysis,
    render_quick,
    render_remedies,
    render_sensitivity,
    render_start,
    screens_table,
)
from .units import Ownership, Shares

__all__ = ["TEMPLATES", "build_parser", "bundled_case_text", "main", "render_analysis"]

TEMPLATES = {
    "starter": "starter.toml",
    "multi-product": "multi_product.toml",
    "heinz": "heinz_beech_nut.toml",
}
EXIT_NO_RESULT, EXIT_BAD_INPUT = 1, 2

_PLAIN = {
    "\u25cf": "o",
    "\u2501": "=",
    "\u2500": "-",
    "\u250a": ":",
    "\u00d7": "x",
    "\u00b7": "-",
    "\u20ac": "EUR ",
    "\u00a3": "GBP ",
}


def _plain_text(exc: UnicodeError) -> tuple[str, int]:
    """Stand-ins for characters that the encoding of a stream does not have."""
    if not isinstance(exc, UnicodeEncodeError):
        raise exc
    return "".join(_PLAIN.get(c, "?") for c in exc.object[exc.start : exc.end]), exc.end


codecs.register_error("mergerlab", _plain_text)


def _is_utf(stream: Any) -> bool:
    return (getattr(stream, "encoding", None) or "utf-8").lower().startswith("utf")


def _tolerate_encodings() -> None:
    """Print stand-ins instead of failing where a stream cannot show a character."""
    for stream in (sys.stdout, sys.stderr):
        if not _is_utf(stream) and hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="mergerlab")


def bundled_case_text(template: str) -> str:
    """Text of a case file shipped with the package (a key of :data:`TEMPLATES`)."""
    return (resources.files("mergerlab") / "cases" / TEMPLATES[template]).read_text("utf-8")


def _say(message: str, style: str = "") -> None:
    """One unwrapped line on standard error."""
    Console(stderr=True, highlight=False).print(Text(message, style=style), soft_wrap=True)


def _error(message: str) -> int:
    _say(f"mergerlab: {message}", "red")
    return EXIT_BAD_INPUT


# ------------------------------------------------------------------------- files in and out


def _load(path: Path) -> Case:
    """Load a case file; problems with the file itself become :class:`CaseError` as well."""
    try:
        return load_case(path)
    except FileNotFoundError:
        folder = path.parent if path.parent.is_dir() else Path()
        stems = {p.stem: p.name for p in folder.glob("*.toml")}
        hint = did_you_mean(path.stem, stems)
        for stem, name in stems.items():
            hint = hint.replace(f"'{stem}'", f"'{path.with_name(name)}'")
        advice = hint or f"; 'mergerlab init {path}' writes a case file to start from"
        raise CaseError(f"{path}: no such file{advice}") from None
    except OSError as exc:
        if path.is_dir():  # Windows raises PermissionError, other systems IsADirectoryError
            raise CaseError(f"{path} is a folder; give the path of a .toml case file") from None
        raise CaseError(f"{path}: cannot be read ({(exc.strerror or 'error').lower()})") from None


def _check_target(path: Path | None, flag: str) -> None:
    """Refuse an output path that cannot be written before any work is done."""
    if path is None:
        return
    if path.is_dir():
        raise CaseError(f"{flag} {path} is a folder; give a file name")
    if path.suffix.lower() == ".toml":
        raise CaseError(f"{flag} {path} would write results over a case file; use another name")
    parent = path.resolve().parent
    existing = parent
    while not existing.exists():
        existing = existing.parent
    if not existing.is_dir():
        raise CaseError(f"{flag} {path}: {existing} is a file, not a folder")
    if not os.access(existing, os.W_OK):
        reason = "is not writable" if parent == existing else "does not exist"
        raise CaseError(f"{flag} {path}: the folder {parent} {reason}")


def _write_new(path: Path, text: str, force: bool) -> None:
    """Write a case file, but never over an existing file unless asked to."""
    if path.is_dir():
        raise CaseError(f"{path} is a folder; give a file name such as {path / 'case.toml'}")
    if path.exists() and not force:
        raise CaseError(f"{path} already exists; choose another name or add --force to replace it")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise CaseError(
            f"{path}: cannot be written ({(exc.strerror or 'error').lower()})"
        ) from None


def _check_targets(args: argparse.Namespace, *flags: str) -> None:
    """Check every output path of a command and refuse to write two results to one file."""
    seen: dict[Path, str] = {}
    for flag in flags:
        path = _json_path(args) if flag == "json" else getattr(args, flag)
        if path is None:
            continue
        if flag != "save":
            _check_target(path, f"--{flag}")
        other = seen.setdefault(path.resolve(), flag)
        if other != flag:
            raise CaseError(f"--{other} and --{flag} both write to {path}; use two file names")


def _json_path(args: argparse.Namespace) -> Path | None:
    """Target of ``--json`` if it is a file."""
    return None if args.json in (None, "-") else Path(args.json)


def _emit(
    args: argparse.Namespace,
    document: Callable[[], dict[str, Any]],
    render: Callable[[Console], None],
) -> None:
    """Human output, JSON on standard output, or human output plus a JSON file."""
    if args.json is None:
        render(make_console())
        return
    from .jsonout import dumps

    target = _json_path(args)
    text = dumps(document(), ascii_only=target is None and not _is_utf(sys.stdout))
    if target is None:
        sys.stdout.write(text + "\n")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n", encoding="utf-8")
    render(make_console())
    _say(f"JSON written to {target}", "dim")


# -------------------------------------------------------------------------------- commands


def _simulate(args: argparse.Namespace, case: Case, after: str = "") -> int:
    from .jsonout import simulate_document

    if args.draws is not None and args.draws < 0:
        raise CaseError("--draws must be 0 (no Monte Carlo bands) or a positive number")
    if args.seed is not None and args.seed < 0:
        raise CaseError(f"--seed must be 0 or a positive number (got {args.seed})")
    _check_targets(args, "report", "json")
    an = analyze(case, draws=args.draws, seed=args.seed)

    def render(console: Console) -> None:
        render_analysis(console, an)
        if after:
            console.print()
            console.print(Text(after, style="dim"))

    _emit(args, lambda: simulate_document(an), render)
    if args.report:
        from .report import write_report

        _say(f"Memo written to {write_report(an, args.report)}", "dim")
    return _any_form(an)


def _any_form(an: Analysis) -> int:
    if any(o.ok for o in an.simulation.outcomes):
        return 0
    _say(
        "mergerlab: no demand form could be calibrated and solved for this case; "
        "see the reason given for each form",
        "red",
    )
    return EXIT_NO_RESULT


def _cmd_demo(args: argparse.Namespace) -> int:
    source = resources.files("mergerlab") / "cases" / TEMPLATES["heinz"]
    with resources.as_file(source) as path:
        case = load_case(path)
    return _simulate(
        args,
        case,
        "Bundled example. Its case file: mergerlab init heinz.toml --template heinz",
    )


def _cmd_init(args: argparse.Namespace) -> int:
    _write_new(args.path, bundled_case_text(args.template), args.force)
    console = make_console()
    kind = "Public shares, assumed margin" if args.template == "heinz" else "Hypothetical numbers"
    console.print(Text(f"{args.path} written. {kind}; edit it, then run"), soft_wrap=True)
    follow = ["simulate", "remedies" if args.template == "multi-product" else "sensitivity"]
    shown = f'"{args.path}"' if " " in str(args.path) else str(args.path)
    for command in follow:
        console.print(Text(f"  mergerlab {command} {shown}"), soft_wrap=True)
    return 0


def _cmd_quick(args: argparse.Namespace) -> int:
    from .jsonout import quick_document
    from .quick import quick_case, wrap_command

    _check_targets(args, "save", "json")
    q = quick_case(
        args.shares,
        args.merge,
        args.margin,
        names=args.names,
        prices=args.prices,
        revenue=args.revenue,
        efficiency=args.efficiency,
        share_basis=args.share_basis,
        outside_share=args.outside_share,
        margin_of=args.margin_of,
        market_elasticity=args.market_elasticity,
        currency=args.currency,
        revenue_unit=args.unit,
        command=wrap_command(args.argv),
    )
    if args.save is not None:
        _write_new(args.save, q.toml, args.force)
    an = analyze(q.case, draws=0)

    def render(console: Console) -> None:
        render_quick(console, q, an)
        if args.save is None:
            console.print()
            console.print(
                Text(
                    "Change an assumption with --market-elasticity, --outside-share, --margin-of "
                    "or --prices.\nAdd --save case.toml to continue from here with a case file.",
                    style="dim",
                )
            )

    _emit(args, lambda: quick_document(q, an), render)
    if args.save is not None:
        _say(f"Case file written to {args.save}; next: mergerlab sensitivity {args.save}", "dim")
    return _any_form(an)


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    from .jsonout import sensitivity_document
    from .sensitivity import case_sensitivity

    case = _load(args.case)
    _check_targets(args, "json")
    r = case_sensitivity(case)
    _emit(
        args,
        lambda: sensitivity_document(case, r),
        lambda console: render_sensitivity(console, case, r),
    )
    if r.base:
        return 0
    _say("mergerlab: no demand form could be calibrated for this case; see the reasons", "red")
    return EXIT_NO_RESULT


def _cmd_remedies(args: argparse.Namespace) -> int:
    from .jsonout import remedies_document
    from .remedies import compare_divestitures

    case = _load(args.case)
    _check_targets(args, "json")
    r = compare_divestitures(
        case.models,
        case.market,
        case.post,
        efficiency=case.efficiency,
        outside="exclude" if case.outside == "exclude" else "atomistic",
    )
    if not r.usable:
        if args.json is not None:
            _emit(args, lambda: remedies_document(case, r), lambda console: None)
        _say(
            "mergerlab: nothing to divest: each merging party sells one product, so selling it "
            "would undo the merger; 'mergerlab init brands.toml --template multi-product' writes "
            "a case with several brands per firm",
            "red",
        )
        return EXIT_NO_RESULT
    _emit(
        args, lambda: remedies_document(case, r), lambda console: render_remedies(console, case, r)
    )
    if any(o.ok for o in r.baseline.values()):
        return 0
    _say("mergerlab: no demand form could be calibrated for this case; see the reasons", "red")
    return EXIT_NO_RESULT


def _cmd_screen(args: argparse.Namespace) -> int:
    from .jsonout import screen_document

    check_shares(args.shares, args.merge, ROUNDING)
    _check_targets(args, "json")
    total = sum(args.shares)
    scale = total if total > 100 else 100.0
    shares = [x / scale for x in args.shares]
    inferred = max(1.0 - sum(shares), 0.0)
    s = Shares.within(shares, "revenue", inferred if inferred > 1e-9 else None)
    owners = [f"F{i + 1}" for i in range(len(shares))]
    pre = Ownership.from_owners(owners)
    post = pre.merged([owners[i - 1] for i in args.merge])
    conc = concentration(s, pre, post)
    results = screen(conc, tuple(args.rules))

    def render(console: Console) -> None:
        if inferred > 1e-9:
            console.print(
                Text(
                    f"Shares sum to {total:g}%; the remaining {100 * inferred:.4g}% are other "
                    "sellers of unknown size.",
                    style="dim",
                )
            )
        elif abs(total - 100) > 1e-9:
            console.print(Text(f"Shares sum to {total:g}% and are rescaled to 100%.", style="dim"))
        screens_table(console, results, conc)

    _emit(args, lambda: screen_document(shares, list(args.merge), conc, results), render)
    return 0


# ---------------------------------------------------------------------------------- parser


def _number(text: str) -> float:
    """A number; a percent sign or decimal comma is refused with the spelling to use."""
    try:
        value = float(text)
    except ValueError:
        parts = [x for x in re.split(r"[,;\s]+", text.strip()) if x]
        plain = text.strip().rstrip("%").replace(",", ".")
        hint = ""
        if len(parts) > 2:
            hint = f"; separate values with spaces: {' '.join(parts)}"
        else:
            try:
                hint = f"; did you mean {float(plain):g}"
                hint += f", or {' '.join(parts)} with a space?" if len(parts) == 2 else "?"
            except ValueError:
                hint = ""
        raise argparse.ArgumentTypeError(f"'{text}' is not a number{hint}") from None
    if value != value or value in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError(f"'{text}' is not a finite number")
    return value


def _whole(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None


class _Parser(argparse.ArgumentParser):
    """Argument errors in one line, with the nearest valid word where a name is wrong."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
        super().__init__(*args, **kwargs)

    def options(self) -> list[str]:
        return [s for a in self._actions for s in a.option_strings if s.startswith("--")]

    def error(self, message: str) -> NoReturn:
        for action in self._actions:
            if action.choices is None or "invalid choice: '" not in message:
                continue
            wrong = message.split("invalid choice: '", 1)[1].split("'", 1)[0]
            name = "command" if action.dest == "command" else "/".join(action.option_strings)
            if name == "command" or name in message:
                valid = [str(c) for c in action.choices]
                hint = did_you_mean(wrong, valid)
                message = f"unknown {name} '{wrong}'{hint or '; choose from ' + ', '.join(valid)}"
                break
        _say(f"{self.prog}: {message} (see {self.prog} --help)", "red")
        raise SystemExit(EXIT_BAD_INPUT)


def _json_option(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--json",
        nargs="?",
        const="-",
        metavar="FILE",
        help="machine-readable output: to standard output, or to FILE next to the normal output",
    )


def _run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--report", type=Path, metavar="FILE", help="write an HTML merger memo here")
    p.add_argument("--draws", type=_whole, metavar="N", help="Monte Carlo draws (0: no bands)")
    p.add_argument("--seed", type=_whole, metavar="N", help="random seed of the Monte Carlo draws")
    _json_option(p)


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="mergerlab",
        description="What a merger does to prices, from shares, prices and one margin.\n"
        "Run 'mergerlab' without arguments for commands to try.",
        epilog="Exit codes: 0 result printed, 1 valid input but no result, 2 bad input.",
    )
    parser.add_argument("--version", action="version", version=f"mergerlab {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command", parser_class=_Parser)

    def add(name: str, summary: str, description: str, *examples: str) -> argparse.ArgumentParser:
        text = "\n".join(f"  {e}" for e in examples)
        return sub.add_parser(
            name, help=summary, description=description, epilog=f"Examples:\n{text}"
        )

    p = add(
        "demo",
        "run the bundled Heinz / Beech-Nut case",
        "Screens, price effects under five demand forms and required cost savings for\n"
        "Heinz / Beech-Nut (2001): public shares, an assumed margin. Needs no file.",
        "mergerlab demo",
        "mergerlab demo --report memo.html",
    )
    _run_options(p)
    p.set_defaults(func=_cmd_demo)

    p = add(
        "quick",
        "price effects from shares and one margin",
        "Guideline screens, price effects by demand form and the cost savings that would offset\n"
        "them, from firm shares and one margin. Every assumption that is filled in is printed.\n"
        "Shares, margin and savings are percentages. Shares below 100% leave the rest to other\n"
        "sellers, whose prices stay fixed.",
        "mergerlab quick --shares 30 25 25 20 --merge 1 2 --margin 40",
        "mergerlab quick --shares 40 35 25 --merge 2 3 --margin 30 --market-elasticity -1.5",
        "mergerlab quick --shares 30 25 25 20 --merge 1 2 --margin 40 --save case.toml",
    )
    p.add_argument(
        "--shares", type=_number, nargs="+", required=True, metavar="PCT", help="share of each firm"
    )
    p.add_argument(
        "--merge",
        type=_whole,
        nargs="+",
        required=True,
        metavar="POS",
        help="positions of the merging firms in --shares, counted from 1",
    )
    p.add_argument(
        "--margin",
        type=_number,
        required=True,
        metavar="PCT",
        help="margin of the first merging firm: (price - cost of one more unit) / price",
    )
    p.add_argument(
        "--margin-of", type=_whole, metavar="POS", help="the margin is that of this firm"
    )
    p.add_argument("--names", nargs="+", metavar="NAME", help="firm names, in the same order")
    p.add_argument("--prices", type=_number, nargs="+", metavar="P", help="prices (default: all 1)")
    p.add_argument(
        "--share-basis",
        choices=("revenue", "quantity"),
        default="revenue",
        help="shares of sales value or of units sold (default: revenue)",
    )
    p.add_argument(
        "--outside-share",
        type=_number,
        metavar="PCT",
        help="share of sales that go to alternatives outside the market; replaces the market "
        "elasticity for logit, CES and linear demand",
    )
    p.add_argument(
        "--market-elasticity",
        type=_number,
        default=-1.0,
        metavar="E",
        help="price elasticity of the whole market, for every demand form (default: -1)",
    )
    p.add_argument(
        "--efficiency",
        type=_number,
        default=0.0,
        metavar="PCT",
        help="marginal-cost saving on the merging products (default: 0)",
    )
    p.add_argument(
        "--revenue", type=_number, metavar="X", help="sales of the listed firms, for money amounts"
    )
    p.add_argument("--unit", default="", help="unit of --revenue, for example million")
    p.add_argument("--currency", default="USD", help="currency of --revenue (default: USD)")
    p.add_argument("--save", type=Path, metavar="FILE", help="write the equivalent case file")
    p.add_argument("--force", action="store_true", help="let --save replace an existing file")
    _json_option(p)
    p.set_defaults(func=_cmd_quick)

    p = add(
        "init",
        "write a commented case file to start from",
        "Write a case file that runs unchanged. Templates: starter (four firms), multi-product\n"
        "(several brands per firm, for remedies), heinz (the case of 'mergerlab demo').",
        "mergerlab init my_case.toml",
        "mergerlab init brands.toml --template multi-product",
    )
    p.add_argument(
        "path", type=Path, nargs="?", default=Path("case.toml"), help="file (default: case.toml)"
    )
    p.add_argument("--template", choices=tuple(TEMPLATES), default="starter")
    p.add_argument("--force", action="store_true", help="replace an existing file")
    p.set_defaults(func=_cmd_init)

    p = add(
        "simulate",
        "simulate the merger in a case file",
        "Screens, price effects by demand form with Monte Carlo bands, required cost savings and\n"
        "consumer harm for a TOML case file.",
        "mergerlab simulate my_case.toml",
        "mergerlab simulate my_case.toml --report memo.html",
        "mergerlab simulate my_case.toml --draws 0 --json",
    )
    p.add_argument("case", type=Path, nargs="?", help="TOML case file")
    _run_options(p)
    p.set_defaults(func=lambda args: _simulate(args, _load(args.case)))

    p = add(
        "sensitivity",
        "which assumption drives the answer",
        "Move each uncertain input of a case across its stated range, one at a time, and show the\n"
        "average price effect at both ends; then the cost saving at which prices do not rise.",
        "mergerlab sensitivity my_case.toml",
        "mergerlab sensitivity my_case.toml --json",
    )
    p.add_argument("case", type=Path, nargs="?", help="TOML case file")
    _json_option(p)
    p.set_defaults(func=_cmd_sensitivity)

    p = add(
        "remedies",
        "rank the divestiture of each product",
        "For merging firms with several products: the consumer harm that remains if one product\n"
        "goes to an independent owner, under every demand form of the case.",
        "mergerlab init brands.toml --template multi-product",
        "mergerlab remedies brands.toml",
    )
    p.add_argument("case", type=Path, nargs="?", help="TOML case file")
    _json_option(p)
    p.set_defaults(func=_cmd_remedies)

    p = add(
        "screen",
        "guideline concentration screens from shares",
        "HHI and share screens of the 2023 and 2010 U.S. and the 2026 EU merger guidelines; the\n"
        "2004 EU guidelines, for mergers notified before 2027, with --rules eu2004.",
        "mergerlab screen --shares 65 17.4 15.4 --merge 2 3",
        "mergerlab screen --shares 65 17.4 15.4 --merge 2 3 --rules eu2026 eu2004",
    )
    p.add_argument(
        "--shares", type=_number, nargs="+", required=True, metavar="PCT", help="shares in percent"
    )
    p.add_argument(
        "--merge",
        type=_whole,
        nargs="+",
        required=True,
        metavar="POS",
        help="positions of the merging firms, counted from 1",
    )
    p.add_argument(
        "--rules",
        nargs="+",
        default=list(RULESETS),
        choices=ALL_RULESETS,
        help=f"rule sets to apply (default: {' '.join(RULESETS)}; eu2004 for mergers notified "
        "before 2027)",
    )
    _json_option(p)
    p.set_defaults(func=_cmd_screen)
    return parser


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    commands = next(a for a in parser._actions if a.dest == "command").choices or {}
    command: Any = dict(commands).get(args.command) if args.command else parser  # type: ignore[call-overload]
    if unknown:
        flag = next((u for u in unknown if u.startswith("-")), unknown[0])
        command.error(f"unknown argument '{flag}'{did_you_mean(flag, command.options())}")
    if args.command in ("simulate", "sensitivity", "remedies") and args.case is None:
        # `simulate --json case.toml`: the option has taken the case file for its own value
        if args.json not in (None, "-") and str(args.json).endswith(".toml"):
            args.case, args.json = Path(args.json), "-"
        else:
            command.error("which case file? 'mergerlab init my_case.toml' writes one")
    args.argv = list(sys.argv[1:] if argv is None else argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    _tolerate_encodings()
    args = _parse(argv)
    try:
        if args.command is None:
            render_start(make_console())
            return 0
        return int(args.func(args))
    except InputError as exc:
        return _error(exc.for_command_line())
    except (CaseError, ValueError) as exc:
        return _error(str(exc))
    except OSError as exc:
        if isinstance(exc, BrokenPipeError):  # the reader of a pipe has closed it, as `head` does
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            return 0
        where = f"{exc.filename}: " if exc.filename else ""
        return _error(f"{where}{(exc.strerror or str(exc)).lower()}")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
