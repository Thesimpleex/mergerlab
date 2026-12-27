"""Case files (TOML) and the end-to-end analysis they drive."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import EquilibriumNotFound, did_you_mean
from .formatting import join_names
from .market import Market
from .metrics import HMTest, hypothetical_monopolist_test
from .screens import ALL_RULESETS, RULESETS
from .simulate import MODEL_KINDS, ModelSpec, SimulationResult, simulate_merger
from .uncertainty import MonteCarloResult, Priors, run_monte_carlo
from .units import Margins, Ownership, ShareBasis, Shares


class CaseError(ValueError):
    """The case file is inconsistent or incomplete.

    ``section``, ``index`` (for ``[[products]]``) and ``key`` say which entry is at fault, so
    that :func:`load_case` can add the line number.
    """

    def __init__(
        self,
        message: str,
        section: str | None = None,
        key: str | None = None,
        index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.section = section
        self.key = key
        self.index = index


CASE_KEYS: dict[str, tuple[str, ...]] = {
    "": (
        "case",
        "market",
        "products",
        "merger",
        "models",
        "uncertainty",
        "screens",
        "hypothetical_monopolist",
        "assumptions",
    ),
    "case": (
        "name",
        "description",
        "currency",
        "period",
        "revenue_unit",
        "source",
        "disclaimer",
    ),
    "market": (
        "share_basis",
        "revenue",
        "other_sellers",
        "other_sellers_price",
        "outside_share",
        "outside_price",
        "market_elasticity",
    ),
    "products": ("name", "owner", "price", "share", "margin", "margin_absolute", "nest"),
    "merger": ("parties", "efficiency"),
    "models": ("include", *MODEL_KINDS),
    "models.logit": (),
    "models.logit_alm": (),
    "models.nested_logit": ("sigma",),
    "models.ces": (),
    "models.linear": ("fill_margins",),
    "models.pcaids": ("product", "own_elasticity", "market_elasticity"),
    "uncertainty": (
        "draws",
        "seed",
        "margin_halfwidth",
        "sigma_range",
        "market_elasticity_range",
        "outside_share_range",
        "diversion_concentration",
    ),
    "screens": ("rulesets", "outside"),
    "hypothetical_monopolist": ("products", "ssnip"),
    "assumptions": ("notes",),
}
"""Every section of a case file with the keys it accepts."""


@dataclass(frozen=True)
class Case:
    """A merger case: market data, merger, demand forms to run and uncertainty ranges."""

    name: str
    market: Market
    parties: tuple[str, ...]
    post: Ownership
    models: tuple[ModelSpec, ...]
    description: str = ""
    currency: str = "USD"
    period: str = "per year"
    revenue_unit: str = ""
    source: str = ""
    disclaimer: str = ""
    efficiency: float = 0.0
    rulesets: tuple[str, ...] = RULESETS
    outside: str = "atomistic"
    priors: Priors = field(default_factory=Priors)
    draws: int = 500
    seed: int = 1
    hm_products: tuple[int, ...] | None = None
    ssnip: float = 0.05
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Analysis:
    """Everything computed for a case."""

    case: Case
    simulation: SimulationResult
    monte_carlo: MonteCarloResult | None
    hypothetical_monopolist: dict[str, HMTest]


def _check_keys(
    table: Any, section: str, index: int | None = None, name: str | None = None
) -> dict[str, Any]:
    """``table`` itself, after checking that it is a table and holds only known keys."""
    if not isinstance(table, dict):
        raise CaseError(f"'{section}' must be a table: write it as [{section}]", "", section)
    allowed = CASE_KEYS[section]
    for key in table:
        if key in allowed:
            continue
        where = f"[{section}]" if section else "the case file"
        if section == "products":
            where = f"[[products]] entry {name or (index or 0) + 1}"
        what = "key" if section else "section"
        homes = [k for k, v in CASE_KEYS.items() if key in v and k]
        if homes:  # a key of another section beats a similar key of this one
            shown = "[[products]]" if homes[0] == "products" else f"[{homes[0]}]"
            hint = f"; '{key}' belongs in {shown}"
        else:
            hint = did_you_mean(key, allowed) or (
                f"; it accepts {', '.join(allowed)}" if allowed else "; this section takes no keys"
            )
        raise CaseError(f"unknown {what} '{key}' in {where}{hint}", section, key, index)
    return table


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    return _check_keys(data.get(name, {}), name)


def _require(d: dict[str, Any], key: str, where: str, index: int | None = None) -> Any:
    if key not in d:
        label = f"[[products]] entry {(index or 0) + 1}" if where == "products" else f"[{where}]"
        raise CaseError(f"missing '{key}' in {label}", where, None, index)
    return d[key]


def _num(value: Any, name: str) -> float:
    """A TOML number as float; anything else is a :class:`CaseError` naming the key."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CaseError(f"'{name}' must be a number, got {value!r}")
    return float(value)


def _int(value: Any, name: str) -> int:
    """A TOML integer; floats such as 2.5 are refused rather than truncated."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise CaseError(f"'{name}' must be a whole number, got {value!r}")
    return value


def _range(d: dict[str, Any], key: str) -> tuple[float, float] | None:
    if key not in d:
        return None
    v = d[key]
    if not (isinstance(v, list) and len(v) == 2):
        raise CaseError(f"'{key}' must be a two-element list [low, high]")
    return (_num(v[0], f"{key}[0]"), _num(v[1], f"{key}[1]"))


def _names(value: Any, key: str, section: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise CaseError(f"'{key}' must be a list of names in quotes, got {value!r}", section, key)
    return list(value)


def _quoted(names: Iterable[str]) -> str:
    return ", ".join(f"'{n}'" for n in names)


class _At:
    """Adds the section and key to a :class:`CaseError` or ``ValueError`` raised inside."""

    def __init__(
        self, section: str, key: str | None = None, index: int | None = None, prefix: str = ""
    ) -> None:
        self.section, self.key, self.index, self.prefix = section, key, index, prefix

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, exc: BaseException | None, tb: object) -> None:
        if isinstance(exc, CaseError):
            if exc.section is None:
                exc.args = (f"{self.prefix}{exc}",)
                exc.section, exc.key, exc.index = self.section, self.key, self.index
        elif isinstance(exc, ValueError):
            raise CaseError(f"{self.prefix}{exc}", self.section, self.key, self.index) from exc


def _fraction(value: float, what: str, section: str, key: str, index: int | None = None) -> float:
    """A share or margin; values from 1 to 100 are refused with the fraction they look like."""
    if 1.0 < value <= 100.0:
        raise CaseError(
            f"{what} is {value:g}; shares and margins are fractions of one: write {value / 100:g}",
            section,
            key,
            index,
        )
    return value


def _parse_products(data: dict[str, Any]) -> list[dict[str, Any]]:
    products = data.get("products")
    if isinstance(products, dict):
        raise CaseError(
            "products must be written with double brackets, one [[products]] block per product",
            "products",
        )
    if not products:
        raise CaseError("at least one [[products]] entry is required")
    if not isinstance(products, list):
        raise CaseError("products must be a list of [[products]] blocks", "", "products")
    for i, p in enumerate(products):
        name = f"'{p['name']}'" if isinstance(p, dict) and "name" in p else None
        _check_keys(p, "products", i, name)
    return products


def _parse_market(mk: dict[str, Any], products: list[dict[str, Any]]) -> Market:
    names = [str(_require(p, "name", "products", i)) for i, p in enumerate(products)]
    if len(set(names)) != len(names):
        twice = next(n for n in names if names.count(n) > 1)
        raise CaseError(
            f"product names must be unique; '{twice}' appears more than once",
            "products",
            "name",
            names.index(twice, names.index(twice) + 1),
        )
    prices, shares_v, margins = [], [], []
    for i, p in enumerate(products):
        with _At("products", "price", i):
            prices.append(_num(p.get("price", 1.0), f"price of {p['name']}"))
            if not prices[-1] > 0:
                raise CaseError(f"prices must be positive; {p['name']} has {prices[-1]:g}")
        with _At("products", "share", i):
            share = _num(_require(p, "share", "products", i), f"share of {p['name']}")
            shares_v.append(_fraction(share, f"share of {p['name']}", "products", "share", i))
            if not share > 0:
                raise CaseError(f"share of {p['name']} is {share:g}; shares must be positive")
        if "margin" in p and "margin_absolute" in p:
            raise CaseError(
                f"product {p['name']!r}: give either margin or margin_absolute",
                "products",
                "margin_absolute",
                i,
            )
        if "margin" in p:
            with _At("products", "margin", i):
                margin = _num(p["margin"], f"margin of {p['name']}")
                margins.append(_fraction(margin, f"margin of {p['name']}", "products", "margin", i))
                if not 0 < margin < 1:
                    raise CaseError(
                        f"margin of {p['name']} is {margin:g}; a Lerner margin, "
                        "(price - marginal cost) / price, must lie between 0 and 1"
                    )
        elif "margin_absolute" in p:
            with _At("products", "margin_absolute", i):
                absolute = _num(p["margin_absolute"], f"margin_absolute of {p['name']}")
                if not 0 < absolute < prices[-1]:
                    raise CaseError(
                        f"margin_absolute of {p['name']} is {absolute:g}; it must be positive "
                        f"and smaller than the price ({prices[-1]:g})"
                    )
                margins.append(absolute / prices[-1])
        else:
            margins.append(float("nan"))
    basis = str(mk.get("share_basis", "revenue"))
    if basis not in ("revenue", "quantity"):
        raise CaseError(
            f"share_basis must be 'revenue' or 'quantity', got '{basis}'", "market", "share_basis"
        )
    shares = _parse_shares(mk, shares_v, basis)
    owners = [str(p.get("owner", p["name"])) for p in products]
    numbers: dict[str, float | None] = {}
    for key in ("revenue", "outside_price", "other_sellers_price", "market_elasticity"):
        with _At("market", key):
            numbers[key] = _num(mk[key], key) if key in mk else None
            value = numbers[key]
            if value is None:
                continue
            if key == "market_elasticity" and not value < 0:
                raise CaseError(
                    f"market_elasticity must be negative, got {value:g} (-1: a 1% price increase "
                    "of all sellers lowers the units sold in the market by 1%)"
                )
            if key != "market_elasticity" and not value > 0:
                raise CaseError(f"{key} must be positive, got {value:g}")
    with _At("market"):
        return Market.build(
            prices,
            shares,
            Margins.lerner(margins),
            owners,
            names,
            revenue=numbers["revenue"],
            outside_price=numbers["outside_price"],
            others_price=numbers["other_sellers_price"],
            market_elasticity=numbers["market_elasticity"],
        )


def _parse_shares(mk: dict[str, Any], values: list[float], basis: str) -> Shares:
    """Product shares together with those of other sellers and of the outside good."""
    given: dict[str, float] = {}
    for key in ("other_sellers", "outside_share"):
        if key in mk:
            with _At("market", key):
                given[key] = _fraction(_num(mk[key], key), key, "market", key)
                if not 0 < given[key] < 1:
                    raise CaseError(f"{key} must lie between 0 and 1, got {given[key]:g}")
    if "outside_share" in given and "market_elasticity" in mk:
        raise CaseError(
            "give either outside_share or market_elasticity; with shares, prices and a margin, "
            "each of the two determines the other",
            "market",
            "market_elasticity",
        )
    others, outside = given.get("other_sellers"), given.get("outside_share")
    total = sum(values) + sum(given.values())
    at = next((k for k in ("outside_share", "other_sellers", "market_elasticity") if k in mk), None)
    with _At("market", at, prefix="shares: "):
        if abs(total - 1.0) < 1e-8:
            return Shares(np.asarray(values), ShareBasis(basis), outside, others)
        parts = ["the products", *given]
        what = join_names(parts)
        if total > 1.0 or outside is not None:
            raise CaseError(f"{what} must sum to 1, but they sum to {total:g}")
        if others is not None or "market_elasticity" in mk:
            raise CaseError(
                f"{what} sum to {total:g}; state the missing {1 - total:.4g} as "
                + ("outside_share" if others is not None else "other_sellers")
            )
        return Shares.total(values, basis)


def _parse_merger(data: dict[str, Any], market: Market) -> tuple[tuple[str, ...], Ownership, float]:
    if "merger" not in data:
        raise CaseError("missing 'merger' section: add [merger] with parties = [owner, owner]")
    merger = _section(data, "merger")
    parties = tuple(_names(_require(merger, "parties", "merger"), "parties", "merger"))
    owners = list(dict.fromkeys(market.ownership.owners or ()))
    for party in parties:
        if party in owners:
            continue
        if party in market.labels:
            owner = (market.ownership.owners or ())[market.labels.index(party)]
            hint = f"; '{party}' is a product, parties lists owners: write '{owner}'"
        else:
            hint = did_you_mean(party, owners) or f"; owners in this file: {_quoted(owners)}"
        raise CaseError(f"merger: unknown owner '{party}' in parties{hint}", "merger", "parties")
    with _At("merger", "parties", prefix="merger: "):
        post = market.ownership.merged(parties)
    with _At("merger", "efficiency"):
        efficiency = _num(merger.get("efficiency", 0.0), "efficiency")
        if not 0 <= efficiency < 1:
            raise CaseError(
                f"efficiency must lie in [0, 1), got {efficiency:g}; it is a fraction of marginal "
                "cost (0.05 for 5%)"
            )
    return parties, post, efficiency


def _parse_models(
    data: dict[str, Any], products: list[dict[str, Any]], market: Market
) -> tuple[ModelSpec, ...]:
    cfg_all = _section(data, "models")
    for kind in MODEL_KINDS:
        if kind in cfg_all:
            _check_keys(cfg_all[kind], f"models.{kind}")
    include = cfg_all.get("include", ["logit", "nested_logit", "ces", "linear", "pcaids"])
    if not isinstance(include, list) or not include:
        raise CaseError(
            f"[models] include must list at least one demand form of {', '.join(MODEL_KINDS)}",
            "models",
            "include",
        )
    for kind in include:
        if kind not in MODEL_KINDS:
            raise CaseError(
                f"unknown demand form '{kind}'{did_you_mean(kind, MODEL_KINDS)}"
                f" (choose from {', '.join(MODEL_KINDS)})",
                "models",
                "include",
            )
    if len(set(include)) != len(include):
        raise CaseError("[models] include lists a demand form twice", "models", "include")
    names = list(market.labels)
    specs: list[ModelSpec] = []
    for kind in include:
        cfg = cfg_all.get(kind, {})
        if kind == "nested_logit":
            for i, p in enumerate(products):
                if "nest" not in p:
                    raise CaseError(
                        f"nested_logit needs a 'nest' for every product; '{p['name']}' has none "
                        "(add nest = 0, 1, ... or drop nested_logit from [models] include)",
                        "products",
                        None,
                        i,
                    )
            nests = []
            for i, p in enumerate(products):
                with _At("products", "nest", i):
                    nests.append(_int(p["nest"], "nest"))
            with _At("models.nested_logit", "sigma"):
                sigma = _num(cfg.get("sigma", 0.5), "sigma")
                if not 0 <= sigma < 1:
                    raise CaseError(f"sigma, the nesting parameter, must lie in [0, 1): {sigma:g}")
            specs.append(ModelSpec(kind, nests=tuple(nests), sigma=sigma))
        elif kind == "pcaids":
            specs.append(_parse_pcaids(cfg, names, market))
        elif kind == "linear":
            fill = cfg.get("fill_margins")
            if fill not in (None, "logit"):
                raise CaseError(
                    f"fill_margins must be 'logit', got {fill!r}", "models.linear", "fill_margins"
                )
            specs.append(ModelSpec(kind, fill_margins_from=fill))
        else:
            specs.append(ModelSpec(kind))
    return tuple(specs)


def _parse_pcaids(cfg: dict[str, Any], names: list[str], market: Market) -> ModelSpec:
    product = cfg.get("product")
    if product is not None and product not in names:
        raise CaseError(
            f"[models.pcaids] product {product!r} is not in [[products]]"
            f"{did_you_mean(str(product), names)}",
            "models.pcaids",
            "product",
        )
    if product is not None:
        idx = names.index(product)
    elif "own_elasticity" in cfg:
        idx = 0
    else:  # the elasticity comes from a margin: take the first single-product firm with one
        lerner, firm_size = market.lerner, market.ownership.matrix.sum(axis=1)
        usable = [i for i in range(len(names)) if np.isfinite(lerner[i]) and firm_size[i] == 1]
        idx = usable[0] if usable else 0
    with _At("models.pcaids"):
        return ModelSpec(
            "pcaids",
            own_elasticity=_num(cfg["own_elasticity"], "own_elasticity")
            if "own_elasticity" in cfg
            else None,
            market_elasticity=_pcaids_market_elasticity(cfg, market),
            known_index=idx,
        )


def _pcaids_market_elasticity(cfg: dict[str, Any], market: Market) -> float:
    common = market.market_elasticity
    key = "market_elasticity"
    own = _num(cfg[key], key) if key in cfg else None
    if own is not None and not own < 0:
        raise CaseError(f"market_elasticity must be negative, got {own:g}")
    if own is not None and common is not None and own != common:
        raise CaseError(
            f"market_elasticity is {own:g} here and {common:g} in [market]; the one in [market] "
            "holds for every demand form, so drop this one"
        )
    return next(x for x in (common, own, -1.0) if x is not None)


def _parse_priors(unc: dict[str, Any], market: Market) -> Priors:
    with _At("uncertainty", prefix="uncertainty: "):
        priors = Priors(
            margin_halfwidth=_num(unc.get("margin_halfwidth", 0.10), "margin_halfwidth"),
            sigma_range=_range(unc, "sigma_range"),
            market_elasticity_range=_range(unc, "market_elasticity_range"),
            diversion_concentration=(
                _num(unc["diversion_concentration"], "diversion_concentration")
                if "diversion_concentration" in unc
                else None
            ),
            outside_share_range=_range(unc, "outside_share_range"),
        )
        if priors.outside_share_range is not None and not market.shares.has_outside:
            raise CaseError(
                "outside_share_range needs an outside_share in [market]"
                + (
                    "; with market_elasticity, vary that with market_elasticity_range"
                    if market.market_elasticity is not None
                    else ""
                )
            )
    return priors


def _parse_notes(data: dict[str, Any]) -> tuple[str, ...]:
    notes = _section(data, "assumptions").get("notes", [])
    if isinstance(notes, str):
        return (notes,)
    if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
        raise CaseError("notes must be a list of texts in quotes", "assumptions", "notes")
    return tuple(notes)


def parse_case(data: dict[str, Any]) -> Case:
    """Build a :class:`Case` from parsed TOML, with explicit errors for inconsistent input."""
    _check_keys(data, "")
    meta = _section(data, "case")
    if "market" not in data:
        raise CaseError(
            "missing 'market' section: add [market] with share_basis and, if the products do not "
            "cover the whole market, other_sellers or outside_share"
        )
    mk = _section(data, "market")
    products = _parse_products(data)
    market = _parse_market(mk, products)
    names = list(market.labels)
    parties, post, efficiency = _parse_merger(data, market)
    specs = _parse_models(data, products, market)
    unc = _section(data, "uncertainty")
    priors = _parse_priors(unc, market)
    with _At("uncertainty", "draws"):
        draws = _int(unc.get("draws", 500), "draws")
        if draws < 0:
            raise CaseError(f"draws must be 0 (no Monte Carlo bands) or positive, got {draws}")
    with _At("uncertainty", "seed"):
        seed = _int(unc.get("seed", 1), "seed")
        if seed < 0:
            raise CaseError(f"seed must be 0 or a positive number, got {seed}")

    screens_cfg = _section(data, "screens")
    rulesets = tuple(_names(screens_cfg.get("rulesets", list(RULESETS)), "rulesets", "screens"))
    for r in rulesets:
        if r not in ALL_RULESETS:
            raise CaseError(
                f"unknown rule set '{r}'{did_you_mean(r, ALL_RULESETS)} "
                f"(choose from {', '.join(ALL_RULESETS)})",
                "screens",
                "rulesets",
            )
    outside = str(screens_cfg.get("outside", "atomistic"))
    if outside not in ("atomistic", "exclude"):
        raise CaseError(
            f"screens.outside must be 'atomistic' or 'exclude', got '{outside}'",
            "screens",
            "outside",
        )

    hm_products = None
    ssnip = 0.05
    if "hypothetical_monopolist" in data:
        where = "hypothetical_monopolist"
        hm = _section(data, where)
        sel = _names(_require(hm, "products", where), "products", where)
        for name in sel:
            if name not in names:
                raise CaseError(
                    f"hypothetical_monopolist products not in [[products]]: '{name}'"
                    f"{did_you_mean(name, names)}",
                    where,
                    "products",
                )
        if not sel:
            raise CaseError("hypothetical_monopolist products is empty", where, "products")
        hm_products = tuple(names.index(s) for s in sel)
        merging = np.flatnonzero(market.ownership.merging_products(post)).tolist()
        if not set(merging) & set(hm_products):
            raise CaseError(
                "the hypothetical monopolist must own a product of a merging firm (section 4.1.1 "
                f"of the 2010 guidelines): one of {_quoted(names[i] for i in merging)}",
                where,
                "products",
            )
        with _At(where, "ssnip"):
            ssnip = _num(hm.get("ssnip", 0.05), "ssnip")
            if not 0 < ssnip < 1:
                raise CaseError(f"ssnip is a fraction such as 0.05, got {ssnip:g}")

    return Case(
        name=str(meta.get("name", "Merger case")),
        market=market,
        parties=parties,
        post=post,
        models=specs,
        description=str(meta.get("description", "")),
        currency=str(meta.get("currency", "USD")),
        period=str(meta.get("period", "per year")),
        revenue_unit=str(meta.get("revenue_unit", "")),
        source=str(meta.get("source", "")),
        disclaimer=str(meta.get("disclaimer", "")),
        efficiency=efficiency,
        rulesets=rulesets,
        outside=outside,
        priors=priors,
        draws=draws,
        seed=seed,
        hm_products=hm_products,
        ssnip=ssnip,
        notes=_parse_notes(data),
    )


_HEADER = re.compile(r"^\s*(\[\[?)\s*([^\[\]]+?)\s*\]\]?\s*(?:#.*)?$")


def _line_of(text: str, section: str | None, key: str | None, index: int | None) -> int | None:
    """Line of ``key`` in ``[section]`` (or of the section header), or ``None`` if not found."""
    if section is None:
        return None
    current, seen, header_line = "", -1, None
    for number, line in enumerate(text.splitlines(), start=1):
        header = _HEADER.match(line)
        if header:
            current = header.group(2).replace('"', "").replace(" ", "")
            if current == section:
                seen += 1
                if index is None or seen == index:
                    header_line = number
            if key is not None and current == (f"{section}.{key}" if section else key):
                return number
            continue
        inside = current == section and (index is None or seen == index)
        if (
            inside
            and key is not None
            and re.match(rf"""^\s*["']?{re.escape(key)}["']?\s*[.=]""", line)
        ):
            return number
    return header_line


def load_case(path: str | Path) -> Case:
    """Read a TOML case file; errors name the file and, where it can be found, the line."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise CaseError(f"{path}: not a text file in UTF-8 encoding") from exc
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        found = re.search(r"^(.*?)\s*\(at line (\d+), column \d+\)$", str(exc))
        where, reason = (f"{path}, line {found[2]}", found[1]) if found else (str(path), str(exc))
        if "('products',)" in reason:
            reason = "write [[products]] with double brackets, one block per product"
        raise CaseError(f"{where}: invalid TOML: {reason[:1].lower()}{reason[1:]}") from exc
    try:
        return parse_case(data)
    except CaseError as exc:
        line = _line_of(text, exc.section, exc.key, exc.index)
        where = f"{path}, line {line}" if line else str(path)
        raise CaseError(f"{where}: {exc}", exc.section, exc.key, exc.index) from exc


def analyze(case: Case, draws: int | None = None, seed: int | None = None) -> Analysis:
    """Run screens, simulation, Monte Carlo bands and the hypothetical monopolist test."""
    sim = simulate_merger(
        case.market,
        case.post,
        case.models,
        efficiency=case.efficiency,
        rulesets=case.rulesets,
        outside=case.outside,
    )
    n_draws = case.draws if draws is None else draws
    mc = (
        run_monte_carlo(
            case.market,
            case.post,
            case.models,
            case.priors,
            draws=n_draws,
            seed=case.seed if seed is None else seed,
            efficiency=case.efficiency,
        )
        if n_draws > 0
        else None
    )
    hm: dict[str, HMTest] = {}
    if case.hm_products is not None:
        for o in sim.outcomes:
            if o.ok and o.calibration is not None:
                try:
                    hm[o.spec.kind] = hypothetical_monopolist_test(
                        o.calibration.demand,
                        case.market.prices,
                        o.calibration.costs,
                        np.asarray(case.hm_products),
                        ssnip=case.ssnip,
                        merging=sim.parties,
                    )
                except EquilibriumNotFound:
                    continue
    return Analysis(case, sim, mc, hm)
