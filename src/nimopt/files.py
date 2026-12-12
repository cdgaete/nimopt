"""A model as a file: its structure in YAML, and its data inline or beside it."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import nimblend as nb
import numpy as np
import numpy.typing as npt
import yaml
from nimblend import Domain

from nimopt.definition import Definition
from nimopt.model import Model
from nimopt.names import check_addressable, check_one_kind
from nimopt.param import Param
from nimopt.sets import as_members, member_text, named_condition
from nimopt.syntax import read, render
from nimopt.term import Relation

VERSION = 5
VERSIONS = (2, 3, 4, 5)
WRITTEN = (3, 4, 5)
KEYS = (
    "version",
    "name",
    "sense",
    "sets",
    "aliases",
    "parameters",
    "variables",
    "constraints",
    "piecewise",
    "objective",
    "data",
)
VARIABLE_KEYS = ("sets", "subset", "lower", "upper", "integer")
CONSTRAINT_KEYS = ("relation", "where", "over")
PIECEWISE_KEYS = (
    "x",
    "x_points",
    "y",
    "y_points",
    "sign",
    "method",
    "active",
    "relaxed",
    "where",
)
PIECEWISE_REQUIRED = PIECEWISE_KEYS[:-3]
SET_KEYS = ("dtype", "members")
_HEAD_3 = """\
# --- Reading this file --------------------------------------------------
# A nimopt model file, format version 3. The keys are written in this
# order, and no other key is accepted: version, name, sense, sets,
# aliases, parameters, variables, constraints, objective, data. Only
# version, name and sense are required.
"""
_HEAD_4 = """\
# --- Reading this file --------------------------------------------------
# A nimopt model file, format version 4. The keys are written in this
# order, and no other key is accepted: version, name, sense, sets,
# aliases, parameters, variables, constraints, piecewise, objective,
# data. Only version, name and sense are required.
"""
_HEAD_5 = """\
# --- Reading this file --------------------------------------------------
# A nimopt model file, format version 5. The keys are written in this
# order, and no other key is accepted: version, name, sense, sets,
# aliases, parameters, variables, constraints, piecewise, objective,
# data. Only version, name and sense are required.
"""
_BODY_HEAD = """\
#
# sense       'min' or 'max', applied to the objective.
# sets        The names of the index sets. Their members are listed
#             under data.
# aliases     name: set. A second name for a set, with the same
#             members, so that a parameter or a variable can be
#             indexed by one set twice.
# parameters  name: [set, ...]. The index sets of a data array. Its
#             values are listed under data.
# objective   An expression over the variables, with no comparison
#             operator. A constant term in the objective is a fixed
#             cost: it is reported with the solver's objective value
#             and is not passed to the solver.
"""
_DATA_4 = """\
# data        The file name of an .npz archive in the same directory
#             as this file, or an inline mapping. It contains one entry
#             per set (its members) and one entry per parameter (its
#             values), in one of two forms: a dense array over the
#             full product of the parameter's index sets, or a table
#             with one column per index set followed by 'value'. A
#             table contains only the entries it lists. A coordinate
#             that is not listed is not a zero; it is a coefficient
#             that does not exist. The constraint row rules below
#             depend on that difference.
#             A set of datetime64 or timedelta64 members is written as
#             a mapping of 'dtype' and 'members' instead of a list:
#               T:
#                 dtype: datetime64[s]
#                 members: ['2030-01-01T00:00:00', '2030-01-01T01:00:00']
#             A datetime64 member is its ISO 8601 string and a
#             timedelta64 member is its integer count of the unit in
#             the dtype. A label column of a table is written in the
#             same text.
#
"""
_DATA_5 = """\
# data        The file name of an .npz archive or of a directory in the
#             same directory as this file, or an inline mapping. The
#             archive and the directory contain one long table per set
#             and one per parameter: a table of a set has the one
#             column member, and a table of a parameter has one column
#             per index set followed by the column value. A table
#             contains only the entries it lists. A coordinate that is
#             not listed is not a zero; it is a coefficient that does
#             not exist. The constraint row rules below depend on that
#             difference. The archive is one npz file, the directory is
#             one parquet file per table, and both contain the same
#             tables.
#             An inline mapping writes a set as its list of members and
#             a parameter as a table of columns and rows, or as a dense
#             array over the full product of its index sets:
#               cost:
#                 columns: [P, W, value]
#                 rows:
#                 - [p0, w0, 1.5]
#             A set of datetime64 or timedelta64 members is written as
#             a mapping of 'dtype' and 'members' instead of a list:
#               T:
#                 dtype: datetime64[s]
#                 members: ['2030-01-01T00:00:00', '2030-01-01T01:00:00']
#             A datetime64 member is its ISO 8601 string and a
#             timedelta64 member is its integer count of the unit in
#             the dtype. A label column of a table is written in the
#             same text.
#
"""
_BODY_TAIL = """\
# variables   name: {sets, subset, lower, upper, integer}
#   sets      The index sets of the variable. Required.
#   subset    A parameter name, or a list of set names. The variable
#             exists only at those coordinates. Default: the full
#             product of its index sets.
#   lower     A number or a parameter name. Default: 0.
#   upper     A number or a parameter name. Default: .inf.
#   integer   true for an integer variable. Default: continuous.
#
# constraints name: {relation, where, over}
#   relation  Required. The whole constraint: an expression, one of
#             <= >= ==, and a right-hand side. The right-hand side is
#             a number or a parameter indexed by the constraint's free
#             index sets. Any term that contains a variable has been
#             moved to the left-hand side.
#   over      The rows, declared explicitly: a parameter name or a list
#             of set names. Every one of those rows exists. A term
#             that has entries at only some of those rows contributes
#             to the rows where it has entries. The right-hand side
#             must have a value at every row; otherwise building the
#             model raises an error.
#   where     The derived rows, restricted to this domain: a parameter
#             name or a list of set names.
#   Giving both over and where is an error. With neither, the rows
#   are derived: the coordinates at which every term has an entry,
#   restricted to the coordinates at which the right-hand side has a
#   value. A term whose parameter has no entry at a coordinate removes
#   that row.
#
"""
_PIECEWISE = """\
# piecewise   name: {x, x_points, y, y_points, sign, method, active,
#                    relaxed, where}
#             A piecewise-linear relation of y to x. Loading the file
#             generates its variables and constraints; they are not
#             written.
#   x         Required. An expression.
#   x_points  Required. A parameter indexed by some or all of the
#             index sets of x and by one breakpoint set. An absent
#             entry is a breakpoint that does not exist; only the last
#             breakpoints of an entity may be absent.
#   y         Required. An expression over the index sets of x.
#   y_points  Required. A parameter over the index sets of x_points,
#             with entries at the same coordinates.
#   sign      Required. <=, >= or ==: y compared with the curve. x is
#             always on the curve.
#   method    Required. incremental: one continuous and one integer
#             variable per segment. tangent: one row per segment; the
#             points are convex under >= and concave under <=. auto:
#             tangent where it applies and no active is given, else
#             incremental.
#   active    A binary variable over the index sets of x, or a sum of
#             them, incremental only. Where it is 0, x is 0 and y is
#             compared with 0.
#   relaxed   true accepts an active between 0 and 1, which scales the
#             curve by its value. Absent is false.
#   where     The entities the declaration covers: a parameter name or
#             a list of set names, over the sets of x_points other than
#             the breakpoint set. Absent is every entity.
#   The generated names are the piecewise name, an underscore and one
#   of: segment, members, x_step, y_step, x_first, y_first, fill,
#   order, x, y, order_bound, fill_order, order_link, active, slope,
#   intercept, x_low, x_high, tangent, x_min, x_max.
#
"""
_SYNTAX = """\
#   Name[s, ...]           a parameter or a variable indexed by its
#                          sets; a bare Name where it has no sets
#   Name['label']          that index fixed at one member; a
#                          datetime64 member is its quoted ISO 8601
#                          string and a timedelta64 member is a quoted
#                          count and numpy unit code such as '3 h'
#   s - k      s + k       that index shifted by k positions; the term
#                          has no entry where the shift leaves the set
#   s.cyclic - k           shifted, wrapping around at the ends
#   Sum(s, ..., body)      body summed over the named sets; the sets
#                          that remain are the constraint's free sets
#   Sum(s, body, where=D)  the same, restricted to the coordinates
#                          of D: a parameter, or a tuple of sets
#                          such as (s, t)
#   + - * / **, unary minus, and parentheses.
#   One comparison operator per relation: write each side of a range
#   as a separate constraint.
# ------------------------------------------------------------------------
"""
INSTRUCTIONS_V3 = (
    _HEAD_3
    + _BODY_HEAD
    + _DATA_4
    + _BODY_TAIL
    + "# Expression syntax, in relation and objective:\n"
    + _SYNTAX
)
INSTRUCTIONS_V4 = (
    _HEAD_4
    + _BODY_HEAD
    + _DATA_4
    + _BODY_TAIL
    + _PIECEWISE
    + "# Expression syntax, in relation, objective and piecewise:\n"
    + _SYNTAX
)
INSTRUCTIONS = (
    _HEAD_5
    + _BODY_HEAD
    + _DATA_5
    + _BODY_TAIL
    + _PIECEWISE
    + "# Expression syntax, in relation, objective and piecewise:\n"
    + _SYNTAX
)


class _Dumper(yaml.SafeDumper):
    """Block mappings, and a list of scalars on one line."""


def _sequence(dumper: Any, data: Any) -> Any:
    flow = all(isinstance(item, (str, int, float, bool)) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _sequence)


def instructions_for(version: Any) -> str:
    """Return the comment block that explains a file of `version`."""
    if version == 5:
        return INSTRUCTIONS
    return INSTRUCTIONS_V4 if version == 4 else INSTRUCTIONS_V3


def yaml_text(mapping: Mapping[str, Any], instructions: bool = False) -> str:
    """Return `mapping` as YAML text, its keys in the order given.

    `instructions=True` prefixes the comment block that explains the format
    of the mapping's version. The block is a YAML comment, and the loader
    ignores it.
    """
    text = yaml.dump(
        mapping,
        Dumper=_Dumper,
        sort_keys=False,
        width=float("inf"),
        default_flow_style=False,
    )
    if not instructions:
        return text
    return instructions_for(mapping.get("version", VERSION)) + text


def written_version(version: Any) -> int:
    """Return `version` as a version a file is written in.

    Raises ValueError for a version other than 3, 4 and 5.
    """
    if isinstance(version, bool) or version not in WRITTEN:
        raise ValueError(f"a file is written in version 3, 4 or 5; got {version!r}")
    return int(version)


def _domain(held: Any, owner: str, slot: str, parameter: Param | None = None) -> Any:
    """Return a condition as a file writes it, or None where there is none.

    A parameter returns its name and a tuple of sets returns their names. A
    domain returns the name of `parameter`, the generated parameter that
    declares the coordinates of that domain. Raises ValueError for a domain
    where `parameter` is None.
    """
    if held is None:
        return None
    if parameter is not None and isinstance(held, Domain):
        return parameter.name
    name = named_condition(held, owner, slot)
    if isinstance(name, str):
        return name
    return list(name)


def _bound(bound: Any, default: float) -> str | float | None:
    if isinstance(bound, Param):
        return bound.name
    return None if float(bound) == default else float(bound)


def _generated_name(owner: str, slot: str) -> str:
    """Return the name of the parameter an unnamed domain generates."""
    return f"{owner}__{slot}"


def _dimensions_of(model: Model, parameters: Iterable[Param]) -> dict[str, Any]:
    """Return each set and each alias a model declares, by name."""
    out: dict[str, Any] = {}
    for variable in model.variables.values():
        for dimension in variable.sets:
            out.setdefault(dimension.name, dimension)
    for parameter in parameters:
        for dimension in parameter.sets:
            out.setdefault(dimension.name, dimension)
    return out


def _conditions(
    model: Model, skip: frozenset[str], parameters: Sequence[Param]
) -> dict[str, Param]:
    """Return the parameters that name a model's unnamed conditions, by name.

    A variable whose `subset=` is a domain with no name generates the parameter
    `<variable>__subset`, and a constraint whose `over=` is one generates
    `<constraint>__over`. The parameter is over the sets of the domain's
    dimensions, and holds 1.0 at each coordinate of the domain. The variables
    come first in declaration order, and the constraints after them.

    A slot that holds a parameter named as the slot would generate it returns
    that parameter. A model loaded from a file declares such a parameter, and
    returns it here as well. Names in `skip` are not read. Raises ValueError
    where the model declares the name a domain with no name generates, and for
    a dimension of a domain that the model declares no set of.
    """
    declared: set[str] | None = None
    dimensions: dict[str, Any] | None = None
    out: dict[str, Param] = {}
    for kind, owners, slot in (
        ("variable", model.variables, "subset"),
        ("constraint", model.constraints, "over"),
    ):
        for name, owner in owners.items():
            if name in skip:
                continue
            given = getattr(owner, slot)
            generated = _generated_name(name, slot)
            if isinstance(given, Param):
                if given.name == generated:
                    out[generated] = given
                continue
            if not isinstance(given, Domain):
                continue
            what = f"{kind} {name!r}"
            if declared is None:
                declared = model._declared_names()
            if generated in declared:
                raise ValueError(
                    f"the model declares {generated!r}, the parameter {what} "
                    f"generates for its {slot}= domain; rename the declaration"
                )
            if dimensions is None:
                dimensions = _dimensions_of(model, parameters)
            try:
                sets = tuple(dimensions[dim] for dim in given.dims)
            except KeyError as missing:
                raise ValueError(
                    f"{what} gives {slot}= a domain over the dimension "
                    f"{missing.args[0]!r}, and the model declares no set of that "
                    f"name; declare the set"
                ) from None
            values = np.ones(given.size, dtype=np.float64)
            out[generated] = Param.from_array(generated, sets, given.array(values))
    return out


def _parts(held: Any, version: int = VERSION) -> tuple[Any, ...]:
    """Return the parts of a file, and the parameters of the unnamed domains.

    The parts are the sets, aliases, parameters, variables, constraints and
    objective, and the last item maps the name of each generated parameter to
    the parameter. The generated parameters are those of `_conditions`, and
    they follow the parameters the model declares.

    Version 4 and version 5 omit what a model's piecewise declarations
    generated, and read the parameters of the declarations. Version 3
    contains every declaration of a model, and raises ValueError for a
    definition with a piecewise declaration.
    """
    if isinstance(held, Definition):
        if version < 4 and held.piecewise_declarations:
            first = next(iter(held.piecewise_declarations))
            raise ValueError(
                f"definition {held.name!r} contains piecewise {first!r}; "
                f"write version 4 or build the model first"
            )
        constraints = [
            (name, relation, where, over)
            for name, (relation, where, over) in held.constraints.items()
        ]
        return (
            tuple(held.sets.values()),
            tuple(held.aliases.values()),
            tuple(held.parameters.values()),
            tuple(held.variables.values()),
            constraints,
            held.objective,
            {},
        )
    if isinstance(held, Model):
        declared = version >= 4
        skip = held._generated() if declared else frozenset()
        walked = held._parameters(as_declared=declared)
        generated = _conditions(held, skip, walked)
        parameters = (
            *(p for p in walked if p.name not in generated),
            *generated.values(),
        )
        constraints = [
            (name, c.relation, c.where, c.over)
            for name, c in held.constraints.items()
            if name not in skip
        ]
        sets, aliases = held._dimensions(parameters, as_declared=declared)
        return (
            sets,
            aliases,
            parameters,
            tuple(v for name, v in held.variables.items() if name not in skip),
            constraints,
            held.objective,
            generated,
        )
    raise TypeError(
        f"a file contains a definition or a model; got {type(held).__name__}"
    )


def _arrays(model: Any, version: int = VERSION) -> dict[str, npt.NDArray[Any]]:
    """Return every set and every parameter of a version 3 or 4 file, by name.

    The sets and parameters are those a file of `version` declares. A
    parameter over its full product is a dense grid. A parameter over less
    is a structured table of one field per dimension and a `value` field.
    """
    sets, _, parameters, *_ = _parts(model, version)
    out = {s.name: np.asarray(s.labels) for s in sets}
    for parameter in parameters:
        array = parameter.materialise()
        if array.domain(parameter.dims).is_full:
            out[parameter.name] = array.to_dense()
            continue
        labels, values = nb.to_long(array)
        dtype = [(dim, labels[dim].dtype) for dim in parameter.dims]
        dtype.append(("value", np.dtype(np.float64)))
        table = np.empty(values.size, dtype=dtype)
        for dim in parameter.dims:
            table[dim] = labels[dim]
        table["value"] = values
        out[parameter.name] = table
    for name, array in out.items():
        if array.dtype.hasobject:
            raise ValueError(
                f"{name!r} is an object array, and a file stores no object "
                f"array without pickling; give its labels one dtype"
            )
    return out


def _piecewise_entry(declaration: Any) -> dict[str, Any]:
    """Return the entry of one piecewise declaration."""
    entry = {
        "x": render(declaration.x),
        "x_points": render(declaration.x_points),
        "y": render(declaration.y),
        "y_points": render(declaration.y_points),
        "sign": declaration.sign,
        "method": declaration.method,
    }
    if declaration.active is not None:
        entry["active"] = render(declaration.active)
    if declaration.relaxed:
        entry["relaxed"] = True
    if declaration.where is not None:
        entry["where"] = _domain(
            declaration.where, f"piecewise {declaration.name!r}", "where="
        )
    return entry


def structure(held: Any, version: int = VERSION) -> dict[str, Any]:
    """Return the mapping of a definition's or a model's file, without data.

    Raises ValueError for a version other than 3, 4 and 5.
    """
    version = written_version(version)
    *parts, generated = _parts(held, version)
    sets, aliases, parameters, variables, constraints, objective = parts
    symbols = (
        ("set", {s.name for s in sets}),
        ("alias", {a.name for a in aliases}),
        ("parameter", {p.name for p in parameters}),
        ("variable", {v.name for v in variables}),
    )
    for at, (kind, names) in enumerate(symbols):
        for name in sorted(names):
            check_addressable(name, kind)
            check_one_kind(name, kind, symbols[:at])
    out = {
        "version": version,
        "name": held.name,
        "sense": held.sense,
        "sets": [s.name for s in sets],
    }
    if aliases:
        out["aliases"] = {a.name: a.base.name for a in aliases}
    out["parameters"] = {p.name: list(p.dims) for p in parameters}
    out["variables"] = {}
    out["constraints"] = {}
    for v in variables:
        entry = {"sets": list(v.dims)}
        for slot, value in (
            (
                "subset",
                _domain(
                    v.subset,
                    f"variable {v.name!r}",
                    "subset=",
                    generated.get(_generated_name(v.name, "subset")),
                ),
            ),
            ("lower", _bound(v.lower, 0.0)),
            ("upper", _bound(v.upper, np.inf)),
        ):
            if value is not None:
                entry[slot] = value
        if v.integer:
            entry["integer"] = True
        out["variables"][v.name] = entry
    for name, relation, where, over in constraints:
        entry = {"relation": render(relation)}
        for slot, value in (
            ("where", _domain(where, f"constraint {name!r}", "where=")),
            (
                "over",
                _domain(
                    over,
                    f"constraint {name!r}",
                    "over=",
                    generated.get(_generated_name(name, "over")),
                ),
            ),
        ):
            if value is not None:
                entry[slot] = value
        out["constraints"][name] = entry
    declarations = held.piecewise_declarations if version >= 4 else {}
    if declarations:
        out["piecewise"] = {
            name: _piecewise_entry(d) for name, d in declarations.items()
        }
    if objective is not None:
        out["objective"] = render(objective)
    return out


def _names(names: Iterable[str]) -> str:
    """Return the names quoted and separated by commas."""
    return ", ".join(repr(name) for name in names)


def _only(entry: Mapping[str, Any], keys: Iterable[str], what: str) -> None:
    unknown = sorted(set(entry) - set(keys))
    if unknown:
        word = "key" if len(unknown) == 1 else "keys"
        raise ValueError(
            f"{what} contains the unknown {word} {_names(unknown)}; "
            f"write only {_names(keys)}"
        )


def _named_set(definition: Any, name: str, what: str) -> Any:
    if name not in definition.sets:
        raise ValueError(
            f"{what} refers to the undeclared set {name!r}; declare it under sets"
        )
    return definition.sets[name]


def _named_dimension(definition: Any, name: str, what: str) -> Any:
    """Return the set or the alias called `name`."""
    if name in definition.aliases:
        return definition.aliases[name]
    return _named_set(definition, name, what)


def _named_parameter(definition: Any, name: str, what: str) -> Any:
    if name not in definition.parameters:
        raise ValueError(
            f"{what} refers to the undeclared parameter {name!r}; declare it "
            f"under parameters"
        )
    return definition.parameters[name]


def _read_domain(definition: Any, given: Any, what: str) -> Any:
    if given is None:
        return None
    if isinstance(given, str):
        return _named_parameter(definition, given, what)
    if isinstance(given, list):
        return tuple(_named_dimension(definition, name, what) for name in given)
    raise ValueError(
        f"{what} is a parameter's name or a list of set names; got {given!r}"
    )


def _read_bound(definition: Any, given: Any, what: str) -> Any:
    if isinstance(given, str):
        return _named_parameter(definition, given, what)
    if isinstance(given, bool) or not isinstance(given, (int, float)):
        raise ValueError(f"{what} is a number or a parameter's name; got {given!r}")
    return float(given)


def _definition(spec: Mapping[str, Any]) -> Definition:
    """Return the definition a file's structure section declares."""
    for key in ("name", "sense"):
        if key not in spec:
            raise ValueError(f"the file declares no {key!r}; add it")
    d = Definition(spec["name"], sense=spec["sense"])
    for name in spec.get("sets") or []:
        d.set(name)
    for name, base in (spec.get("aliases") or {}).items():
        d.alias(name, _named_set(d, base, f"alias {name!r}"))
    for name, dims in (spec.get("parameters") or {}).items():
        what = f"parameter {name!r}"
        d.param(name, tuple(_named_dimension(d, dim, what) for dim in dims))
    for name, entry in (spec.get("variables") or {}).items():
        what = f"variable {name!r}"
        _only(entry, VARIABLE_KEYS, what)
        d.var(
            name,
            tuple(_named_dimension(d, dim, what) for dim in entry["sets"]),
            subset=_read_domain(d, entry.get("subset"), f"{what} subset"),
            lower=_read_bound(d, entry.get("lower", 0.0), f"{what} lower"),
            upper=_read_bound(d, entry.get("upper", np.inf), f"{what} upper"),
            integer=bool(entry.get("integer", False)),
        )
    symbols = {**d.sets, **d.aliases, **d.parameters, **d.variables}
    for name, entry in (spec.get("constraints") or {}).items():
        what = f"constraint {name!r}"
        _only(entry, CONSTRAINT_KEYS, what)
        relation = read(entry["relation"], symbols)
        if not isinstance(relation, Relation):
            raise ValueError(
                f"{what} reads to no comparison: {entry['relation']!r} is an "
                f"expression with no sense; write one of <=, >= or =="
            )
        d.constraint(
            name,
            relation,
            where=_read_domain(d, entry.get("where"), f"{what} where"),
            over=_read_domain(d, entry.get("over"), f"{what} over"),
        )
    for name, entry in (spec.get("piecewise") or {}).items():
        what = f"piecewise {name!r}"
        _only(entry, PIECEWISE_KEYS, what)
        missing = [key for key in PIECEWISE_REQUIRED if key not in entry]
        if missing:
            raise ValueError(
                f"{what} declares no {_names(missing)}; write "
                f"{_names(PIECEWISE_REQUIRED)}"
            )
        active = entry.get("active")
        d.piecewise(
            name,
            x=read(entry["x"], symbols),
            x_points=read(entry["x_points"], symbols),
            y=read(entry["y"], symbols),
            y_points=read(entry["y_points"], symbols),
            sign=entry["sign"],
            method=entry["method"],
            active=None if active is None else read(active, symbols),
            relaxed=bool(entry.get("relaxed", False)),
            where=_read_domain(d, entry.get("where"), f"{what} where"),
        )
    if "objective" in spec:
        objective = read(spec["objective"], symbols)
        if isinstance(objective, Relation):
            raise ValueError(
                f"the objective reads to a comparison: {spec['objective']!r}; "
                f"write an expression with no comparison operator"
            )
        d.set_objective(objective)
    return d


def _spec(text: str) -> dict[str, Any]:
    spec = yaml.safe_load(text)
    if not isinstance(spec, dict):
        raise ValueError(f"a model file is a YAML mapping; got {type(spec).__name__}")
    version = spec.get("version")
    if version not in VERSIONS:
        accepted = " or ".join(str(v) for v in VERSIONS)
        raise ValueError(
            f"the file declares version {version!r}; pass a file of version {accepted}"
        )
    _only(spec, KEYS, "a model file")
    if "piecewise" in spec and version < 4:
        raise ValueError(
            f"the file declares version {version} and contains piecewise; "
            f"declare version 4"
        )
    return spec


def _written(value: Any) -> Any:
    """Return one label as the value its inline entry contains.

    A datetime64 label returns its ISO 8601 string. A timedelta64 label
    returns its integer count. Every other label returns its Python value.
    """
    if value.dtype.kind == "M":
        return member_text(value)
    if value.dtype.kind == "m":
        return int(value.astype(np.int64))
    return value.item()


def to_inline(model: Any, version: int = VERSION) -> dict[str, Any]:
    """Return a model's data as the block its file of `version` contains."""
    out = {}
    for name, array in _arrays(model, version).items():
        if array.dtype.names is not None:
            columns = list(array.dtype.names)
            out[name] = {
                "columns": columns,
                "rows": [
                    [_written(array[c][k]) for c in columns] for k in range(array.size)
                ],
            }
        elif array.dtype.kind in "Mm":
            out[name] = {
                "dtype": str(array.dtype),
                "members": [_written(value) for value in array],
            }
        else:
            out[name] = array.tolist()
    return out


def _columns(name: str, dims: Sequence[str], columns: Sequence[str]) -> None:
    """Raise where a long table's columns are not the dimensions then `value`."""
    expected = list(dims) + ["value"]
    if list(columns) != expected:
        raise ValueError(
            f"parameter {name!r} is given columns {list(columns)}; a table "
            f"lists the dimensions then value: {expected}"
        )


def _table(
    name: str, dims: Sequence[str], columns: Sequence[str], rows: Sequence[Any]
) -> tuple[dict[str, npt.NDArray[Any]], npt.NDArray[np.float64]]:
    """Return a long table as the pair `build` takes, with its columns checked."""
    _columns(name, dims, columns)
    expected = list(dims) + ["value"]
    held = list(zip(*rows)) if rows else [[] for _ in expected]
    labels = {dim: np.asarray(held[j]) for j, dim in enumerate(dims)}
    return labels, np.asarray(held[-1], dtype=np.float64)


def _members(name: str, entry: Mapping[str, Any]) -> npt.NDArray[Any]:
    """Return a set's members from the mapping form of an inline entry.

    The mapping declares `dtype` and `members`. Raises ValueError for a
    missing key, for a dtype that is not a datetime64 or a timedelta64 dtype,
    and for a member that does not convert exactly to that dtype.
    """
    what = f"set {name!r}"
    _only(entry, SET_KEYS, what)
    missing = " and ".join(repr(key) for key in SET_KEYS if key not in entry)
    if missing:
        raise ValueError(f"{what} declares no {missing}; write dtype and members")
    given = entry["dtype"]
    message = (
        f"{what} declares the dtype {given!r}; write a datetime64 or a "
        f"timedelta64 dtype, or write the members as a list"
    )
    try:
        dtype = np.dtype(given)
    except TypeError:
        raise ValueError(message) from None
    if dtype.kind not in "Mm":
        raise ValueError(message)
    return as_members(entry["members"], dtype, what)


def from_inline(block: Mapping[str, Any], definition: Definition) -> dict[str, Any]:
    """Return the mapping `build` takes, from a file's inline block."""
    out = {}
    for name, value in block.items():
        parameter = definition.parameters.get(name)
        if parameter is not None and isinstance(value, dict):
            _only(value, ("columns", "rows"), f"parameter {name!r}")
            out[name] = _table(name, parameter.dims, value["columns"], value["rows"])
        elif parameter is not None:
            out[name] = np.asarray(value, dtype=np.float64)
        elif isinstance(value, dict):
            out[name] = _members(name, value)
        else:
            out[name] = np.asarray(value)
    return out


def _set_columns(name: str, columns: Sequence[str]) -> None:
    """Raise where a set table's columns are not the one column `member`."""
    if list(columns) != ["member"]:
        raise ValueError(
            f"set {name!r} is given columns {list(columns)}; a set table has "
            f"the one column 'member'"
        )


def from_tables(
    tables: Mapping[str, Mapping[str, npt.NDArray[Any]]], definition: Definition
) -> dict[str, Any]:
    """Return the mapping `build` takes, from the tables of a version 5 file.

    A table named after a set is that set's members under the column
    `member`. A table named after a parameter is its label columns and its
    `value` column. Raises ValueError for a table named after no set and no
    parameter, for a set table of other columns, and for a parameter table
    whose columns are not its dimensions then `value`.
    """
    out = {}
    for name, table in tables.items():
        if name in definition.sets:
            _set_columns(name, list(table))
            out[name] = np.asarray(table["member"])
            continue
        parameter = definition.parameters.get(name)
        if parameter is None:
            raise ValueError(
                f"the data contains the table {name!r}; declare it as a set or "
                f"a parameter"
            )
        _columns(name, parameter.dims, list(table))
        labels = {dim: np.asarray(table[dim]) for dim in parameter.dims}
        out[name] = (labels, np.asarray(table["value"], dtype=np.float64))
    return out


def write_npz(arrays: Mapping[str, Any], path: Any) -> None:
    """Write the arrays `_arrays` gathered as an `.npz` at `path`."""
    np.savez_compressed(path, **arrays)


def read_npz(path: Any, definition: Definition) -> dict[str, Any]:
    """Return the mapping `build` takes, from a version 2 to 4 data archive."""
    out = {}
    with np.load(path, allow_pickle=False) as held:
        for name in held.files:
            array = held[name]
            if array.dtype.names is None:
                out[name] = array
                continue
            parameter = definition.parameters.get(name)
            dims = () if parameter is None else parameter.dims
            _columns(name, dims, list(array.dtype.names))
            labels = {dim: array[dim] for dim in dims}
            values = np.asarray(array["value"], dtype=np.float64)
            out[name] = (labels, values)
    return out


def _read_data(data: Any, definition: Definition, version: int) -> dict[str, Any]:
    """Return the mapping `build` takes, from a data archive or directory.

    `nb.read_tables` reads the data of a version 5 file: an archive, or a
    directory of parquet files. `read_npz` reads the structured arrays of a
    file of version 2 to 4.
    """
    if version >= 5:
        return from_tables(nb.read_tables(data), definition)
    return read_npz(data, definition)


def _loads(text: str, data: Any, directory: Any) -> Any:
    spec = _spec(text)
    version = spec["version"]
    definition = _definition(spec)
    inside = spec.get("data")
    if inside is not None and data is not None:
        raise ValueError(
            "the file contains data and data= is given; pass one of the two sources"
        )
    if isinstance(inside, str):
        if directory is None:
            raise ValueError(
                f"the text refers to {inside!r} as its data, and text has no "
                f"directory to find it in; read the file with load(path)"
            )
        if Path(inside).name != inside:
            raise ValueError(
                f"a data file is written beside the model file with no "
                f"directory; got {inside!r}"
            )
        data = directory / inside
    elif isinstance(inside, dict):
        return definition.build(from_inline(inside, definition))
    elif inside is not None:
        raise ValueError(
            f"data is an inline mapping, the name of an .npz archive or the "
            f"name of a directory beside the file; got {type(inside).__name__}"
        )
    if data is None:
        return definition
    if isinstance(data, (str, Path)):
        return definition.build(_read_data(Path(data), definition, version))
    return definition.build(data)


def loads(text: str, data: Any = None) -> Any:
    """Return the definition `text` declares, or the model it builds.

    `data` is a mapping `build` takes, the path of an `.npz` archive or the
    path of a directory of parquet tables. Text that refers to a sidecar
    raises. Text has no directory to read the sidecar from.
    """
    return _loads(text, data, None)


def load(path: Any, data: Any = None) -> Any:
    """Return the definition the file at `path` declares, or its model."""
    path = Path(path)
    return _loads(path.read_text(), data, path.parent)


def dumps(
    what: Any, inline: bool = False, instructions: bool = False, version: int = VERSION
) -> str:
    """Return the text of a definition's file, or of a model's file.

    A model's data is included with `inline=True` alone. The text contains no
    sidecar line. `instructions=True` prefixes the comment block that
    explains the format. `version` is 5, 4 or 3. Version 3 writes the
    declarations a piecewise declaration generated in its place, and raises
    ValueError for a definition that contains one. Raises ValueError for a
    definition with `inline=True`. Raises TypeError for a value that is not a
    definition or a model.
    """
    if isinstance(what, Definition):
        if inline:
            raise ValueError(
                "a definition contains no data to inline; pass a model, or "
                "pass inline=False"
            )
        return yaml_text(structure(what, version), instructions)
    if not isinstance(what, Model):
        raise TypeError(
            f"a file contains a definition or a model; got {type(what).__name__}"
        )
    mapping = structure(what, version)
    if inline:
        mapping["data"] = to_inline(what, version)
    return yaml_text(mapping, instructions)


def _tables(model: Any) -> dict[str, dict[str, npt.NDArray[Any]]]:
    """Return a model's sets and parameters as long tables, keyed by name.

    A set is one table of its members under the column `member`. A
    parameter is one table with a label column per dimension and a `value`
    column, including one whose array covers the full product of its sets.
    Raises ValueError for a table whose labels are an object array.
    """
    sets, _, parameters, *_ = _parts(model, VERSION)
    tables: dict[str, dict[str, npt.NDArray[Any]]] = {}
    for held in sets:
        tables[held.name] = {"member": np.asarray(held.labels)}
    for parameter in parameters:
        labels, values = nb.to_long(parameter.materialise())
        table = {dim: labels[dim] for dim in parameter.dims}
        table["value"] = values
        tables[parameter.name] = table
    for name, table in tables.items():
        for field in table.values():
            if field.dtype.hasobject:
                raise ValueError(
                    f"{name!r} is an object array, and a file stores no object "
                    f"array without pickling; give its labels one dtype"
                )
    return tables


def content_hash(model: Any) -> str:
    """Return the content hash of a model, as 64 hexadecimal characters.

    The hash covers the structure of version 5 without the name, and every
    value of the tables of its sets and parameters. The order of the set
    members, the sets of a variable and the terms of an expression are part
    of it. The declaration order, the name, the data format of a file and the
    dtype width of a label are not. Raises TypeError for a definition or for
    another object that is not a model.
    """
    if not isinstance(model, Model):
        raise TypeError(f"content_hash takes a model; got {type(model).__name__}")
    mapping = structure(model, 5)
    mapping.pop("name")
    mapping.pop("data", None)
    mapping["sets"] = sorted(mapping["sets"])
    return nb.digest(_tables(model), document=mapping)


def _check_data_format(
    data_format: Any, version: int, path: Path, what: Any, inline: bool
) -> None:
    """Raise ValueError for a data format the file at `path` cannot write."""
    if data_format not in ("npz", "parquet"):
        raise ValueError(
            f"data_format {data_format!r} is not supported at {path}; write "
            f"'npz' or 'parquet'"
        )
    if data_format == "npz":
        return
    if version < 5:
        raise ValueError(
            f"data_format 'parquet' is not supported at version {version}; "
            f"write version 5 or data_format 'npz'"
        )
    if not path.suffix:
        raise ValueError(
            f"path {path} has no suffix for data_format 'parquet'; write a file "
            f"name with a suffix"
        )
    if inline or not isinstance(what, Model):
        raise ValueError(
            f"data_format 'parquet' writes the data of a model at {path}; write "
            f"data_format 'npz' or a model with inline=False"
        )


def save(
    what: Any,
    path: Any,
    inline: bool = False,
    instructions: bool = False,
    version: int = VERSION,
    data_format: str = "npz",
) -> None:
    """Write `what` to `path`: a definition's file, or a model's with its data.

    A model's data goes beside the file under the file's stem, or into the
    file itself with `inline=True`. `data_format` is "npz" for one archive
    `<stem>.npz`, or "parquet" for a directory `<stem>` of one parquet file
    per table, written at version 5 alone. `instructions=True` writes the
    comment block that explains the format at the top of the file.
    `version` is 5, 4 or 3. Version 3 writes the declarations a piecewise
    declaration generated in its place, and raises ValueError for a
    definition that contains one. Raises ValueError for a `data_format`
    other than "npz" and "parquet", for "parquet" at version 3 or version 4,
    for "parquet" at a path with no suffix, and for "parquet" with
    `inline=True` or a definition.
    """
    path = Path(path)
    version = written_version(version)
    _check_data_format(data_format, version, path, what, inline)
    if isinstance(what, Model) and not inline:
        mapping = structure(what, version)
        directory = data_format == "parquet"
        sidecar = path.with_suffix("") if directory else path.with_suffix(".npz")
        mapping["data"] = sidecar.name
        if version >= 5:
            nb.write_tables(sidecar, _tables(what))
        else:
            write_npz(_arrays(what, version), sidecar)
        path.write_text(yaml_text(mapping, instructions))
        return
    path.write_text(dumps(what, inline, instructions, version))
