import importlib
import re
import textwrap

import nimblend as nb
import numpy as np
import pytest

from nimopt import (
    Definition,
    Model,
    Param,
    Set,
    Sum,
    dumps,
    load,
    loads,
    save,
    subset,
)
from nimopt.files import (
    CONSTRAINT_KEYS,
    INSTRUCTIONS,
    INSTRUCTIONS_V3,
    INSTRUCTIONS_V4,
    KEYS,
    PIECEWISE_KEYS,
    VARIABLE_KEYS,
    yaml_text,
)
from nimopt.models import MODELS
from nimopt.models import transport as worked_transport
from reference import dense_matrix


def module(name):
    return importlib.import_module(f"nimopt.models.{name}")


DISPATCH = textwrap.dedent(
    """\
    version: 5
    name: dispatch
    sense: min
    sets: [G, T]
    parameters:
      price: [G, T]
      eta: [G, T]
      cap: [G, T]
      ramp_limit: [G, T]
      load: [T]
      budget: [G]
      live: [G]
    variables:
      gen:
        sets: [G, T]
        upper: cap
    constraints:
      balance:
        relation: Sum(G, gen[G, T]) == load[T]
      ramp:
        relation: gen[G, T] - gen[G, T - 1] <= ramp_limit[G, T]
      annual_cap:
        relation: Sum(T, gen[G, T]) <= budget[G]
        where: live
    objective: Sum(G, T, (price[G, T] / eta[G, T]) * gen[G, T])
    """
)


def dispatch():
    d = Definition("dispatch", sense="min")
    G, T = d.set("G"), d.set("T")
    price, eta = d.param("price", (G, T)), d.param("eta", (G, T))
    cap, ramp_limit = d.param("cap", (G, T)), d.param("ramp_limit", (G, T))
    load_ = d.param("load", (T,))
    budget, live = d.param("budget", (G,)), d.param("live", (G,))
    gen = d.var("gen", (G, T), upper=cap)
    d.constraint("balance", Sum(G, gen[G, T]) == load_[T])
    d.constraint("ramp", gen[G, T] - gen[G, T - 1] <= ramp_limit[G, T])
    d.constraint("annual_cap", Sum(T, gen[G, T]) <= budget[G], where=live)
    d.set_objective(Sum(G, T, (price[G, T] / eta[G, T]) * gen[G, T]))
    return d


def test_a_definition_writes_the_file_the_spec_shows():
    assert dumps(dispatch()) == DISPATCH


def test_the_file_reads_back_to_a_definition_that_writes_the_same_file():
    d = loads(DISPATCH)
    assert isinstance(d, Definition)
    assert list(d.sets) == ["G", "T"]
    assert d.variables["gen"].upper is d.parameters["cap"]
    assert d.constraints["annual_cap"][1] is d.parameters["live"]
    assert dumps(d) == DISPATCH


def test_defaults_are_omitted_and_read_back_as_defaults():
    d = Definition("d")
    S = d.set("S")
    d.var("x", (S,))
    d.var("z", (S,), lower=-np.inf, upper=3.0, integer=True)
    text = dumps(d)
    assert (
        "  x:\n    sets: [S]\n"
        "  z:\n    sets: [S]\n    lower: -.inf\n    upper: 3.0\n    integer: true\n"
    ) in text
    back = loads(text)
    assert (back.variables["x"].lower, back.variables["x"].upper) == (0.0, np.inf)
    assert (back.variables["z"].lower, back.variables["z"].upper) == (-np.inf, 3.0)
    assert back.variables["z"].integer is True


def test_a_subset_and_stated_rows_write_as_the_definition_takes_them():
    d = Definition("d")
    P, W = d.set("P"), d.set("W")
    cost = d.param("cost", (P, W))
    flow = d.var("flow", (P, W), subset=cost)
    d.constraint("all", Sum(W, flow[P, W]) <= 1.0, over=(P,))
    text = dumps(d)
    assert "    subset: cost\n" in text
    assert "    over: [P]\n" in text
    back = loads(text)
    assert back.variables["flow"].subset is back.parameters["cost"]
    assert [s.name for s in back.constraints["all"][2]] == ["P"]


def test_a_model_writes_its_structure_in_order_of_first_appearance():
    P = Set("P", np.array(["a", "b"]))
    cost = Param.from_dense("cost", (P,), np.ones(2))
    m = Model("m", sense="max")
    x = m.var("x", (P,), upper=cost)
    m.constraint("cap", Sum(P, cost[P] * x[P]) <= 3.0)
    assert dumps(m) == textwrap.dedent(
        """\
        version: 5
        name: m
        sense: max
        sets: [P]
        parameters:
          cost: [P]
        variables:
          x:
            sets: [P]
            upper: cost
        constraints:
          cap:
            relation: Sum(P, cost[P] * x[P]) <= 3
        """
    )


def test_a_model_over_a_domain_with_no_name_is_refused_by_name():
    P = Set("P", np.array(["a", "b"]))
    m = Model("m")
    x = m.var("x", (P,))
    m.constraint("cap", x[P] <= 1.0, where=subset((P,), {"P": np.array(["a"])}))
    with pytest.raises(ValueError, match="constraint 'cap'.*no name.*parameter"):
        dumps(m)
    n = Model("n")
    n.var("y", (P,), subset=subset((P,), {"P": np.array(["a"])}))
    with pytest.raises(ValueError, match="variable 'y'.*no name.*parameter"):
        dumps(n)


def test_a_model_whose_symbol_the_spelling_cannot_address_is_refused():
    P = Set("my-set", np.array(["a"]))
    m = Model("m")
    m.var("x", (P,))
    with pytest.raises(ValueError, match="'my-set'.*identifier"):
        dumps(m)


HEAD = "version: 2\nname: d\nsense: min\nsets: [S]\n"
ONE_VARIABLE = f"{HEAD}variables:\n  x: {{sets: [S]}}\n"


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("name: d\nsense: min\n", "version"),
        ("version: 1\nname: d\nsense: min\n", "version 1"),
        ("version: 2\nname: d\nsense: min\nextra: 1\n", "extra"),
        (f"{HEAD}variables:\n  x: {{sets: [S], bound: 1}}\n", "bound"),
        (
            f"{ONE_VARIABLE}constraints:\n  c: {{relation: 'x[S] <= 1', on: S}}\n",
            "on",
        ),
        (
            f"{ONE_VARIABLE}constraints:\n  c: {{relation: 'x[S] + 1'}}\n",
            "no comparison",
        ),
        (f"{ONE_VARIABLE}objective: 'x[S] <= 1'\n", "comparison"),
        (f"{HEAD}parameters:\n  c: [Q]\n", "'Q'"),
        (f"{HEAD}variables:\n  x: {{sets: [S], upper: cap}}\n", "'cap'"),
        ("- 1\n", "mapping"),
    ],
)
def test_a_file_the_format_does_not_carry_is_refused_naming_what(text, names):
    with pytest.raises(ValueError, match=names):
        loads(text)


def same_model(a, b):
    assert (a.n_rows, a.n_columns, a.nnz) == (b.n_rows, b.n_columns, b.nnz)
    assert np.array_equal(dense_matrix(a), dense_matrix(b))
    assert np.array_equal(a.objective_coefficients(), b.objective_coefficients())
    assert [c.n_rows for c in a.constraints.values()] == [
        c.n_rows for c in b.constraints.values()
    ]


@pytest.mark.parametrize("name", MODELS)
def test_every_worked_model_round_trips_through_its_file(name):
    held = module(name)
    d = held.definition()
    text = dumps(d)
    back = loads(text)
    assert dumps(back) == text
    inputs = held.data()
    same_model(d.build(inputs), back.build(inputs))
    assert back.build(inputs).solve().objective == pytest.approx(
        d.build(inputs).solve().objective
    )


def test_a_file_is_saved_and_loaded_as_a_definition(tmp_path):
    path = tmp_path / "dispatch.yaml"
    save(dispatch(), path)
    assert path.read_text() == DISPATCH
    assert dumps(load(path)) == DISPATCH


def transport_model():
    """The worked transport model bound to its inputs."""
    return worked_transport.definition().build(worked_transport.data())


@pytest.mark.parametrize("form", ["npz", "parquet"])
@pytest.mark.parametrize("name", MODELS)
def test_every_worked_model_round_trips_in_both_forms(tmp_path, name, form):
    module = importlib.import_module(f"nimopt.models.{name}")
    model = module.definition().build(module.data())
    save(model, tmp_path / "m.yaml", data_format=form)
    assert "version: 5" in (tmp_path / "m.yaml").read_text()
    assert (tmp_path / ("m.npz" if form == "npz" else "m")).exists()
    assert load(tmp_path / "m.yaml").solve().objective == pytest.approx(
        model.solve().objective, rel=1e-9
    )


def test_version_5_writes_each_set_and_parameter_as_a_long_table(tmp_path):
    save(transport_model(), tmp_path / "m.yaml")
    tables = nb.read_tables(tmp_path / "m.npz")
    assert {name: list(t) for name, t in tables.items()} == {
        "P": ["member"],
        "W": ["member"],
        "cost": ["P", "W", "value"],
        "supply": ["P", "value"],
        "demand": ["W", "value"],
    }
    # supply covers every plant: a long table, not a grid
    assert tables["supply"]["value"].size == 4


def test_a_version_4_file_loads_as_before(tmp_path):
    model = worked_transport.definition().build(worked_transport.data())
    save(model, tmp_path / "m.yaml", version=4)
    assert load(tmp_path / "m.yaml").solve().objective == pytest.approx(
        model.solve().objective, rel=1e-9
    )


def test_parquet_with_version_4_raises(tmp_path):
    with pytest.raises(ValueError, match="data_format"):
        save(transport_model(), tmp_path / "m.yaml", version=4, data_format="parquet")


def test_an_unknown_data_format_raises(tmp_path):
    with pytest.raises(ValueError, match="data_format"):
        save(transport_model(), tmp_path / "m.yaml", data_format="csv")


def test_parquet_needs_a_file_suffix(tmp_path):
    with pytest.raises(ValueError, match="suffix"):
        save(transport_model(), tmp_path / "m", data_format="parquet")


@pytest.mark.parametrize("form", ["npz", "parquet"])
def test_saving_twice_replaces_the_data(tmp_path, form):
    data = worked_transport.data()
    first = worked_transport.definition().build(data)
    save(first, tmp_path / "m.yaml", data_format=form)
    second = worked_transport.definition().build({**data, "demand": data["demand"] * 2})
    save(second, tmp_path / "m.yaml", data_format=form)
    assert load(tmp_path / "m.yaml").solve().objective == pytest.approx(
        second.solve().objective, rel=1e-9
    )


def test_a_version_5_table_that_names_no_symbol_raises(tmp_path):
    save(transport_model(), tmp_path / "m.yaml")
    tables = nb.read_tables(tmp_path / "m.npz")
    tables["extra"] = {"value": np.array([1.0])}
    nb.write_tables(tmp_path / "m.npz", tables)
    with pytest.raises(ValueError, match="the data contains the table 'extra'"):
        load(tmp_path / "m.yaml")


def test_a_version_5_set_table_of_other_columns_raises(tmp_path):
    save(transport_model(), tmp_path / "m.yaml")
    tables = nb.read_tables(tmp_path / "m.npz")
    tables["P"] = {"value": np.array([1.0])}
    nb.write_tables(tmp_path / "m.npz", tables)
    with pytest.raises(ValueError, match="set 'P' is given columns"):
        load(tmp_path / "m.yaml")


def test_parquet_writes_no_data_file_for_a_definition_or_an_inline_model(tmp_path):
    with pytest.raises(ValueError, match="data_format"):
        save(transport_model(), tmp_path / "m.yaml", inline=True, data_format="parquet")
    with pytest.raises(ValueError, match="data_format"):
        save(worked_transport.definition(), tmp_path / "d.yaml", data_format="parquet")
    assert list(tmp_path.iterdir()) == []


def test_a_definition_has_nothing_to_inline(tmp_path):
    with pytest.raises(ValueError, match="no data to inline"):
        save(dispatch(), tmp_path / "d.yaml", inline=True)


def built_transport():
    inputs = worked_transport.data()
    return worked_transport.definition().build(inputs), inputs


def test_a_model_inlines_its_data_in_the_three_shapes():
    P = Set("P", np.array(["a", "b"]))
    W = Set("W", np.array(["u", "v", "w"]))
    cost = Param.from_long(
        "cost",
        (P, W),
        {"P": np.array(["a", "b"]), "W": np.array(["u", "w"])},
        np.array([1.0, 2.0]),
    )
    cap = Param.from_dense("cap", (P,), np.array([4.0, 9.0]))
    m = Model("m")
    x = m.var("x", (P, W), subset=cost, upper=cap)
    m.constraint("cap", Sum(W, cost[P, W] * x[P, W]) <= cap[P])
    text = dumps(m, inline=True)
    # `cap` leads `cost` because a variable's bounds are walked before its subset
    assert text.endswith(
        textwrap.dedent(
            """\
            data:
              P: [a, b]
              W: [u, v, w]
              cap: [4.0, 9.0]
              cost:
                columns: [P, W, value]
                rows:
                - [a, u, 1.0]
                - [b, w, 2.0]
            """
        )
    )
    back = loads(text)
    assert isinstance(back, Model)
    same_model(m, back)


def test_a_long_parameter_covering_its_product_inlines_as_a_grid():
    P = Set("P", np.array(["a", "b"]))
    full = Param.from_long(
        "full", (P,), {"P": np.array(["b", "a"])}, np.array([2.0, 1.0])
    )
    m = Model("m")
    x = m.var("x", (P,), upper=full)
    m.constraint("cap", x[P] <= full[P])
    assert "  full: [1.0, 2.0]\n" in dumps(m, inline=True)


def test_a_file_with_an_inline_block_loads_to_a_built_model(tmp_path):
    m, _ = built_transport()
    path = tmp_path / "transport.yaml"
    save(m, path, inline=True)
    back = load(path)
    assert isinstance(back, Model)
    same_model(m, back)
    assert back.solve().objective == pytest.approx(m.solve().objective)


def test_a_model_saves_its_data_beside_the_file_and_loads_back(tmp_path):
    m, _ = built_transport()
    path = tmp_path / "transport.yaml"
    save(m, path)
    assert path.read_text().endswith("data: transport.npz\n")
    assert (tmp_path / "transport.npz").is_file()
    back = load(path)
    assert isinstance(back, Model)
    same_model(m, back)
    a, b = m.assemble(), back.assemble()
    assert np.array_equal(a.indptr, b.indptr)
    assert np.array_equal(a.indices, b.indices)
    assert np.array_equal(a.values, b.values)
    assert np.array_equal(a.col_lower, b.col_lower)
    assert np.array_equal(a.col_upper, b.col_upper)
    assert np.array_equal(a.col_cost, b.col_cost)


def test_the_sidecar_holds_the_three_shapes_under_the_symbols_names(tmp_path):
    # version 4 writes a set as a list, a parameter over its full product as a
    # dense grid, and one over less as a table of its dimensions and value
    m, inputs = built_transport()
    save(m, tmp_path / "t.yaml", version=4)
    with np.load(tmp_path / "t.npz", allow_pickle=False) as held:
        assert set(held.files) == set(inputs)
        assert held["cost"].dtype.names == ("P", "W", "value")
        assert held["supply"].shape == inputs["supply"].shape
        assert held["P"].tolist() == inputs["P"].tolist()


def test_a_definition_builds_from_a_sidecar_named_by_the_caller(tmp_path):
    m, _ = built_transport()
    save(m, tmp_path / "t.yaml")
    d = worked_transport.definition()
    save(d, tmp_path / "bare.yaml")
    back = load(tmp_path / "bare.yaml", data=tmp_path / "t.npz")
    assert isinstance(back, Model)
    same_model(m, back)
    also = load(tmp_path / "bare.yaml", data=worked_transport.data())
    same_model(m, also)


def test_two_sources_for_one_model_are_refused(tmp_path):
    m, inputs = built_transport()
    save(m, tmp_path / "t.yaml")
    with pytest.raises(ValueError, match="two sources"):
        load(tmp_path / "t.yaml", data=inputs)
    with pytest.raises(ValueError, match="two sources"):
        loads(dumps(m, inline=True), data=inputs)


def test_text_cannot_name_a_sidecar():
    with pytest.raises(ValueError, match="no directory"):
        loads(DISPATCH + "data: dispatch.npz\n")


def test_a_sidecar_name_carries_no_directory(tmp_path):
    (tmp_path / "d.yaml").write_text(DISPATCH + "data: ../elsewhere.npz\n")
    with pytest.raises(ValueError, match="no directory"):
        load(tmp_path / "d.yaml")


def test_an_inline_table_states_the_dimensions_then_value():
    text = DISPATCH + textwrap.dedent(
        """\
        data:
          G: [base]
          T: [0]
          price: [[1.0]]
          eta: [[1.0]]
          cap: [[1.0]]
          ramp_limit: [[1.0]]
          load: [1.0]
          budget: [1.0]
          live:
            columns: [value, G]
            rows:
            - [1.0, base]
        """
    )
    with pytest.raises(ValueError, match="'live'.*\\['G', 'value'\\]"):
        loads(text)


def test_an_object_array_is_refused_before_the_sidecar_is_written(tmp_path):
    P = Set("P", np.array(["a", 1], dtype=object))
    m = Model("m")
    m.var("x", (P,))
    with pytest.raises(ValueError, match="'P'.*object"):
        save(m, tmp_path / "m.yaml")
    assert not (tmp_path / "m.npz").exists()


def test_the_data_a_sidecar_carries_is_named_by_the_file(tmp_path):
    m, inputs = built_transport()
    save(m, tmp_path / "t.yaml")
    with np.load(tmp_path / "t.npz", allow_pickle=False) as held:
        keep = {name: held[name] for name in held.files if name != "cost"}
    np.savez(tmp_path / "t.npz", **keep)
    with pytest.raises(ValueError, match="does not cover \\['cost'\\]"):
        load(tmp_path / "t.yaml")


def test_a_sidecar_keeps_the_dtype_each_label_column_carries(tmp_path):
    # a structured array read row by row returns a datetime64 as the integer
    # behind it, and the label then resolves against nothing
    hours = np.array(["2030-01-01", "2030-01-02", "2030-01-03"], dtype="datetime64[ns]")
    P = Set("P", np.array(["a", "b"]))
    T = Set("T", hours)
    cost = Param.from_long(
        "cost",
        (P, T),
        {"P": np.array(["a", "b"]), "T": hours[[0, 2]]},
        np.array([1.0, 2.0]),
    )
    m = Model("m")
    x = m.var("x", (P, T), subset=cost)
    m.constraint("cap", Sum(T, cost[P, T] * x[P, T]) <= 1.0)
    path = tmp_path / "m.yaml"
    save(m, path)
    with np.load(tmp_path / "m.npz", allow_pickle=False) as held:
        assert held["cost"].dtype["T"] == np.dtype("datetime64[ns]")
    back = load(path)
    assert isinstance(back, Model)
    same_model(m, back)


def test_an_objective_over_no_dimension_survives_the_file():
    d = Definition("scalar", sense="min")
    S = d.set("S")
    theta = d.var("theta", (), lower=-np.inf)
    x = d.var("x", (S,))
    d.constraint("tail", theta - Sum(S, x[S]) >= 0.0)
    d.set_objective(theta)
    text = dumps(d)
    assert "objective: theta\n" in text
    assert dumps(loads(text)) == text


def test_dumps_prefixes_the_block_where_instructions_is_asked():
    assert (
        yaml_text({"version": 2}, instructions=True) == INSTRUCTIONS_V3 + "version: 2\n"
    )
    assert (
        yaml_text({"version": 4}, instructions=True) == INSTRUCTIONS_V4 + "version: 4\n"
    )
    assert yaml_text({"version": 5}, instructions=True) == INSTRUCTIONS + "version: 5\n"
    assert yaml_text({"version": 2}) == "version: 2\n"


def test_a_definition_writes_the_block_only_where_instructions_is_asked():
    d = dispatch()
    assert dumps(d, instructions=True) == INSTRUCTIONS + dumps(d)
    assert "#" not in dumps(d)


def test_a_model_writes_the_block_above_its_inline_data():
    m = worked_transport.definition().build(worked_transport.data())
    text = dumps(m, inline=True, instructions=True)
    assert text == INSTRUCTIONS + dumps(m, inline=True)
    block, head, data = (
        text.index(s) for s in ("Reading this file", "version: 5", "data:")
    )
    assert block < head < data


def test_save_writes_a_definition_with_the_block(tmp_path):
    d = dispatch()
    save(d, tmp_path / "d.yaml", instructions=True)
    assert (tmp_path / "d.yaml").read_text() == INSTRUCTIONS + dumps(d)


def test_save_writes_a_model_with_the_block_above_the_sidecar_line(tmp_path):
    m = worked_transport.definition().build(worked_transport.data())
    save(m, tmp_path / "m.yaml", instructions=True)
    text = (tmp_path / "m.yaml").read_text()
    assert text == INSTRUCTIONS + dumps(m) + "data: m.npz\n"


def test_a_file_carrying_the_block_reads_to_the_definition_the_rest_states():
    d = dispatch()
    assert dumps(loads(dumps(d, instructions=True))) == dumps(d)


def test_a_definition_with_the_block_round_trips_to_the_same_text():
    text = dumps(dispatch(), instructions=True)
    assert dumps(loads(text), instructions=True) == text


def test_a_saved_model_with_the_block_loads_and_saves_to_the_same_file(tmp_path):
    m = worked_transport.definition().build(worked_transport.data())
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    save(m, tmp_path / "a" / "m.yaml", instructions=True)
    save(load(tmp_path / "a" / "m.yaml"), tmp_path / "b" / "m.yaml", instructions=True)
    again = (tmp_path / "b" / "m.yaml").read_text()
    assert again == (tmp_path / "a" / "m.yaml").read_text()


def test_the_block_names_every_key_of_the_format():
    # a key added to the format without a line in the block fails here
    for key in (*KEYS, *VARIABLE_KEYS, *CONSTRAINT_KEYS, *PIECEWISE_KEYS):
        assert re.search(rf"\b{key}\b", INSTRUCTIONS), key


def test_the_block_is_ascii_comment_lines():
    # every line is a YAML comment, and the loader ignores it; the text is
    # ASCII and the file is written the same under any locale
    for block in (INSTRUCTIONS, INSTRUCTIONS_V3):
        lines = block.splitlines()
        assert lines and all(line.startswith("#") for line in lines)
        assert block.endswith("\n")
        assert block.isascii()


def test_an_unknown_key_is_written_as_text():
    text = "version: 3\nname: m\nsense: min\nextra: 1\nother: 2\n"
    with pytest.raises(
        ValueError,
        match="a model file contains the unknown keys 'extra', 'other'; "
        "write only 'version', 'name', 'sense'",
    ):
        loads(text)


CURVE = textwrap.dedent(
    """\
    version: 5
    name: curve
    sense: min
    sets: [G, T, B]
    parameters:
      xp: [G, B]
      yp: [G, B]
      demand: [T]
    variables:
      p:
        sets: [G, T]
      c:
        sets: [G, T]
    constraints:
      balance:
        relation: Sum(G, p[G, T]) == demand[T]
    piecewise:
      cost:
        x: p[G, T]
        x_points: xp[G, B]
        y: c[G, T]
        y_points: yp[G, B]
        sign: '>='
        method: incremental
    objective: Sum(G, T, c[G, T])
    """
)


def test_a_definition_writes_its_piecewise_declaration():
    from test_definition import curve

    assert dumps(curve()) == CURVE


def test_a_piecewise_declaration_reads_back_to_the_same_file():
    d = loads(CURVE)
    assert list(d.piecewise_declarations) == ["cost"]
    assert dumps(d) == CURVE


def test_an_active_expression_reads_back_to_the_same_file():
    d = Definition("d")
    G, B = d.set("G"), d.set("B")
    xp = d.param("xp", (G, B))
    x, y = d.var("x", (G,)), d.var("y", (G,))
    u = d.var("u", (G,), upper=1.0, integer=True)
    d.piecewise("cost", x[G], xp[G, B], y[G], xp[G, B], "==", "incremental", u[G])
    text = dumps(d)
    assert "    active: u[G]\n" in text
    assert dumps(loads(text)) == text


def test_a_model_saves_its_piecewise_declaration_as_version_five(tmp_path):
    from test_definition import curve, curve_data

    save(curve().build(curve_data()), tmp_path / "m.yaml")
    text = (tmp_path / "m.yaml").read_text()
    assert text.startswith("version: 5\n")
    assert "  cost:\n    x: p[G, T]\n" in text
    assert "cost_" not in text
    back = load(tmp_path / "m.yaml")
    assert list(back.piecewise_declarations) == ["cost"]
    assert back.solve().objective == pytest.approx(85.0)
    save(back, tmp_path / "again.yaml")
    again = (tmp_path / "again.yaml").read_text()
    assert again == text.replace("data: m.npz", "data: again.npz")


def test_a_model_saves_the_generated_declarations_as_version_three(tmp_path):
    from test_definition import curve, curve_data

    save(curve().build(curve_data()), tmp_path / "m.yaml", version=3)
    text = (tmp_path / "m.yaml").read_text()
    assert text.startswith("version: 3\n")
    assert "piecewise" not in text
    assert "    subset: cost_members\n" in text
    assert "xp" not in text
    back = load(tmp_path / "m.yaml")
    assert back.piecewise_declarations == {}
    assert back.solve().objective == pytest.approx(85.0)


@pytest.mark.parametrize("version", [3, 4])
def test_a_model_with_a_piecewise_declaration_round_trips_inline(version):
    from test_definition import curve, curve_data

    text = dumps(curve().build(curve_data()), inline=True, version=version)
    back = loads(text)
    assert back.solve().objective == pytest.approx(85.0)
    assert dumps(back, inline=True, version=version) == text


def test_a_definition_with_a_piecewise_declaration_is_not_written_as_version_three(
    tmp_path,
):
    from test_definition import curve

    message = (
        "definition 'curve' contains piecewise 'cost'; write version 4 or "
        "build the model first"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        dumps(curve(), version=3)
    with pytest.raises(ValueError, match=re.escape(message)):
        save(curve(), tmp_path / "d.yaml", version=3)


def test_a_definition_without_one_is_written_as_version_three():
    text = dumps(dispatch(), version=3)
    assert text == DISPATCH.replace("version: 5\n", "version: 3\n")
    assert dumps(loads(text)) == DISPATCH


@pytest.mark.parametrize("version", [2, 6, "4", True])
def test_a_file_is_written_only_as_version_three_four_or_five(version):
    with pytest.raises(
        ValueError,
        match=re.escape(f"a file is written in version 3, 4 or 5; got {version!r}"),
    ):
        dumps(dispatch(), version=version)


def test_the_version_three_block_is_written_above_a_version_three_file():
    text = dumps(dispatch(), instructions=True, version=3)
    assert text == INSTRUCTIONS_V3 + dumps(dispatch(), version=3)
    assert "piecewise" not in INSTRUCTIONS_V3
    assert "format version 3" in INSTRUCTIONS_V3


def test_a_version_three_file_with_piecewise_raises():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "the file declares version 3 and contains piecewise; declare version 4"
        ),
    ):
        loads(CURVE.replace("version: 5\n", "version: 3\n"))


def test_an_unknown_key_in_a_piecewise_entry_raises():
    text = CURVE.replace(
        "    method: incremental\n", "    method: incremental\n    segments: 3\n"
    )
    with pytest.raises(
        ValueError, match="piecewise 'cost' contains the unknown key 'segments'"
    ):
        loads(text)


def test_a_piecewise_entry_without_a_required_key_raises():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "piecewise 'cost' declares no 'method'; write 'x', 'x_points', "
            "'y', 'y_points', 'sign', 'method'"
        ),
    ):
        loads(CURVE.replace("    method: incremental\n", ""))


def relaxed_curve_model():
    """A model whose piecewise declaration is relaxed."""
    G = Set("G", np.array(["g0"]))
    K = Set("K", np.arange(3))
    xp = Param.from_dense("xp", (G, K), [[2.0, 5.0, 10.0]])
    yp = Param.from_dense("yp", (G, K), [[20.0, 35.0, 80.0]])
    m = Model("relaxed")
    p = m.var("p", (G,), upper=10.0)
    c = m.var("c", (G,), lower=-1e4)
    u = m.var("u", (G,), upper=1.0)
    m.piecewise(
        "curve",
        x=p[G],
        x_points=xp[G, K],
        y=c[G],
        y_points=yp[G, K],
        sign=">=",
        method="incremental",
        active=u[G],
        relaxed=True,
    )
    demand = Param.from_dense("demand", (G,), np.array([0.5]))
    m.constraint("meet", p[G] >= demand[G])
    m.set_objective(Sum(G, c[G]))
    return m


def test_a_relaxed_declaration_round_trips_as_version_five(tmp_path):
    m = relaxed_curve_model()
    save(m, tmp_path / "m.yaml")
    assert "relaxed: true" in (tmp_path / "m.yaml").read_text()
    back = load(tmp_path / "m.yaml")
    assert back.piecewise_declarations["curve"].relaxed is True
    assert back.solve().objective == pytest.approx(3.5)


def test_a_declaration_that_is_not_relaxed_writes_no_relaxed_key(tmp_path):
    from test_definition import curve, curve_data

    save(curve().build(curve_data()), tmp_path / "m.yaml")
    assert "relaxed" not in (tmp_path / "m.yaml").read_text()


def test_a_where_parameter_round_trips_as_version_five(tmp_path):
    from test_definition import split, split_data

    save(split().build(split_data()), tmp_path / "m.yaml")
    text = (tmp_path / "m.yaml").read_text()
    assert "    where: committed\n" in text
    assert "    where: flexible\n" in text
    back = load(tmp_path / "m.yaml")
    assert back.piecewise_declarations["on"].where.name == "committed"
    assert back.solve().objective == pytest.approx(34.5)
    save(back, tmp_path / "again.yaml")
    again = (tmp_path / "again.yaml").read_text()
    assert again == text.replace("data: m.npz", "data: again.npz")


def test_a_where_of_sets_is_written_as_their_names(tmp_path):
    # a: 10 at slope 1 and 5 at slope 2; b's slope is 2 throughout
    G = Set("G", np.array(["a", "b"]))
    K = Set("K", np.arange(3))
    xp = Param.from_dense("xp", (G, K), [[0.0, 10.0, 20.0], [0.0, 10.0, 20.0]])
    yp = Param.from_dense("yp", (G, K), [[0.0, 10.0, 30.0], [0.0, 20.0, 40.0]])
    m = Model("sets")
    p = m.var("p", (G,))
    c = m.var("c", (G,))
    m.constraint("meet", Sum(G, p[G]) == 15.0)
    m.piecewise("curve", p[G], xp[G, K], c[G], yp[G, K], ">=", "tangent", where=(G,))
    m.set_objective(Sum(G, c[G]))
    save(m, tmp_path / "m.yaml")
    assert "    where: [G]\n" in (tmp_path / "m.yaml").read_text()
    assert load(tmp_path / "m.yaml").solve().objective == pytest.approx(20.0)


def test_a_declaration_without_where_writes_no_where_key(tmp_path):
    from test_definition import curve, curve_data

    save(curve().build(curve_data()), tmp_path / "m.yaml")
    assert "where:" not in (tmp_path / "m.yaml").read_text()


def test_a_where_that_identifies_an_undeclared_parameter_raises():
    from test_definition import split

    text = dumps(split()).replace("where: committed", "where: nowhere")
    message = (
        "piecewise 'on' where refers to the undeclared parameter 'nowhere'; "
        "declare it under parameters"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        loads(text)


def test_a_where_domain_with_no_name_raises_on_save(tmp_path):
    from test_piecewise import forms_model

    m = forms_model(lambda G, B: subset((G,), {"G": np.array(["b"])}))
    message = (
        "piecewise 'curve' gives where= a domain with no name; declare its "
        "members as a parameter and refer to that parameter"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        save(m, tmp_path / "m.yaml")


def test_a_declaration_with_where_saves_its_generated_rows_as_version_three(tmp_path):
    from test_definition import split, split_data

    save(split().build(split_data()), tmp_path / "m.yaml", version=3)
    text = (tmp_path / "m.yaml").read_text()
    assert "piecewise" not in text
    assert load(tmp_path / "m.yaml").solve().objective == pytest.approx(34.5)


def test_a_set_named_by_a_keyword_is_refused_when_it_is_declared():
    d = Definition("keywords")
    with pytest.raises(ValueError, match="'lambda'.*keyword"):
        d.set("lambda")


def test_a_model_with_a_set_named_by_a_keyword_is_not_written():
    T = Set("lambda", np.array(["a"]))
    m = Model("keywords")
    x = m.var("x", (T,))
    m.constraint("c", x[T] <= 1.0)
    with pytest.raises(ValueError, match="'lambda'.*keyword"):
        dumps(m)


def test_a_model_with_one_name_for_two_kinds_is_not_written():
    # the file has one table of symbols; loads raises on the same name
    T = Set("T", np.array(["a", "b"]))
    cap = Param.from_dense("cap", (T,), np.array([1.0, 2.0]))
    m = Model("kinds")
    x = m.var("cap", (T,), upper=cap)
    m.constraint("c", x[T] <= 5.0)
    message = "variable 'cap' is already declared as a parameter; declare another name"
    with pytest.raises(ValueError, match=re.escape(message)):
        dumps(m, inline=True)


def test_dumps_returns_the_text_save_writes_for_a_definition(tmp_path):
    d = dispatch()
    save(d, tmp_path / "d.yaml")
    assert (tmp_path / "d.yaml").read_text() == dumps(d)


def test_dumps_of_a_definition_with_inline_data_raises():
    with pytest.raises(ValueError, match="a definition contains no data to inline"):
        dumps(dispatch(), inline=True)


def test_dumps_of_a_value_that_is_not_a_definition_or_a_model_raises():
    with pytest.raises(
        TypeError, match="a file contains a definition or a model; got int"
    ):
        dumps(1)


def test_a_model_and_a_definition_have_no_to_yaml():
    assert not hasattr(Model, "to_yaml")
    assert not hasattr(Definition, "to_yaml")
