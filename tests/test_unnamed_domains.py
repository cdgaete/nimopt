import nimblend as nb
import numpy as np
import pytest

from nimopt import Model, Param, Set, Sum, content_hash, dumps, load, loads, save

PARAMETERS = "parameters:\n  cost: [P, T]\n  gen__subset: [P, T]\n  cap__over: [T]\n"


def unnamed_model():
    """Return a model whose variable and constraint hold domains with no name."""
    P = Set("P", np.array(["a", "b"]))
    T = Set("T", np.array(["t0", "t1"]))
    cost = Param.from_long(
        "cost",
        (P, T),
        {
            "P": np.array(["a", "a", "b", "b"]),
            "T": np.array(["t0", "t1", "t0", "t1"]),
        },
        np.array([1.0, 2.0, 3.0, 4.0]),
    )
    m = Model("m", sense="max")
    members = nb.Domain.from_labels(
        ("P", "T"),
        {"P": P.coord, "T": T.coord},
        {"P": np.array(["a", "a", "b"]), "T": np.array(["t0", "t1", "t0"])},
    )
    gen = m.var("gen", (P, T), upper=2.0, subset=members)
    rows = nb.Domain.from_labels(("T",), {"T": T.coord}, {"T": np.array(["t0"])})
    m.constraint("cap", Sum(P, gen[P, T]) <= 1.5, over=rows)
    m.set_objective(Sum(P, T, cost[P, T] * gen[P, T]))
    return m


def test_a_model_with_an_unnamed_domain_writes_a_parameter_for_it():
    m = unnamed_model()
    text = dumps(m)
    assert PARAMETERS in text
    assert "    subset: gen__subset\n" in text
    assert "    over: cap__over\n" in text
    assert m.solve().objective == pytest.approx(8.5)


def test_a_model_with_unnamed_domains_inlines_and_loads_to_the_same_text():
    m = unnamed_model()
    text = dumps(m, inline=True)
    assert PARAMETERS in text
    back = loads(text)
    assert isinstance(back, Model)
    assert back.solve().objective == pytest.approx(8.5)
    assert dumps(back, inline=True) == text


@pytest.mark.parametrize(
    ("version", "data_format"), [(5, "npz"), (5, "parquet"), (4, "npz"), (3, "npz")]
)
def test_a_model_with_unnamed_domains_saves_and_loads_to_the_same_file(
    tmp_path, version, data_format
):
    m = unnamed_model()
    first = tmp_path / "first" / "m.yaml"
    second = tmp_path / "second" / "m.yaml"
    for directory in (first.parent, second.parent):
        directory.mkdir()
    save(m, first, version=version, data_format=data_format)
    text = first.read_text()
    assert PARAMETERS in text
    sidecar = first.with_suffix("" if data_format == "parquet" else ".npz")
    if version >= 5:
        tables = nb.read_tables(sidecar)
        assert tables["gen__subset"]["P"].tolist() == ["a", "a", "b"]
        assert tables["gen__subset"]["T"].tolist() == ["t0", "t1", "t0"]
        assert tables["gen__subset"]["value"].tolist() == [1.0, 1.0, 1.0]
        assert tables["cap__over"]["value"].tolist() == [1.0]
    else:
        with np.load(sidecar) as held:
            assert held["cap__over"]["T"].tolist() == ["t0"]
            assert held["cap__over"]["value"].tolist() == [1.0]
    back = load(first)
    assert back.solve().objective == pytest.approx(8.5)
    save(back, second, version=version, data_format=data_format)
    assert second.read_text() == text
    if version == 5:
        assert content_hash(back) == content_hash(m)


def test_a_generated_name_the_model_declares_raises(tmp_path):
    P = Set("P", np.array(["a", "b"]))
    declared = Param.from_dense("gen__subset", (P,), np.array([1.0, 1.0]))
    m = Model("m")
    m.var(
        "gen",
        (P,),
        upper=declared,
        subset=nb.Domain.from_labels(("P",), {"P": P.coord}, {"P": np.array(["a"])}),
    )
    with pytest.raises(ValueError, match="'gen__subset'"):
        dumps(m)
    path = tmp_path / "m.yaml"
    with pytest.raises(ValueError, match="'gen__subset'"):
        save(m, path)
    assert list(tmp_path.iterdir()) == []
    n = Model("n")
    x = n.var("x", (P,))
    n.constraint(
        "cap",
        x[P] <= 1.0,
        over=nb.Domain.from_labels(("P",), {"P": P.coord}, {"P": np.array(["a"])}),
    )
    n.var("z", (P,), upper=Param.from_dense("cap__over", (P,), np.array([1.0, 1.0])))
    with pytest.raises(ValueError, match="'cap__over'"):
        dumps(n)
