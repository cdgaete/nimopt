import re

import numpy as np
import pytest

import nimopt as no
from nimopt import Model, Param, Set, Sum
from nimopt.models import fleet, transport


def model(**changes):
    data = {**transport.data(), **changes}
    return transport.definition().build(data)


def small(upper=10.0, members=("a", "b"), cost=(1.0, 2.0)):
    P = Set("P", np.array(members))
    c = Param.from_dense("cost", (P,), np.array(cost))
    m = Model("m")
    x = m.var("x", (P,), upper=upper)
    m.constraint("floor", Sum(P, c[P] * x[P]) >= 1.0)
    m.set_objective(Sum(P, c[P] * x[P]))
    return m


def two_sets(first):
    sets = {"x": Set("P", np.array(["a"])), "y": Set("Q", np.array(["b"]))}
    m = Model("m")
    names = ["x", "y"] if first == "x" else ["y", "x"]
    v = {n: m.var(n, (sets[n],)) for n in names}
    for n in names:
        m.constraint(f"{n}_cap", Sum(sets[n], v[n][sets[n]]) <= 1.0)
    m.set_objective(
        Sum(sets["x"], v["x"][sets["x"]]) + Sum(sets["y"], v["y"][sets["y"]])
    )
    return m


def test_the_hash_is_64_hex_characters():
    assert re.fullmatch(r"[0-9a-f]{64}", no.content_hash(model()))


def test_two_builds_have_one_hash():
    assert no.content_hash(model()) == no.content_hash(model())


@pytest.mark.parametrize("form", ["npz", "parquet"])
def test_a_load_keeps_the_hash(tmp_path, form):
    no.save(model(), tmp_path / "m.yaml", data_format=form)
    assert no.content_hash(no.load(tmp_path / "m.yaml")) == no.content_hash(model())


def test_the_name_does_not_change_the_hash():
    text = no.dumps(model(), inline=True)
    renamed = re.sub(r"(?m)^name: .*$", "name: other", text)
    assert no.content_hash(no.loads(renamed)) == no.content_hash(model())


def test_two_worked_models_keep_the_hash_value():
    assert (
        no.content_hash(model())
        == "a823c7306e38ffc3cd0f924fe033bda40f1ce298371ad3f457c6082956c4eddf"
    )
    built = fleet.definition().build(fleet.data())
    assert (
        no.content_hash(built)
        == "8c49046d72284ed3083caf8617bc7bff852883b1624ce4c3245afaf16e7f16d8"
    )


def test_one_parameter_value_changes_the_hash():
    assert no.content_hash(small(cost=(1.0, 2.5))) != no.content_hash(small())


def test_one_bound_changes_the_hash():
    assert no.content_hash(small(upper=11.0)) != no.content_hash(small())


def test_one_set_member_changes_the_hash():
    assert no.content_hash(small(members=("a", "c"))) != no.content_hash(small())


def test_the_order_of_set_members_changes_the_hash():
    assert no.content_hash(small(members=("b", "a"))) != no.content_hash(small())


def test_the_order_of_declarations_keeps_the_hash():
    assert no.content_hash(two_sets("x")) == no.content_hash(two_sets("y"))


def test_a_definition_raises_type_error():
    with pytest.raises(TypeError):
        no.content_hash(transport.definition())


def test_negative_zero_and_zero_have_one_hash():
    assert no.content_hash(small(upper=-0.0)) == no.content_hash(small(upper=0.0))


def test_npz_and_parquet_loads_have_one_hash(tmp_path):
    no.save(model(), tmp_path / "a.yaml", data_format="npz")
    no.save(model(), tmp_path / "b.yaml", data_format="parquet")
    assert no.content_hash(no.load(tmp_path / "a.yaml")) == no.content_hash(
        no.load(tmp_path / "b.yaml")
    )


def test_another_object_raises_type_error():
    with pytest.raises(TypeError):
        no.content_hash("m.yaml")
