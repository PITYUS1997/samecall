import collections
import copy
import dataclasses
import datetime
import itertools
from collections import namedtuple

import numpy as np
import pandas as pd
import pint
import polars as pl
import pytest
import scipy.sparse
import scipy.stats
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from samecall.compare import (
    buffers,
    deviation,
    difference,
    is_comparable,
    is_quantity,
    leaves,
    modified,
    snapshot,
    state,
)

units = pint.UnitRegistry()
Pair = namedtuple("Pair", "a b")


@dataclasses.dataclass
class Fit:
    slope: float
    residuals: np.ndarray
    label: str = "x"


class Plain:
    def __init__(self, x):
        self.x = x
        self._hidden = np.random.random()


def make(k):
    """Results of many kinds that differ only in one number."""
    data = np.array([1.0, 2.0, k])
    return {
        "float": k,
        "array": data,
        "list": [1.0, k],
        "nested": {"a": (1, [data, "text"]), "b": None},
        "structured": np.array([(1, k), (2, 2.0)], dtype=[("n", "i4"), ("v", "f8")]),
        "objects": np.array([1, None, k], dtype=object),
        "ragged": np.array([data, data[:2]], dtype=object),
        "namedtuple": Pair(1.0, data),
        "dataclass": Fit(1.0, data),
        "plain object": Plain(data),
        "scipy": scipy.stats.linregress([1.0, 2.0, 3.0], [1.0, 2.0, k]),
        "sparse": scipy.sparse.csr_matrix([[0.0, k], [1.0, 0.0]]),
        "huge sparse": scipy.sparse.coo_matrix(([k], ([3], [4])), (10**6, 10**6)),
        "quantity": units.Quantity(data, "m"),
        "series": pd.Series(data),
        "nullable": pd.Series([1, None, int(k)], dtype="Int64"),
        "index": pd.Index(data),
        "frame": pd.DataFrame({"a": data, "b": ["x", "y", "z"]}),
        "same column names": pd.DataFrame([[1.0, k]], columns=["a", "a"]),
        "dataarray": xr.DataArray(data),
        "dataarray of quantity": xr.DataArray(units.Quantity(data, "m")),
        "dataset": xr.Dataset({"a": ("x", data)}),
        "polars": pl.Series([1.0, None, k]),
        "polars frame": pl.DataFrame({"a": data}),
        "times": np.array(["2024-01-01", int(k)], dtype="M8[D]"),
        "timestamp": pd.Timestamp(int(k), unit="D"),
        "masked": np.ma.array(data, mask=[True, False, False]),
    }


@pytest.mark.parametrize("kind", make(3.0))
def test_results_of_every_kind_are_compared(kind):
    assert difference(make(3.0)[kind], make(3.0)[kind]) is None
    assert difference(make(3.0)[kind], make(4.0)[kind])
    assert deviation(make(3.0)[kind], make(3.0)[kind]) == 0
    assert deviation(make(3.0)[kind], make(4.0)[kind]) > 0


@pytest.mark.parametrize("value", [None, "text", object(), len, np, int, {1, 2}, [], {},
                                   ValueError("x"), np.array(["a"])])
def test_things_without_numbers_are_ignored(value):
    assert difference(value, value) is None
    assert deviation(value, value) == 0


def test_results_that_contain_themselves():
    loop = [1.0]
    loop.append(loop)
    assert difference(loop, loop) is None
    box = Plain(None)
    box.x = box
    assert difference(box, box) is None


def test_the_container_itself_does_not_matter():
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    frame = pd.DataFrame(data)
    assert difference(frame, data) is None
    assert difference(data, frame) is None
    assert difference(frame[[0]], data[:, :1]) is None
    assert difference(data, list(data)) is None
    assert difference((1.0, 2.0), np.array([1.0, 2.0])) is None
    assert difference(frame, data + 1)


def test_only_visible_entries_are_compared():
    a = np.ma.array([1.0, 5.0, 3.0], mask=[False, True, False])
    assert difference(a, np.array([1.0, 99.0, 3.0])) is None  # the mask was lost
    assert difference(a, np.array([1.0, 99.0, 4.0]))
    assert difference(np.ma.masked, 3.0) is None


def test_shape_and_count():
    assert difference(np.zeros(3), np.zeros(4)) == "shape (3,) became (4,)"
    assert difference((np.zeros(3), 1.0), (np.zeros(3),)) == "2 results became 1"
    assert difference(1.0, np.array([1.0]))
    assert difference(1.0, np.array([1.0]), shapes=False) is None
    assert difference(1.0, np.array([2.0]), shapes=False)


def test_time_zones_and_units_are_the_same_instants():
    times = pd.date_range("2024-01-01", periods=3, freq="h", tz="Europe/Budapest")
    assert difference(times, times.tz_convert("UTC").as_unit("s")) is None
    assert difference(pd.Series(times), pd.Series(times.tz_convert("Asia/Tokyo"))) is None
    assert difference(times, times + pd.Timedelta("1h"))


def test_a_table_with_these_column_names_is_not_a_quantity():
    quakes = pd.DataFrame({"magnitude": [5.0], "units": ["Mw"]})
    assert not is_quantity(quakes)
    assert not is_quantity(xr.DataArray([1.0], attrs={"magnitude": 1, "units": "m"}))
    assert len(leaves(quakes)) == 2


def test_state_sees_changes_that_matter():
    x = np.ma.array([1.0, 2.0], mask=[False, True])
    y = x.copy()
    y.data[1] = 7  # hidden
    assert not modified(state(x), state(y))
    y[0] = 7
    assert modified(state(x), state(y))
    q = units.Quantity(np.array([1.0]), "km")
    assert modified(state(q), state(units.Quantity(np.array([1.0]), "m")))
    s = pd.Series([1.0, 2.0])
    assert modified(state(s), state(s.set_axis([5, 6])))
    assert not modified(state(s), state(s.copy()))
    assert state("text") == state(3.0) == state([]) == []


def test_buffers_are_the_real_memory():
    x = np.array([1.0, 2.0])
    for value in (x, units.Quantity(x, "m"), xr.DataArray(x), xr.Dataset({"a": ("x", x)})):
        assert np.shares_memory(buffers(value)[0], x)


@given(hnp.arrays(hnp.scalar_dtypes(), hnp.array_shapes(max_dims=3, max_side=4)))
def test_difference_of_a_value_and_itself(x):
    assert difference(x, x) is None
    assert deviation(x, x) == 0
    assert not modified(state(x), state(x.copy()))


@given(st.recursive(st.none() | st.floats() | st.integers() | st.booleans() | st.text()
                    | st.complex_numbers(),
                    lambda s: st.lists(s) | st.dictionaries(st.text(), s)
                    | st.tuples(s, s)))
def test_difference_of_nested_containers(x):
    assert difference(x, x) is None


@pytest.mark.parametrize("value", [[[0.0]], [[1.0], [2.0]], [[1, 2], [3, 4]], [[[5.0]]]])
def test_nested_lists_equal_the_same_array(value):
    assert difference(np.array(value), value) is None
    assert difference(value, np.array(value)) is None


def test_ragged_lists_can_be_compared():
    assert difference([[1.0], [2.0, 3.0]], [[1.0], [2.0, 3.0]]) is None
    assert difference([[1.0], [2.0, 3.0]], [[1.0], [2.0, 4.0]])


class Slotted:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


MORE = {
    "generator": lambda k: (v for v in [1.0, k]),
    "map": lambda k: map(float, [1.0, k]),
    "zip": lambda k: zip([1.0], [k]),
    "chain": lambda k: itertools.chain([1.0], [k]),
    "set": lambda k: {1.0, k},
    "deque": lambda k: collections.deque([1.0, k]),
    "keys": lambda k: {1.0: "a", k: "b"},
    "slots": lambda k: Slotted(k),
    "datetime": lambda k: datetime.datetime(2024, 1, int(k)),
    "aware": lambda k: datetime.datetime(2024, 1, int(k), tzinfo=datetime.UTC),
    "date": lambda k: datetime.date(2024, 1, int(k)),
    "timedelta": lambda k: datetime.timedelta(hours=k),
}


@pytest.mark.parametrize("kind", MORE)
def test_more_kinds_of_results(kind):
    make = MORE[kind]
    assert is_comparable(make(3.0))
    assert difference(make(3.0), make(3.0)) is None
    assert difference(make(3.0), make(4.0))


def test_endless_generator():
    assert difference(itertools.count(), itertools.count()) is None
    assert difference(itertools.count(), itertools.count(1))


def test_results_without_numbers():
    for value in ("text", None, {"a", "b"}, ["x"], object(), len):
        assert not is_comparable(value)


def test_snapshot_does_not_follow_later_changes():
    x = np.ones(3)
    for value in (x, [x], {"a": x}, pd.Series(x, copy=False), (x, pd.Series(x, copy=False)),
                  Plain(x), np.ma.array(x, copy=False)):
        x[:] = 1
        kept = snapshot(value)
        x[:] = 5
        assert all((leaf == 1).all() for leaf in leaves(kept)), type(value)


def test_truncated_only_if_it_is():
    assert "truncated" in difference(2.75, 2)
    assert "truncated" not in difference(2.75, 3)
    assert "truncated" not in difference(1e24, 2003764205206896640)


def modify(value, change):
    before = state(copy.deepcopy(value))
    change(value)
    return modified(before, state(value))


@pytest.mark.parametrize("change", [
    lambda d: d.__setitem__("k", d["k"].str.upper()),
    lambda d: setattr(d, "columns", ["A", "K"]),
    lambda d: d.rename(columns={"a": "z"}, inplace=True),
    lambda d: setattr(d, "index", ["p", "r"]),
    lambda d: setattr(d.index, "name", "row"),
    lambda d: d.attrs.update(unit="K"),
])
def test_changes_of_tables(change):
    assert modify(pd.DataFrame({"a": [1.0, 2.0], "k": ["x", None]}, index=["p", "q"]),
                  change)


def test_changes_of_other_containers():
    zoned = pd.Series(pd.date_range("2024", periods=2, tz="UTC"))
    assert modify(zoned, lambda s: s.__setitem__(0, s[1]))
    assert modify(pd.Series([1.0]), lambda s: setattr(s, "name", "q"))
    assert modify(xr.DataArray([1.0]), lambda d: d.attrs.update(units="K"))
    assert modify(xr.Dataset({"a": ("x", [1.0])}), lambda d: d.a.attrs.update(units="K"))
    assert modify({"x": np.ones(2)}, lambda p: p["x"].__setitem__(0, 5))
    assert modify([3.0, 1.0], lambda v: v.sort())
    assert modify(np.array(["a", None], object), lambda a: a.__setitem__(0, "b"))


@pytest.mark.parametrize("value", [
    pd.DataFrame({"a": [1.0, np.nan], "k": ["x", None], "o": [object(), pd.NaT]}),
    pd.Series(pd.array([1, None], dtype="Int64")), np.array([np.nan, object()], object),
    xr.DataArray([1.0], attrs={"a": np.ones(2), "o": object()}), {"x": [np.nan, "a"]},
    np.array([(1, np.nan)], dtype=[("a", int), ("b", float)]),
], ids=lambda v: type(v).__name__)
def test_a_copy_is_not_a_change(value):
    assert not modify(value, lambda v: None)


def test_lists_and_dicts_may_grow():
    assert not modify([1.0], lambda v: v.append(2.0))
    assert not modify({"x": 1.0}, lambda v: v.update(y=2.0))


def test_storage_of_sparse_matrices_does_not_count():
    rows = np.array([1.0, 2.0, 3.0]), np.array([2, 0, 1]), np.array([0, 2, 3])
    assert not modify(scipy.sparse.csr_matrix(rows), lambda m: m.sort_indices())
    assert modify(scipy.sparse.csr_matrix(rows), lambda m: m.data.sort() or
                  m.data.__imul__(2))
