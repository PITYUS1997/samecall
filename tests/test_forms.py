import subprocess
import sys

import numpy as np
import pandas as pd
import pint
import polars as pl
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from samecall.compare import buffers, difference, leaves, modified, state
from samecall.core import _copy_call
from samecall.forms import CHECKS, DEFAULT_CHECKS, perturbed, spread, take, variants

units = pint.UnitRegistry()
FLOATS = np.array([1.5, -2.25, 3.0])


def forms(value, *checks):
    return [(name, changed) for name, _, changed in variants(value, checks or CHECKS)]


def names(value):
    return {name for name, _ in forms(value)}


def test_checks():
    assert set(DEFAULT_CHECKS) < set(CHECKS)
    assert len(set(CHECKS)) == len(CHECKS)
    assert "byteorder" not in DEFAULT_CHECKS  # it can crash the process


def test_forms_of_each_container():
    array = {"integer", "readonly", "list", "layout", "byteorder", "float32"}
    assert names(FLOATS) == array
    assert names(np.array([1.5])) == array - {"layout"} | {"scalar"}
    assert names(1.5) == {"integer", "float32", "scalar"}
    assert names(units.Quantity(FLOATS, "m")) == array - {"list"}
    assert names(pd.Series(FLOATS)) == {"integer", "series", "float32"}
    assert names(xr.DataArray(FLOATS)) == {"integer", "readonly"}
    assert names(xr.Dataset({"a": ("x", FLOATS)})) == {"integer", "readonly"}
    assert names(pl.Series(FLOATS)) == {"integer"}
    assert names(np.ma.array(FLOATS, mask=[0, 1, 0])) == {"integer", "readonly"}
    assert names(np.matrix([[1.0, 2.0]])) <= {"integer", "readonly"}
    for value in (None, "text", True, 3, object(), {}, np.array([]), pl.Series(["a"])):
        assert names(value) <= {"readonly"}


def test_layouts():
    square = np.arange(12.0).reshape(3, 4)
    fortran, strided = [changed for _, changed in forms(square, "layout")]
    assert fortran.flags.f_contiguous and not fortran.flags.c_contiguous
    assert not strided.flags.forc
    [compact] = [changed for _, changed in forms(square[:, ::2].T[:2], "layout")
                 if changed.flags.c_contiguous]
    np.testing.assert_array_equal(compact, square[:, ::2].T[:2])


@pytest.mark.parametrize("dtype", ["f8", "i4", "u2", "?", "c8", "M8[s]", "U3"])
def test_gaps_hold_other_values(dtype):
    x = np.ones(3, dtype)
    view = spread(x)
    np.testing.assert_array_equal(view, x)
    assert not (view.base[1::2] == x).any()


def test_masked_integers():
    x = np.ma.array([1.4, np.nan, 3.0], mask=[False, True, False])
    [(_, reference, changed)] = variants(x, ["integer"])
    assert changed.dtype == np.int64
    assert changed.mask.tolist() == reference.mask.tolist() == x.mask.tolist()
    np.testing.assert_array_equal(reference.filled(), changed.filled())
    assert forms(np.ma.array([1.0], mask=[True]), "integer") == []


def test_containers_keep_their_labels():
    x = xr.DataArray(FLOATS, coords={"x": [5, 6, 7]}, dims="x", attrs={"units": "K"})
    [(_, changed)] = forms(x, "integer")
    assert changed.dtype == np.int64
    assert changed.attrs == x.attrs and changed.x.equals(x.x)
    both = xr.Dataset({"a": x, "n": ("x", ["p", "q", "r"])})
    [(_, changed)] = forms(both, "integer")
    assert changed.a.dtype == np.int64 and changed.n.equals(both.n)


def test_missing_values_are_not_converted():
    assert forms(pd.Series([1.0, np.nan]), "series") == []
    assert forms(pl.Series([1.0, None]), "integer") == []
    assert forms(np.array([1.0, 1e-60]), "float32") == []
    assert forms(np.array([1.0, 1e60]), "float32") == []


def test_timezone():
    times = pd.date_range("2024-01-01", periods=2, freq="h", tz="Europe/Budapest")
    for value in (times, times.tz_convert("UTC"), pd.Series([1.0, 2.0], index=times)):
        [(_, changed)] = forms(value, "timezone")
        old, new = getattr(value, "index", value), getattr(changed, "index", changed)
        assert (old == new).all() and str(old.tz) != str(new.tz)
    assert forms(times.tz_localize(None), "timezone") == []


def test_take():
    for value in (FLOATS, FLOATS.tolist(), pd.Series(FLOATS), units.Quantity(FLOATS, "m"),
                  pl.Series(FLOATS)):
        assert type(take(value, np.array([2, 0]))) is type(value)
        assert difference(np.array([3.0, 1.5]), leaves(take(value, np.array([2, 0])))[0]
                          ) is None


def test_perturbed_is_a_tiny_change():
    for value in (FLOATS, pd.Series(FLOATS), units.Quantity(FLOATS, "m"),
                  xr.DataArray(FLOATS), np.float32(FLOATS)):
        new = perturbed(value, 1)
        assert modified(state(value), state(new))
        assert difference(value, new) is None


def test_optional_packages_are_not_imported():
    code = ("import sys, numpy as np\nfrom samecall import check_call\n"
            "check_call(np.sort, (np.array([2.0, 1.0]),))\n"
            "print({'pandas', 'scipy', 'xarray', 'polars', 'pint'} & set(sys.modules))")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=False)
    assert run.stdout.strip() == "set()", run.stderr


SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=4)
ARRAYS = hnp.arrays(hnp.floating_dtypes() | hnp.integer_dtypes() | hnp.complex_number_dtypes()
                    | hnp.boolean_dtypes(), SHAPES)
F8 = hnp.arrays("f8", hnp.array_shapes(max_dims=1, max_side=5),
                elements=st.floats(-1e9, 1e9))
CONTAINERS = st.one_of(
    ARRAYS, st.floats(),
    st.builds(np.ma.array, F8),
    st.builds(lambda x: np.ma.masked_greater(x, 0), F8),
    st.builds(pd.Series, F8),
    st.builds(pl.Series, F8),
    st.builds(lambda x: units.Quantity(x, "degC"), F8),
    st.builds(xr.DataArray, F8),
    st.builds(lambda x: xr.Dataset({"a": ("x", x), "b": ("x", x * 2)}), F8),
)


@given(CONTAINERS)
def test_variants_hold_the_same_numbers(value):
    before = _copy_call((value,), {})[0][0]
    for check, reference, changed in variants(value, CHECKS):
        exact = check != "float32"  # comparing units converts in single precision
        assert difference(reference, changed, rtol=0 if exact else 1e-6, atol=0,
                          shapes=check != "scalar") is None
        if check not in ("integer", "float32"):
            assert reference is value
    assert not modified(state(before), state(value))


LAYOUTS = {
    "c": lambda x: x,
    "fortran": np.asfortranarray,
    "strided": lambda x: spread(x) if x.ndim else x,
    "reversed": lambda x: x[::-1] if x.ndim else x,
    "transposed": lambda x: (spread(x) if x.ndim else x).T,
    "broadcast": lambda x: np.broadcast_to(x, (3, *x.shape)),
}


@given(ARRAYS, st.sampled_from(sorted(LAYOUTS)), st.booleans(), st.booleans())
def test_copies_keep_everything(array, layout, locked, nested):
    array = LAYOUTS[layout](array)
    if locked:
        array = array.view()
        array.flags.writeable = False
    [copied] = _copy_call(([array],) if nested else (array,), {})[0]
    if nested:
        [copied] = copied
    np.testing.assert_array_equal(copied, array)
    assert copied.dtype == array.dtype
    for flag in ("C_CONTIGUOUS", "F_CONTIGUOUS", "WRITEABLE"):
        assert copied.flags[flag] == array.flags[flag], flag
    if array.size:
        assert not np.shares_memory(copied, array)


def test_copies_of_containers_keep_flags():
    locked = FLOATS.copy()
    locked.flags.writeable = False
    for value in (units.Quantity(locked, "m"), xr.DataArray(locked), {"a": (locked,)},
                  xr.Dataset({"a": ("x", locked)}), np.ma.array(locked, copy=False)):
        [new] = _copy_call((value,), {})[0]
        array = new["a"][0] if isinstance(new, dict) else buffers(new)[0]
        assert not array.flags.writeable
        assert not np.shares_memory(array, locked)


def test_an_array_passed_twice_stays_one_array():
    (a, b), kwargs = _copy_call((FLOATS, FLOATS), {"c": FLOATS})
    assert a is b is kwargs["c"]


def test_a_huge_broadcast_array_is_cheap_to_copy():
    [new] = _copy_call((np.broadcast_to(1.0, 2**45),), {})[0]
    assert new.shape == (2**45,)


def test_scalars_that_are_not_rounded():
    for value in (0.1, -0.4, 0.5, 1.0, 0.9, -1.2):  # steps, fractions
        assert forms(value, "integer") == [], value
    assert forms(np.array([0.1, 0.2]), "integer") == []
    assert forms(5.4, "integer") == [("integer", 5)]
    assert forms(0.0, "integer") == [("integer", 0)]


def test_only_plain_arrays_become_lists():
    assert forms(np.matrix([[1.0], [2.0]]), "list") == []


def test_time_units():
    times = pd.DatetimeIndex(["2024-01-01", None, "2024-01-02"])
    for value in (times, times.tz_localize("Europe/Budapest"), pd.Series(times),
                  times.to_numpy()):
        changed = forms(value, "timeunit")
        assert len(changed) == 2, value
        assert all(c.dtype != value.dtype for _, c in changed)
        assert all(difference(value, c) is None for _, c in changed)
    days = np.array(["2024-01-01"], "M8[D]")
    assert len(forms(days, "timeunit")) == 3
    assert forms(np.ones(2), "timeunit") == []


def test_times_out_of_range():
    far = np.array(["3000-01-01"], "M8[s]")
    assert [c.dtype.str for _, c in forms(far, "timeunit")] == ["<M8[us]"]
    index = pd.DatetimeIndex(np.array(["3000-01-01"], "M8[us]"))
    assert [c.unit for _, c in forms(index, "timeunit")] == ["s"]
    assert len(forms(index.tz_localize("Europe/Budapest"), "timeunit", "timezone")) == 2
