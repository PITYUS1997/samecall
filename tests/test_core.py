import contextlib
import copy
import functools
import logging
import random
import subprocess
import sys
import threading
import tracemalloc
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pint
import polars as pl
import pytest
import scipy.linalg
import scipy.signal
import scipy.sparse
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from samecall import check_call
from samecall.compare import modified, state
from samecall.forms import CHECKS, DEFAULT_CHECKS

TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1


def found(func, *args, **kwargs):
    return {(f.check, f.argument) for f in check_call(func, args, kwargs)}


def test_clean_function_has_no_findings():
    assert found(lambda x, y=1.0: np.asarray(x) * 2 + y, np.array([1.0, 2.5])) == set()


def test_integer_truncation():
    def insert_mean(x):
        return np.insert(x, 0, x.mean())
    [finding] = [f for f in check_call(insert_mean, (np.array([1.0, 2.0, 5.0, 3.0]),))
                 if f.check == "integer"]
    assert "2.75 became 2" in finding.detail
    assert "may be intended" in finding.detail


def test_only_a_plain_integer_result_may_be_intended():
    def overflow(x):
        return (x * 1e30).astype(x.dtype)

    def inside(x):
        return np.insert(x, 0, x.mean()) * 0.5
    values = np.array([1.0, 2.0, 5.0, 3.0])
    for function in (overflow, inside):
        [finding] = check_call(function, (values,), checks=["integer"])
        assert "intended" not in finding.detail


def test_demanding_equal_types_is_a_refusal():
    def strict(a, b):
        if a.dtype != b.dtype:
            raise ValueError("a and b must have the same type")
        return a + b
    stats = Counter()
    assert check_call(strict, (VECTOR, VECTOR + 1), checks=["integer"], stats=stats) == []
    assert stats["integer: refused"]


def test_named_or_configured_in_place():
    def inplace_scale(x):
        x *= 2

    class Scaler:
        def __init__(self, copy):
            self.copy = copy

        def transform(self, x, copy=None):
            x *= 2
            return x
    checks = ["mutation", "readonly"]
    stats = Counter()
    assert check_call(inplace_scale, (VECTOR.copy(),), checks=checks, stats=stats) == []
    assert stats["mutation: works in place on purpose"]
    assert check_call(Scaler(False).transform, (VECTOR.copy(),), checks=checks) == []
    assert check_call(Scaler(True).transform, (VECTOR.copy(),), checks=checks)


def test_terms_that_cancel_are_no_difference():
    def distance(x):  # contiguous and strided sums round differently
        noise = 7e-15 if x.flags.c_contiguous else 0.0
        return np.full(3, noise)
    assert check_call(distance, (VECTOR,), checks=["layout"]) == []

    def wrong(x):
        return np.full(3, 1e-9 if x.flags.c_contiguous else 0.0)
    assert check_call(wrong, (VECTOR,), checks=["layout"])


def test_integer_crash():
    def scale(x):
        x = x.copy()
        x /= 2
        return x
    assert ("integer", "x") in found(scale, np.array([1.0, 3.0]))


def test_explained_refusal_is_not_a_finding():
    def strict(x):
        if x.dtype.kind != "f":
            raise ValueError("x must have a floating dtype")
        return x
    assert found(strict, np.array([1.0])) == set()


def test_list_that_repeats_instead_of_multiplying():
    assert ("list", "x") in found(lambda x: np.asarray(x * 2), np.array([1.0, 2.0]))


def test_mutation_and_readonly():
    def clip(x):
        x[x < 0] = 0
        return x.sum()
    assert found(clip, np.array([-1.0, 2.0])) == {("mutation", "x"), ("readonly", "x")}


def test_documented_output_arguments_are_left_alone():
    def fill(x, out):
        out[:] = x
        return out
    assert found(fill, np.array([1.0]), np.zeros(1)) == set()


def test_overwrite_flag_allows_mutation():
    def solve(x, overwrite_x=False):
        x[0] = 9
        return 1.0
    assert found(solve, np.array([1.0]), overwrite_x=True) == set()
    assert found(solve, np.array([1.0])) == {("mutation", "x"), ("readonly", "x")}


def test_time_unit():
    def seconds(times):
        return np.asarray(times.asi8) / 1e9
    times = pd.date_range("2024-01-01", periods=2, freq="h")
    assert ("timeunit", "times") in found(seconds, times)


def test_series_integer():
    def halve(x):
        x = x.copy()
        x[:] = np.asarray(x) // 1 if x.dtype.kind == "f" else np.asarray(x) * 0
        return x
    assert ("integer", "x") in found(halve, pd.Series([1.0, 2.0]))


def test_float32_is_not_compared_with_float64():
    assert found(lambda x: np.asarray(x).mean(), np.float32([0.1, 0.2, 0.3])) == set()


def test_unrepeatable_function_is_skipped():
    rng = np.random.default_rng()
    assert found(lambda x: x + rng.random(), np.array([1.0])) == set()


def test_inputs_and_random_state_are_left_unchanged():
    x = np.array([-1.0, 2.0])
    before = np.random.get_state()[1].copy()

    def noisy(x):
        x[0] = 5
        return np.random.random()
    check_call(noisy, (x,))
    assert x.tolist() == [-1.0, 2.0]
    np.testing.assert_array_equal(before, np.random.get_state()[1])


@pytest.mark.parametrize("value", [True, "a", None, np.nan, np.inf, 1e300, []])
def test_odd_scalars_do_not_break_it(value):
    assert found(lambda v: 1.0, value) == set()


def test_masked_arrays_are_not_converted():
    x = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False])
    assert found(lambda x: np.ma.sum(x), x) == set()


# --- one function that each check must catch, and one that it must not flag ---

def series(*values, index=None):
    return pd.Series(values, index=index, dtype=float)


def ignores_order(x):
    return np.ravel(x, order="K").copy()


def native_bytes(x):
    return np.frombuffer(x.tobytes(), x.dtype.newbyteorder("=")).copy()


def rounded_sum(x):
    """Loses digits that single precision cannot hold."""
    return np.asarray(x) * 1e6 - np.round(np.asarray(x) * 1e6)


def linear(x):
    return np.asarray(x) * 2 + 1


def hour_of_day(t):
    return np.asarray(t.hour)


def first_of(x):
    return x[0] if isinstance(x, np.ndarray) else x * 2


VECTOR = np.array([1.5, 4.25, 3.0, -2.0])
SQUARE = np.arange(12.0).reshape(3, 4) + 0.5
BUDAPEST = pd.date_range("2024-01-01", periods=3, freq="h", tz="Europe/Budapest")
CASES = {
    "layout": (ignores_order, linear, SQUARE),
    "byteorder": (native_bytes, linear, VECTOR),
    "series": (lambda x: x.std(), np.std, series(1.5, 2.5, 7.0)),
    "float32": (rounded_sum, linear, VECTOR + 0.1),
    "scalar": (first_of, linear, 1.5),
    "elementwise": (lambda x: x - x.mean(), linear, VECTOR),
    "order": (np.cumsum, np.max, VECTOR),
    "nan": (lambda x: x - x.mean(), linear, VECTOR),
    "timezone": (hour_of_day, lambda t: t.tz_convert("UTC").hour, BUDAPEST),
    "index": (lambda x: x[0], lambda x: x * 2, series(1.5, 2.5)),
    "integer": (lambda x: np.insert(x, 0, 0.5), linear, VECTOR),
    "list": (lambda x: np.asarray(x * 2), linear, VECTOR),
    "readonly": (lambda x: x.sort(), np.sort, VECTOR),
    "mutation": (lambda x: x.sort(), np.sort, VECTOR),
    "timeunit": (lambda t: np.asarray(t.asi8), lambda t: t + pd.Timedelta("1h"),
                 pd.date_range("2024-01-01", periods=2)),
}


def test_every_check_has_a_case():
    assert set(CASES) == set(CHECKS)


@pytest.mark.parametrize("check", CHECKS)
def test_each_check_catches_and_spares(check):
    bad, good, value = CASES[check]
    assert {f.check for f in check_call(bad, (value,), checks=[check])} == {check}
    stats = Counter()
    assert check_call(good, (value,), checks=[check], stats=stats) == []
    assert stats[check] and not stats[f"{check}: refused"]


def test_strided_view():
    def raw(x):
        return np.lib.stride_tricks.as_strided(x, strides=(8,)).copy()
    [finding] = check_call(raw, (VECTOR,), checks=["layout"])
    assert finding.detail.endswith("(strided view)")


def test_default_checks_are_used():
    stats = Counter()
    check_call(linear, (VECTOR,), stats=stats)
    assert {k for k in stats if k in CHECKS} == set(DEFAULT_CHECKS) - {"series", "timeunit"}


def test_unknown_check():
    with pytest.raises(ValueError, match="nosuch"):
        check_call(linear, (VECTOR,), checks=["nosuch"])


def test_explained_byte_order_error_is_a_refusal():
    def cython(x):
        if not x.dtype.isnative:
            raise ValueError("Big-endian buffer not supported on little-endian compiler")
        return x
    assert check_call(cython, (VECTOR,), checks=["byteorder"]) == []


def test_series_with_different_labels_are_not_replaced():
    a, b = series(1, 2, index=[0, 1]), series(1, 2, index=[1, 2])
    assert check_call(lambda a, b: a + b, (a, b), checks=["series"]) == []


def test_lost_index():
    def forgets(x):
        return pd.Series(x.to_numpy() * 2)
    for x in (series(1, 2), series(1, 2, index=[7, 9])):
        [finding] = check_call(forgets, (x,), checks=["index"])
        assert finding.detail == "the index of the input was lost"


def test_order_permutes_all_vectors_together():
    x, y = np.array([1.0, 2.0, 4.0]), np.array([3.0, 5.0, 1.0])
    assert check_call(np.corrcoef, (x, y), checks=["order"]) == []
    assert check_call(lambda x, w: (x * w).sum(), (x, y.tolist()), checks=["order"]) == []
    [finding] = check_call(lambda x, y: TRAPEZOID(y, x), (x, y), checks=["order"])
    assert finding.argument == "x, y"
    assert check_call(np.interp, (x[:2], x, y), checks=["order"]) == []


def test_nan_in_a_table():
    def scale(x):
        return x / x.max()
    [finding] = check_call(scale, (SQUARE,), checks=["nan"])
    assert "nan" in finding.detail
    assert check_call(lambda x: x / 2, (SQUARE,), checks=["nan"]) == []


def test_rounding_errors_are_not_findings():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1000, (301, 97))
    x -= x.mean()
    assert np.sum(x) != np.sum(np.asfortranarray(x))  # both are only noise
    stats = Counter()
    assert check_call(np.sum, (x,), stats=stats) == []
    if func is principal_axes:
        assert stats["layout: only rounding errors"]


def test_small_true_differences_are_findings():
    def tiny(x):
        return np.asarray(x) * (1e-20 if x.dtype.kind == "f" else 2e-20)
    assert {f.check for f in check_call(tiny, (VECTOR,))} == {"integer"}


# --- containers ---------------------------------------------------------------

def truncates(x):
    """Add a half without leaving the dtype of the input."""
    if isinstance(x, xr.Dataset):
        return x.map(truncates)
    if isinstance(x, pl.Series):
        return (x + 0.5).cast(x.dtype)
    return (x + 0.5).astype(x.dtype)


@pytest.mark.parametrize("value", [
    xr.DataArray(VECTOR, dims="x"), xr.Dataset({"a": ("x", VECTOR)}), pl.Series(VECTOR),
    series(*VECTOR), np.ma.array(VECTOR, mask=[0, 1, 0, 0]),
], ids=lambda v: type(v).__name__)
def test_containers(value):
    assert found(truncates, value) == {("integer", "x")}
    assert found(lambda x: x * 2, value) == set()


def test_containers_that_are_modified():
    def reset(x):
        x[0] = 9.0
    array = {("mutation", "x"), ("readonly", "x")}
    assert found(reset, xr.DataArray(VECTOR)) == array
    assert found(reset, pl.Series(VECTOR)) == {("mutation", "x")}
    assert found(reset, np.ma.array(VECTOR, mask=[0, 1, 0, 0])) == array

    def rename(x):
        x["b"] = x["a"]
    assert found(rename, xr.Dataset({"a": ("x", VECTOR)})) == {("mutation", "x")}
    assert found(rename, pd.DataFrame({"a": VECTOR})) == {("mutation", "x")}

    def convert(q):
        q.ito("m")
    q = pint.UnitRegistry().Quantity(VECTOR, "km")
    assert ("mutation", "q") in found(convert, q)
    assert str(q.units) == "kilometer"


def test_masked_results():
    x = np.ma.array(VECTOR, mask=[False, True, False, False])
    assert found(lambda x: np.ma.masked_less(x, 2.0), x) == set()
    assert found(lambda x: x.filled(), x) == set()
    assert found(lambda x: x / 0, x) == set()


# --- robustness ---------------------------------------------------------------

@pytest.mark.parametrize("error", [SystemExit(3), GeneratorExit(), RecursionError(),
                                   MemoryError(), ValueError(), BaseException("odd")])
@pytest.mark.parametrize("only_integers", [False, True])
def test_any_exception_is_survived(error, only_integers):
    def fail(x):
        if not only_integers or np.asarray(x).dtype.kind == "i":
            raise error
        return x
    expected = {("integer", "x")} if only_integers else set()
    assert found(fail, VECTOR) == expected


def test_an_error_without_a_text():
    class Broken(RuntimeError):
        def __str__(self):
            raise RuntimeError

    def fail(x):
        if x.dtype.kind == "i":
            raise Broken
    [finding] = check_call(fail, (VECTOR,), checks=["integer"])
    assert "Broken" in finding.detail


@pytest.mark.parametrize("only_integers", [False, True])
def test_ctrl_c_is_not_swallowed(only_integers):
    def stop(x):
        if not only_integers or np.asarray(x).dtype.kind == "i":
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        check_call(stop, (VECTOR,))


def test_output_and_warnings_are_hidden(capsys):
    def noisy(x):
        print("hello")
        print("hello", file=sys.stderr)
        warnings.warn("hello", stacklevel=1)
        np.seterr(all="raise")
        return x
    before = np.geterr()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert found(noisy, VECTOR) == set()
    assert np.geterr() == before
    assert capsys.readouterr() == ("", "")


def test_strange_results():
    class Hostile:
        def __getattr__(self, name):
            raise RuntimeError(name)

    def itself(x):
        return itself
    assert found(itself, VECTOR) == set()
    assert found(lambda x: (i for i in x), VECTOR) == set()
    stats = Counter()
    assert check_call(lambda x: Hostile(), (VECTOR,), stats=stats) == []
    assert stats["skipped: result cannot be compared"] == 1


def test_inputs_that_cannot_be_copied_are_counted():
    stats = Counter()
    assert check_call(lambda x, lock: x, (VECTOR, threading.Lock()), stats=stats) == []
    assert stats == {"skipped: inputs cannot be copied": 1}


def test_callables_without_a_name():
    assert found(functools.partial(np.add, 1.0), VECTOR) == set()
    assert found(np.sin, VECTOR) == set()


def test_method_does_not_change_its_object():
    class Counting:
        calls = 0

        def add(self, x):
            self.calls += 1
            return np.insert(x, 0, 0.5)
    counter = Counting()
    assert found(counter.add, VECTOR) == {("integer", "x")}
    assert counter.calls == 0


def test_python_random_state_is_restored():
    state = random.getstate()
    assert found(lambda x: x * random.random(), VECTOR) == set()
    assert random.getstate() == state


# --- snippets -----------------------------------------------------------------

def test_snippet_receives_the_two_forms(monkeypatch):
    seen = []

    def fake(function, args, kwargs, slot, reference, changed):
        seen.append((function, len(args), kwargs, slot, reference.dtype, changed.dtype))
        return "code"
    monkeypatch.setattr("samecall.core.make_snippet", fake)
    [finding] = check_call(np.insert, (VECTOR, 0), {"values": 0.5}, name="numpy.insert",
                           checks=["integer"])
    assert finding.snippet == "code"
    assert seen == [("numpy.insert", 2, {"values": 0.5}, 0, np.float64, np.int64)]


@pytest.mark.parametrize("result", [RuntimeError("no"), None, 3])
def test_failing_snippet_is_empty(monkeypatch, result):
    def fake(*args):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr("samecall.core.make_snippet", fake)
    [finding] = check_call(np.insert, (VECTOR, 0, 0.5), checks=["integer"])
    assert finding.snippet == ""


def test_real_snippets_show_the_defect():
    for check, func in (("integer", np.insert), ("mutation", np.put)):
        [finding] = check_call(func, (VECTOR, 0, 0.5), checks=[check])
        run = subprocess.run([sys.executable, "-c", finding.snippet], capture_output=True,
                             text=True, check=False)
        first, second = run.stdout.splitlines()
        assert first != second, run.stderr


# --- properties ---------------------------------------------------------------

ARRAYS = hnp.arrays("f8", hnp.array_shapes(max_dims=2, max_side=5),
                    elements=st.floats(-1e6, 1e6))
WRAPPERS = [np.array, np.ma.array, xr.DataArray, np.asfortranarray,
            lambda x: pd.Series(x.ravel()), lambda x: pl.Series(x.ravel()),
            lambda x: [x, x], lambda x: x.tolist(),
            lambda x: xr.Dataset({"a": (["x", "y"][:x.ndim], x)})]


@given(ARRAYS, st.sampled_from(WRAPPERS))
def test_inputs_are_untouched(array, wrap):
    def destroy(x):
        with contextlib.suppress(Exception):
            x[0] = 7.0
        with contextlib.suppress(Exception):
            x["b"] = 7.0
        with contextlib.suppress(Exception):
            x.sort()
        return 1.0
    value = wrap(array)
    before = copy.deepcopy(value)
    check_call(destroy, (value,), checks=CHECKS)
    assert not modified(state(before), state(value))
    if isinstance(value, list):
        assert repr(value) == repr(before)


@given(ARRAYS)
def test_correct_functions_have_no_findings(x):
    for func in (np.sort, np.sum, np.mean, np.std, np.exp, np.cumsum, np.transpose,
                 lambda x: np.asarray(x) - np.mean(x), lambda x: np.asarray(x) / 3):
        assert check_call(func, (x,), name="f") == []


def test_view_outside_its_memory_is_not_read():
    # Reading it kills Python; SciPy has such a test for bisplrep.
    x = np.lib.stride_tricks.as_strided(np.zeros(()), shape=(400**2,))
    stats = Counter()
    assert check_call(lambda x: 1.0, (x,), stats=stats) == []
    assert any(name.startswith("skipped") for name in stats)


@pytest.mark.parametrize("make", [
    lambda a: a[::-1], lambda a: a[2:5], lambda a: a.reshape(2, 5)[:, 1:3].T,
    lambda a: np.lib.stride_tricks.sliding_window_view(a, 3),
    lambda a: np.frombuffer(a.tobytes()), lambda a: a.view("i8")[1:]])
def test_ordinary_views_are_checked(make):
    stats = Counter()
    check_call(lambda x: x.sum(), (make(np.arange(10.0)),), stats=stats)
    assert stats["calls"] == 1


# --- findings of the first review ---------------------------------------------

def test_loops_do_not_become_endless():
    def steps(end, dt):
        t, n = 0.0, 0
        while t < end:
            t, n = t + dt, n + 1
            if n > 10**6:
                raise KeyboardInterrupt  # fails the test
        return n
    assert found(steps, 1.0, 0.1) == set()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs sys.monitoring")
@pytest.mark.parametrize("swallow", [(), Exception])
def test_replays_that_never_end(monkeypatch, swallow):
    monkeypatch.setattr("samecall.core.MIN_SECONDS", 0.2)

    def endless(x):
        while np.asarray(x).dtype.kind == "i":
            with contextlib.suppress(swallow):
                sum(range(10))
        return np.asarray(x)
    [finding] = check_call(endless, (VECTOR,))
    assert finding.check == "integer" and "did not finish" in finding.detail
    assert sys.monitoring.get_tool(4) is None


def test_methods_of_c_and_partials_and_objects():
    x = np.array([3.0, 1.0, 2.0])
    assert found(x.sort) == set()
    assert x.tolist() == [3.0, 1.0, 2.0]
    total = np.zeros(3)
    found(functools.partial(np.add, out=total), x, x)
    assert total.tolist() == [0.0, 0.0, 0.0]

    class Counting:
        def __init__(self):
            self.calls = []

        def __call__(self, x):
            self.calls.append(1)
            return np.insert(x, 0, 0.5)
    counter = Counting()
    assert found(counter, VECTOR) == {("integer", "x")}
    assert counter.calls == []


def test_logging_is_left_alone(monkeypatch):
    monkeypatch.setattr(logging.root, "handlers", [])

    def logs(x):
        logging.info("hello")  # noqa: LOG015
        return x
    found(logs, VECTOR)
    assert logging.root.handlers == []


def test_reused_buffer_and_generator():
    buffer = np.zeros(4)

    def reuses(x):
        buffer[:] = np.full_like(x, x.mean() / 3)
        return buffer

    def lazy(x):
        yield from np.full_like(x, x.mean() / 3)
    assert ("integer", "x") in found(reuses, VECTOR)
    assert ("integer", "x") in found(lazy, VECTOR)


def test_results_without_numbers_are_counted():
    stats = Counter()
    assert check_call(lambda x: str(x), (VECTOR,), stats=stats) == []
    assert stats["integer"] == 0
    assert stats["integer: result without numbers"] == 1


def low_rank():
    rng = np.random.default_rng(1)
    return rng.normal(0, 10, (20, 3)) @ rng.normal(size=(3, 8))


def eigenvectors(x):
    x = np.asarray(x, float)
    return np.linalg.eigh(x.T @ x)


def principal_axes(x):
    x = np.asarray(x, float)
    return np.linalg.svd(x - x.mean(0))[2]


def whitened(x):
    values, vectors = eigenvectors(x)
    return (x @ vectors) / np.sqrt(np.abs(values))


@pytest.mark.parametrize("func", [eigenvectors, principal_axes, whitened])
def test_results_that_the_input_does_not_define(func):
    stats = Counter()
    for x in (low_rank(), np.full((9, 7), 0.3)):
        assert check_call(func, (x,), checks=["layout"], stats=stats) == []
    assert stats["layout: only rounding errors"]


def test_large_changes_of_defined_results_are_findings():
    def wrong(x):  # correct for C order only
        return np.linalg.eigh(np.ravel(x, order="K").reshape(x.shape))
    good = np.array([[4.0, 1.0, 0.0], [0.5, 3.0, 1.0], [0.0, 2.0, 9.0]])
    assert found(wrong, good) == {("layout", "x")}

    def mixed(x):  # an undefined result does not excuse the other one
        return eigenvectors(x)[1], np.ravel(x, order="K").copy()
    assert found(mixed, low_rank()) == {("layout", "x")}


def test_real_defects_in_scipy():
    whole = np.asfortranarray([[2, 1, 5], [4, 3, 1], [1, 7, 2]])
    if "1.18" in scipy.__version__:
        assert {c for c, _ in found(scipy.linalg.lu, whole)} == {"list", "layout"}
        x = np.random.default_rng(0).normal(0, 1, 41)
        for view in (x[::2], x[::-1]):
            assert ("layout", "signal") in found(scipy.signal.symiirorder1, view, 1.0, 0.1)


def test_labels_with_a_meaning_are_kept():
    times = series(1, 3, 2, index=[30, 10, 20])

    def area(q):
        t = q.index if isinstance(q, pd.Series) else np.arange(len(q))
        return TRAPEZOID(np.asarray(q), np.asarray(t))
    assert found(area, times) == set()
    assert found(lambda q: pd.Series(q).idxmax(), times) == set()
    frame = pd.DataFrame({"a": [1.0, 2.0, 4.0]}, index=[10, 20, 30])
    assert found(lambda d, w: d.mul(w, axis=0), frame, times) == set()
    std = lambda d, w: w.std()
    assert found(std, frame, times.set_axis(frame.index)) == {("series", "w")}


def test_intended_outputs():
    x = VECTOR.copy()
    for args, kwargs in (((x, x + 1), {"out": x}), ((x, x + 1, x), {})):
        assert check_call(np.add, args, kwargs) == []
    assert check_call(np.exp, (x, x)) == []
    assert check_call(np.nan_to_num, (np.array([1.0, np.nan]),), {"copy": False}) == []
    assert ("mutation", "a") in found(np.put, x, 0, 0.5)


def test_sparse_storage():
    a = scipy.sparse.csr_matrix((np.array([1.0, 2.0, 3.0]), np.array([2, 0, 1]),
                                 np.array([0, 2, 3])))
    assert found(lambda a: a.max(axis=1).toarray(), a) == set()


def test_same_array_passed_twice():
    def nearest(a, b):
        gap = np.abs(np.asarray(a)[:, None] - np.asarray(b)[None]).astype(float)
        if a is b:
            np.fill_diagonal(gap, np.inf)
        return gap.min(1)
    assert found(nearest, VECTOR, VECTOR) == set()

    def adds(a, b):
        return np.asarray(a + b)
    [finding] = check_call(adds, (VECTOR, VECTOR))
    assert (finding.check, finding.argument) == ("list", "a, b")


def test_images_scaled_by_their_dtype():
    def as_float(image):
        image = np.asarray(image)
        whole = image.dtype.kind == "i"
        return image / np.iinfo(image.dtype).max if whole else image * 1.0
    stats = Counter()
    assert check_call(as_float, (VECTOR,), stats=stats) == []
    assert stats["integer: scaled like an image"]


def test_no_warnings_reach_the_caller():
    x = np.r_[np.arange(9.0) + 0.1, np.nan, np.inf]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found(np.nan_to_num, x, copy=False)
        check_call(lambda x: x * (x.flags.c_contiguous + 1), (x,), checks=CHECKS)
    assert caught == []


def test_one_impossible_form_does_not_hide_the_others():
    far = pd.DatetimeIndex(np.array(["3000-01-01"], "M8[us]"), tz="Europe/Budapest")
    checks = ["timeunit", "timezone"]
    assert {f.check for f in check_call(hour_of_day, (far,), checks=checks)} == {"timezone"}


def test_views_much_larger_than_their_memory():
    window = np.lib.stride_tricks.sliding_window_view(np.arange(2000.0), 500)
    stats = Counter()
    tracemalloc.start()
    try:
        assert check_call(lambda w: w[:, 0].sum(), (window,), stats=stats) == []
        assert tracemalloc.get_traced_memory()[1] < window.nbytes
        huge = np.broadcast_to(1.0, 2**45)
        assert check_call(lambda x: x[0], (huge,), stats=stats) == []
    finally:
        tracemalloc.stop()
    assert stats["skipped: views much larger than their memory"] == 2
    assert stats["mutation: input cannot be compared"] == 1


def test_object_with_hostile_attributes():
    class Hostile:
        @property
        def instance(self):
            raise RuntimeError("no")

        def __call__(self, x):
            return np.multiply(x, 2)
    assert found(Hostile(), VECTOR) == set()
