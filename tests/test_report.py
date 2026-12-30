import contextlib
import datetime
import functools
import io
import json
import logging
import random
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pytest

from samecall.report import DESCRIPTIONS, FORMATS, make_snippet, render

SEEN = []


def record(*args, **kwargs):
    SEEN.append((args, kwargs))
    return args[0] if len(args) > 1 else kwargs.get("x", args[0])


def add_one(x):
    x += 1


def truncate(x, position, container=np.array):
    """A long result with one entry that depends on the dtype."""
    result = np.zeros(1500)
    result[position] = np.full_like(x, 1.5)[0]
    return container(result)


class Holder:
    """Printed as an address."""

    def __init__(self, x):
        self.data = {"part": [np.full_like(x, 1.5)]}


class Slots:
    __slots__ = ("data",)

    def __init__(self, x):
        self.data = np.full_like(x, 1.5)


def small_change(x):
    return 1000 + (0.0001 if x.dtype.kind == "f" else 0.0002) * np.ones(3)


def hidden_change(x):
    return np.array([1.000002, 1.0]) if x.dtype.kind == "f" else np.array([1, 1])


def dataset(x):
    import xarray as xr
    return xr.Dataset({"v": ("t", np.r_[np.zeros(2000), np.full_like(x, 1.5)])})


def values(x):
    return (v for v in np.full_like(x, 1.5))


def refuse_integers(x):
    if x.dtype.kind == "i":
        raise RuntimeError("no integers")
    return np.zeros(5000)


def ignore_strides(x):
    return np.ndarray(x.shape, x.dtype, np.lib.stride_tricks.as_strided(
        x, x.shape, (x.itemsize,)).tobytes()).copy()


def distance(a, b):
    return 0.0 if a is b else float(np.abs(a - b).sum()) + (a.dtype.kind == "f")


def shared_buffer(a, b, scale):
    return 0.0 if a is not b else scale.sum() * (2 if scale.dtype.kind == "f" else 3)


@functools.lru_cache
def cached(x):
    return 1.5 if isinstance(x, float) else 1


def noisy(x):
    return np.random.random() + random.random() + np.full_like(x, 1.5)[0]


def rename(frame):
    frame.rename(columns={"a": "z"}, inplace=True)


def replace_late(x):
    x[1200] = 7


def exponential_in_place(x, out):
    np.exp(x, out)


class Scale:
    def __init__(self, factor=2.0):
        self.factor = factor

    def __call__(self, x):
        return np.full_like(x, 1.5) * self.factor

    def times(self, x):
        return np.full_like(x, 1.5)

    @classmethod
    def make(cls, x):
        return np.full_like(x, 1.5)

    @staticmethod
    def plain(x):
        return np.full_like(x, 1.5)


FLOATS = np.array([3.0, 4.0])
INTEGERS = np.array([3, 4])


def run(code):
    """Execute a snippet and return the calls it made to ``record``."""
    SEEN.clear()
    with contextlib.redirect_stdout(io.StringIO()) as output:
        exec(compile(code, "snippet", "exec"), {})  # noqa: S102
    return list(SEEN), output.getvalue()


def rebuild(value):
    """What the snippet passes to the function for this value."""
    code = make_snippet(f"{__name__}.record", (1, value), {"key": value}, 0, 1, 2)
    assert code, "no code was written"
    first, second = run(code)[0]
    assert first[0][0] == 1
    assert second[0][0] == 2
    return first[0][1]


def not_written(value):
    return make_snippet(f"{__name__}.record", (1, value), {}, 0, 1, 2) == ""


@pytest.mark.parametrize("value", [
    None, True, 3, -2.5, 0.1 + 0.2, 5e-324, 1.7976931348623157e308, -0.0, "a\n'\"é, b",
    b"\x00a", 1 + 2j, complex(-0.0, 1.0), [1, [2.0, "x"]], (), (1,), (1, 2), {"a": [1]}, {},
    slice(1, None, 2), range(3), datetime.date(2024, 1, 2), float, np.mean, np.float64,
], ids=lambda v: getattr(v, "__name__", None) or repr(v))
def test_python_values(value):
    new = rebuild(value)
    assert type(new) is type(value)
    assert repr(new) == repr(value)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_floats_that_are_not_finite(value):
    np.testing.assert_equal(rebuild(value), value)
    np.testing.assert_equal(rebuild(np.array([value, 1.0])), np.array([value, 1.0]))


@pytest.mark.parametrize("value", [
    np.float32(0.1), np.float64(0.1), np.float16(0.1), np.int8(-3), np.uint64(2**64 - 1),
    np.bool_(True), np.complex64(0.1 + 1j), np.str_("a"), np.datetime64("2024-01-02T03"),
    np.timedelta64(5, "s"), np.longdouble("0.1"),
], ids=repr)
def test_numpy_scalars(value):
    new = rebuild(value)
    assert type(new) is type(value)
    assert new.dtype == value.dtype
    assert new == value


RANDOM = np.random.default_rng(1).normal(size=(3, 4))
ARRAYS = {
    "random": RANDOM,
    "float32": RANDOM.astype("float32"),
    "float16": RANDOM.astype("float16"),
    "negative zero": np.array([-0.0, 0.0]),
    "int32": np.arange(4, dtype="int32"),
    "int64": np.arange(4, dtype="int64"),
    "uint8": np.array([[1, 255]], dtype="uint8"),
    "bool": np.array([True, False]),
    "complex": np.array([1 + 2j, -1j]),
    "zero-dimensional": np.array(2.5),
    "empty": np.array([]),
    "empty int": np.empty((0, 3), dtype="int64"),
    "text": np.array(["a, b", "c"]),
    "objects": np.array([1, "a", None], dtype=object),
    "times": np.array(["2024-01-01T01", "NaT"], dtype="datetime64[h]"),
    "durations": np.array([1, 2], dtype="timedelta64[ms]"),
    "big endian": np.array([1.5, 2.5], dtype=">f8"),
    "big endian int": np.array([1, 2], dtype=">i4"),
    "fortran": np.asfortranarray(RANDOM),
    "strided": RANDOM[:, ::2],
    "reversed": RANDOM[0, ::-1],
    "constant": np.full((50, 60), 0.1),
    "arange": np.arange(5000),
    "arange float": np.arange(3000.0),
    "linspace": np.linspace(0, 0.7, 2000),
}


@pytest.mark.parametrize("name", ARRAYS)
@pytest.mark.parametrize("locked", [False, True])
def test_arrays(name, locked):
    value = ARRAYS[name].copy(order="K") if locked else ARRAYS[name]
    if locked:
        value.flags.writeable = False
    new = rebuild(value)
    assert type(new) is np.ndarray
    assert new.dtype == value.dtype
    assert new.dtype.byteorder == value.dtype.byteorder
    assert new.shape == value.shape
    assert new.flags.writeable is not locked
    assert new.flags.c_contiguous == value.flags.c_contiguous
    assert new.flags.f_contiguous == value.flags.f_contiguous
    if value.dtype.kind == "O":
        assert new.tolist() == value.tolist()
    else:
        assert new.tobytes() == value.tobytes()


def test_masked_array():
    value = np.ma.array([1.0, 2.0], mask=[True, False])
    new = rebuild(value)
    assert new.mask.tolist() == [True, False]
    assert new.data.tolist() == [1.0, 2.0]


def pandas_values():
    pd = pytest.importorskip("pandas")
    days = pd.date_range("2024-03-30", periods=3, freq="D", tz="Europe/Budapest")
    odd = pd.DatetimeIndex(["2024-01-01 01:02:03", "2024-01-05"])
    return pd, {
        "series": pd.Series([0.1, np.nan], name="a"),
        "labels": pd.Series([1, 2], index=["x", "y"]),
        "integer labels": pd.Series([1.0, 2.0], index=pd.Index([5, 7], name="n")),
        "text": pd.Series(["a", "b"]),
        "nullable": pd.Series([1, None], dtype="Int64"),
        "category": pd.Series(["a", "b", "a"], dtype="category"),
        "zoned series": pd.Series(days),
        "daily": days,
        "hourly": pd.date_range("2024-01-01 05:00", periods=30, freq="h", name="t"),
        "seconds": odd.as_unit("s"),
        "nanoseconds": odd.as_unit("ns"),
        "zoned": odd.tz_localize("UTC").tz_convert("America/New_York"),
        "ambiguous hour": pd.date_range("2024-10-27", periods=5, freq="h",
                                        tz="Europe/Budapest")[1:],
        "fixed offset": odd.tz_localize("+02:00"),
        "missing time": pd.DatetimeIndex(["2024-01-01", None]),
        "durations": pd.to_timedelta([1, 2], unit="h"),
        "multi": pd.MultiIndex.from_tuples([(1, "a"), (2, "b")], names=["i", None]),
        "range": pd.RangeIndex(2, 10, 3),
        "frame": pd.DataFrame({"a": [1, 2], "b": [0.1, 0.2], "c": ["x", "y"]}, index=odd),
        "empty frame": pd.DataFrame(index=[1, 2]),
        "timestamp": pd.Timestamp("2024-01-01 02:03", tz="Europe/Budapest"),
        "timedelta": pd.Timedelta(hours=5),
        "NaT": pd.NaT,
    }


@pytest.mark.parametrize("name", [
    "series", "labels", "integer labels", "text", "nullable", "category", "zoned series",
    "daily", "hourly", "seconds", "nanoseconds", "zoned", "ambiguous hour", "fixed offset",
    "missing time", "durations", "multi", "range", "frame", "empty frame", "timestamp",
    "timedelta", "NaT"])
def test_pandas(name):
    pd, values = pandas_values()
    value = values[name]
    new = rebuild(value)
    assert type(new) is type(value)
    if isinstance(value, pd.Series):
        pd.testing.assert_series_equal(new, value, check_exact=True, check_freq=True)
    elif isinstance(value, pd.DataFrame):
        pd.testing.assert_frame_equal(new, value, check_exact=True, check_freq=True)
    elif isinstance(value, pd.Index):
        pd.testing.assert_index_equal(new, value, exact=True, check_exact=True)
        assert getattr(new, "freq", None) == getattr(value, "freq", None)
        assert getattr(new, "unit", None) == getattr(value, "unit", None)
        assert str(getattr(new, "tz", "")) == str(getattr(value, "tz", ""))
    elif value is not pd.NaT:
        assert new == value
        assert new.unit == value.unit


def test_quantity_of_the_application_registry():
    pint = pytest.importorskip("pint")
    units = pint.get_application_registry()
    for value in (units.Quantity(np.array([20, 15]), "degC"), units.Quantity(0.1, "m/s"),
                  units.Quantity(3.0, "")):
        new = rebuild(value)
        np.testing.assert_array_equal(new.magnitude, value.magnitude)
        assert np.asarray(new.magnitude).dtype == np.asarray(value.magnitude).dtype
        assert new.units == value.units


def test_quantity_of_a_private_registry_uses_that_registry(monkeypatch):
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    monkeypatch.setattr(sys.modules[__name__], "ureg", ureg, raising=False)
    # equality of quantities of two registries raises, so this needs the same one
    assert rebuild(ureg.Quantity(2.0, "km")) == ureg.Quantity(2000.0, "m")


def test_metpy_snippet_runs_in_a_new_process():
    pytest.importorskip("metpy.calc")
    from metpy.units import units
    pressure = units.Quantity(np.array([1000.0, 950.0, 900.0, 800.0]), "hPa")
    temperature = units.Quantity(np.array([20.0, 17.0, 15.0, 9.0]), "degC")
    dewpoint = units.Quantity(np.array([12.0, 11.0, 7.0, 2.0]), "degC")
    code = make_snippet(
        "metpy.calc.parcel_profile_with_lcl", (pressure, temperature, dewpoint), {}, 1,
        temperature, units.Quantity(np.array([20, 17, 15, 9]), "degC"))
    assert "from metpy.units import units" in code
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=True)
    first, second = map(float, result.stdout.split())
    assert second == int(first) != first


def test_data_array():
    xr = pytest.importorskip("xarray")
    pd = pytest.importorskip("pandas")
    value = xr.DataArray(
        RANDOM[:2, :3].copy(), dims=("time", "x"), name="t", attrs={"units": "K"},
        coords={"time": pd.date_range("2024-01-01", periods=2), "x": [1, 2, 4],
                "height": ((), 2.0, {"units": "m"})})
    new = rebuild(value)
    xr.testing.assert_identical(new, value)
    assert new.dtype == value.dtype


def test_values_without_short_code_give_no_snippet():
    loop = []
    loop.append(loop)
    for value in (object(), lambda: 1, np.random.default_rng(), np.zeros(2, dtype="i4,f8"),
                  np.random.default_rng(0).normal(size=2000), "x" * 5000, loop,
                  np.broadcast_to(1.0, 2**45)):
        assert not_written(value)


def test_snippet_is_never_longer_than_the_limit():
    for size in (10, 90, 100, 150, 200, 300, 400):
        value = np.random.default_rng(0).normal(size=size)
        code = make_snippet(f"{__name__}.record", (1, value), {}, 0, 1, 2)
        assert code.count("\n") <= 40
        assert size > 90 or code


def test_functions_that_cannot_be_imported_give_no_snippet():
    for name in ("nosuchmodule.f", f"{__name__}.missing", "f", "", "__main__.f",
                 f"{__name__}.f.<locals>.g", f"{__name__}.SEEN"):
        assert make_snippet(name, (1,), {}, 0, 1.0, 1) == ""


def test_wrong_slot_gives_no_snippet():
    for slot in (1, -1, "missing", None):
        assert make_snippet(f"{__name__}.record", (1,), {}, slot, 1.0, 1) == ""


def test_keyword_slot_and_both_forms():
    code = make_snippet(f"{__name__}.record", (7,), {"x": 1.0}, "x", 2.0, [3])
    assert run(code)[0] == [((7,), {"x": 2.0}), ((7,), {"x": [3]})]
    assert run(code)[1] == "2.0\n[3]\n"


def test_method_needs_an_instance_that_can_be_written():
    assert make_snippet(f"{__name__}.Scale.times", (Scale(), 1.0), {}, 1, 1.0, 1) == ""
    code = make_snippet("builtins.str.zfill", ("7", 3), {}, 1, 3, 4)
    assert run(code)[1] == "007\n0007\n"


def test_function_name_that_hides_a_builtin():
    code = make_snippet("numpy.sum", (1,), {}, 0, [1.0, 2.0], [1, 4])
    assert run(code)[1] == "3.0\n5\n"


def test_mutation_shows_the_input_before_and_after():
    x = np.array([1.0, 2.0])
    code = make_snippet(f"{__name__}.add_one", (x,), {}, 0, x, x)
    assert run(code)[1] == "[1. 2.]\n[2. 3.]\n"


def shown(function, args, slot=0, forms=(FLOATS, INTEGERS), **kwargs):
    """The two lines a snippet prints; they must differ."""
    code = make_snippet(f"{__name__}.{function}", args, kwargs, slot, *forms)
    assert code, "no code was written"
    first, second = run(code)[1].splitlines()
    assert first != second
    return first, second, code


def test_long_results_show_the_first_differing_entry():
    first, second, code = shown("truncate", (FLOATS, 1200))
    assert (first, second) == ("1.5", "1.0")
    assert "print(first[1200])" in code


@pytest.mark.parametrize("container", ["Series", "DataFrame"])
def test_long_pandas_results(container):
    pytest.importorskip("pandas")
    code = make_snippet(f"{__name__}.truncate_{container}", (FLOATS,), {}, 0, FLOATS,
                        INTEGERS)
    assert ".iloc[1200" in code
    assert run(code)[1] == "1.5\n1.0\n"


def truncate_Series(x):
    import pandas as pd
    return truncate(x, 1200, pd.Series)


def truncate_DataFrame(x):
    import pandas as pd
    return truncate(x, 1200, pd.DataFrame)


def test_dataset_result():
    pytest.importorskip("xarray")
    first, second, code = shown("dataset", (FLOATS,))
    assert (first, second) == ("1.5", "1.0")
    assert "first['v'].values[2000]" in code


@pytest.mark.parametrize(("function", "path"), [
    ("Holder", "first.data['part'][0][0]"), ("Slots", "first.data[0]"),
    ("values", "list(first)[0]")])
def test_objects_printed_as_addresses(function, path):
    first, second, code = shown(function, (FLOATS,))
    assert (first, second) == ("1.5", "1")
    assert f"print({path})" in code


def test_difference_hidden_by_the_print_precision():
    _, _, code = shown("hidden_change", (FLOATS,))
    assert "print(first[0])" in code


def test_no_difference_gives_no_snippet():
    assert make_snippet(f"{__name__}.small_change", (FLOATS,), {}, 0, FLOATS,
                        INTEGERS) == ""
    assert make_snippet("numpy.sin", (FLOATS,), {}, 0, FLOATS, INTEGERS) == ""
    assert make_snippet(f"{__name__}.record", (FLOATS,), {}, 0, FLOATS, FLOATS) == ""


def test_error_for_one_form_is_marked():
    code = make_snippet(f"{__name__}.refuse_integers", (FLOATS,), {}, 0, FLOATS, INTEGERS)
    assert "# works" in code
    assert "# raises RuntimeError" in code
    with pytest.raises(RuntimeError, match="no integers"):
        run(code)


@pytest.mark.parametrize("dtype", ["f8", "f4", "i8", "u1", "?", "c16"])
def test_constant_strided_array_has_other_gaps(dtype):
    value = np.full(6, 2, dtype=dtype)
    shown("ignore_strides", (value,), forms=(value, np.repeat(value, 2)[::2]))


def test_object_that_is_passed_twice():
    # both arguments change together, so there is nothing to show
    assert make_snippet(f"{__name__}.distance", (FLOATS, FLOATS), {}, 0, FLOATS,
                        INTEGERS) == ""
    _, _, code = shown("shared_buffer", (RANDOM, RANDOM, FLOATS), slot=2)
    assert "return shared_buffer(shared1, shared1, value)" in code
    _, _, code = shown("exponential_in_place", (FLOATS, FLOATS), forms=(FLOATS, FLOATS))
    assert "exponential_in_place(value, value)" in code


def test_random_function_is_seeded():
    first, second, code = shown("noisy", (FLOATS,))
    assert float(first) - float(second) == pytest.approx(0.5)
    assert "np.random.seed(0)" in code
    assert "    random.seed(0)" in code


def test_cached_function_shows_the_difference_and_keeps_its_cache():
    cached.cache_clear()
    first, second, _ = shown("cached", (2.0,), forms=(2.0, 2))
    assert (first, second) == ("1.5", "1")
    assert cached.cache_info().currsize == 0


def test_mutation_that_print_would_not_show():
    x = np.zeros(1500)
    first, second, code = shown("replace_late", (x,), forms=(x, x))
    assert (first, second) == ("0.0", "7.0")
    assert "print(original[1200])" in code


def test_renamed_column():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"a": np.zeros(500)})
    first, second, _ = shown("rename", (frame,), forms=(frame, frame))
    assert (first, second) == ("a", "z")


def test_objects_that_cannot_be_named_give_no_snippet():
    from samecall import check_call
    for function in (Scale().times, Scale(), functools.partial(truncate, position=1)):
        (finding,) = check_call(function, (FLOATS,), checks=["integer"])
        assert finding.snippet == ""
    for name in ("make", "plain"):
        shown(f"Scale.{name}", (FLOATS,))


def test_no_warnings_and_no_lasting_effects():
    state, handlers = random.getstate(), logging.root.handlers[:]
    numpy_state = np.random.get_state()[1].copy()
    values = np.r_[np.arange(9.0), np.inf]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_snippet(f"{__name__}.add_one", (values,), {}, 0, values, values)
        # Not run here: the written code sets the seed itself.
        assert make_snippet(f"{__name__}.noisy", (FLOATS,), {}, 0, FLOATS, INTEGERS)
    assert random.getstate() == state
    assert (np.random.get_state()[1] == numpy_state).all()
    assert logging.root.handlers == handlers


# reports

@dataclass
class Finding:
    function: str
    check: str
    argument: str
    detail: str
    snippet: str = ""

    @property
    def key(self):
        return f"{self.function}:{self.check}"


FINDINGS = [
    Finding("lib.f", "integer", "x", "1.5 became 1", "print('``` & <b>')\n"),
    Finding("lib._g_", "never heard of", "a|b", "raised `E`: \x00\x1b[31m\ud800 ]]>\n<x> é"),
]
STATS = Counter({"calls": 3, "integer": 4, "list": 2, "list: refused": 1,
                 "skipped: not repeatable": 2})
META = {"functions": 2, "ignored": 1, "baseline": 5, "not_replayed": 6,
        "skipped": {"too large": 1}, "version": "0.1.0"}


@pytest.mark.parametrize("fmt", FORMATS)
def test_missing_information_and_no_findings(fmt):
    assert render([], Counter(), {}, fmt).endswith("\n")
    for skipped in (3, ["lib.h"], "all", {"x": 1}, None):
        render(FINDINGS, STATS, {"functions": ["a", "b"], "skipped": skipped}, fmt)


def test_unknown_format():
    with pytest.raises(ValueError, match="yaml"):
        render([], {}, {}, "yaml")


def test_text():
    lines = render(FINDINGS, STATS, META, "text").splitlines()
    assert lines[0] == "lib.f [integer] x: 1.5 became 1"
    assert "\\x1b[31m" in lines[1]
    assert lines[2] == "2 findings, 1 ignored: 2 functions, 3 calls, 6 comparisons"
    for note in ("5 findings already in the baseline",
                 "6 calls NOT replayed", "too large: 1", "list: refused: 1",
                 "skipped: not repeatable: 2"):
        assert note in lines


@pytest.mark.parametrize("fmt", FORMATS)
def test_notes_are_in_every_format(fmt):
    notes = ["could not import pkg.broken", "worker gw1 ended"]
    text = render([], {}, {"notes": notes}, fmt)
    assert all(note in text for note in notes)


def test_markdown_escapes():
    text = render(FINDINGS, STATS, META, "markdown")
    row = next(line for line in text.splitlines() if line.startswith("| lib.\\_g"))
    assert row.replace("\\|", "").count("|") == 5
    assert "a\\|b" in row
    assert "\\`E\\`" in row
    assert "\\<x\\>" in row
    assert "````python\nprint('``` & <b>')\n````" in text


def test_json():
    data = json.loads(render(FINDINGS, STATS, META, "json"))
    assert data["findings"][0] == {
        "function": "lib.f", "check": "integer", "argument": "x", "detail": "1.5 became 1",
        "key": "lib.f:integer", "snippet": "print('``` & <b>')\n"}
    assert data["stats"]["list: refused"] == 1
    assert data["not_replayed"] == 6


def test_sarif_structure():
    data = json.loads(render(FINDINGS, STATS, META, "sarif"))
    assert data["version"] == "2.1.0"
    (run,) = data["runs"]
    rules = run["tool"]["driver"]["rules"]
    assert {r["id"] for r in rules} == {*DESCRIPTIONS, "never heard of"}
    assert all(r["shortDescription"]["text"] for r in rules)
    assert len(run["results"]) == 2
    for result in run["results"]:
        assert rules[result["ruleIndex"]]["id"] == result["ruleId"]
        assert result["message"]["text"]
        assert result["locations"][0]["logicalLocations"][0]["fullyQualifiedName"]


def test_sarif_points_to_source_in_this_project(tmp_path, monkeypatch):
    (tmp_path / "sarif_example.py").write_text("\n\ndef f(x):\n    return x\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.chdir(tmp_path)
    data = json.loads(render([Finding("sarif_example.f", "list", "x", "d")], {}, {}, "sarif"))
    place = data["runs"][0]["results"][0]["locations"][0]["physicalLocation"]
    assert place["artifactLocation"]["uri"] == "sarif_example.py"
    assert place["region"]["startLine"] == 3


def test_sarif_paths_are_encoded_and_start_at_the_root(tmp_path, monkeypatch):
    folder = tmp_path / "with space#1"
    folder.mkdir()
    (folder / "sarif_\u00e9.py").write_text("def f(x):\n    return x\n")
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.syspath_prepend(folder)
    monkeypatch.chdir(tmp_path / "elsewhere")
    finding = Finding("sarif_\u00e9.f", "list", "x", "d")

    def location(meta):
        data = json.loads(render([finding], {}, meta, "sarif"))
        return data["runs"][0]["results"][0]["locations"][0]

    uri = location({"root": tmp_path})["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == "with%20space%231/sarif_%C3%A9.py"
    assert "physicalLocation" not in location({})


def test_junit():
    root = ET.fromstring(render(FINDINGS, STATS, META, "junit").encode())
    assert root.attrib["failures"] == "2"
    cases = root.findall("testsuite/testcase")
    assert [c.attrib["classname"] for c in cases] == ["lib.f", "lib._g_"]
    assert "\\x00" in cases[1].find("failure").attrib["message"]
    assert "print('``` & <b>')" in cases[0].find("failure").text
    assert "6 comparisons" in root.find("testsuite/system-out").text


def test_junit_without_findings_passes():
    root = ET.fromstring(render([], STATS, META, "junit").encode())
    assert root.attrib == {"tests": "1", "failures": "0", "errors": "0"}
    assert root.find("testsuite/testcase/failure") is None
