"""Write findings as text, Markdown, JSON, SARIF or JUnit, and as runnable code."""
import builtins
import contextlib
import copy
import importlib
import inspect
import io
import itertools
import json
import keyword
import logging
import os
import random
import re
import sys
import tokenize
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

FORMATS = ("text", "markdown", "json", "sarif", "junit")

DESCRIPTIONS = {
    "integer": "Whole numbers stored as integers give another answer than the same "
               "numbers stored as floats.",
    "list": "A list gives another answer than an array with the same numbers.",
    "readonly": "The function fails or changes its answer for a read-only array.",
    "timeunit": "A time index stored in another unit (s, us, ns) gives another answer.",
    "mutation": "The function modifies the input of the caller.",
    "layout": "The memory layout of an array (Fortran order, strides) changes the "
              "answer.",
    "byteorder": "An array in non-native byte order gives another answer.",
    "series": "A pandas Series gives another answer than an array with the same "
              "numbers.",
    "float32": "Single precision input changes the answer by more than its precision "
               "explains.",
    "scalar": "A scalar gives another answer than an array with that one number.",
    "elementwise": "Values computed together differ from values computed one by one.",
    "order": "The order of the values changes an answer that should not depend on it.",
    "nan": "A missing value changes answers that do not belong to it.",
    "timezone": "The same moments in another time zone give another answer.",
    "index": "The labels of a pandas index change the answer.",
}

QUESTION = ("A finding is a question: some functions depend on the form of their input "
            "on purpose.")

MAX_LINES = 40
MAX_WIDTH = 88
MAX_CHARACTERS = MAX_LINES * MAX_WIDTH


def describe(check):
    """One sentence for a check, also for one that is not known here."""
    return DESCRIPTIONS.get(check, f"The '{check}' form of the input changes the answer.")


# ---------------------------------------------------------------- snippets

class _CannotWrite(Exception):
    """The value has no short, exact representation as code."""


READ_ONLY = """def read_only(array):
    array.flags.writeable = False
    return array"""

STRIDED = """def strided(array, gaps):  # a view of every second entry in memory
    memory = np.empty((*array.shape[:-1], 2 * array.shape[-1]), array.dtype)
    memory[..., 1::2] = gaps
    memory[..., ::2] = array
    return memory[..., ::2]"""

HELPERS = {"read_only": READ_ONLY, "strided": STRIDED}

# Names the snippet uses itself, so the checked function must not take them.
RESERVED = {"np", "pd", "xr", "pint", "datetime", "units", "read_only", "strided",
            "call", "value", "first", "second", "original", "copy", "random"}

SCALARS = (bool, int, float, complex, str, bytes, type(None), np.generic)


class _Writer:
    """Turn values into expressions; collects the imports these need."""

    def __init__(self, root):
        self.root = root  # top-level package of the checked function
        self.imports = {}  # source line -> None, in order of use
        self.namespace = {}
        self.registry = None
        self.helpers = {}  # name -> None, in order of use

    def use(self, line):
        if line not in self.imports:
            exec(line, self.namespace)  # noqa: S102 - our own import lines
            self.imports[line] = None

    def helper(self, name):
        if name not in self.helpers:
            exec(HELPERS[name], self.namespace)  # noqa: S102
            self.helpers[name] = None

    def exact(self, value):
        """Code for the value, checked by running it."""
        code = self.code(value)
        if len(code) > MAX_CHARACTERS:
            raise _CannotWrite
        if not _same(value, eval(code, self.namespace)):
            raise _CannotWrite
        return code

    def first_exact(self, value, candidates):
        """The first of several expressions that rebuilds the value."""
        for code in candidates:
            try:
                if _same(value, eval(code, self.namespace)):
                    return code
            except Exception:
                continue
        raise _CannotWrite

    def code(self, value):
        kind = type(value)
        if value is None or value is Ellipsis or kind in (bool, int, str, bytes):
            return repr(value)
        if kind is float:
            return repr(value) if np.isfinite(value) else f'float("{value}")'
        if kind is complex:
            return f"complex({self.code(value.real)}, {self.code(value.imag)})"
        if kind in (list, tuple):
            if len(value) > MAX_CHARACTERS:
                raise _CannotWrite
            items = ", ".join(map(self.code, value))
            if kind is list:
                return f"[{items}]"
            return f"({items},)" if len(value) == 1 else f"({items})"
        if kind is dict:
            pairs = (f"{self.code(k)}: {self.code(v)}" for k, v in value.items())
            return "{" + ", ".join(pairs) + "}"
        if kind is slice:
            parts = map(self.code, (value.start, value.stop, value.step))
            return f"slice({', '.join(parts)})"
        if kind is range:
            return repr(value)
        if kind.__module__ == "datetime" and getattr(value, "tzinfo", None) is None:
            self.use("import datetime")
            return repr(value)
        if hasattr(value, "_REGISTRY") and hasattr(value, "dimensionality"):
            return self.pint(value)
        if isinstance(value, np.dtype):
            self.use("import numpy as np")
            return f"np.dtype({value.str!r})"
        if isinstance(value, np.generic):
            return self.numpy_scalar(value)
        if isinstance(value, np.ndarray):
            return self.array(value)
        if callable(value):
            return self.named(value)
        root = kind.__module__.split(".")[0]
        if root == "pandas":
            return self.pandas(value)
        if root == "xarray" and kind.__name__ == "DataArray":
            return self.data_array(value)
        raise _CannotWrite

    def named(self, value):
        name = getattr(value, "__name__", "")
        if name.isidentifier() and getattr(builtins, name, None) is value:
            return name
        if name.isidentifier() and getattr(np, name, None) is value:
            self.use("import numpy as np")
            return f"np.{name}"
        raise _CannotWrite

    # numpy

    def numpy_scalar(self, value):
        self.use("import numpy as np")
        if isinstance(value, np.datetime64):
            return f"np.datetime64({str(value)!r}, {np.datetime_data(value)[0]!r})"
        if isinstance(value, np.timedelta64):
            number = "'NaT'" if np.isnat(value) else int(value.astype("int64"))
            return f"np.timedelta64({number}, {np.datetime_data(value)[0]!r})"
        name = type(value).__name__
        if getattr(np, name, None) is not type(value):
            raise _CannotWrite
        return self.first_exact(value, (
            f"np.{name}({item})" for item in self.items(np.asarray(value).reshape(1))))

    def items(self, flat):
        """Shortest exact text of every element of a one-dimensional array."""
        kind = flat.dtype.kind
        if kind in "biuUS":
            return [repr(v) for v in flat.tolist()]
        if kind == "f":
            # str() of the scalar is the shortest text at its own precision
            native = flat.astype(flat.dtype.newbyteorder("="))
            if native.dtype.itemsize > 8:
                return [repr(str(v)) for v in native]
            return [str(v) if np.isfinite(v) else
                    "np.nan" if np.isnan(v) else "np.inf" if v > 0 else "-np.inf"
                    for v in native]
        if kind == "c":
            return [self.code(v) for v in flat.tolist()]
        if kind == "M":
            return [repr(str(v)) for v in np.datetime_as_string(flat)]
        if kind == "m":
            return [repr(v) for v in flat.astype("int64").tolist()]
        if kind == "O":
            return [self.code(v) for v in flat.tolist()]
        raise _CannotWrite

    def array(self, value, ignore_flags=False):
        self.use("import numpy as np")
        if type(value) is np.ma.MaskedArray:
            data = self.array(np.array(value.data))
            mask = self.array(np.array(value.mask))
            return f"np.ma.array({data}, mask={mask})"
        if type(value) is not np.ndarray or value.size > 1_000_000:
            raise _CannotWrite
        code = self.contents(value)
        if not ignore_flags and not value.flags.writeable:
            self.helper("read_only")
            code = f"read_only({code})"
        return code

    def contents(self, value):
        """The array without its read-only flag, but with its memory layout."""
        if value.size and any(s < 0 for s, n in zip(value.strides, value.shape) if n > 1):
            flip = tuple(slice(None, None, -1) if s < 0 and n > 1 else slice(None)
                         for s, n in zip(value.strides, value.shape))
            index = ", ".join("::-1" if s.step else ":" for s in flip)
            return f"{self.contents(value[flip])}[{index}]"
        flags = value.flags
        order = ""
        if value.size and not flags.c_contiguous:
            if not flags.f_contiguous:
                self.helper("strided")
                return f"strided({self.contents(value.copy(order='C'))}, {_gap(value)})"
            order = ', order="F"'
        dtype = value.dtype
        default = dtype.isnative and dtype.kind in "bfcU" and dtype in (
            np.dtype(bool), np.dtype(float), np.dtype(complex))
        text = (repr(dtype.name) if dtype.isnative and dtype.kind != "O"
                else "object" if dtype.kind == "O" else repr(dtype.str))
        if dtype.kind in "US":
            text = repr(dtype.str)
        suffix = "" if default else f", dtype={text}"
        if value.size > 8:
            short = self.regular(value, suffix, order)
            if short:
                return short
        if value.size > MAX_CHARACTERS // 3:
            raise _CannotWrite
        if value.size == 0:
            if value.ndim == 1:
                return f"np.array([]{suffix})"
            return f"np.empty({value.shape}{suffix})"
        items = iter(self.items(value.ravel(order="C")))

        def nested(shape):
            if not shape:
                return next(items)
            return "[" + ", ".join(nested(shape[1:]) for _ in range(shape[0])) + "]"
        return f"np.array({nested(value.shape)}{suffix}{order})"

    def regular(self, value, suffix, order):
        """Short code for constant and evenly spaced arrays, if it is exact."""
        if value.dtype.kind not in "iufb":
            return None
        flat = value.ravel()
        first, _, last = self.items(flat[[0, 1, -1]])
        if (flat == flat[0]).all() and np.isfinite(flat[0]):
            candidates = [f"np.full({value.shape}, {first}{suffix}{order})"]
        elif value.ndim == 1 and value.dtype.kind in "iu":
            step = int(flat[1]) - int(flat[0])
            stop = int(flat[0]) + step * flat.size
            step = f", {step}" if step != 1 else ""
            candidates = [f"np.arange({first}, {stop}{step}{suffix})"]
        elif value.ndim == 1 and value.dtype == np.float64:
            candidates = [f"np.arange({float(flat.size)})",
                          f"np.linspace({first}, {last}, {flat.size})"]
        else:
            return None
        plain = np.array(value, order="F" if order else "C")
        try:
            return self.first_exact(plain, candidates)
        except _CannotWrite:
            return None

    # pint

    def pint(self, value):
        registry = value._REGISTRY
        if self.registry is None:
            self.use(_registry_import(registry, self.root))
            self.registry = registry
        elif self.registry is not registry:
            raise _CannotWrite
        unit = repr(format(getattr(value, "units", value), "D"))
        if not hasattr(value, "magnitude"):
            return f"units.Unit({unit})"
        return f"units.Quantity({self.code(value.magnitude)}, {unit})"

    # pandas

    def pandas(self, value):
        import pandas as pd
        self.use("import pandas as pd")
        if value is pd.NaT:
            return "pd.NaT"
        if value is pd.NA:
            return "pd.NA"
        kind = type(value)
        if kind in (pd.Timestamp, pd.Timedelta):
            tz = getattr(value, "tz", None)
            zone = f", tz={str(tz)!r}" if tz else ""
            unit = f".as_unit({value.unit!r})"
            text = str(value.tz_localize(None) if tz else value)
            number = value.as_unit("ns").value
            return self.first_exact(value, (
                f"pd.{kind.__name__}({text!r}{zone}){unit}",
                f"pd.{kind.__name__}({number}, unit='ns'{zone}){unit}"))
        if isinstance(value, pd.Index):
            return self.index(value, pd)
        if kind is pd.Series:
            name = "" if value.name is None else f", name={self.code(value.name)}"
            values = self.column(value, pd)
            return f"pd.Series({values}{self.index_argument(value.index, pd)}{name})"
        if kind is pd.DataFrame:
            if not value.columns.is_unique:
                raise _CannotWrite
            columns = ", ".join(
                f"{self.code(label)}: {self.column(value[label], pd)}"
                for label in value.columns.tolist())
            index = self.index_argument(value.index, pd, always=not columns)
            return "pd.DataFrame({" + columns + "}" + index + ")"
        raise _CannotWrite

    def index_argument(self, index, pd, always=False):
        default = (type(index) is pd.RangeIndex and index.name is None
                   and index.start == 0 and index.step == 1)
        if default and not always:
            return ""
        return f", index={self.index(index, pd)}"

    def column(self, value, pd):
        """Values of a Series or an Index, without index and name."""
        if len(value) > MAX_CHARACTERS and value.dtype.kind not in "iuf":
            raise _CannotWrite
        dtype = value.dtype
        if isinstance(dtype, np.dtype):
            if dtype.kind == "O":
                return f"np.array([{', '.join(self.items(value.to_numpy()))}], dtype=object)"
            return self.array(value.to_numpy(), ignore_flags=True)
        if isinstance(dtype, pd.DatetimeTZDtype):
            return self.index(pd.DatetimeIndex(value).rename(None), pd)
        if isinstance(dtype, pd.CategoricalDtype):
            items = ", ".join(map(self.code, value.tolist()))
            categories = ", ".join(map(self.code, dtype.categories.tolist()))
            return (f"pd.Categorical([{items}], categories=[{categories}], "
                    f"ordered={dtype.ordered})")
        items = ", ".join(map(self.code, value.tolist()))
        return f"pd.array([{items}], dtype={str(dtype)!r})"

    def index(self, value, pd):
        self.use("import numpy as np")
        self.use("import pandas as pd")
        name = "" if value.name is None else f", name={self.code(value.name)}"
        if type(value) is pd.RangeIndex:
            return f"pd.RangeIndex({value.start}, {value.stop}, {value.step}{name})"
        if type(value) is pd.MultiIndex:
            return (f"pd.MultiIndex.from_tuples({self.code(value.tolist())}, "
                    f"names={self.code(list(value.names))})")
        if type(value) is pd.DatetimeIndex:
            return self.datetime_index(value, name, pd)
        if type(value) is pd.TimedeltaIndex:
            freq = f", freq={value.freqstr!r}" if value.freq is not None else ""
            values = self.array(value.to_numpy(), ignore_flags=True)
            return f"pd.TimedeltaIndex({values}{freq}{name})"
        if type(value) is not pd.Index:
            raise _CannotWrite
        if not isinstance(value.dtype, np.dtype) and value.inferred_type == "string":
            items = ", ".join(map(self.code, value.tolist()))
            return self.first_exact(value, (
                f"pd.Index([{items}]{name})",
                f"pd.Index([{items}], dtype={str(value.dtype)!r}{name})"))
        return f"pd.Index({self.column(value, pd)}{name})"

    def datetime_index(self, value, name, pd):
        unit = getattr(value, "unit", "ns")
        zone = f", tz={str(value.tz)!r}" if value.tz is not None else ""
        freq = f", freq={value.freqstr!r}" if value.freq is not None else ""
        candidates = []
        if freq and len(value):
            start = value[0].tz_localize(None)
            text = str(start.date() if start == start.normalize() else start)
            candidates.append(f"pd.date_range({text!r}, periods={len(value)}{freq}"
                              f"{zone}{name}, unit={unit!r})")
        utc = value.tz_convert(None) if zone else value
        code = self.array(utc.to_numpy(), ignore_flags=True)
        if zone:
            code = (f"pd.DatetimeIndex({code}).tz_localize('UTC')"
                    f".tz_convert({str(value.tz)!r})")
        candidates.append(f"pd.DatetimeIndex({code}{freq}{name})")
        return self.first_exact(value, candidates)

    # xarray

    def data_array(self, value):
        self.use("import xarray as xr")

        def variable(array):
            raw = array.data
            if type(raw) is np.ndarray:
                return self.array(raw, ignore_flags=array.name in array.dims)
            if hasattr(raw, "_REGISTRY"):
                return self.code(raw)
            raise _CannotWrite  # dask and others would have to be computed

        coords = []
        for name, coord in value.coords.items():
            attributes = f", {self.code(coord.attrs)}" if coord.attrs else ""
            coords.append(f"{self.code(name)}: ({self.code(coord.dims)}, "
                          f"{variable(coord)}{attributes})")
        code = f"xr.DataArray({variable(value)}, dims={self.code(value.dims)}"
        if coords:
            code += ", coords={" + ", ".join(coords) + "}"
        if value.name is not None:
            code += f", name={self.code(value.name)}"
        if value.attrs:
            code += f", attrs={self.code(dict(value.attrs))}"
        return code + ")"


def _gap(array):
    """A value to put between the entries that differs from them.

    A function that ignores the strides must not be right by luck.
    """
    kind = array.dtype.kind
    if kind in "fc":
        return "np.nan"
    if kind == "b":
        return repr(not array.flat[0])
    if kind in "iu":
        return repr(next(n for n in range(99, -1, -1) if not (array == n).any()))
    return "0"


def _plain_registry(registry):
    """pint wraps its application registry in a proxy; return the real one."""
    if type(registry).__name__ == "ApplicationRegistry":
        return registry.get()
    return registry


def _registry_import(registry, root):
    """Import line for the registry the library uses, bound to ``units``.

    Quantities of two registries cannot be combined, so a new registry would
    make the snippet fail inside the library.
    """
    registry = _plain_registry(registry)
    modules = [m for m in list(sys.modules) if m.split(".")[0] in ("metpy", root)]
    # the documented place first, then public modules, then short names
    modules.sort(key=lambda m: (m != "metpy.units", "._" in m, m.count("."), m))
    for module in modules:
        for name, value in list(getattr(sys.modules[module], "__dict__", {}).items()):
            if (type(value).__name__.endswith("Registry") and not isinstance(value, type)
                    and name.isidentifier() and _plain_registry(value) is registry):
                alias = "" if name == "units" else " as units"
                return f"from {module} import {name}{alias}"
    import pint
    if _plain_registry(pint.get_application_registry()) is registry:
        return "import pint; units = pint.get_application_registry()"
    return "import pint; units = pint.UnitRegistry()"


def _same_array(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "O":
        return all(map(_same, a.ravel().tolist(), b.ravel().tolist()))
    if a.dtype.kind in "fc":
        missing = np.isnan(a)
        if not np.array_equal(missing, np.isnan(b)):
            return False
        a, b = np.where(missing, 0, a), np.where(missing, 0, b)
    if a.dtype.kind == "f" and a.dtype.itemsize > 8:
        return np.array_equal(a, b) and np.array_equal(np.signbit(a), np.signbit(b))
    return a.tobytes() == b.tobytes()  # tells -0.0 from 0.0


def _same(a, b):
    """Equal in value, type, dtype and memory layout."""
    if hasattr(a, "_REGISTRY"):
        if str(getattr(a, "units", a)) != str(getattr(b, "units", b)):
            return False
        return not hasattr(a, "magnitude") or _same(a.magnitude, b.magnitude)
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ma.MaskedArray):
        return (np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
                and _same_array(a.data, b.data))
    if isinstance(a, np.ndarray):
        flags = ("writeable", "c_contiguous", "f_contiguous")
        return _same_array(a, b) and all(
            getattr(a.flags, f) == getattr(b.flags, f) for f in flags)
    if isinstance(a, np.generic):
        return _same_array(np.asarray(a), np.asarray(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict):
        return _same(list(a.items()), list(b.items()))
    if isinstance(a, float):
        return np.isnan(a) and np.isnan(b) or repr(a) == repr(b)
    if isinstance(a, complex):
        return _same(a.real, b.real) and _same(a.imag, b.imag)
    if type(a).__module__.split(".")[0] == "xarray":
        return (a.identical(b) and type(a.data) is type(b.data)
                and a.dtype == b.dtype
                and all(a[c].dtype == b[c].dtype for c in a.coords))
    if type(a).__module__.split(".")[0] == "pandas":
        return _same_pandas(a, b)
    return bool(a == b)


def _same_pandas(a, b):
    if hasattr(a, "columns"):
        return (_same(a.columns, b.columns) and _same(a.index, b.index)
                and list(a.dtypes) == list(b.dtypes) and a.equals(b))
    if hasattr(a, "index") and hasattr(a, "iloc"):
        return (_same(a.name, b.name) and _same(a.index, b.index)
                and a.dtype == b.dtype and a.equals(b))
    if hasattr(a, "names") and hasattr(a, "dtype"):
        return (a.equals(b) and a.dtype == b.dtype and list(a.names) == list(b.names)
                and getattr(a, "freq", None) == getattr(b, "freq", None))
    if a is b:
        return True
    return (bool(a == b) and getattr(a, "unit", "") == getattr(b, "unit", "")
            and str(getattr(a, "tz", "")) == str(getattr(b, "tz", "")))


def _find(function):
    """Split a dotted name into module and attribute path, checked by lookup."""
    parts = function.split(".")
    if not all(p.isidentifier() and not keyword.iskeyword(p) for p in parts):
        raise _CannotWrite
    for i in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:i])
        if module == "__main__":
            break
        target = sys.modules.get(module)
        if target is None:
            try:
                target = importlib.import_module(module)
            except Exception:
                continue
        for part in parts[i:]:
            target = getattr(target, part, None)
        if callable(target):
            return module, parts[i:], target
    raise _CannotWrite


def _wrap(line):
    """Break a long line after commas, never inside a string."""
    if len(line) <= MAX_WIDTH:
        return line
    breaks = [t.end[1] for t in tokenize.generate_tokens(io.StringIO(line).readline)
              if t.type == tokenize.OP and t.string == ","]
    margin = " " * (len(line) - len(line.lstrip()) + 4)
    lines, start, last, prefix = [], 0, 0, ""
    for end in [*breaks, len(line)]:
        if len(prefix) + end - start > MAX_WIDTH and last > start:
            lines.append(prefix + line[start:last].strip(" " if lines else ""))
            start, prefix = last, margin
        last = end
    lines.append(prefix + line[start:].strip())
    return "\n".join(lines)


# Finding the entry that shows the difference

def _members(x):
    """Names of the data attributes of a plain object."""
    names = list(getattr(x, "__dict__", ()))
    for kind in type(x).__mro__:
        slots = kind.__dict__.get("__slots__", ())
        names += [slots] if isinstance(slots, str) else list(slots)
    return [n for n in dict.fromkeys(names) if n.isidentifier() and hasattr(x, n)]


def _package(x):
    return type(x).__module__.split(".")[0]


def _leaf(x, path):
    """(array, function from index to code) for anything like an array, or None."""
    def by_index(index):
        return f"{path}[{', '.join(map(str, index))}]" if index else path

    package = _package(x)
    if isinstance(x, (np.ndarray, *SCALARS)) or package == "datetime":
        return np.asarray(x) if not np.ma.isMaskedArray(x) else x, by_index
    if package == "pandas" and hasattr(x, "to_numpy"):
        accessor = path + ".iloc" if hasattr(x, "iloc") else path
        return x.to_numpy(), lambda index: f"{accessor}[{', '.join(map(str, index))}]"
    if package == "polars" and type(x).__name__ == "Series":
        return x.to_numpy(), by_index
    if package == "xarray" and hasattr(x, "values") and hasattr(x, "dims") and (
            type(x).__name__ == "DataArray"):
        path += ".values"
        return x.values, by_index
    if package == "scipy" and hasattr(x, "toarray") and np.prod(x.shape) < 1e7:
        path += ".toarray()"
        return x.toarray(), by_index
    if isinstance(x, (list, tuple)) and x and all(isinstance(v, SCALARS) for v in x):
        array = np.empty(len(x), dtype=object)
        array[:] = x
        with contextlib.suppress(Exception):
            array = np.asarray(x) if np.asarray(x).dtype.kind in "biufc" else array
        return array, by_index
    return None


def _pairs(a, b, left, right, metadata=False, depth=0):
    """Yield (array, array, code, code) for all matching parts of two results.

    The code gets the shape for the index ``None``.
    """
    if depth > 8:
        return
    quantities = [hasattr(x, "magnitude") and hasattr(x, "units") for x in (a, b)]
    if all(quantities) and str(a.units) != str(b.units):
        if metadata:
            yield from _pairs(str(a.units), str(b.units), f"{left}.units",
                              f"{right}.units")
        a, b = a.to_base_units(), b.to_base_units()
        left, right = f"{left}.to_base_units()", f"{right}.to_base_units()"
    if any(quantities):
        if quantities[0]:
            a, left = a.magnitude, f"{left}.magnitude"
        if quantities[1]:
            b, right = b.magnitude, f"{right}.magnitude"
        yield from _pairs(a, b, left, right, metadata, depth + 1)
        return
    if metadata:
        for name in ("columns", "index", "name", "names", "attrs", "dtype"):
            if _package(a) in ("pandas", "xarray") and all(hasattr(x, name) for x in (a, b)):
                x, y, end = getattr(a, name), getattr(b, name), f".{name}"
                if hasattr(x, "tolist"):
                    x, y, end = x.tolist(), y.tolist(), f"{end}.tolist()"
                elif name == "dtype":
                    x, y = str(x), str(y)
                elif callable(x):
                    continue
                yield from _pairs(x, y, left + end, right + end, False, depth + 1)
        if isinstance(a, np.ndarray) and a.dtype != b.dtype:
            yield from _pairs(str(a.dtype), str(b.dtype), f"{left}.dtype", f"{right}.dtype")
    one, other = _leaf(a, left), _leaf(b, right)
    if one and other:
        def code(entry, path):
            return lambda index: f"np.shape({path})" if index is None else entry(index)
        yield one[0], other[0], code(one[1], left), code(other[1], right)
        return
    if hasattr(a, "__next__") and hasattr(b, "__next__") or (
            type(a).__name__ == type(b).__name__ == "deque"):
        a, b = (list(itertools.islice(x, 100_000)) for x in (a, b))
        yield from _pairs(a, b, f"list({left})", f"list({right})", metadata, depth + 1)
    elif isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        yield from _pairs(sorted(a), sorted(b), f"sorted({left})", f"sorted({right})",
                          metadata, depth + 1)
    elif hasattr(a, "keys") and hasattr(b, "keys"):
        x, y = list(a.keys()), list(b.keys())
        if x != y:
            yield from _pairs(x, y, f"list({left})", f"list({right})", False, depth + 1)
        for key in x:
            if key in b and isinstance(key, SCALARS):
                key_code = repr(key.item() if isinstance(key, np.generic) else key)
                yield from _pairs(a[key], b[key], f"{left}[{key_code}]",
                                  f"{right}[{key_code}]", metadata, depth + 1)
    elif isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
        if len(a) != len(b):
            yield (np.array(len(a)), np.array(len(b)), lambda _: f"len({left})",
                   lambda _: f"len({right})")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            yield from _pairs(x, y, f"{left}[{i}]", f"{right}[{i}]", metadata, depth + 1)
    elif type(a) is type(b) and not callable(a):
        for name in _members(a):
            if hasattr(b, name):
                yield from _pairs(getattr(a, name), getattr(b, name), f"{left}.{name}",
                                  f"{right}.{name}", metadata, depth + 1)


def _differing(a, b, rtol):
    """Index of the first differing entry, or None."""
    if a.dtype.kind in "biufc" and b.dtype.kind in "biufc":
        x, y = np.ma.filled(a, 0), np.ma.filled(b, 0)
        finite = np.abs(x[np.isfinite(x)])
        scale = float(finite.max()) if finite.size else 0.0
        unequal = ~np.isclose(x, y, rtol=rtol, atol=1e-9 * scale, equal_nan=True)
        unequal |= np.ma.getmaskarray(a) != np.ma.getmaskarray(b)
    else:
        def unlike(x, y):
            if isinstance(x, SCALARS) and isinstance(y, SCALARS):
                x, y = np.asarray(x), np.asarray(y)
                if x.dtype.kind in "biufc" and y.dtype.kind in "biufc":
                    return _differing(x, y, rtol) is not None
            missing = x != x, y != y  # noqa: PLR0124 - NaN and NaT
            return False if all(m is True for m in missing) else bool(x != y)
        if a.size > 100_000:
            return None
        unequal = np.array([unlike(x, y) for x, y in zip(a.ravel().tolist(),
                                                       b.ravel().tolist())], dtype=bool)
        unequal = unequal.reshape(a.shape)
    if not unequal.any():
        return None
    return tuple(int(i) for i in np.argwhere(unequal)[0])


def _difference(a, b, left, right, metadata=False):
    """Code for the first differing entry of both, and whether it is easy to see.

    Large differences come first: small ones may only be a by-product.
    """
    parts = list(_pairs(a, b, left, right, metadata))
    for rtol in (1e-3, 1e-6):
        for x, y, one, other in parts:
            if x.shape != y.shape:
                return one(None), other(None), True
            index = _differing(x, y, rtol)
            if index is not None:
                # arrays are printed with eight digits
                numbers = x.dtype.kind in "biufc" and y.dtype.kind in "biufc"
                visible = not numbers or f"{x[index]:.6g}" != f"{y[index]:.6g}"
                return one(index), other(index), visible
    return None


def _is_short(*values):
    """Whether ``print`` shows these values completely, and not as addresses."""
    texts = [str(v) for v in values]
    return len(set(texts)) == len(texts) and all(
        len(t) <= 300 and " at 0x" not in t and "..." not in t for t in texts)


@contextlib.contextmanager
def _quiet():
    """Run foreign code without output and without lasting effects."""
    python, numpy = random.getstate(), np.random.get_state(legacy=False)
    handlers = logging.root.handlers[:]
    try:
        with (warnings.catch_warnings(), np.errstate(all="ignore"),
              contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO())):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.root.handlers[:] = handlers
        random.setstate(python)
        np.random.set_state(numpy)


def _seeds_needed(action):
    """Run the action; returns its result and code that makes it repeatable."""
    random.seed(0)
    np.random.seed(0)
    python, numpy = random.getstate(), str(np.random.get_state()[1:])
    drawn = np.random.get_state()[1].copy()
    result = action()
    lines = []
    if random.getstate() != python:
        lines.append("random.seed(0)")
    now = np.random.get_state()
    if str(now[1:]) != numpy or (now[1] != drawn).any():
        lines.append("np.random.seed(0)")
    return result, lines


def make_snippet(function, args, kwargs, slot, reference, changed):
    """Runnable code that shows how one argument in another form changes the result.

    ``slot`` is the position or the keyword of that argument. If both forms are
    written with the same code, the function is one that modifies its input, and
    the snippet prints that input before and after the call. The function is
    called for this, to find the entry that differs. Returns ``""`` if a value
    cannot be written as short, exact code, or if the code shows no difference:
    ``function`` may be the name of a bound method, whose object is not known.
    """
    try:
        with _quiet():
            return _make_snippet(function, args, kwargs or {}, slot, reference, changed)
    except KeyboardInterrupt:
        raise
    except BaseException:  # a report must never fail because of an odd value
        return ""


def _arguments(writer, args, kwargs, slot):
    """Code for all arguments, and assignments for objects that are passed twice."""
    given = {**dict(enumerate(args)), **kwargs}
    names, assignments, arguments = {}, [], []
    if not isinstance(given[slot], SCALARS):
        names[id(given[slot])] = "value"
    identities = [id(v) for v in given.values() if not isinstance(v, SCALARS)]
    for key, value in given.items():
        if isinstance(key, str) and (not key.isidentifier() or keyword.iskeyword(key)):
            raise _CannotWrite
        code = "value" if key == slot else names.get(id(value))
        if code is None:
            code = writer.exact(value)
            if identities.count(id(value)) > 1:
                names[id(value)] = f"shared{len(assignments) + 1}"
                assignments.append(f"{names[id(value)]} = {code}")
                code = names[id(value)]
        arguments.append(code if isinstance(key, int) else f"{key}={code}")
    return ", ".join(arguments), assignments


def _make_snippet(function, args, kwargs, slot, reference, changed):
    module, path, target = _find(function)
    if hasattr(target, "cache_info") and hasattr(target, "__wrapped__"):
        path = [*path, "__wrapped__"]  # to a cache, 2.0 and 2 are the same call
    if slot not in (kwargs if isinstance(slot, str) else range(len(args))):
        return ""
    writer = _Writer(module.split(".")[0])
    arguments, body = _arguments(writer, args, kwargs, slot)
    before, after = writer.exact(reference), writer.exact(changed)

    alias = path[0]
    if alias in RESERVED or hasattr(builtins, alias) or re.fullmatch(r"shared\d+", alias):
        alias = "function"
    renamed = "" if alias == path[0] else f" as {alias}"
    own_import = f"from {module} import {path[0]}{renamed}"
    expression = f"{'.'.join([alias, *path[1:]])}({arguments})"
    exec(own_import, writer.namespace)  # noqa: S102

    if before == after:
        code = _show_mutation(writer, before, body, expression)
    else:
        code = _show_results(writer, before, after, body, expression)
    if not code:
        return ""
    imports = [part for line in writer.imports for part in line.split("; ")]
    imports.append(own_import)
    # "units = ..." has to stay below all imports
    imports.sort(key=lambda line: (line.startswith("units ="), line.startswith("from ")))
    blocks = ["\n".join(imports), *(HELPERS[name] for name in writer.helpers), code]
    text = "\n\n\n".join(blocks) + "\n"
    longest = max(map(len, text.splitlines()))
    if text.count("\n") > MAX_LINES or longest > 2 * MAX_WIDTH:
        return ""
    compile(text, "<snippet>", "exec")
    return text


def _seed_imports(writer, seeds):
    for line in seeds:
        writer.use("import numpy as np" if line.startswith("np.") else "import random")


def _show_mutation(writer, value, body, expression):
    space = writer.namespace
    exec("\n".join([*body, f"value = {value}"]), space)  # noqa: S102
    original = copy.deepcopy(space["value"])
    _, seeds = _seeds_needed(lambda: eval(expression, space))
    _seed_imports(writer, seeds)
    found = _difference(original, space["value"], "original", "value", metadata=True)
    if not found:
        return ""
    lines = [f"value = {value}"]
    if found[2] and _is_short(original, space["value"]):
        lines += ["print(value)", *body, *seeds, expression, "print(value)"]
    else:
        writer.use("import copy")
        if "np.shape" in found[0]:
            writer.use("import numpy as np")
        lines += ["original = copy.deepcopy(value)", *body, *seeds, expression,
                  f"print({found[0]})", f"print({found[1]})"]
    return "\n".join(map(_wrap, lines))


def _show_results(writer, before, after, body, expression):
    space = writer.namespace

    def define(seeds):
        lines = [*body, *seeds, f"return {expression}"]
        return "\n".join(["def call(value):", *(_wrap("    " + line) for line in lines)])

    exec(define(()), space)  # noqa: S102
    first, seeds = _seeds_needed(lambda: eval(f"call({before})", space))
    _seed_imports(writer, seeds)
    try:
        random.seed(0)
        np.random.seed(0)
        second = eval(f"call({after})", space)
    except Exception as error:
        start = f"print(call({before}))" if _is_short(first) else f"call({before})"
        shown = [_wrap(start) + "  # works",
                 _wrap(f"call({after})") + f"  # raises {type(error).__name__}"]
        return "\n\n\n".join([define(seeds), "\n".join(shown)])

    found = _difference(first, second, "first", "second")
    if not found:
        return ""
    # with other numbers in the input, other numbers in the result are expected
    same_input = not _difference(eval(before, space), eval(after, space), "", "")
    if _is_short(first, second) and (found[2] or not same_input):
        shown = [f"print(call({before}))", f"print(call({after}))"]
    elif same_input:
        if "np.shape" in found[0] + found[1]:
            writer.use("import numpy as np")
        shown = [f"first = call({before})", f"second = call({after})",
                 f"print({found[0]})", f"print({found[1]})"]
    else:
        return ""
    return "\n\n\n".join([define(seeds), "\n".join(map(_wrap, shown))])


# ----------------------------------------------------------------- reports

def render(findings, stats, meta, fmt="text"):
    """The whole report as one string.

    ``meta`` may lack any of its keys: functions, ignored, baseline, not_replayed,
    skipped, version, notes (a list of strings), root (SARIF paths start there).
    """
    writers = {"text": _text, "markdown": _markdown, "json": _json, "sarif": _sarif,
               "junit": _junit}
    if fmt not in writers:
        raise ValueError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    return writers[fmt](list(findings), Counter(stats or {}), dict(meta or {}))


def _number(value):
    if value is None:
        return 0
    return len(value) if hasattr(value, "__len__") else int(value)


def _comparisons(stats):
    return sum(n for name, n in stats.items() if name != "calls" and ":" not in name)


def _summary(findings, stats, meta):
    return (f"{len(findings)} findings, {_number(meta.get('ignored'))} ignored: "
            f"{_number(meta.get('functions'))} functions, {stats['calls']} calls, "
            f"{_comparisons(stats)} comparisons")


def _notes(stats, meta):
    """What the caller has to say, and everything that was not checked."""
    notes = [str(note) for note in meta.get("notes") or ()]
    if _number(meta.get("baseline")):
        notes.append(f"{_number(meta['baseline'])} findings already in the baseline")
    if _number(meta.get("not_replayed")):
        notes.append(f"{_number(meta['not_replayed'])} calls NOT replayed")
    skipped = meta.get("skipped")
    if isinstance(skipped, dict):
        notes += [f"{reason}: {_number(n)}" for reason, n in skipped.items() if _number(n)]
    elif isinstance(skipped, (list, tuple, set)):
        notes += [f"skipped: {item}" for item in skipped]
    elif skipped:
        notes.append(f"{skipped} skipped" if isinstance(skipped, int) else str(skipped))
    notes += [f"{name}: {n}" for name, n in sorted(stats.items()) if ":" in name and n]
    return notes


def _one_line(text):
    """Keep one finding on one line and control codes out of the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in str(text))


def _text(findings, stats, meta):
    lines = [_one_line(f"{f.function} [{f.check}] {f.argument}: {f.detail}")
             for f in findings]
    lines.append(_summary(findings, stats, meta))
    lines += map(_one_line, _notes(stats, meta))
    if any(getattr(f, "snippet", "") for f in findings):
        lines.append("Code to reproduce the findings is in the markdown and json reports.")
    return "\n".join(lines) + "\n"


def _escape(text):
    return re.sub(r"([\\`*_\[\]<>|~&])", r"\\\1", _one_line(text))


def _markdown(findings, stats, meta):
    lines = ["# samecall", "", _escape(_summary(findings, stats, meta)), ""]
    lines += [f"- {_escape(note)}" for note in _notes(stats, meta)]
    if findings:
        lines += ["", "| Function | Check | Argument | Difference |", "|---|---|---|---|"]
        lines += ["| " + " | ".join(map(_escape, (
            f.function, f.check, f.argument, f.detail))) + " |" for f in findings]
        lines += ["", QUESTION, "", "## Checks", ""]
        for check in dict.fromkeys(f.check for f in findings):
            lines.append(f"- **{_escape(check)}**: {_escape(describe(check))}")
    snippets = [f for f in findings if getattr(f, "snippet", "")]
    if snippets:
        lines += ["", "## Code"]
    for f in snippets:
        ticks = max(map(len, re.findall("`+", f.snippet)), default=0)
        fence = "`" * max(3, ticks + 1)
        title = ", ".join(map(_escape, (f.function, f.check, f.argument)))
        lines += ["", f"### {title}", "", fence + "python", f.snippet.rstrip("\n"), fence]
    return "\n".join(lines).rstrip("\n") + "\n"


def _json(findings, stats, meta):
    return json.dumps({
        "version": meta.get("version"),
        "functions": _number(meta.get("functions")),
        "ignored": _number(meta.get("ignored")),
        "baseline": _number(meta.get("baseline")),
        "not_replayed": _number(meta.get("not_replayed")),
        "skipped": meta.get("skipped") or 0,
        "notes": [str(note) for note in meta.get("notes") or ()],
        "stats": {str(name): int(n) for name, n in stats.items()},
        "findings": [{
            "function": f.function, "check": f.check, "argument": f.argument,
            "detail": f.detail, "key": f.key, "snippet": getattr(f, "snippet", ""),
        } for f in findings],
    }, indent=2, default=str) + "\n"


def _location(function, root):
    """SARIF location; with file and line if the source is below ``root``."""
    location = {"logicalLocations": [{"fullyQualifiedName": function, "kind": "function"}]}
    try:
        target = inspect.unwrap(_find(function)[2])
        path = os.path.relpath(inspect.getsourcefile(target), root)
        line = target.__code__.co_firstlineno
    except Exception:  # built in, or on another drive
        return location
    parts = path.split(os.sep)
    if ".." not in parts and "site-packages" not in parts:
        location["physicalLocation"] = {
            "artifactLocation": {"uri": urllib.parse.quote("/".join(parts)), "uriBaseId": "%SRCROOT%"},
            "region": {"startLine": line}}
    return location


def _sarif(findings, stats, meta):
    checks = list(dict.fromkeys([*DESCRIPTIONS, *(f.check for f in findings)]))
    driver = {
        "name": "samecall",
        "rules": [{
            "id": check, "name": check,
            "shortDescription": {"text": describe(check)},
            "defaultConfiguration": {"level": "warning"},
        } for check in checks],
    }
    if meta.get("version"):
        driver["version"] = str(meta["version"])
    results = [{
        "ruleId": f.check, "ruleIndex": checks.index(f.check), "level": "warning",
        "message": {"text": f"{f.function}, argument {f.argument}: {f.detail}"},
        "locations": [_location(f.function, meta.get("root") or os.curdir)],
        "partialFingerprints": {"samecall/v1": f"{f.key}:{f.argument}"},
        **({"properties": {"snippet": f.snippet}} if getattr(f, "snippet", "") else {}),
    } for f in findings]
    notifications = [{"level": "note", "message": {"text": note}}
                     for note in _notes(stats, meta)]
    return json.dumps({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": driver},
            "invocations": [{"executionSuccessful": True,
                             "toolExecutionNotifications": notifications}],
            "results": results,
        }],
    }, indent=2) + "\n"


def _xml(text):
    """XML 1.0 has no way to write most control characters, even escaped."""
    return re.sub("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]",
                  lambda m: repr(m[0])[1:-1], str(text))


def _junit(findings, stats, meta):
    # an empty suite is an error for some CI systems
    total = str(max(len(findings), 1))
    counts = {"tests": total, "failures": str(len(findings)), "errors": "0"}
    root = ET.Element("testsuites", counts)
    suite = ET.SubElement(root, "testsuite", {"name": "samecall", **counts, "skipped": "0"})
    for f in findings:
        case = ET.SubElement(suite, "testcase", classname=_xml(f.function),
                             name=_xml(f"{f.check} [{f.argument}]"))
        failure = ET.SubElement(case, "failure", type=_xml(f.check), message=_xml(f.detail))
        failure.text = _xml("\n\n".join(
            filter(None, [describe(f.check), getattr(f, "snippet", "")])))
    if not findings:
        ET.SubElement(suite, "testcase", classname="samecall", name="no findings")
    ET.SubElement(suite, "system-out").text = _xml(
        "\n".join([_summary(findings, stats, meta), *_notes(stats, meta)]))
    ET.indent(root)
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(
        root, encoding="unicode") + "\n"
