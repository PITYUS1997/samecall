"""Recognise containers, flatten results and compare them.

Optional packages are looked up in ``sys.modules``: a value can only come from
a package that has been imported already.
"""
import collections
import dataclasses
import datetime
import itertools
import numbers
import sys
import types

import numpy as np

MAX_DEPTH = 10  # nesting of results
MAX_DENSE = 10_000_000  # elements of a sparse matrix that may be written out
MAX_ITEMS = 10_000  # items taken from a generator, which may never end
NUMERIC = "biufc"
# These run code of the checked function while they are read.
ITERATORS = (types.GeneratorType, map, filter, zip, enumerate, reversed)


class Leaves(list):
    """A result that has been flattened already."""


def optional(module, name):
    """A class of an optional package, or () which matches nothing."""
    return getattr(sys.modules.get(module), name, ())


def is_series(x):
    return isinstance(x, optional("pandas", "Series"))


def is_frame(x):
    return isinstance(x, optional("pandas", "DataFrame"))


def is_index(x):
    return isinstance(x, optional("pandas", "Index"))


def is_dataarray(x):
    return isinstance(x, optional("xarray", "DataArray"))


def is_dataset(x):
    return isinstance(x, optional("xarray", "Dataset"))


def is_polars_series(x):
    return isinstance(x, optional("polars", "Series"))


def is_sparse(x):
    test = optional("scipy.sparse", "issparse")
    return bool(test) and test(x)


def is_quantity(x):
    """pint-like: a magnitude plus units.

    Columns and attributes of pandas and xarray objects can have these names.
    """
    if isinstance(x, (np.ndarray, type)) or is_frame(x) or is_series(x):
        return False
    if is_dataarray(x) or is_dataset(x):
        return False
    return hasattr(x, "magnitude") and hasattr(x, "units")


def _plain(values):
    """An array; numbers stored as objects become floats."""
    if not isinstance(values, np.ma.MaskedArray):
        values = np.asarray(values)
    if values.dtype.kind == "O":
        try:
            return values.astype(float)
        except Exception:
            return values
    return values


def _pandas_values(x):
    if getattr(x.dtype, "tz", None) is not None:  # compare instants
        x = x.dt.tz_convert(None) if is_series(x) else x.tz_convert(None)
    elif not isinstance(x.dtype, np.dtype) and getattr(x.dtype, "_is_numeric", False):
        return x.to_numpy(dtype=float, na_value=np.nan)
    return _plain(x)


def _sparse_leaves(x):
    if np.prod(x.shape, dtype=float) <= MAX_DENSE:
        return [np.asarray(x.toarray())]
    x = x.tocsr(copy=True)
    x.sum_duplicates()
    x.eliminate_zeros()
    return [x.data, x.indices, x.indptr]


def _slot_names(kind):
    names = vars(kind).get("__slots__", ())
    return (names,) if isinstance(names, str) else tuple(names)


def _moment(x):
    """A datetime, date or timedelta of the standard library for NumPy."""
    if isinstance(x, datetime.timedelta):
        return np.array(np.timedelta64(x))
    if isinstance(x, datetime.datetime) and x.utcoffset() is not None:
        x = x.astimezone(datetime.UTC).replace(tzinfo=None)
    return np.array(np.datetime64(x))


def _fields(x, nested):
    """Public attributes of a result object, or None if it has none.

    Attributes of unknown objects are followed one level only: some objects
    lead to a whole application.
    """
    if isinstance(x, (type, types.ModuleType, types.FunctionType, BaseException)):
        return None
    if dataclasses.is_dataclass(x):
        return [getattr(x, f.name, None) for f in dataclasses.fields(x)]
    values = {name: getattr(x, name, None) for kind in type(x).__mro__
              for name in _slot_names(kind)}
    values.update(getattr(x, "__dict__", None) or {})
    if nested or not values:
        return None
    return [v for k, v in values.items() if not str(k).startswith("_")]


def _rectangular(values):
    """Nested lists of plain numbers as one array, or None."""
    def plain(v, depth=0):
        if isinstance(v, list):
            return depth < MAX_DEPTH and all(plain(x, depth + 1) for x in v)
        return isinstance(v, (numbers.Number, np.generic))

    if not plain(values):
        return None
    try:
        return np.asarray(values)
    except (ValueError, OverflowError):  # ragged
        return None


def leaves(result, _open=(), _nested=False):
    """Flatten a result into a list of arrays.

    Things without numbers become arrays of dtype object, which are ignored.
    """
    if isinstance(result, Leaves):
        return list(result)
    if isinstance(result, (numbers.Number, np.generic, str)) and not (
            isinstance(result, np.void)):
        return [np.asarray(result) if isinstance(result, str) else _plain(result)]
    if id(result) in _open or len(_open) >= MAX_DEPTH:
        return []
    _open = (*_open, id(result))

    def flat(values, nested=_nested):
        return [leaf for v in values for leaf in leaves(v, _open, nested)]

    if isinstance(result, (np.ndarray, np.void)):
        if result.dtype.names:
            return flat(result[n] for n in result.dtype.names)
        array = _plain(result)
        if array.dtype.kind == "O" and any(
                isinstance(v, (np.ndarray, list, tuple)) for v in array.flat):
            return flat(array.flat)
        return [array]
    if is_quantity(result):
        if hasattr(result, "to_base_units"):
            result = result.to_base_units()
        return flat([result.magnitude])
    if isinstance(result, dict):
        keys = list(result)
        if keys and all(isinstance(k, (numbers.Number, np.generic)) for k in keys):
            return [_plain(keys), *flat(result.values())]
        return flat(result.values())
    if isinstance(result, tuple):
        return flat(result)
    if isinstance(result, (set, frozenset)):
        if all(isinstance(v, (numbers.Real, np.number)) for v in result):
            return [_plain(sorted(result))]
        return [np.array(None)]
    if isinstance(result, ITERATORS) or type(result).__module__ == "itertools":
        return leaves(list(itertools.islice(result, MAX_ITEMS)), _open, _nested)
    if isinstance(result, collections.deque):
        return leaves(list(result), _open, _nested)
    if isinstance(result, list):
        if all(isinstance(v, (numbers.Number, np.generic)) for v in result):
            return [_plain(result)]
        table = _rectangular(result)
        return flat(result) if table is None else [table]
    if is_frame(result):
        return [_pandas_values(result.iloc[:, i]) for i in range(result.shape[1])]
    if is_series(result) or is_index(result):
        return [_pandas_values(result)]
    if is_dataarray(result):
        return flat([result.data if is_quantity(result.data) else result.values])
    if is_dataset(result):
        return flat(result.data_vars.values())
    if is_polars_series(result):
        return [_plain(result.to_numpy())]
    if isinstance(result, optional("polars", "DataFrame")):
        return flat(result.get_columns())
    if is_sparse(result):
        return _sparse_leaves(result)
    if hasattr(result, "asm8"):  # pandas Timestamp and Timedelta
        return [np.asarray(result.asm8)]
    if isinstance(result, (datetime.date, datetime.timedelta)):
        return [_moment(result)]
    if isinstance(result, range) or hasattr(type(result), "__array__"):
        return [_plain(result)]
    values = _fields(result, _nested)
    if values is not None:
        return flat(values, True)
    return [np.array(None)]


def _copied(array):
    if array is np.ma.masked:
        return array
    try:
        return array.copy(order="K")
    except MemoryError:  # a small array can be broadcast to any size
        return array


def snapshot(result):
    """The numbers of a result as they are now.

    A function may return the same buffer again, or a generator that can be
    read only once.
    """
    if type(result) is np.ndarray and not result.dtype.hasobject:
        return _copied(result)
    if is_series(result) or is_frame(result):
        return result.copy(deep=True)
    if type(result) is tuple and any(is_series(v) for v in result):
        return tuple(map(snapshot, result))
    return Leaves(map(_copied, leaves(result)))


def is_comparable(result):
    """Whether a result has any numbers or times."""
    return any(a.dtype.kind in NUMERIC + "mM" for a in leaves(result))


def _aligned(expected, actual):
    """Leaves of both; [a, b] and (a, b) and array([a, b]) are the same."""
    left, right = leaves(expected), leaves(actual)
    if len(left) == len(right) and is_frame(expected) == is_frame(actual):
        return left, right
    axis = -1 if is_frame(expected) or is_frame(actual) else 0
    for many, one in ((left, right), (right, left)):
        if len(one) != 1 or not many or any(m.shape != many[0].shape for m in many):
            continue
        together = np.stack(many, axis)
        if together.shape == one[0].shape:
            many[:] = [together]
            break
    return left, right


def _pairs(expected, actual, shapes=True):
    """Yield comparable (a, b, where) with at least one dimension.

    ``where`` marks the entries that neither side masks. Raises ValueError if
    the structure differs.
    """
    left, right = _aligned(expected, actual)
    if len(left) != len(right):
        raise ValueError(f"{len(left)} results became {len(right)}")
    for a, b in zip(left, right):
        both_times = a.dtype.kind == b.dtype.kind and a.dtype.kind in "mM"
        if not both_times and (a.dtype.kind not in NUMERIC or b.dtype.kind not in NUMERIC):
            continue
        if a is np.ma.masked or b is np.ma.masked:
            continue
        if not shapes and a.size == b.size:
            a, b = a.reshape(-1), b.reshape(-1)
        if a.shape != b.shape:
            raise ValueError(f"shape {a.shape} became {b.shape}")
        where = ~(np.ma.getmaskarray(a) | np.ma.getmaskarray(b))
        yield (np.atleast_1d(np.ma.getdata(a)), np.atleast_1d(np.ma.getdata(b)),
               np.atleast_1d(where))


def difference(expected, actual, rtol=1e-6, atol=1e-9, shapes=True):
    """Describe the first numerical difference, or return None.

    ``atol`` is relative to the largest entry of the same array. With
    ``shapes=False``, a number and an array with one element are equal.
    """
    try:
        for a, b, where in _pairs(expected, actual, shapes):
            if a.dtype.kind in "mM":
                close = (a == b) | (np.isnat(a) & np.isnat(b))
            else:
                with np.errstate(all="ignore"):
                    finite = np.isfinite(a) & where
                    scale = float(np.abs(a[finite]).max()) if finite.any() else 0.0
                    if not np.isfinite(scale):
                        scale = 0.0
                    close = (a == b) | np.isclose(
                        a, b, rtol=rtol, atol=atol * scale, equal_nan=True)
            close |= ~where
            if not close.all():
                i = tuple(np.argwhere(~close)[0])
                if a.dtype.kind in "mM":
                    return f"{a[i]} became {b[i]}"
                text = f"{a[i]:.10g} became {b[i]:.10g}"
                if (a.dtype.kind == "f" and b.dtype.kind in "iu"
                        and b[i] == np.trunc(a[i])):
                    text += " (result truncated to integers)"
                return text
    except ValueError as error:
        return str(error)
    return None


def deviations(expected, actual, shapes=True):
    """(largest difference, largest entry) of each pair of numeric arrays.

    None if the structure differs. NaN on one side is an infinite difference.
    """
    found = []
    try:
        for a, b, where in _pairs(expected, actual, shapes):
            if a.dtype.kind in "mM":
                same = (a == b) | (np.isnat(a) & np.isnat(b)) | ~where
                found.append((0.0 if same.all() else np.inf, 0.0))
                continue
            with np.errstate(all="ignore"):
                gap = np.abs(np.subtract(a, b, dtype=np.result_type(a, b, float)))
                sizes = np.abs(a).astype(float)
            gap = gap[where & (a != b) & ~(np.isnan(a) & np.isnan(b))]
            sizes = sizes[where & np.isfinite(sizes)]
            largest = np.inf if np.isnan(gap).any() else float(gap.max(initial=0))
            found.append((largest, float(sizes.max(initial=0))))
    except ValueError:
        return None
    return found


def deviation(expected, actual, shapes=True):
    """The largest absolute difference; infinite if it has no size."""
    found = deviations(expected, actual, shapes)
    return np.inf if found is None else max((gap for gap, _ in found), default=0.0)


def buffers(value):
    """The NumPy arrays that hold the data of an input container."""
    if isinstance(value, np.ndarray):
        return [value]
    if is_quantity(value):
        return buffers(value.magnitude)
    if is_dataarray(value):
        return buffers(value.variable._data)
    if is_dataset(value):
        return [b for v in value.variables.values() for b in buffers(v._data)]
    return []


class Items(list):
    """The items of a plain list, which may grow or shrink."""


def _objects(*values):
    """A 1-D array of objects, whatever they are."""
    array = np.empty(len(values), object)
    for i, v in enumerate(values):  # NumPy must not look inside
        array[i] = v
    return array


def state(value):
    """Everything about an input that a function could modify, as a list.

    Empty for values that are not data. Lists and dicts are searched for data;
    that they grow or shrink is not reported: some exist to collect results.
    """
    if isinstance(value, np.ma.MaskedArray):  # hidden entries do not count
        mask = np.ma.getmaskarray(value)
        if value.dtype.names:
            return [np.asarray(value)]
        return [mask, np.where(mask, np.zeros((), value.dtype), np.ma.getdata(value))]
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, list) and value and all(
            isinstance(v, (numbers.Number, str, np.generic)) for v in value):
        return [_objects(Items(value))]
    if isinstance(value, (list, tuple, dict)):
        parts = value.values() if isinstance(value, dict) else value
        return [part for v in parts if v is not value for part in state(v)]
    if is_quantity(value):
        parts = state(value.magnitude)
        return parts and [*parts, np.array(str(value.units))]
    if is_series(value):
        return [np.asarray(value), np.asarray(value.index),
                _objects(value.name, list(value.index.names), dict(value.attrs))]
    if is_frame(value):
        columns = [np.asarray(value.iloc[:, i]) for i in range(value.shape[1])]
        names = list(value.index.names), list(value.columns.names), dict(value.attrs)
        return [np.asarray(value.columns), np.asarray(value.index), _objects(*names),
                *columns]
    if is_dataarray(value):
        coords = [np.asarray(c.values) for c in value.coords.values()]
        return [np.asarray(value.values), *coords,
                _objects(value.name, value.dims, dict(value.attrs))]
    if is_dataset(value):
        names = np.array([str(n) for n in value.variables])
        attrs = [dict(v.attrs) for v in value.variables.values()]
        return [names, *(np.asarray(v.values) for v in value.variables.values()),
                _objects(dict(value.attrs), *attrs)]
    if is_polars_series(value):
        return [np.asarray(value.to_numpy()), _objects(value.name)]
    if is_sparse(value):  # the order of the entries in memory does not count
        return _sparse_leaves(value)
    return []


def _equal(a, b):
    """Whether an object and its copy are equal; True if that is unclear."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Items) and len(a) != len(b):
        return True
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return not modified([a], [b])
    if type(a).__eq__ is object.__eq__:  # the copy is never equal
        return True
    try:
        return bool(a == b) or str(a) == str(b)  # NaN is not equal to itself
    except Exception:
        return True


def _same_entries(a, b):
    """np.array_equal with equal NaN; that of NumPy 1 copies both arrays."""
    if a.shape != b.shape:
        return False
    same = np.asarray(a == b)
    if not same.all() and a.dtype.kind in "fcmM" and b.dtype.kind in "fcmM":
        missing = np.isnat if a.dtype.kind in "mM" else np.isnan
        same = same | (missing(a) & missing(b))
    return bool(same.all())


def modified(before, after):
    """Whether two results of :func:`state` differ in dtype, shape or content."""
    if len(before) != len(after):
        return True
    for a, b in zip(before, after):
        if a.dtype != b.dtype or a.shape != b.shape:
            return True
        if a.dtype.hasobject:
            if not all(map(_equal, a.ravel().tolist(), b.ravel().tolist())):
                return True
        elif a.dtype.names:
            if any(modified([a[n]], [b[n]]) for n in a.dtype.names):
                return True
        elif not _same_entries(a, b):
            return True
    return False
