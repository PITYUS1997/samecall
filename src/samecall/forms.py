"""Build other forms of one value that hold the same numbers."""
import datetime

import numpy as np

from .compare import (
    is_dataarray,
    is_dataset,
    is_frame,
    is_index,
    is_polars_series,
    is_quantity,
    is_series,
    optional,
)

# Few correct functions fail these. Known exceptions, where ``integer`` changes the
# answer by design: numpy.histogram with bins="auto" (whole bins for integers) and
# functions that keep the dtype of the input, such as those of scipy.ndimage. The
# text of a finding says so if only the result was rounded to integers.
DEFAULT_CHECKS = ("integer", "list", "readonly", "timeunit", "mutation",
                  "layout", "series")
# These ask a question that only makes sense for some functions. ``byteorder``
# has few false alarms, but compiled code that ignores the byte order can crash
# the whole process: scipy.interpolate.bisplrep in SciPy 1.18.1 does.
CHECKS = (*DEFAULT_CHECKS, "byteorder", "float32", "scalar", "timezone",
          "index", "elementwise", "order", "nan")

MAX_INTEGER = 2**31
INTEGER_FILL = 999999  # numpy's fill value of masked integers


def _round_masked(value):
    """Rounded, with harmless numbers where the mask hides the original ones."""
    mask = np.ma.getmaskarray(value).copy()
    data = np.where(mask, 0.0, np.ma.getdata(value)).round()
    return (np.ma.MaskedArray(data, mask, fill_value=INTEGER_FILL),
            np.ma.MaskedArray(data.astype("int64"), mask, fill_value=INTEGER_FILL))


def integer_pair(value):
    """The value rounded, as float64 and as integers. None if not usable.

    A scalar is not rounded to 0, which would make a step or a tolerance vanish
    and a loop endless. It does not become 1 either: many functions take 1.0 as
    a fraction and 1 as a count.
    """
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (float, np.float64)):
        if not np.isfinite(value) or abs(value) >= MAX_INTEGER:
            return None
        whole = round(float(value))
        if abs(whole) == 1 or (whole == 0 and value != 0):
            return None
        return float(whole), whole
    if is_polars_series(value):
        if str(value.dtype) != "Float64" or value.null_count() or not len(value):
            return None
        if integer_pair(value.to_numpy()) is None:
            return None
        rounded = value.round(0)
        return rounded, rounded.cast(optional("polars", "Int64"))
    if isinstance(value, np.ndarray) or is_series(value):
        # float32 would change precision as well, which is another question
        if value.dtype != np.float64 or value.size == 0:
            return None
        masked = isinstance(value, np.ma.MaskedArray)
        visible = value.compressed() if masked else np.asarray(value)
        if not np.isfinite(visible).all() or not visible.size:
            return None
        if np.abs(visible).max() >= MAX_INTEGER:
            return None
        if visible.any() and not visible.round().any():  # only zeros would be left
            return None
        if masked:
            return _round_masked(value)
        rounded = value.round()
        return rounded, rounded.astype("int64")
    return None


def spread(array):
    """A copy with unused memory between the entries, so not contiguous.

    The gaps hold other numbers: code that ignores the strides must not get
    the right answer by luck.
    """
    big = np.empty((*array.shape[:-1], 2 * array.shape[-1]), array.dtype)
    big[..., ::2] = array
    if array.dtype.kind in "fc":
        big[..., 1::2] = np.nan
    elif array.dtype.kind in "iub":
        big[..., 1::2] = ~array
    else:
        big[..., 1::2] = np.zeros((), array.dtype)
    return big[..., ::2]


def _layouts(array):
    """The same array in the other memory layouts."""
    if array.ndim > 1 and not array.flags.f_contiguous:
        yield np.asfortranarray(array)
    if not array.flags.c_contiguous:
        yield np.ascontiguousarray(array)
    elif array.shape[-1] > 1:
        yield spread(array)


def _locked(array):
    new = array.copy(order="K")
    new.flags.writeable = False
    return new


def _single_pair(value):
    """The value with the precision of float32, stored as float64 and float32."""
    scalar = isinstance(value, float)
    if not (scalar or type(value) is np.ndarray or is_series(value)):
        return None
    array = np.asarray(value)
    if array.dtype != np.float64 or not array.size or not np.isfinite(array).all():
        return None
    if np.abs(array).max() > np.finfo(np.float32).max:
        return None
    if scalar:
        return float(np.float32(value)), np.float32(value)
    single = value.astype(np.float32)
    # tiny numbers would become zero
    if ((np.asarray(single) == 0) != (array == 0)).any():
        return None
    return single.astype(np.float64), single


def _other_timezone(value):
    """The same instants in UTC, or in another zone if they are in UTC."""
    times = value.index if is_series(value) or is_frame(value) else value
    zone = getattr(times, "tz", None)
    if zone is None or not isinstance(times, optional("pandas", "DatetimeIndex")):
        return None
    if str(zone).upper() in ("UTC", "UTC+00:00"):
        return value.tz_convert(datetime.timezone(datetime.timedelta(hours=5)))
    return value.tz_convert("UTC")


def _time_units(value):
    """Datetimes in other units, if these hold the same instants."""
    for unit in ("s", "us", "ns"):
        try:
            if isinstance(value, np.ndarray):
                changed = value.astype(f"M8[{unit}]")
                back = changed.astype(value.dtype)  # wraps around if out of range
                same = ((back == value) | np.isnat(value)).all()
            else:
                changed = (value.dt if is_series(value) else value).as_unit(unit)
                same = ((changed == value) | value.isna()).all()
        except (ValueError, OverflowError, AttributeError):  # such as year 3000 in ns
            continue
        if same and changed.dtype != value.dtype:
            yield changed


def _wrapped(value, inner, checks, make):
    """Variants of the data inside a container, put back into the container."""
    for name, reference, changed in variants(inner, checks):
        yield name, value if reference is inner else make(reference), make(changed)


def _dataset_variants(value, checks):
    arrays = dict(value.data_vars)
    for check in ("integer", "readonly"):
        reference, changed = {}, {}
        for name, array in arrays.items():
            for _, one, other in variants(array, {check} & set(checks)):
                reference[name], changed[name] = one, other
        if changed:
            same = all(reference[n] is one for n, one in arrays.items() if n in reference)
            yield (check, value if same else value.assign(reference),
                   value.assign(changed))


def variants(value, checks=DEFAULT_CHECKS):
    """Yield (check, reference, changed) with the same numbers in both.

    ``reference`` is ``value`` itself where no rounding is needed. The checks
    that look at a whole call are not here but in ``core.py``.
    """
    if is_quantity(value):
        # units turn lists into arrays anyway
        yield from _wrapped(value, value.magnitude, set(checks) - {"list"},
                            lambda m: type(value)(m, value.units))
        return
    if is_dataarray(value):
        yield from _wrapped(value, value.data, {"integer", "readonly"} & set(checks),
                            lambda data: value.copy(data=data))
        return
    if is_dataset(value):
        yield from _dataset_variants(value, checks)
        return
    if "integer" in checks:
        pair = integer_pair(value)
        if pair is not None:
            yield "integer", *pair
    if isinstance(value, np.ndarray) and value.ndim and "readonly" in checks:
        yield "readonly", value, _locked(value)
    if isinstance(value, np.ma.MaskedArray):  # the other forms lose the mask
        return
    # other dtypes and empty arrays do not survive a round trip via list
    if ("list" in checks and type(value) is np.ndarray and value.ndim and value.size
            and value.dtype in (np.float64, np.int64)):
        yield "list", value, value.tolist()
    # subclasses such as np.matrix have rules of their own
    if type(value) is np.ndarray and value.size and value.dtype.kind in "biufc":
        if "layout" in checks and value.ndim:
            for changed in _layouts(value):
                yield "layout", value, changed
        if "byteorder" in checks and value.dtype.itemsize > 1:
            yield "byteorder", value, value.astype(value.dtype.newbyteorder())
    # pandas skips missing values on purpose, NumPy does not
    if ("series" in checks and is_series(value) and isinstance(value.dtype, np.dtype)
            and value.dtype.kind in "biufc" and len(value) and not value.isna().any()):
        yield "series", value, value.to_numpy(copy=True)
    if "float32" in checks:
        pair = _single_pair(value)
        if pair is not None:
            yield "float32", *pair
    if "scalar" in checks:
        if isinstance(value, float):
            yield "scalar", value, np.array([value])
        elif type(value) is np.ndarray and value.shape == (1,) and value.dtype.kind == "f":
            yield "scalar", value, float(value[0])
    if "timeunit" in checks and np.size(value) and (
            type(value) is np.ndarray and value.dtype.kind == "M"
            or isinstance(value, optional("pandas", "DatetimeIndex"))
            or is_series(value) and str(value.dtype).startswith("datetime64")):
        for changed in _time_units(value):
            yield "timeunit", value, changed
    if "timezone" in checks:
        changed = _other_timezone(value)
        if changed is not None:
            yield "timezone", value, changed


def with_data(value, change):
    """A copy of an input container after ``change(array)``; None if unknown."""
    if isinstance(value, np.ndarray):
        return change(value)
    if is_quantity(value) and isinstance(value.magnitude, np.ndarray):
        return type(value)(change(value.magnitude), value.units)
    if is_series(value) and isinstance(value.dtype, np.dtype):
        return type(value)(change(value.to_numpy(copy=True)), index=value.index,
                           name=value.name)
    if is_dataarray(value):
        return value.copy(data=with_data(value.data, change))
    return None


def perturbed(value, seed, integers=False):
    """The value with every float moved by about one rounding error.

    Seed 0 moves nothing, but makes the same kind of copy. With ``integers``,
    these are moved as well, as floats.
    """
    def change(array):
        if array.dtype.kind not in ("fciu" if integers else "fc"):
            return array
        floats = array if array.dtype.kind in "fc" else array.astype(float)
        eps = np.finfo(floats.dtype).eps
        steps = [-eps, eps] if seed else [0.0]
        signs = np.random.default_rng(seed).choice(steps, array.shape)
        return (floats * (1 + signs.astype(floats.real.dtype))).astype(floats.dtype)
    new = with_data(value, change)
    return value if new is None else new


def vector_length(value):
    """Length of 1-D data, 0 for a value without a length, None if unclear."""
    if is_quantity(value):
        value = value.magnitude
    if isinstance(value, np.ndarray) or is_series(value) or is_index(value):
        return len(value) if value.ndim == 1 else None if value.ndim else 0
    if is_polars_series(value):
        return len(value)
    if is_dataarray(value) or is_dataset(value) or is_frame(value):
        return None
    if isinstance(value, (list, tuple)):
        plain = all(isinstance(v, (int, float, np.number)) for v in value)
        return len(value) if plain and isinstance(value, list) else None
    return 0


def take(value, positions):
    """Some entries of 1-D data, in the same container."""
    if is_quantity(value):
        return type(value)(value.magnitude[positions], value.units)
    if is_series(value):
        return value.iloc[positions]
    if isinstance(value, list):
        return [value[i] for i in positions]
    return value[positions]
