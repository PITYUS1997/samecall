"""Repeat one call in other forms and collect the differences."""
import contextlib
import copy
import ctypes
import functools
import inspect
import io
import logging
import numbers
import random
import sys
import threading
import time
import types
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from numpy.lib.array_utils import byte_bounds
except ImportError:  # NumPy 1
    from numpy import byte_bounds

from .compare import (
    ITERATORS,
    Leaves,
    buffers,
    deviations,
    difference,
    is_comparable,
    is_frame,
    is_series,
    leaves,
    modified,
    optional,
    snapshot,
    state,
)
from .forms import (
    CHECKS,
    DEFAULT_CHECKS,
    perturbed,
    spread,
    take,
    variants,
    vector_length,
    with_data,
)
from .report import make_snippet

# Arguments that exist to be written to.
OUTPUT_NAMES = {"out", "output"}
# The other form is a different type or different data: any error may be meant.
MAY_REFUSE = {"list", "series", "scalar", "elementwise", "order", "nan"}
# These change the numbers themselves, so any large difference counts.
OTHER_NUMBERS = {"integer", "float32", "nan"}
INTEGER_RESULT = " (integer result for integer input, may be intended)"
MAX_ELEMENTS = 8  # calls made by the elementwise check
MAX_EXPANDED = 1_000_000  # bytes of a view that repeats its memory
# A replay is stopped after this many seconds, or this many times the duration
# of the original call, whichever is longer.
MIN_SECONDS, MAX_SLOWDOWN = 3.0, 30


@dataclass(frozen=True)
class Finding:
    """One argument form that changed the answer of one function."""

    function: str
    check: str
    argument: str
    detail: str
    snippet: str = ""

    @property
    def key(self):
        return f"{self.function}:{self.check}"

    def __str__(self):
        return f"{self.function} [{self.check}] {self.argument}: {self.detail}"


@dataclass
class Trial:
    """One comparison: a reference call and one or more changed calls.

    ``arrange(expected, actuals)`` turns the results into two that must be
    equal. It returns None if the check does not apply to these results, or a
    text that describes a defect.
    """

    check: str
    label: str
    reference: tuple
    changed: list
    arrange: Callable = lambda expected, actuals: (expected, actuals[0])
    # (slot, reference value, changed value) if only one argument differs
    single: Any = None
    note: str = ""


def _guard(action, *args):
    """Return (result, None) or (None, error). Only Ctrl-C gets through."""
    try:
        return action(*args), None
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # also SystemExit
        return None, error


class _TooSlow(BaseException):
    """A replay takes far longer than the original call."""


class _Unreadable(Exception):
    """The call worked, but its result cannot be read."""


class _Runner:
    """Calls one function with copies of its inputs.

    A changed input can make a loop endless. From Python 3.12 on, loops written in
    Python are stopped: the interpreter reports every jump, without a second
    thread. Compiled code and older versions cannot be stopped this way.
    """

    def __init__(self, func):
        self.func = func
        self.limit = self.end = float("inf")
        self.tool = None
        self.thread = threading.get_ident()

    def __enter__(self):
        monitoring = getattr(sys, "monitoring", None)
        for tool in (4, 3) if monitoring else ():  # numbers without a fixed use
            if monitoring.get_tool(tool) is None:
                monitoring.use_tool_id(tool, "samecall")
                monitoring.register_callback(tool, monitoring.events.JUMP, self._jump)
                self.tool = tool
                break
        return self

    def __exit__(self, *_):
        if self.tool is not None:
            self._watch(False)
            sys.monitoring.register_callback(self.tool, sys.monitoring.events.JUMP, None)
            sys.monitoring.free_tool_id(self.tool)
            self.tool = None

    def _jump(self, *_):
        if time.monotonic() > self.end and threading.get_ident() == self.thread:
            raise _TooSlow

    def _watch(self, on):
        self.end = time.monotonic() + self.limit if on else float("inf")
        if self.tool is not None and self.limit < float("inf"):
            sys.monitoring.set_events(self.tool, sys.monitoring.events.JUMP if on else 0)

    def __call__(self, call):
        """The result as it was directly after the call."""
        func, args, kwargs = _copy_all(self.func, call)
        return self.quietly(lambda: self._read(func(*args, **kwargs)))

    @staticmethod
    def _read(result):
        try:
            return snapshot(result)
        except Exception as error:
            if isinstance(result, ITERATORS):  # an error of the function itself
                raise
            raise _Unreadable from error

    def quietly(self, action):
        """Call without output, warnings or lasting effects on global settings."""
        with (_global_state(), warnings.catch_warnings(), np.errstate(all="ignore"),
              contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO())):
            warnings.simplefilter("ignore")
            self._watch(True)
            try:
                return action()
            finally:
                self._watch(False)


@contextlib.contextmanager
def _global_state():
    """Seed the random generators; restore them and the root logger afterwards."""
    python, numpy = random.getstate(), np.random.get_state(legacy=False)
    handlers, level = logging.root.handlers[:], logging.root.level
    try:
        random.seed(0)
        with contextlib.suppress(Exception):  # not every bit generator has a seed
            np.random.seed(0)
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        logging.root.handlers[:] = handlers  # logging.info() may add one
        logging.root.setLevel(level)


def _memory(array):
    """(first address, number of bytes) between the outer entries of an array."""
    low, high = byte_bounds(array)
    return low, high - low


def _copy_view(array):
    """Copy a view with the memory between its entries, so with the same strides."""
    low, size = _memory(array)
    if size > 8 * array.nbytes + 1000:  # few entries of a large array
        axes = np.argsort([-abs(s) for s in array.strides], kind="stable")
        flips = tuple(slice(None, None, -1 if s < 0 else 1) for s in array.strides)
        ordered = array[flips].transpose(axes)
        return spread(ordered).transpose(np.argsort(axes))[flips]
    # Code that ignores the strides may read beyond either end: let it find the
    # same values each time, and NaN for floats.
    margin = (size // 64 + 1) * 64
    memory = np.full(size + 2 * margin, 255, np.uint8)
    memory[margin:margin + size] = np.frombuffer(
        (ctypes.c_char * size).from_address(low), np.uint8)
    start = margin + array.__array_interface__["data"][0] - low
    return np.ndarray(array.shape, array.dtype, memory, start, array.strides)


def _inside_its_memory(array):
    """False if a view (np.lib.stride_tricks) reaches beyond the array it views."""
    owner = array
    while getattr(owner, "base", None) is not None:
        owner = owner.base
        if type(owner) is np.ndarray and owner.flags.owndata:
            break
    if type(owner) is not np.ndarray or not array.size:
        return True
    low, high = byte_bounds(array)
    first, last = byte_bounds(owner)
    return first <= low and high <= last


def _copy_array(array):
    """Copy an array with its dtype, memory layout and read-only flag."""
    if not _inside_its_memory(array):  # reading it could kill Python
        raise ValueError("array points outside its memory")
    if type(array) is not np.ndarray or array.dtype.hasobject:
        new = copy.deepcopy(array)
    elif array.flags.forc or not array.size:
        new = array.copy(order="K")
    else:
        new = _copy_view(array)
    if not array.flags.writeable:
        new.flags.writeable = False
    return new


def _nested_arrays(value, seen):
    """Arrays inside a value, also in lists, tuples, dicts and containers."""
    if id(value) in seen:
        return
    if isinstance(value, (list, tuple, dict)):
        seen.add(id(value))
        for v in value.values() if isinstance(value, dict) else value:
            yield from _nested_arrays(v, seen)
    else:
        yield from buffers(value)


def _copy_with(memo, value):
    """deepcopy that keeps the memory layout and flags of arrays."""
    for array in _nested_arrays(value, set()):
        if id(array) not in memo:
            memo[id(array)] = _copy_array(array)
    return copy.deepcopy(value, memo)


def _copy_call(args, kwargs):
    """Copy all inputs. An array that is passed twice is still one array."""
    return _copy_with({}, (tuple(args), dict(kwargs)))


def _copy_function(func, memo):
    """The function with a copy of the object or arguments that it carries.

    Variables that a function closes over and globals cannot be copied.
    """
    if isinstance(func, functools.partial):
        args, kwargs = _copy_with(memo, (func.args, func.keywords))
        return functools.partial(_copy_function(func.func, memo), *args, **kwargs)
    if isinstance(func, (type, types.FunctionType, np.ufunc)):
        return func
    owner = getattr(func, "__self__", None)
    if isinstance(owner, (type, types.ModuleType)):
        return func
    if owner is not None:
        owner = _copy_with(memo, owner)
        if inspect.ismethod(func):
            return types.MethodType(func.__func__, owner)
        return getattr(owner, func.__name__)
    try:
        return copy.deepcopy(func, memo)
    except Exception:
        if hasattr(func, "__name__"):  # compiled functions, not objects
            return func
        raise


def _copy_all(func, call):
    memo = {}
    args, kwargs = _copy_with(memo, call)
    return _copy_function(func, memo), args, kwargs


def _named(func, args, kwargs):
    """Yield (position or keyword, name, value) for every argument."""
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except Exception:
        parameters = []
    for i, value in enumerate(args):
        name = str(i)
        for j, p in enumerate(parameters):
            if j == i or (j < i and p.kind is p.VAR_POSITIONAL):
                name = p.name
                break
        if isinstance(func, np.ufunc) and i >= func.nin:
            name = "out"
        yield i, name, value
    for name, value in kwargs.items():
        yield name, name, value


def _slots(func, args, kwargs):
    """List (positions or keywords, name, value) for every input.

    An object that is passed twice is one input. Arguments that the function
    is asked to write to are left out, also where they are inputs as well.
    """
    found, outputs = {}, []
    for slot, name, value in _named(func, args, kwargs):
        if name in OUTPUT_NAMES:
            outputs += _nested_arrays(value, set())
            continue
        single = value is None or isinstance(value, (numbers.Number, np.generic, str))
        key = (slot,) if single else id(value)
        slots, names, _ = found.get(key, ((), (), None))
        found[key] = (*slots, slot), (*names, name), value
    return [(slots, ", ".join(dict.fromkeys(names)), value)
            for slots, names, value in found.values()
            if not any(np.may_share_memory(a, b) for b in outputs
                       for a in _nested_arrays(value, set()))]


def _replace(call, new_values):
    """The call with some inputs replaced: {positions or keywords: value}."""
    args, kwargs = list(call[0]), dict(call[1])
    for slots, new in new_values.items():
        for slot in slots:
            if isinstance(slot, int):
                args[slot] = new
            else:
                kwargs[slot] = new
    return tuple(args), kwargs


def _message(error):
    text, _ = _guard(str, error)
    return text or ""


def _is_refusal(error):
    """A deliberate, explained rejection of the type is not a defect."""
    text = _message(error)
    if type(error).__name__ == "UFuncTypeError" or "read-only" in text:
        return False
    if "Cannot cast ufunc" in text:
        return False
    if isinstance(error, (TypeError, NotImplementedError)):
        return True
    return isinstance(error, ValueError) and any(
        word in text.lower() for word in ("dtype", "endian", "byte order", "same type"))


def _works_in_place(func, slots):
    """Whether the caller asked for, or was told of, changes to the input."""
    options = {name: value for _, name, value in slots}
    # the recorder calls methods through an object with this attribute
    owner = getattr(func, "__self__", getattr(func, "instance", None))
    if isinstance(getattr(owner, "copy", None), bool):  # as in scikit-learn
        options.setdefault("copy", owner.copy)
        if options["copy"] is None:
            options["copy"] = owner.copy
    if any(value is True for name, value in options.items()
           if name.startswith("overwrite") or name == "inplace"):
        return True
    if options.get("copy") is False:
        return True
    name = getattr(func, "__name__", "")
    return isinstance(name, str) and "inplace" in name.replace("_", "").lower()


def _only_result_is_integer(pair):
    """Whether the answers agree, apart from decimals lost in an integer result."""
    left, right = leaves(pair[0]), leaves(pair[1])
    if len(left) != len(right):
        return False
    kept, found = [], False
    for a, b in zip(left, right):
        if a.dtype.kind == "f" and b.dtype.kind in "iu" and a.shape == b.shape:
            finite = a[np.isfinite(a)]
            size = float(np.abs(finite).max()) if finite.size else 0.0
            with np.errstate(all="ignore"):
                gap = np.abs(a - b)
            if finite.size != a.size or gap.max(initial=0) > max(2.0, size / 4):
                return False
            b, found = a, True
        kept.append(b)
    return found and difference(Leaves(left), Leaves(kept)) is None


# --- trials that change one value -------------------------------------------

def _same_index(slots):
    """Series with different indexes are aligned, plain arrays cannot be."""
    indexes = [v.index for _, _, v in slots if is_series(v)]
    return all(index.equals(indexes[0]) for index in indexes)


def _labels_do_not_matter(slots):
    """Whether series can become arrays without losing information.

    Labels can hold data, such as times. They do not if they only count the
    rows, or if other pandas arguments have the same ones.
    """
    indexes = [v.index for slot, _, v in slots if is_series(v) or is_frame(v)
               for _ in slot]
    if all(_counts_rows(index) for index in indexes):
        return True
    return len(indexes) > 1 and all(index.equals(indexes[0]) for index in indexes)


def _counts_rows(index):
    return index.equals(optional("pandas", "RangeIndex")(len(index)))


def _layout_note(value):
    raw = getattr(value, "magnitude", value)
    if raw.flags.c_contiguous:
        return " (C order)"
    return " (Fortran order)" if raw.flags.f_contiguous else " (strided view)"


def _is_expanded(value):
    """Whether a copy would need far more memory than the view itself."""
    return any(a.nbytes > MAX_EXPANDED and a.nbytes > 2 * _memory(a)[1]
               for a in buffers(value))


def _value_trials(call, slots, checks, stats):
    if not _labels_do_not_matter(slots):
        checks = [c for c in checks if c != "series"]
    for slot, label, value in slots:
        if _is_expanded(value):
            stats["skipped: views much larger than their memory"] += 1
            continue
        for check in checks:
            forms, error = _guard(lambda c=check, v=value: list(variants(v, [c])))
            if error is not None:
                stats[f"{check}: form cannot be made"] += 1
                continue
            for _, reference, changed in forms:
                original = call
                if reference is not value:
                    original = _replace(call, {slot: reference})
                yield Trial(check, label, original, [_replace(call, {slot: changed})],
                            single=_single(slot, reference, changed),
                            note=_layout_note(changed) if check == "layout" else "")


def _single(slots, reference, changed):
    """What a snippet needs, or None if several arguments change together."""
    return (slots[0], reference, changed) if len(slots) == 1 else None


# --- trials that look at the whole call --------------------------------------

def _vectors(slots):
    """(length, slots) of the 1-D data if all of it has one length."""
    lengths = {slot: vector_length(value) for slot, _, value in slots}
    sizes = set(lengths.values()) - {0, 1}
    if None in sizes or len(sizes) != 1:
        return 0, []
    [n] = sizes
    return n, [s for s in slots if lengths[s[0]] == n]


def _joint(call, check, group, positions, arrange):
    """A trial that takes other positions of all vectors together."""
    changed = [_replace(call, {slot: take(value, p) for slot, _, value in group})
               for p in positions]
    single = None
    if len(group) == len(changed) == 1:
        slot, _, value = group[0]
        single = _single(slot, value, take(value, positions[0]))
    label = ", ".join(name for _, name, _ in group)
    return Trial(check, label, call, changed, arrange, single)


def _order_trials(call, slots):
    n, group = _vectors(slots)
    if not n:
        return
    order = np.random.default_rng(0).permutation(n)
    if (order == np.arange(n)).all():
        order = np.roll(order, 1)

    def arrange(expected, actuals):
        left, right = leaves(expected), leaves(actuals[0])
        if len(left) != len(right):
            return left, right
        pairs = [(a[order] if a.ndim else a, b) for a, b in zip(left, right)
                 if a.shape == () or a.shape[0] == n]
        return tuple(map(list, zip(*pairs))) if pairs else None
    yield _joint(call, "order", group, [order], arrange)


def _elementwise_trials(call, slots):
    n, group = _vectors(slots)
    if not n:
        return
    picks = np.unique(np.linspace(0, n - 1, min(n, MAX_ELEMENTS)).astype(int))

    def arrange(expected, actuals):
        whole, parts = leaves(expected), [leaves(a) for a in actuals]
        used = [i for i, a in enumerate(whole) if a.shape == (n,)]
        if not used or any(len(p) != len(whole) for p in parts):
            return None
        if any(p[i].size != 1 for p in parts for i in used):
            return None
        return ([whole[i][picks] for i in used],
                [np.ma.concatenate([p[i].reshape(-1) for p in parts]) for i in used])
    yield _joint(call, "elementwise", group, [np.array([i]) for i in picks], arrange)


def _nan_trials(call, slots):
    for slot, label, value in slots:
        shape = np.shape(getattr(value, "magnitude", value))
        size = int(np.prod(shape))
        if not shape or size < 2:
            continue
        middle = size // 2

        def poke(array, middle=middle):
            if array.dtype.kind not in "fc":
                raise TypeError("no NaN in this dtype")
            array = array.copy()
            array[np.unravel_index(middle, array.shape)] = np.nan
            return array

        changed, _ = _guard(with_data, value, poke)
        if changed is None:
            continue

        keep = np.arange(size) != middle

        def arrange(expected, actuals, shape=shape, keep=keep):
            left, right = leaves(expected), leaves(actuals[0])
            pairs = [(a.reshape(-1)[keep], b.reshape(-1)[keep])
                     for a, b in zip(left, right) if a.shape == b.shape == shape]
            return tuple(map(list, zip(*pairs))) if pairs else None
        yield Trial("nan", label, call, [_replace(call, {slot: changed})], arrange,
                    _single(slot, value, changed))


def _index_trials(call, slots):
    """Give all series other labels, or keep labels that are special already."""
    group = [s for s in slots if is_series(s[2])]
    if not group or not _same_index(slots):
        return
    n = len(group[0][2])
    labels = group[0][2].index
    default = _counts_rows(labels)
    new = {slot: value for slot, _, value in group}
    if default:
        labels = type(group[0][2])(np.arange(n) * 2 + n + 100).pipe(
            optional("pandas", "Index"))
        new = {slot: value.set_axis(labels) for slot, value in new.items()}

    def arrange(expected, actuals):
        actual = actuals[0]
        for part in actual if isinstance(actual, tuple) else [actual]:
            if (is_series(part) and len(part) == n
                    and not part.index.isin(labels).all()):
                return "the index of the input was lost"
        return expected, actual
    slot, _, value = group[0]
    yield Trial("index", ", ".join(name for _, name, _ in group), call,
                [_replace(call, new)], arrange,
                _single(slot, value, new[slot]) if default and len(group) == 1 else None)


CALL_TRIALS = {"order": _order_trials, "elementwise": _elementwise_trials,
               "nan": _nan_trials, "index": _index_trials}


def _trials(call, slots, checks, stats):
    yield from _value_trials(call, slots, checks, stats)
    for check, make in CALL_TRIALS.items():
        if check in checks:
            trials, _ = _guard(lambda make=make: list(make(call, slots)))
            yield from trials or ()


# --- judging a trial ---------------------------------------------------------

def _tolerances(check, rtol):
    if check == "float32":
        return {"rtol": max(rtol, 1e-4), "atol": 1e-5}
    return {"rtol": rtol, "shapes": check != "scalar"}


def _explains(noise, changes):
    """Whether noise alone can cause the changes, for each array of the result."""
    if noise is None or changes is None:
        return noise is None
    if len(noise) != len(changes):
        return False
    return all(change <= 1e-9 * size or change <= 100 * n or n >= 0.01 * size > 0
               for (change, _), (n, size) in zip(changes, noise))


def _is_roundoff(run, trial, expected, pair):
    """Whether moving the inputs by one rounding error does as much.

    Sums that cancel, such as the mean of centred data, have no correct
    digits, and some results are not defined by the input at all, such as the
    eigenvectors of equal eigenvalues. The noise is measured between two calls
    with inputs of the same form, so that a defect of a form is not noise.
    """
    single = trial.check == "float32"
    changes = deviations(*pair, shapes=trial.check != "scalar")
    slots = _slots(run.func, *trial.reference)
    scale = 0.0
    for _, _, value in slots:
        for a in state(value):
            if a.dtype.kind in "iufc" and a.size:
                sizes = np.abs(a[np.isfinite(a)].astype(complex))
                scale = max(scale, float(sizes.max(initial=0)))
    change = max((c for c, _ in changes), default=0.0) if changes else np.inf
    small = change <= (1e-3 if single else 1e-9) * scale
    if trial.check in OTHER_NUMBERS:
        if not small:
            return False
    else:  # terms of the size of the input, or of its square, that cancel
        nothing = 1e-14 * max(scale, scale**2)
        if changes and all(c <= nothing and (c == 0 or size <= nothing)
                           for c, size in changes):
            return True
    for integers in (False, True):
        results = []
        for seed in range(3):
            moved = {slot: perturbed(v, seed, integers) for slot, _, v in slots}
            other, error = _guard(run, _replace(trial.reference, moved))
            if error is not None:
                break
            results.append(other)
        if len(results) < 3:
            continue
        noises = [deviations(results[0], other) for other in results[1:]]
        largest = max(max((n for n, _ in noise), default=0.0) if noise is not None
                      else np.inf for noise in noises)
        if small and change <= 100 * largest * (2**29 if single else 1):
            return True
        if trial.check not in OTHER_NUMBERS and all(_explains(n, changes) for n in noises):
            return True
    return False


def _is_image_scale(pair):
    """Image libraries scale integers by the range of their dtype."""
    expected, actual = pair
    scaled = Leaves(a * float(np.iinfo(np.int64).max) if a.dtype.kind == "f" else a
                    for a in leaves(actual))
    return difference(expected, scaled) is None


def _judge(run, trial, expected, rtol, stats):
    """Describe what is wrong, or return None."""
    check = trial.check
    actuals = []
    for call in trial.changed:
        actual, error = _guard(run, call)
        if isinstance(error, _Unreadable):
            raise error
        if error is not None:
            stats[check] += 1
            if check in MAY_REFUSE or _is_refusal(error):
                stats[f"{check}: refused"] += 1
                return None
            if isinstance(error, _TooSlow):
                return f"did not finish within {run.limit:.0f} s"
            message = (_message(error).splitlines() or [""])[0][:120]
            return f"raised {type(error).__name__}: {message}"
        actuals.append(actual)
    pair = trial.arrange(expected, actuals)
    if pair is None:
        stats[f"{check}: not applicable"] += 1
        return None
    if isinstance(pair, str):
        stats[check] += 1
        return pair
    if not is_comparable(expected):
        stats[f"{check}: result without numbers"] += 1
        return None
    stats[check] += 1
    detail = difference(*pair, **_tolerances(check, rtol))
    if detail and _guard(_is_roundoff, run, trial, expected, pair)[0]:
        stats[f"{check}: only rounding errors"] += 1
        return None
    if detail and check == "integer" and _guard(_is_image_scale, pair)[0]:
        stats[f"{check}: scaled like an image"] += 1
        return None
    if detail and check == "integer" and _guard(_only_result_is_integer, pair)[0]:
        return detail.split(" (")[0] + INTEGER_RESULT
    return detail


def _snippet(name, call, single):
    if single is None:  # several arguments changed together
        return ""
    text, _ = _guard(make_snippet, name, *call, *single)
    return text if isinstance(text, str) else ""


def _mutations(run, name, call, slots, stats):
    (func, args, kwargs), error = _guard(_copy_all, run.func, call)
    if error or _guard(run.quietly, lambda: func(*args, **kwargs))[1]:
        return
    for slot, label, value in slots:
        after = args[slot[0]] if isinstance(slot[0], int) else kwargs[slot[0]]
        before, error = _guard(state, value)
        if error is None and not before:  # not data
            continue
        changed = None
        if error is None:
            now, error = _guard(state, after)
        if error is None:
            changed, error = _guard(modified, before, now)
        if error is not None:
            stats["mutation: input cannot be compared"] += 1
            continue
        stats["mutation"] += 1
        if changed:
            yield Finding(name, "mutation", label, "input was modified",
                          _snippet(name, call, _single(slot, value, value)))


def _name(func):
    module = getattr(func, "__module__", None) or type(func).__module__
    return f"{module}.{getattr(func, '__qualname__', type(func).__qualname__)}"


def check_call(func, args=(), kwargs=None, *, name=None, checks=DEFAULT_CHECKS,
               rtol=1e-6, stats=None):
    """Repeat one call with its inputs in other forms.

    Returns a list of :class:`Finding`, at most one per check and argument.
    ``stats``, if given, is a Counter that receives the number of comparisons
    made per check, and what was skipped.
    """
    unknown = set(checks) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks: {sorted(unknown)}")
    call = (tuple(args), dict(kwargs or {}))
    name = name or _guard(_name, func)[0] or "unknown"
    stats = Counter() if stats is None else stats
    with (warnings.catch_warnings(), np.errstate(all="ignore"), _Runner(func) as run):
        warnings.simplefilter("ignore")
        return _check(run, call, name, checks, rtol, stats)


def _check(run, call, name, checks, rtol, stats):
    _, error = _guard(_copy_all, run.func, call)
    if error is not None:
        stats["skipped: inputs cannot be copied"] += 1
        return []
    start = time.monotonic()
    first, error = _guard(run, call)
    if error is None:
        run.limit = max(MIN_SECONDS, MAX_SLOWDOWN * (time.monotonic() - start))
        baseline, error = _guard(run, call)
    if error is not None and not isinstance(error, _Unreadable):
        stats["skipped: call fails when repeated"] += 1
        return []
    if error is None:
        changed, error = _guard(difference, first, baseline, rtol)
    if error is not None:
        stats["skipped: result cannot be compared"] += 1
        return []
    if changed:
        stats["skipped: not repeatable"] += 1
        return []
    stats["calls"] += 1

    slots = _slots(run.func, *call)
    if _guard(_works_in_place, run.func, slots)[0]:
        checks = [c for c in checks if c not in ("mutation", "readonly")]
        stats["mutation: works in place on purpose"] += 1
    findings = []
    if "mutation" in checks:
        findings += _mutations(run, name, call, slots, stats)

    seen = set()
    for trial in _trials(call, slots, checks, stats):
        if (trial.check, trial.label) in seen:
            continue
        expected = baseline
        if trial.reference is not call:
            expected, error = _guard(run, trial.reference)
            if error is not None:  # rounding made the input invalid
                stats[f"{trial.check}: reference fails"] += 1
                continue
        detail, error = _guard(_judge, run, trial, expected, rtol, stats)
        if error is not None:
            stats[f"{trial.check}: result cannot be compared"] += 1
        elif detail:
            seen.add((trial.check, trial.label))
            findings.append(Finding(name, trial.check, trial.label, detail + trial.note,
                                    _snippet(name, trial.reference, trial.single)))
    return findings
