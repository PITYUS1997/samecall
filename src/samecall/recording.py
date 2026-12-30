"""Record the calls made to the public functions of some modules, and replay them.

Usable without pytest::

    recorder = Recorder(["mylib.calc"])
    recorder.install()
    ...                      # code that calls mylib.calc
    recorder.restore()
    result = merge([recorder.replay()])

Python functions are not replaced. The interpreter reports when their code starts
and ends (``sys.monitoring``, or a profile function in Python 3.11), so identity,
pickling, signatures, recursion and the origin of warnings stay as they are.
Compiled functions cannot be watched like that. They are recorded only on request,
with a stand-in in their place.
"""
import contextlib
import ctypes
import dis
import functools
import gc
import importlib
import inspect
import io
import logging
import pkgutil
import re
import sys
import threading
import time
import types
import unittest.mock
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from fnmatch import fnmatchcase

import numpy as np

from .compare import is_quantity
from .core import Finding, _copy_call, check_call
from .forms import DEFAULT_CHECKS
from .guard import no_side_effects

# Repeating these could read, write, send or show something. Whole first words only:
# "show" and "show_map", but not "showalter_index".
SIDE_EFFECTS = re.compile(
    "(test|get|read|write|save|load|fetch|download|upload|send|open|close|kill|plot|show|"
    "delete|remove|unlink)(_|[A-Z]|$)")
TEST_MODULES = ("test", "tests", "testing", "conftest")

MAX_BYTES = 10_000_000  # of one call
MAX_TOTAL_BYTES = 500_000_000  # of all recorded calls
MAX_NODES = 20_000  # objects inside one call

# C functions without a public type.
C_FUNCTION_TYPES = {"cython_function_or_method", "fused_cython_function", "fortran",
                    "_ArrayFunctionDispatcher"}

LAZY = "async and generator functions"
IO_NAME = "functions left out because of their name (see --samecall-select)"
EXCLUDED = "functions excluded by a pattern"
UNSUPPORTED = "callable objects of an unsupported kind"
COMPILED = "compiled functions and partial objects (see --samecall-compiled)"
SHARED = "compiled functions kept in a container of the library"
REPLACED = ("functions with calls that are not repeated, because something was replaced "
            "at that time (monkeypatch, mock or similar)")
REFUSED = ("functions that tried to write files, start programs or use the network "
           "when repeated")
TOO_LARGE = "functions with calls too large to copy"
NO_COPY = "functions with calls that cannot be copied"
MORE = "functions with more examples than --samecall-max-examples"
RAISED = "functions whose every call raised an error"
NOT_CALLED = "functions never called directly by the tests"


class _CannotCopy(Exception):
    pass


class _TooLarge(Exception):
    pass


class _OutOfTime(KeyboardInterrupt):
    """Passes, like Ctrl-C, through code that survives everything else."""


def weigh(value, limit=MAX_BYTES):
    """Bytes a deep copy would need. Broadcast arrays can be huge yet cost nothing."""
    total, stack, seen = 0, [value], set()
    while stack:
        x = stack.pop()
        if x is None or isinstance(x, (int, float, complex, np.generic, type,
                                       types.ModuleType, types.FunctionType)):
            continue
        if id(x) in seen:
            continue
        seen.add(id(x))
        kind = type(x)
        if kind.__module__.startswith("unittest.mock"):
            raise _CannotCopy("a mock")
        if isinstance(x, (str, bytes, bytearray)):
            total += len(x)
        elif isinstance(x, (list, tuple, set, frozenset, dict)):
            total += 32 * len(x)
            if len(x) <= MAX_NODES:
                stack.extend(x)
                if isinstance(x, dict):
                    stack.extend(x.values())
            elif not isinstance(next(iter(x)), (int, float)):
                raise _TooLarge
        elif is_quantity(x):
            stack.append(x.magnitude)
        elif isinstance(size := getattr(x, "nbytes", None), (int, np.integer)):
            total += int(size)
        elif hasattr(x, "memory_usage"):
            total += int(np.sum(x.memory_usage()))
        elif hasattr(kind, "__del__"):
            raise _CannotCopy("deleting the copy may close something")
        else:
            stack.extend(getattr(x, "__dict__", {}).values())
            for base in kind.__mro__:
                slots = vars(base).get("__slots__", ())
                for name in (slots,) if isinstance(slots, str) else slots:
                    if not name.startswith("__"):
                        stack.append(getattr(x, name, None))
        if total > limit or len(seen) > MAX_NODES:
            raise _TooLarge
    return total


def _describe(x):
    if isinstance(x, (str, bool)):
        return f"{type(x).__name__}/{x!r}"
    if isinstance(x, (list, tuple)):
        depth, inner = 1, x
        while isinstance(inner, (list, tuple)) and inner:
            inner, depth = inner[0], depth + 1
        return f"{type(x).__name__}/{type(inner).__name__}/{depth}"
    raw = x.magnitude if is_quantity(x) else x
    name = getattr(x, "__qualname__", "") if callable(x) else ""
    return (f"{type(x).__name__}/{getattr(raw, 'dtype', '')}/"
            f"{getattr(raw, 'ndim', '')}{name}")


def _shape_of_call(args, kwargs):
    """Calls with the same key are treated as the same example."""
    return repr(([_describe(a) for a in args],
                 [(k, _describe(v)) for k, v in sorted(kwargs.items())]))


def _is_lazy(func):
    """The result of these is not a value yet."""
    return any(test(func) for test in (
        inspect.isgeneratorfunction, inspect.iscoroutinefunction,
        inspect.isasyncgenfunction))


def _innermost(func):
    """The function below partial objects and decorators."""
    for _ in range(50):
        if isinstance(func, functools.partial):
            func = func.func
        elif isinstance(func, np.vectorize):
            func = func.pyfunc
        elif hasattr(func, "__wrapped__"):
            func = func.__wrapped__
        else:
            break
    return func


def _python_function(value):
    """The function whose code runs when ``value`` is called, if that is certain."""
    if isinstance(value, functools._lru_cache_wrapper):
        value = value.__wrapped__  # runs for new arguments only, which is enough
    elif type(value) is np.vectorize:
        value = np.vectorize.__call__
    return value if inspect.isfunction(value) else None


def _classify(value):
    """"function", "object" (needs a stand-in), "unsupported" or "" (not callable)."""
    if _python_function(value) is not None:
        return "function"
    if isinstance(value, type) or not callable(value):
        return ""
    if isinstance(value, types.BuiltinFunctionType):
        # methods of a hidden object, such as a random generator, have a state
        owner = getattr(value, "__self__", None)
        plain = owner is None or isinstance(owner, types.ModuleType)
        return "object" if plain else "unsupported"
    if (isinstance(value, (functools.partial, np.ufunc, functools._lru_cache_wrapper))
            or type(value).__name__ in C_FUNCTION_TYPES):
        return "object"
    return "unsupported"


def _belongs(value, root):
    """Whether an object that a module shows is its own, not an import from elsewhere."""
    if isinstance(value, np.ufunc):
        return root == "numpy" or getattr(np, value.__name__, None) is not value
    if isinstance(value, functools.partial):
        return True
    if isinstance(value, np.vectorize):
        value = value.pyfunc
    module = getattr(value, "__module__", None)
    if not isinstance(module, str):
        return _classify(value) == "object"
    return module.split(".")[0] == root


def _look_up(module, name):
    return getattr(importlib.import_module(module), name)


class _StandIn:
    """Looks like the object it replaces, but calls something else.

    Only for callables that are not Python functions, and only on request: a warning
    from a compiled function then seems to come from this file, and the original is
    another object than the stand-in.
    """

    __slots__ = ("_samecall_call", "_samecall_place", "_samecall_real")

    def __init__(self, real, call, place):
        object.__setattr__(self, "_samecall_real", real)
        object.__setattr__(self, "_samecall_call", call)
        object.__setattr__(self, "_samecall_place", place)

    def __call__(self, *args, **kwargs):
        __tracebackhide__ = True
        return self._samecall_call(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._samecall_real, name)

    def __setattr__(self, name, value):
        setattr(self._samecall_real, name, value)

    def __eq__(self, other):
        return self._samecall_real == getattr(other, "_samecall_real", other)

    def __hash__(self):
        return hash(self._samecall_real)

    def __repr__(self):
        return repr(self._samecall_real)

    def __reduce_ex__(self, protocol):
        return _look_up, self._samecall_place

    __class__ = property(lambda self: type(self._samecall_real))
    __doc__ = property(lambda self: self._samecall_real.__doc__)
    __module__ = property(lambda self: self._samecall_real.__module__)


class _Bound:
    """A method with its instance, which every call gets as a fresh copy."""

    def __init__(self, func, instance):
        self.func, self.instance = func, instance
        self.__module__, self.__qualname__ = func.__module__, func.__qualname__
        with contextlib.suppress(TypeError, ValueError):
            signature = inspect.signature(func)
            self.__signature__ = signature.replace(
                parameters=list(signature.parameters.values())[1:])

    def __call__(self, *args, **kwargs):
        (instance,), _ = _copy_call((self.instance,), {})
        return self.func(instance, *args, **kwargs)


@dataclass
class _Target:
    label: str
    examples: dict = field(default_factory=dict)


@dataclass
class _Source:
    """One covered function."""

    func: object  # what to call again
    code_of: object  # the Python function whose code runs then
    kind: str = "function"  # or "method", "classmethod"
    holder: type = None  # the class that defines the method
    name: str = ""
    labels: dict = field(default_factory=dict)  # class (or None) -> label

    def runs(self, values):
        """Functions from one decorator share their code, but not its variables."""
        if isinstance(self.func, np.vectorize):
            return values.get("self") is self.func
        cells = self.code_of.__closure__ or ()
        for name, cell in zip(self.code_of.__code__.co_freevars, cells):
            with contextlib.suppress(ValueError):  # an empty cell
                if values.get(name, self) is not cell.cell_contents:
                    return False
        return True

    def label_for(self, args):
        """The public name of this call, or None if it has none."""
        if None in self.labels:
            return self.labels[None]
        if not args:
            return None
        cls = args[0] if self.kind == "classmethod" else type(args[0])
        line = getattr(cls, "__mro__", ())
        if next((c for c in line if self.name in vars(c)), None) is not self.holder:
            return None
        return next((self.labels[c] for c in line if c in self.labels), None)


@dataclass
class _Example:
    order: tuple
    func: object
    args: tuple
    kwargs: dict
    seconds: float = 0.0


def _arguments(func, values):
    """Rebuild a call from the variables of its frame.

    Arguments that are the default are left out: a copy of a default such as
    ``MISSING = object()`` would no longer be recognised.
    """
    code = func.__code__
    names, count = code.co_varnames, code.co_argcount
    positional = names[:count]
    keyword_only = names[count:count + code.co_kwonlyargcount]
    rest = list(names[count + code.co_kwonlyargcount:])
    extra = values[rest.pop(0)] if code.co_flags & inspect.CO_VARARGS else ()
    more = values[rest.pop(0)] if code.co_flags & inspect.CO_VARKEYWORDS else {}
    defaults = func.__defaults__ or ()
    defaults = dict(zip(positional[count - len(defaults):], defaults))
    defaults.update(func.__kwdefaults__ or {})

    def given(name):
        return name not in defaults or values[name] is not defaults[name]
    needed = count if extra else max(
        (i + 1 for i in range(code.co_posonlyargcount) if given(positional[i])), default=0)
    args, kwargs = [], {}
    for i, name in enumerate(positional):
        if i < needed or len(args) == i and given(name):
            args.append(values[name])
        elif given(name):
            kwargs[name] = values[name]
    kwargs.update({name: values[name] for name in keyword_only if given(name)})
    return (*args, *extra), {**kwargs, **more}


class _Monitoring:
    """Report start and end of chosen functions, Python 3.12 and later."""

    def __init__(self, on_start, on_end):
        self.on_start, self.on_end = on_start, on_end
        self.codes = {}  # by id: equal code in two files is not the same code
        self.tool = None

    def start(self):
        monitoring = sys.monitoring
        for tool in (4, 3, 5):  # numbers without a fixed use
            if monitoring.get_tool(tool) is None:
                break
        else:
            raise RuntimeError("other tools use all of sys.monitoring")
        monitoring.use_tool_id(tool, "samecall")
        self.tool = tool
        events = monitoring.events
        for event, callback in ((events.PY_START, self._started),
                                (events.PY_RETURN, self._returned),
                                (events.PY_UNWIND, self._unwound)):
            monitoring.register_callback(tool, event, callback)
        monitoring.set_events(tool, events.PY_UNWIND)

    def add(self, code):
        events = sys.monitoring.events
        self.codes[id(code)] = code
        sys.monitoring.set_local_events(
            self.tool, code, events.PY_START | events.PY_RETURN)

    def resume(self):
        pass

    def stop(self):
        if self.tool is None:
            return
        monitoring = sys.monitoring
        for code in self.codes.values():
            monitoring.set_local_events(self.tool, code, 0)
        monitoring.set_events(self.tool, 0)
        for event in ("PY_START", "PY_RETURN", "PY_UNWIND"):
            monitoring.register_callback(self.tool, getattr(monitoring.events, event), None)
        monitoring.free_tool_id(self.tool)
        self.tool = None

    def _started(self, code, offset):
        self.on_start(code, sys._getframe(1))

    def _returned(self, code, offset, value):
        self.on_end(code, sys._getframe(1), False)

    def _unwound(self, code, offset, error):
        if id(code) in self.codes:
            self.on_end(code, sys._getframe(1), True)

    @staticmethod
    def variables(frame):
        found = frame.f_locals
        values = dict(found)
        if type(found) is dict:  # Python 3.12: a copy that would keep them alive
            found.clear()
        return values


class _Profiling:
    """The same for Python 3.11. Slower: Python reports every call."""

    def __init__(self, on_start, on_end):
        self.on_start, self.on_end = on_start, on_end
        self.codes = {}  # by id: equal code in two files is not the same code

    def start(self):
        if sys.getprofile() is not None:
            raise RuntimeError("another profiler is active")
        threading.setprofile(self._event)
        sys.setprofile(self._event)

    def add(self, code):
        self.codes[id(code)] = code

    def resume(self):
        """A test that used a profiler itself has removed this one."""
        if sys.getprofile() is None:
            sys.setprofile(self._event)

    def stop(self):
        if threading.getprofile() == self._event:
            threading.setprofile(None)
        if sys.getprofile() == self._event:
            sys.setprofile(None)

    def _event(self, frame, event, argument):
        code = frame.f_code
        if id(code) not in self.codes:
            return
        if event == "call":
            self.on_start(code, frame)
        elif event == "return":
            last = dis.opname[code.co_code[frame.f_lasti]]
            self.on_end(code, frame, not last.startswith(("RETURN", "INSTRUMENTED_RETURN")))

    @staticmethod
    def variables(frame):
        return dict(frame.f_locals)


class _Replacements:
    """Which patches of monkeypatch and mock are active right now."""

    def __init__(self):
        self.active = {}  # id -> the object that made the patch
        self.older = {}  # the same, for patches from before the recording
        self.lost = False  # one of the older ones is gone
        self.starts, self.ends = {}, {}  # id of the code -> (code, first parameter)

    def codes(self):
        """The code that applies and removes patches."""
        pairs = []
        for name in ("unittest.mock", "mock.mock"):  # and the backport
            module = sys.modules.get(name)
            if module is not None:
                pairs += [(module._patch.__enter__, module._patch.__exit__),
                          (module._patch_dict._patch_dict,
                           module._patch_dict._unpatch_dict)]
        module = sys.modules.get("_pytest.monkeypatch")
        if module is not None:
            cls = module.MonkeyPatch
            pairs += [(getattr(cls, name), cls.undo) for name in (
                "setattr", "delattr", "setitem", "delitem", "syspath_prepend", "chdir")]
        for start, end in pairs:
            for func, table in ((start, self.starts), (end, self.ends)):
                func = inspect.unwrap(func)
                code = func.__code__
                table[id(code)] = code, code.co_varnames[0]
        return [code for code, _ in [*self.starts.values(), *self.ends.values()]]

    def find_older(self):
        """Patches of plugins and conftest files, usually for the whole run.

        They are harmless as long as they are still active during the replay.
        """
        self.older.update((id(p), p) for p in unittest.mock._patch._active_patches)
        module = sys.modules.get("_pytest.monkeypatch")
        if module is not None:
            for x in gc.get_objects():
                if type(x) is module.MonkeyPatch and (
                        x._setattr or x._setitem or x._cwd or x._savesyspath is not None):
                    self.older[id(x)] = x

    def started(self, code, frame):
        patch = frame.f_locals.get(self.starts[id(code)][1])
        self.active[id(patch)] = patch

    def ended(self, code, frame, raised):
        # a patch that failed to start is not active
        key = id(code)
        if key in self.ends or raised and key in self.starts:
            _, name = self.ends.get(key) or self.starts[key]
            patch = frame.f_locals.get(name)
            if key in self.starts and hasattr(patch, "undo"):
                return  # an earlier change by the same monkeypatch may be active
            self.active.pop(id(patch), None)
            if self.older.pop(id(patch), None) is not None:
                self.lost = True


class _Deadline:
    """Raise _OutOfTime in this thread when the time is over.

    Python code is stopped at once, one long call into C only when it returns.
    """

    def __init__(self, stop):
        self.stop = stop
        self.thread = threading.get_ident()
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.struck = False

    def _raise(self, error):
        with contextlib.suppress(AttributeError):  # CPython only
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(self.thread), ctypes.py_object(error))

    def _watch(self):
        wait = max(0.0, self.stop - time.monotonic())
        # again and again: the checked code may have swallowed the first one
        while not self.done.wait(min(wait, threading.TIMEOUT_MAX)):
            with self.lock:
                if not self.done.is_set() and self._inside():
                    self.struck = True
                    self._raise(_OutOfTime)
            wait = 0.1

    def _inside(self):
        """Whether the thread is still in a check, not already on its way out."""
        frame = sys._current_frames().get(self.thread)
        while frame is not None and frame.f_code is not Recorder._check.__code__:
            frame = frame.f_back
        return frame is not None

    def __enter__(self):
        threading.Thread(target=self._watch, daemon=True).start()

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self.lock:
            self.done.set()
        if self.struck:
            # One may not have arrived yet. Only one can be on its way, so another
            # one takes its place and is caught here. Withdrawing it instead makes
            # Python 3.11 hang as soon as a profiler is used.
            with contextlib.suppress(_OutOfTime):
                self._raise(_OutOfTime)
                for _ in range(1000):
                    pass


class Recorder:
    """Records calls between :meth:`install` and :meth:`restore`.

    ``select`` and ``exclude`` are fnmatch patterns for ``name``, ``Class.name`` or
    the full name. ``select`` replaces the default choice; ``+pattern`` adds to it.
    """

    def __init__(self, modules, *, recursive=False, select=(), exclude=(),
                 max_examples=6, compiled=False):
        self.modules = list(dict.fromkeys(modules))
        self.recursive = recursive
        self.only = [p for p in select if not p.startswith("+")]
        self.also = [p[1:] for p in select if p.startswith("+")]
        self.exclude = list(exclude)
        self.max_examples = max_examples
        self.compiled = compiled
        self.known = {}  # first public name -> all public names of that function
        self.targets = {}  # label -> _Target, with at least one call
        self.skipped = {}  # reason -> labels
        self.raised = set()
        self.notes = []
        self.active = False
        # set by the user of this class
        self.position = 0  # which test is running
        self.replaced = False  # this test replaces something in a way not seen here
        self._used = set()  # patterns that matched
        self._counter = 0
        self._bytes = 0
        self._local = threading.local()
        self._lock = threading.Lock()
        self._sources = {}  # id of the code -> its _Source objects
        self._by_id = {}  # id of a function -> _Source
        self._watch = None
        self._patches = _Replacements()
        self._globals = {}  # id of a module dict -> (dict, its callables and modules)
        self._new = {}  # id of a compiled function -> stand-in
        self._old = {}  # id of a stand-in -> function
        self._keep = []  # ids stay valid only while the objects live
        self._undo = []
        self._inner = {}  # package -> ids of what its containers hold

    # --- what to record

    def _skip(self, reason, label):
        self.skipped.setdefault(reason, set()).add(label)

    def _import(self):
        """Yield all covered modules. Only the named ones must exist."""
        for name in self.modules:
            module = importlib.import_module(name)
            yield module
            if self.recursive:
                yield from self._submodules(module)

    def _submodules(self, package):
        path = getattr(package, "__path__", None)
        if path is None:
            return
        for info in pkgutil.iter_modules(path, package.__name__ + "."):
            last = info.name.rpartition(".")[2]
            if (last.startswith(("_", "test_")) or last.endswith(("_test", "_tests"))
                    or last in TEST_MODULES):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    module = importlib.import_module(info.name)
            except KeyboardInterrupt:
                raise
            except BaseException as error:  # some modules call sys.exit
                text = (str(error).splitlines() or [""])[0]
                self.notes.append(f"could not import {info.name}: "
                                  f"{type(error).__name__}: {text}")
                continue
            yield module
            yield from self._submodules(module)

    def _wanted(self, label, name):
        """Apply the name rules to one public function."""
        short = label.split(".")
        names = (name, ".".join(short[-2:]), label)

        def matches(patterns):
            hits = {p for p in patterns for n in names if fnmatchcase(n, p)}
            self._used |= hits
            return bool(hits)
        if matches(self.exclude):
            self._skip(EXCLUDED, label)
            return False
        if matches(self.also):
            return True
        if self.only:
            return matches(self.only)
        if SIDE_EFFECTS.match(name):
            self._skip(IO_NAME, label)
            return False
        return True

    def _add(self, label, name, value, kind="function", holder=None, owner=None):
        """Cover one function. Methods of a private class get a name per ``owner``."""
        source = self._by_id.get(id(value))
        if source is not None:
            if source.holder is holder is not None and self._wanted(label, name):
                source.labels.setdefault(owner, label)
                self.known[next(iter(source.labels.values()))].append(label)
            return
        if id(value) in self._new or not self._wanted(label, name):
            return
        style = _classify(value)
        if _is_lazy(value) or _is_lazy(_innermost(value)):
            self._skip(LAZY, label)
        elif style == "function":
            code_of = _python_function(value)
            func = value if type(value) is np.vectorize else code_of
            source = _Source(func, code_of, kind, holder, name, {owner: label})
            self._sources.setdefault(id(code_of.__code__), []).append(source)
            self._by_id[id(value)] = source
            self._keep.append(value)
            self.known[label] = [label]
            for part in (code_of, _innermost(value)):
                space = getattr(part, "__globals__", None)
                if space is not None and id(space) not in self._globals:
                    self._globals[id(space)] = (space, {
                        k: v for k, v in space.items()
                        if callable(v) or isinstance(v, types.ModuleType)})
        elif style == "object" and kind == "function" and holder is None:
            if self.compiled:
                self._add_stand_in(label, value)
            else:
                self._skip(COMPILED, label)
        else:
            self._skip(UNSUPPORTED, label)

    def _add_stand_in(self, label, value):
        root = label.split(".")[0]
        if id(value) in self._contained(root):
            self._skip(SHARED, label)  # it would no longer be the same object
            return
        target = _Source(value, None, labels={None: label})
        module, _, name = label.rpartition(".")

        def call(*args, **kwargs):
            __tracebackhide__ = True
            if not self.active or getattr(self._local, "inside", None):
                return value(*args, **kwargs)
            self._local.inside = "stand-in"
            try:
                captured = self._capture(target, args, kwargs)
                start = time.perf_counter()
                try:
                    result = value(*args, **kwargs)
                except BaseException:
                    self.raised.add(label)
                    raise
                self._store(captured, time.perf_counter() - start)
                return result
            finally:
                self._local.inside = None
        self.known[label] = [label]
        self._new[id(value)] = stand_in = _StandIn(value, call, (module, name))
        self._old[id(stand_in)] = value
        self._keep += [value, stand_in]

    def _contained(self, root):
        """The ids of everything in the containers and classes of a package."""
        if root in self._inner:
            return self._inner[root]
        found = self._inner[root] = set()
        for name, module in list(sys.modules.items()):
            if name.split(".")[0] != root or not isinstance(module, types.ModuleType):
                continue
            stack = [(v, 0) for v in vars(module).values()]
            while stack:
                x, depth = stack.pop()
                if isinstance(x, dict):
                    items = list(x.values())
                elif isinstance(x, (list, tuple, set, frozenset)):
                    items = list(x)
                elif isinstance(x, type) and str(x.__module__).split(".")[0] == root:
                    items = [getattr(v, "__func__", v) for v in vars(x).values()]
                else:
                    continue
                if len(items) <= 10_000:
                    found.update(map(id, items))
                    if depth < 2:
                        stack += [(v, depth + 1) for v in items]
        return found

    def _discover(self):
        classes = {}
        for module in self._import():
            root = module.__name__.split(".")[0]
            for name, value in list(vars(module).items()):
                if name.startswith("_") or isinstance(value, types.ModuleType):
                    continue
                label = f"{module.__name__}.{name}"
                if isinstance(value, type):
                    home = str(value.__module__)
                    if (f"{home}.".startswith(module.__name__ + ".")
                            or home.split(".")[0] == root
                            and name in getattr(module, "__all__", ())):
                        classes.setdefault(value, label)
                elif _classify(value) and _belongs(value, root):
                    self._add(label, name, value)
        for cls, label in classes.items():
            self._add_methods(cls, label, set(classes) - {cls})
        for option, patterns in (("select", self.only), ("select", self.also),
                                 ("exclude", self.exclude)):
            self.notes += [f"samecall_{option}: {p} matches no function"
                           for p in patterns if p not in self._used]

    def _add_methods(self, cls, label, other_public):
        root = cls.__module__.split(".")[0]
        seen = set()
        for base in cls.__mro__:
            if str(base.__module__).split(".")[0] != root:
                continue
            for name, value in list(vars(base).items()):
                if name.startswith("_") or name in seen:
                    continue
                seen.add(name)
                if base in other_public:  # covered under its own name
                    continue
                full = f"{label}.{name}"
                if isinstance(value, staticmethod):
                    if _belongs(value.__func__, root):
                        self._add(full, name, value.__func__, holder=base)
                elif isinstance(value, classmethod):
                    self._add(full, name, value.__func__, "classmethod", base, cls)
                elif isinstance(value, (functools.partialmethod,
                                        functools.singledispatchmethod)):
                    self._skip(UNSUPPORTED, full)
                elif _classify(value) and _belongs(value, root):
                    self._add(full, name, value, "method", base, cls)

    # --- watching

    def _set(self, holder, name, old, new):
        if isinstance(holder, dict):
            holder[name] = new
        else:
            setattr(holder, name, new)
        self._undo.append((holder, name, old, new))

    def _swap(self, value, depth=0):
        """The value with stand-ins in it, also inside tuples and partial objects.

        Lists and dicts are left alone: a copy would cut the link to their owner.
        """
        new = self._new.get(id(value))
        if new is None and depth < 4 and type(value) is tuple:
            items = [self._swap(x, depth + 1) for x in value]
            if any(a is not b for a, b in zip(value, items)):
                new = tuple(items)
        elif new is None and type(value) is functools.partial:
            func = self._swap(value.func, depth + 1)
            if func is not value.func:
                new = functools.partial(func, *value.args, **value.keywords)
        if new is None:
            return value
        if id(value) not in self._new:  # shared objects must stay shared
            self._new[id(value)] = new
            self._keep.append(value)
        return new

    def install(self, places=(), containers=()):
        """Start to record.

        ``places`` and ``containers`` matter only for compiled functions: modules that
        may have imported them, and dicts such as the parameters of a test.
        """
        try:
            self._discover()
            if self._new:
                roots = {name.split(".")[0] for name in self.modules}
                own = [m for n, m in list(sys.modules.items())
                       if n.split(".")[0] in roots and isinstance(m, types.ModuleType)]
                for module in {id(m): m for m in [*own, *places]}.values():
                    for name, value in list(vars(module).items()):
                        new = self._new.get(id(value))
                        if new is not None:
                            self._set(module, name, value, new)
                for holder in {id(c): c for c in containers}.values():
                    for name, value in list(holder.items()):
                        new = self._swap(value)
                        if new is not value:
                            self._set(holder, name, value, new)
            for space, before in self._globals.values():
                for name in before:  # a stand-in is no change
                    before[name] = space.get(name)
            self._start_watching()
        except BaseException:
            self.restore()
            raise
        self.active = True

    def _start_watching(self):
        kind = _Monitoring if hasattr(sys, "monitoring") else _Profiling
        watch = kind(self._on_start, self._on_end)
        watch.start()
        self._watch = watch
        for code in self._patches.codes():
            watch.add(code)
        for (source, *_) in self._sources.values():
            watch.add(source.code_of.__code__)
        self._patches.find_older()

    def next_test(self, position, replaced=False):
        """Tell which test the following calls belong to."""
        self.position, self.replaced = position, replaced
        if self._watch is not None:
            self._watch.resume()
            if "mock.mock" in sys.modules:  # may be imported at any time
                for code in self._patches.codes():
                    if id(code) not in self._watch.codes:
                        self._watch.add(code)

    def restore(self):
        """Stop recording and put the original objects back. Safe to call twice."""
        self.active = False
        if self._watch is not None:
            self._watch.stop()
            self._watch = None
        while self._undo:
            holder, name, old, new = self._undo.pop()
            with contextlib.suppress(Exception):
                if isinstance(holder, dict):
                    if holder.get(name) is new:
                        holder[name] = old
                # something else is there now if a test replaced it on purpose
                elif vars(holder).get(name) is new:
                    setattr(holder, name, old)
        # modules that were imported in the meantime
        for module in list(sys.modules.values()) if self._old else ():
            if isinstance(module, types.ModuleType):
                for name, value in list(vars(module).items()):
                    if id(value) in self._old:
                        setattr(module, name, self._old[id(value)])

    # --- recording

    def _on_start(self, code, frame):
        if id(code) in self._patches.starts:
            self._patches.started(code, frame)
        local = self._local
        sources = self._sources.get(id(code))
        if sources is None or not self.active or getattr(local, "inside", None):
            return
        local.inside, local.captured, local.label = "capture", None, None
        try:
            values = self._watch.variables(frame)
            source = next((s for s in sources if s.runs(values)), None)
            if source is not None:
                args, kwargs = _arguments(source.code_of, values)
                if isinstance(source.func, np.vectorize):
                    args = args[1:]
                local.label = source.label_for(args)
                if local.label is not None:
                    local.captured = self._capture(source, args, kwargs)
        except Exception:  # must never break a test
            if local.label is not None:
                self._skip(NO_COPY, local.label)
        finally:
            # calls inside a covered function are not recorded on their own
            local.inside = id(frame) if local.label is not None else None
            local.start = time.perf_counter()

    def _on_end(self, code, frame, raised):
        local = self._local
        if getattr(local, "inside", None) == id(frame):
            if raised:
                self.raised.add(local.label)
            else:
                self._store(local.captured, time.perf_counter() - local.start)
            local.inside = local.captured = None
        if id(code) in self._patches.ends or raised:
            self._patches.ended(code, frame, raised)

    def _store(self, captured, seconds):
        if captured is None:
            return
        target, key, example, size = captured
        example.seconds = seconds
        with self._lock:
            if key not in target.examples:
                target.examples[key] = example
                self._bytes += size

    def _something_replaced(self):
        if self.replaced or self._patches.active:
            return True
        return any(space.get(name) is not value
                   for space, before in self._globals.values()
                   for name, value in before.items())

    def _capture(self, source, args, kwargs):
        """Copy the input before the call. Must never break a test."""
        label = source.label_for(args)
        target = self.targets.get(label) or _Target(label)
        try:
            bound = ()
            if source.kind != "function":
                bound, args = args[:1], args[1:]
            owner = [getattr(b if isinstance(b, type) else type(b), "__qualname__", "")
                     for b in bound]
            key = f"{owner}{_shape_of_call(args, kwargs)}"
            if key in target.examples:
                return None
            if self._something_replaced():
                self._skip(REPLACED, label)
                return None
            if len(target.examples) >= self.max_examples:
                self._skip(MORE, label)
                return None
            size = weigh((bound, args, kwargs))
            if self._bytes + size > MAX_TOTAL_BYTES:
                raise _TooLarge
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bound, _ = _copy_call(bound, {})
                args, kwargs = _copy_call(args, kwargs)
            func = source.func
            if source.kind == "method":
                func = _Bound(func, *bound)
            elif source.kind == "classmethod":
                func = functools.partial(func, *bound)
            self._counter += 1
            self.targets[label] = target
            return target, key, _Example(
                (self.position, self._counter), func, args, kwargs), size
        except _TooLarge:
            self._skip(TOO_LARGE, label)
        except Exception:
            self._skip(NO_COPY, label)
        return None

    # --- replaying

    def replay(self, checks=DEFAULT_CHECKS, seconds=60.0, run=True):
        """Check the recorded calls; the result is plain data for :func:`merge`.

        With ``run=False`` everything is reported as not replayed.
        """
        self.restore()
        if self._patches.lost:
            for label in self.targets:
                self._skip(REPLACED, label)
            self.targets = {}
        calls = []
        for target in self.targets.values():
            # one call of every function first, in case the time runs out
            calls += [(rank, target, key, example) for rank, (key, example)
                      in enumerate(target.examples.items())]
        calls.sort(key=lambda call: call[0])
        stop = time.monotonic() + seconds
        interrupted = struck = False
        records = []
        logging_level = logging.root.manager.disable
        sink = io.StringIO()
        write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            logging.disable(logging.CRITICAL)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                for _, target, key, example in calls:
                    record = {"function": target.label, "key": key,
                              "order": list(example.order), "replayed": False,
                              "refused": False, "findings": [], "stats": {}}
                    records.append(record)
                    # every call is repeated at least three times
                    left = stop - time.monotonic()
                    if not run or interrupted or struck or left <= 3 * example.seconds:
                        continue
                    deadline = _Deadline(stop)
                    try:
                        # the guard outside: the deadline must not interrupt its exit
                        with no_side_effects() as refused, deadline:
                            findings, stats = self._check(target, example, checks)
                    except _OutOfTime:
                        deadline.close()  # it may have struck inside __exit__
                        struck = True
                        continue
                    except KeyboardInterrupt:
                        interrupted = True
                        continue
                    struck = deadline.struck
                    if struck:  # swallowed, so the results are not reliable
                        continue
                    if refused:  # the function may have hidden it
                        record.update(replayed=True, refused=True)
                    else:
                        record.update(replayed=True, findings=findings, stats=stats)
                    sink.seek(0)
                    sink.truncate()
        finally:
            logging.disable(logging_level)
            sys.dont_write_bytecode = write_bytecode
        return {"calls": records, "functions": self.known,
                "skipped": {k: sorted(v) for k, v in self.skipped.items()},
                "raised": sorted(self.raised), "notes": self.notes,
                "interrupted": interrupted}

    def _check(self, target, example, checks):
        stats = Counter()
        try:
            findings = check_call(example.func, example.args, example.kwargs,
                                  name=target.label, checks=checks, stats=stats)
        except KeyboardInterrupt:
            raise
        except BaseException as error:  # not expected, but the others must go on
            return [], {f"skipped: replay stopped by {type(error).__name__}": 1}
        if isinstance(example.func, _Bound):  # the snippet could not show the instance
            findings = [replace(f, snippet="") for f in findings]
        return [asdict(f) for f in findings], {k: int(n) for k, n in stats.items()}


@dataclass
class Result:
    """What all recorders found together."""

    findings: list = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    functions: set = field(default_factory=set)  # with at least one replayed call
    covered: int = 0  # functions that would have been recorded
    not_replayed: list = field(default_factory=list)  # one function name per call
    skipped: dict = field(default_factory=dict)  # reason -> function names
    notes: list = field(default_factory=list)
    interrupted: bool = False


def merge(parts, max_examples=6):
    """Combine the results of several processes as if one had run all the tests.

    Every process keeps its own first examples. Of all of them, only those that a
    single process would have kept are used.
    """
    result = Result()
    calls, skipped, known, raised = {}, {}, {}, set()
    for part in parts:
        for call in part["calls"]:
            examples = calls.setdefault(call["function"], {})
            other = examples.get(call["key"])
            # the earliest one, but any replayed one before one that was not
            if other is None or (not call["replayed"], call["order"]) < (
                    not other["replayed"], other["order"]):
                examples[call["key"]] = call
        for reason, labels in part["skipped"].items():
            skipped.setdefault(reason, set()).update(labels)
        known.update(part["functions"])
        raised.update(part["raised"])
        result.notes += [n for n in part["notes"] if n not in result.notes]
        result.interrupted |= part["interrupted"]
    seen = set()
    for label in sorted(calls):
        kept = sorted(calls[label].values(), key=lambda call: call["order"])
        if len(kept) > max_examples:
            skipped.setdefault(MORE, set()).add(label)
        for call in kept[:max_examples]:
            if not call["replayed"]:
                result.not_replayed.append(label)
                continue
            if call["refused"]:
                skipped.setdefault(REFUSED, set()).add(label)
                continue
            result.functions.add(label)
            result.stats.update(call["stats"])
            for data in call["findings"]:
                finding = Finding(**data)
                if (finding.key, finding.argument) not in seen:
                    seen.add((finding.key, finding.argument))
                    result.findings.append(finding)
    raised -= set(calls)
    mentioned = set().union(raised, calls, *skipped.values())
    skipped[RAISED] = raised
    skipped[NOT_CALLED] = {name for name, all_names in known.items()
                           if not mentioned.intersection(all_names)}
    result.covered = len(known)
    result.skipped = {k: sorted(v) for k, v in sorted(skipped.items()) if v}
    result.findings.sort(key=lambda f: (f.key, f.argument))
    return result
