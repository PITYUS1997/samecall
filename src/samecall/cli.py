"""Replay the calls in docstring examples: ``python -m samecall MODULE``."""
import argparse
import builtins
import contextlib
import doctest
import functools
import importlib
import inspect
import io
import logging
import os
import pkgutil
import random
import sys
import tempfile
import time
import warnings
from collections import Counter

import numpy as np

from . import __version__
from .core import _copy_call, check_call
from .forms import CHECKS, DEFAULT_CHECKS
from .guard import no_side_effects
from .report import FORMATS, describe, render

SKIP_PREFIXES = ("_", "test", "get_", "read_", "write_", "save_", "load_",
                 "fetch_", "download", "plot", "show", "delete_", "remove_")
SKIP_MODULES = ("_", "test", "conftest", "setup")

MAX_CALLS = 6  # different calls replayed per function
MAX_BYTES = 10_000_000  # of the arguments of one call

DESCRIPTION = """\
Check functions without a test suite: run the examples in the docstrings of
MODULE, repeat the calls they make with the same numbers in another form, and
report every function whose answer changes.
"""
EPILOG = """\
WARNING: this executes the code in the docstrings, and calls the functions
again several times. Only use it on packages you trust. The code runs in a
temporary working directory, but nothing else is isolated: an example that
deletes files or uses the network will do so. When the calls are repeated,
writing files, starting programs and using the network are refused.

exit codes: 0 no findings, 1 findings, 2 usage or import error
"""


class UsageError(Exception):
    """Reported in one line, with exit code 2."""


class Recorder:
    """Replaces the public functions of modules by wrappers that keep the calls."""

    def __init__(self):
        self.functions = {}  # original function -> dotted name
        self.wrappers = {}
        self.calls = {}  # dotted name -> keys of the calls that were seen
        self.pending = []  # (function, name, args, kwargs), not replayed yet
        self.too_large = set()
        self.not_copied = set()
        self.recording = False
        self.patched = []

    def add(self, function, name):
        if function not in self.functions:
            self.functions[function] = name
            wrapper = self._wrap(function, name)
            if _is_cached(function):
                for attribute in ("cache_info", "cache_clear", "cache_parameters"):
                    setattr(wrapper, attribute, getattr(function, attribute))
            self.wrappers[function] = wrapper

    def _wrap(self, function, name):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if not self.recording:
                return function(*args, **kwargs)
            self._keep(function, name, args, kwargs)
            self.recording = False  # only calls made by the example itself
            try:
                return function(*args, **kwargs)
            finally:
                self.recording = True
        return wrapper

    def _keep(self, function, name, args, kwargs):
        try:
            seen = self.calls.setdefault(name, set())
            key = _shape_of_call(args, kwargs)
            if key in seen or len(seen) >= MAX_CALLS:
                return
            if _size((args, kwargs)) > MAX_BYTES:
                self.too_large.add(name)
                return
            copied = _copy_call(args, kwargs)
        except Exception:  # generators, open files, views outside their memory
            self.not_copied.add(name)
            return
        seen.add(key)
        # a cache would answer the repeated calls without calling the function
        target = function.__wrapped__ if _is_cached(function) else function
        self.pending.append((target, name, *copied))

    def patch(self, modules):
        for module in modules:
            for name, value in list(vars(module).items()):
                if _is_function(value) and value in self.wrappers:
                    setattr(module, name, self.wrappers[value])
                    self.patched.append((module, name, value))

    def unpatch(self):
        for module, name, value in self.patched:
            setattr(module, name, value)
        self.patched.clear()


def _is_cached(value):
    return isinstance(value, functools._lru_cache_wrapper)


def _is_function(value):
    return inspect.isfunction(value) or _is_cached(value)


def _public_modules(roots):
    """Loaded public modules of the packages: examples may use any of them."""
    return [module for name, module in list(sys.modules.items())
            if name.split(".")[0] in roots and "._" not in name
            and inspect.ismodule(module)]


def _shape_of_call(args, kwargs):
    """Calls with the same key are treated as the same example."""
    def describe_value(x):
        if isinstance(x, (list, tuple)) and any(
                isinstance(v, (list, tuple, np.ndarray)) for v in x[:MAX_CALLS]):
            # np.ndim refuses rows of different lengths
            return f"{type(x).__name__}({', '.join(map(describe_value, x[:MAX_CALLS]))})"
        raw = getattr(x, "magnitude", x)
        text = f"{type(x).__name__}/{getattr(raw, 'dtype', '')}/{np.ndim(raw)}"
        return text + (repr(x) if isinstance(x, (str, bool)) else "")
    return (tuple(map(describe_value, args)),
            tuple((k, describe_value(v)) for k, v in sorted(kwargs.items())))


def _size(x, depth=0):
    """Bytes a copy would need. A broadcast array may be huge and yet cost nothing."""
    if depth > 8:  # may contain itself
        return 0
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple, set, frozenset)):
        return sum(_size(v, depth + 1) for v in x)
    raw = getattr(x, "magnitude", x)
    size = getattr(raw, "nbytes", None)
    if size is None and hasattr(raw, "memory_usage"):
        size = np.sum(raw.memory_usage())
    if isinstance(size, (int, np.integer)):
        return int(size)
    # modules, classes and functions are not copied
    if inspect.isroutine(x) or inspect.isclass(x) or inspect.ismodule(x):
        return 0
    return _size(getattr(x, "__dict__", {}), depth + 1)


def _import(name):
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return importlib.import_module(name)
    except (Exception, SystemExit) as error:
        message = (str(error).splitlines() or [""])[0]
        raise UsageError(
            f"cannot import {name}: {type(error).__name__}: {message}") from error


def _submodules(module, skipped):
    """The public submodules, at any depth."""
    for info in pkgutil.iter_modules(getattr(module, "__path__", ())):
        if info.name.startswith(SKIP_MODULES):
            continue
        name = f"{module.__name__}.{info.name}"
        try:
            child = _import(name)
        except UsageError:
            skipped["submodules that cannot be imported"] += 1
            continue
        yield child
        yield from _submodules(child, skipped)


def _public(module):
    """Yield (name, object) for the callables a module offers."""
    root = module.__name__.split(".")[0]
    names = getattr(module, "__all__", None) or list(vars(module))
    for name in names:
        value = getattr(module, name, None)
        if (not name.startswith("_") and callable(value)
                and (getattr(value, "__module__", None) or "").split(".")[0] == root):
            yield name, value


def _is_checkable(name, function):
    return not (name.startswith(SKIP_PREFIXES) or inspect.isgeneratorfunction(function)
                or inspect.iscoroutinefunction(function))


def _find_examples(module, objects):
    """Yield (docstring with examples, object it belongs to)."""
    finder = doctest.DocTestFinder(exclude_empty=True)
    if module.__doc__:
        only_module = doctest.DocTestFinder(exclude_empty=True, recurse=False)
        for test in only_module.find(module, module.__name__, globs={}):
            yield test, module
    for name, value in objects:
        # module=False: the object may be defined in a private module
        for test in finder.find(value, f"{module.__name__}.{name}", module=False,
                                globs={}):
            yield test, value


def _namespace(module, owner, wrappers):
    """Names an example may use: like doctest, those of the defining module."""
    root = module.__name__.split(".")[0]
    names = {"np": np, root: sys.modules[root],
             **vars(sys.modules.get(getattr(owner, "__module__", None), module)), **vars(module)}
    for name, value in names.items():
        if _is_function(value):
            names[name] = wrappers.get(value, value)
    return {**names, "__name__": "__main__"}


def _run_examples(test, namespace, skipped):
    """Execute one docstring. Returns the first unexpected error, or None."""
    failure = None
    for number, example in enumerate(test.examples):
        if example.options.get(doctest.SKIP):
            skipped["examples marked +SKIP"] += 1
            continue
        try:
            code = compile(example.source, f"<{test.name}[{number}]>", "single",
                           dont_inherit=True)
            exec(code, namespace)  # noqa: S102 - the purpose of this command
        except (Exception, SystemExit) as error:
            if example.exc_msg is None:
                skipped["examples that failed"] += 1
                failure = failure or f"{type(error).__name__}: {error}"
    return failure


@contextlib.contextmanager
def _seeded():
    """Give examples that draw unseeded random numbers the same data every time."""
    original = np.random.default_rng

    @functools.wraps(original)
    def default_rng(seed=None):
        return original(0 if seed is None else seed)

    np.random.default_rng = default_rng
    try:
        yield
    finally:
        np.random.default_rng = original


@contextlib.contextmanager
def _sandbox():
    """Keep what examples do to global state away from the next docstring."""
    folder = os.getcwd()
    state, numpy_state = random.getstate(), np.random.get_state()
    displayhook, stdin, argv = sys.displayhook, sys.stdin, sys.argv
    environment = dict(os.environ)
    handlers, level = logging.root.handlers[:], logging.root.level
    random.seed(0)
    np.random.seed(0)
    sys.displayhook, sys.stdin, sys.argv = sys.__displayhook__, io.StringIO(), [""]
    try:
        with (contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()),
              warnings.catch_warnings(), np.errstate(), np.printoptions()):
            warnings.simplefilter("ignore")
            yield
    finally:
        os.chdir(folder)
        random.setstate(state)
        np.random.set_state(numpy_state)
        sys.displayhook, sys.stdin, sys.argv = displayhook, stdin, argv
        logging.root.handlers[:] = handlers  # these would write to closed streams
        logging.root.setLevel(level)
        os.environ.clear()
        os.environ.update(environment)
        vars(builtins).pop("_", None)
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            pyplot.close("all")


@contextlib.contextmanager
def _no_bytecode():
    """A late import must not count as writing a file."""
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        yield
    finally:
        sys.dont_write_bytecode = before


def check_modules(names, *, recursive=False, checks=DEFAULT_CHECKS, seconds=60):
    """Run the examples of the modules; returns (findings, stats, meta)."""
    stop = time.monotonic() + seconds
    skipped, stats, recorder = Counter(), Counter(), Recorder()
    modules = {}
    for name in names:
        module = _import(name)
        modules[name] = module
        if recursive:
            modules.update((m.__name__, m) for m in _submodules(module, skipped))

    documented = {}  # objects are often offered by several modules
    excluded, others = set(), set()
    for name, module in modules.items():
        for attribute, value in _public(module):
            if _is_function(value) and _is_checkable(attribute, value):
                recorder.add(value, f"{name}.{attribute}")
            elif _is_function(value):
                excluded.add(value)
            elif not inspect.isclass(value):
                others.add(id(value))
                continue
            documented.setdefault(value, (module, attribute))
    if not recorder.functions:
        raise UsageError(f"no public functions found in {', '.join(names)}")
    skipped["functions skipped because of their name"] = len(
        excluded - recorder.functions.keys())
    skipped["public callables that are not functions"] = len(others)
    tests = []
    for module in modules.values():
        objects = [(attribute, value) for value, (home, attribute) in documented.items()
                   if home is module]
        tests += [(module, *found) for found in _find_examples(module, objects)]

    findings, failures, not_replayed, replayed = {}, [], 0, set()
    time_is_up = False
    recorder.patch(_public_modules({name.split(".")[0] for name in modules}))
    try:
        for module, test, owner in tests:
            if time.monotonic() > stop:
                time_is_up = True
                skipped["docstrings NOT run"] += 1
                continue
            with _sandbox():
                namespace = _namespace(module, owner, recorder.wrappers)
                recorder.recording = True
                try:
                    with _seeded():
                        failure = _run_examples(test, namespace, skipped)
                finally:
                    recorder.recording = False
            if failure:
                failures.append(f"{test.name}: {failure}")
            calls, recorder.pending = recorder.pending, []
            for function, name, args, kwargs in calls:
                if time.monotonic() > stop:
                    time_is_up = True
                    not_replayed += 1
                    continue
                counts = Counter()
                with _sandbox(), _no_bytecode(), no_side_effects() as refused:
                    found = check_call(function, args, kwargs, name=name, checks=checks,
                                       stats=counts)
                if refused:  # what it did instead says nothing about the function
                    stats["skipped: writes files, starts programs or uses the network"] += 1
                    continue
                replayed.add(name)
                stats.update(counts)
                for finding in found:
                    findings.setdefault((finding.key, finding.argument), finding)
    finally:
        recorder.unpatch()
    skipped["functions with calls too large to copy"] = len(recorder.too_large)
    skipped["functions with calls that cannot be copied"] = len(recorder.not_copied)
    skipped["functions without a usable example"] = (
        len(recorder.functions) - len(recorder.calls))
    meta = {"functions": len(replayed), "not_replayed": not_replayed,
            "skipped": {
                **{reason: n for reason, n in skipped.items() if n},
                **({"docstrings with a failing example": failures} if failures else {})},
            "notes": ["the time limit was reached; raise it with --time"]
            if time_is_up else [], "version": __version__}
    return [findings[key] for key in sorted(findings)], stats, meta


def _checks(text):
    names = [name.strip() for name in text.split(",") if name.strip()]
    if names == ["all"]:
        return tuple(CHECKS)
    unknown = [name for name in names if name not in CHECKS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"unknown check {', '.join(unknown) or text!r}; choose from "
            f"{', '.join(CHECKS)}")
    return tuple(names)


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m samecall", description=DESCRIPTION, epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modules", nargs="*", metavar="MODULE",
                        help="importable name, such as mylib.calc")
    parser.add_argument("--recursive", action="store_true",
                        help="also check the public submodules")
    parser.add_argument("--checks", type=_checks, default=tuple(DEFAULT_CHECKS),
                        metavar="A,B", help="checks to run, separated by commas, or 'all'")
    parser.add_argument("--format", choices=FORMATS, default="text")
    parser.add_argument("--output", metavar="FILE", help="write the report to FILE")
    parser.add_argument("--time", type=float, default=60, metavar="SECONDS",
                        help="start nothing new after this time (default: 60)")
    parser.add_argument("--report-only", action="store_true",
                        help="exit with 0 even if there are findings")
    parser.add_argument("--list-checks", action="store_true",
                        help="describe the checks and exit")
    parser.add_argument("--version", action="version", version=f"samecall {__version__}")
    return parser


def _list_checks():
    for check in CHECKS:
        default = "" if check in DEFAULT_CHECKS else " (not run by default)"
        print(f"{check:12} {describe(check)}{default}")


def main(argv=None):
    """Run the command line and return its exit code."""
    parser = _parser()
    options = parser.parse_args(argv)
    if options.list_checks:
        _list_checks()
        return 0
    if not options.modules:
        parser.error("name at least one MODULE")
    output = options.output and os.path.abspath(options.output)
    if output and (os.path.isdir(output) or not os.path.isdir(os.path.dirname(output))):
        parser.error(f"cannot write to {options.output}")

    os.environ["MPLBACKEND"] = "Agg"  # plt.show() must not wait for a user
    folder = os.getcwd()
    # relative entries would point into the temporary directory
    sys.path[:] = [os.path.abspath(p) for p in sys.path]
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            try:
                os.chdir(temporary)
                findings, stats, meta = check_modules(
                    options.modules, recursive=options.recursive, checks=options.checks,
                    seconds=options.time)
            finally:
                os.chdir(folder)  # Windows cannot delete the current directory
        report = render(findings, stats, meta, options.format)
        if output:
            with open(output, "w", encoding="utf-8") as file:
                file.write(report)
        else:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(errors="backslashreplace")
            sys.stdout.write(report)
    except (UsageError, OSError) as error:
        print(f"samecall: {error}", file=sys.stderr)
        return 2
    return 1 if findings and not options.report_only else 0
