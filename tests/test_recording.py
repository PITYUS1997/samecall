"""The recorder without pytest."""
import copy
import functools
import inspect
import os
import pickle
import shutil
import sys
import threading
import time
import types
import warnings
from unittest import mock

import numpy as np
import pytest

from samecall import recording
from samecall.recording import Recorder, merge, weigh

SOURCE = '''
import functools
import math
import numpy as np
from math import sqrt

REGISTRY = {}

def bad(x):
    return np.insert(x, 0, x.mean())

def decorate(f):
    @functools.wraps(f)
    def inner(*args, **kwargs):
        return f(*args, **kwargs)
    return inner

@decorate
def decorated(x):
    return np.insert(x, 0, x.mean())

partial = functools.partial(bad)
ufunc = np.frompyfunc(lambda a: a + 1, 1, 1)
vector = np.vectorize(lambda a: a + 1)
sine = np.sin

@functools.lru_cache
def cached(x):
    return 7 // 2 if isinstance(x, int) else 3.5

def get_data(x):
    return x

def _private(x):
    return x

def numbers():
    yield 1

async def later():
    return 1

@decorate
def wrapped_generator():
    yield 1

def fails(x):
    raise ValueError(x)

class Callable:
    def __call__(self):
        return 1

instance = Callable()

class _Base:
    def inherited(self, x):
        return np.insert(x, 0, x.mean())

class Model(_Base):
    def __init__(self, start):
        self.values = np.array(start)

    def push(self, x):
        self.values += x.sum()
        return self.values

    def insert(self, x):
        self.count = getattr(self, "count", 0) + 1
        return np.insert(x, 0, x.mean()) + self.values[0]

    @classmethod
    def make(cls, x):
        return np.insert(x, 0, x.mean())

    @staticmethod
    def static(x):
        return np.insert(x, 0, x.mean())

    @property
    def size(self):
        return self.values.size

    def _hidden(self):
        return 1

class Track(np.ndarray):
    def bump(self):
        self += 1
        return self.sum()
'''


@pytest.fixture
def lib():
    module = types.ModuleType("reclib")
    sys.modules["reclib"] = module
    exec(SOURCE, module.__dict__)  # noqa: S102
    yield module
    del sys.modules["reclib"]


@pytest.fixture(params=["_Monitoring", "_Profiling"])
def watch(request):
    """Both ways to watch functions. The second one is for Python 3.11."""
    if not hasattr(sys, "monitoring"):
        if request.param == "_Monitoring":
            pytest.skip("needs Python 3.12")
        yield
        return
    original = recording._Monitoring
    # by hand: an active monkeypatch would stop the recording
    recording._Monitoring = getattr(recording, request.param)
    yield
    recording._Monitoring = original


@pytest.fixture
def record(lib, watch):
    recorders = []

    def make(**options):
        recorder = Recorder(["reclib"], **options)
        recorders.append(recorder)
        recorder.install()
        return recorder
    yield make
    for recorder in recorders:
        recorder.restore()


X = np.array([1.0, 2.0, 4.0])


def keys(recorder, **options):
    return {f.key for f in merge([recorder.replay(("integer", "mutation"), **options)]
                                 ).findings}


def test_module_stays_the_same(lib, record):
    before, classes = dict(vars(lib)), dict(vars(lib.Model))

    def same():
        return (all(vars(lib)[name] is value for name, value in before.items())
                and all(vars(lib.Model)[name] is value for name, value in classes.items()))
    recorder = record()
    assert same()
    recorder.restore()
    recorder.restore()
    assert same()
    if hasattr(sys, "monitoring"):
        assert sys.monitoring.get_tool(4) != "samecall"
    assert sys.getprofile() is None


def test_functions_behave_the_same(lib, record):
    exec("""
import warnings
def warner(x, k=1, *, flag=None):
    warnings.warn("old", DeprecationWarning, stacklevel=2)
    return x
def recurse(n):
    return 0 if n == 0 else 1 + recurse(n - 1)
""", vars(lib))  # noqa: S102
    recorder = record()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lib.warner(1.0)
    assert caught[0].filename == __file__
    assert inspect.getfullargspec(lib.warner).args == ["x", "k"]
    assert lib.warner.__defaults__ == (1,)
    assert pickle.loads(pickle.dumps(lib.warner)) is lib.warner
    depth = sys.getrecursionlimit() - len(inspect.stack(0)) - 20
    assert lib.recurse(depth) == depth
    assert recorder.targets.keys() == {"reclib.warner", "reclib.recurse"}


def test_functions_from_one_decorator(lib, record):
    lib.second = lib.decorate(lambda x: x * 2)
    lib.second.__module__ = "reclib"
    lib._third = lib.decorate(lambda x: x * 3)
    recorder = record()
    lib.second(X)
    lib._third(X)
    assert recorder.targets.keys() == {"reclib.second"}
    lib.decorated(X)
    assert keys(recorder) == {"reclib.decorated:integer"}


CALLS = """
MISSING = object()
def plain(a, b=MISSING, c=3): pass
def star(a, b=1, *rest, c=2, **more): pass
def only(a, b=2, /, c=3, *, d=4, e): pass
"""


@pytest.mark.parametrize("call, args, kwargs", [
    ("plain(9)", (9,), {}),
    ("plain(9, MISSING, 3)", (9,), {}),
    ("plain(c=5, a=9)", (9,), {"c": 5}),
    ("plain(9, 8, 7)", (9, 8, 7), {}),
    ("star(9, 1, 7, x=6)", (9, 1, 7), {"x": 6}),
    ("star(9, c=5)", (9,), {"c": 5}),
    ("only(9, 2, 8, e=1)", (9,), {"c": 8, "e": 1}),
    ("only(9, 7, e=1)", (9, 7), {"e": 1}),
])
def test_calls_are_rebuilt(lib, record, call, args, kwargs):
    exec(CALLS, vars(lib))  # noqa: S102
    recorder = record()
    eval(call, vars(lib))
    (target,) = recorder.targets.values()
    (example,) = target.examples.values()
    assert (example.args, example.kwargs) == (args, kwargs)


def test_nested_calls_and_errors(lib, record):
    lib.outer = lib.decorate(lambda x: lib.bad(x))
    lib.outer.__module__ = "reclib"
    recorder = record()
    lib.outer(X)
    assert recorder.targets.keys() == {"reclib.outer"}
    with pytest.raises(ValueError):
        lib.fails(1)
    assert recorder.raised == {"reclib.fails"}
    lib.bad(X)
    assert "reclib.bad" in recorder.targets


@pytest.mark.parametrize("name", ["bad", "decorated"])
def test_kinds_of_functions(lib, record, name):
    recorder = record()
    getattr(lib, name)(X)
    assert keys(recorder) == {f"reclib.{name}:integer"}


def test_stand_ins_for_compiled_functions(lib, record):
    ufunc, partial = lib.ufunc, lib.partial
    recorder = record()
    assert recording.COMPILED in recorder.skipped
    assert lib.ufunc is ufunc
    recorder.restore()
    recorder = record(compiled=True)
    assert lib.ufunc is not ufunc
    assert lib.ufunc(1) == 2
    assert isinstance(lib.ufunc, np.ufunc)
    assert lib.ufunc.nin == 1
    assert lib.ufunc == ufunc
    assert {ufunc: 1}[lib.ufunc] == 1
    assert repr(lib.ufunc) == repr(ufunc)
    assert isinstance(lib.partial, functools.partial)
    assert lib.partial.func is partial.func
    assert pickle.loads(pickle.dumps(lib.ufunc)) is lib.ufunc
    assert copy.deepcopy(lib.ufunc) is lib.ufunc
    lib.partial(X)
    result = merge([recorder.replay()])
    assert lib.ufunc is ufunc
    assert result.functions == {"reclib.ufunc", "reclib.partial"}
    assert "reclib.partial:integer" in {f.key for f in result.findings}


def test_vectorize(lib, record):
    lib._other = np.vectorize(lambda a: a + 2)
    recorder = record()
    assert lib.vector(1) == 2
    lib._other(1)
    assert merge([recorder.replay()]).functions == {"reclib.vector"}


def test_compiled_function_in_a_container_is_left_alone(lib, record):
    lib.REGISTRY["u"] = lib.ufunc
    recorder = record(compiled=True)
    assert lib.REGISTRY["u"] is lib.ufunc
    assert recorder.skipped[recording.SHARED] == {"reclib.ufunc"}


def test_cache_does_not_hide_the_difference(lib, record):
    recorder = record()
    lib.cached(2.0)
    assert lib.cached.cache_info().currsize == 1
    assert keys(recorder) == {"reclib.cached:integer"}
    assert lib.cached.cache_info().currsize == 1


def test_cached_method(lib, record):
    exec("def quick(self, x): return x * 2", vars(lib))  # noqa: S102
    lib.Model.quick = functools.lru_cache(lib.quick)
    del lib.quick
    lib.Model.part = functools.partialmethod(lib.Model.push, X)
    recorder = record()
    model = lib.Model([1.0])
    model.quick(1)
    assert "reclib.Model.quick" in recorder.targets
    assert "reclib.Model.part" in recorder.skipped[recording.UNSUPPORTED]


def test_builtins_and_foreign_functions(lib):
    lib.c_function = np.asarray  # numpy's own, so not covered
    lib.hidden_state = [].append
    recorder = Recorder(["reclib"])
    recorder.install()
    recorder.restore()
    foreign = {"reclib.sqrt", "reclib.sine", "reclib.c_function"}
    assert not foreign & recorder.known.keys()
    assert not foreign & recorder.skipped[recording.COMPILED]


def test_c_functions_of_scipy():
    module = pytest.importorskip("scipy.linalg.lapack")
    original = module.dgetrf
    recorder = Recorder(["scipy.linalg.lapack", "scipy.special"], select=["dgetrf", "expit"],
                        compiled=True)
    recorder.install()
    try:
        import scipy.special
        module.dgetrf(np.eye(2))
        scipy.special.expit(1.0)
    finally:
        recorder.restore()
    assert module.dgetrf is original
    result = merge([recorder.replay(("integer",))])
    assert result.functions == {"scipy.linalg.lapack.dgetrf", "scipy.special.expit"}
    assert not result.findings


def test_wrapped_attribute_of_decorated_functions(lib, record):
    inner = lib.decorated.__wrapped__
    record()
    assert lib.decorated.__wrapped__ is inner


def test_methods(lib, record):
    recorder = record()
    model = lib.Model([1.0])
    model.insert(X)
    model.inherited(X)
    lib.Model.make(X)
    lib.Model.static(X)
    result = merge([recorder.replay(("integer", "mutation"))])
    assert [f.key for f in result.findings] == [
        f"reclib.Model.{m}:integer" for m in ("inherited", "insert", "make", "static")]
    assert {f.argument for f in result.findings} == {"x"}
    assert not any(f.snippet for f in result.findings if "ins" in f.function)


def test_inherited_methods_get_the_right_class(lib, record):
    exec("""
class _Root:
    def scale(self, x):
        return np.insert(x, 0, x.mean())
    @classmethod
    def build(cls, x):
        return x * 2
class A(_Root): pass
class B(_Root): pass
class _Hidden(B): pass
class C(A):
    def scale(self, x):
        return super().scale(x) + 1
class _Private(_Root): pass
""", vars(lib))  # noqa: S102
    recorder = record()
    lib.B().scale(X)
    assert recorder.targets.keys() == {"reclib.B.scale"}
    lib._Hidden().scale(X[:1])
    lib.B.build(X)
    lib.C().scale(X)
    lib._Private().scale(X)
    result = merge([recorder.replay(("integer",))])
    assert result.functions == {"reclib.B.scale", "reclib.B.build", "reclib.C.scale"}
    assert {f.key for f in result.findings} == {
        "reclib.B.scale:integer", "reclib.C.scale:integer"}
    # one function with several names was called, whatever the name
    assert "reclib.A.scale" not in result.skipped[recording.NOT_CALLED]


def test_changed_instance_is_no_finding(lib, record):
    recorder = record()
    model = lib.Model([1.0])
    model.push(X)
    track = X.view(lib.Track).copy()
    track.bump()
    result = merge([recorder.replay()])
    assert not result.findings
    assert result.functions == {"reclib.Model.push", "reclib.Track.bump"}
    assert not result.stats["skipped: not repeatable"]
    assert model.values[0] == 8


def test_instance_that_cannot_be_copied(lib, record):
    recorder = record()
    model = lib.Model([1.0])
    model.lock = threading.Lock()
    model.push(X)
    big = lib.Model([1.0])
    big.data = np.broadcast_to(1.0, 2**40)
    big.insert(X)
    skipped = merge([recorder.replay()]).skipped
    assert skipped[recording.NO_COPY] == ["reclib.Model.push"]
    assert skipped[recording.TOO_LARGE] == ["reclib.Model.insert"]


def test_everything_left_out_is_named(lib, record):
    recorder = record(exclude=["Model.*", "bad"])
    with pytest.raises(ValueError):
        lib.fails(1)
    skipped = merge([recorder.replay()]).skipped
    assert skipped[recording.LAZY] == [
        "reclib.later", "reclib.numbers", "reclib.wrapped_generator"]
    assert skipped[recording.IO_NAME] == ["reclib.get_data"]
    assert skipped[recording.UNSUPPORTED] == ["reclib.instance"]
    assert skipped[recording.RAISED] == ["reclib.fails"]
    assert "reclib.bad" in skipped[recording.EXCLUDED]
    assert "reclib.Model.make" in skipped[recording.EXCLUDED]
    assert "reclib.decorated" in skipped[recording.NOT_CALLED]


@pytest.mark.parametrize("select, expected", [
    (["get_*"], {"get_data"}),
    (["+get_*"], {"get_data", "bad"}),
    (["*"], {"get_data", "bad"}),
    (["Model.push"], {"Model.push"}),
    (["reclib.b*"], {"bad"}),
])
def test_select(lib, record, select, expected):
    found = {t.removeprefix("reclib.") for t in record(select=select).known}
    assert found >= expected
    if len(expected) == 1:
        assert found == expected


@pytest.mark.parametrize("name, wanted", [
    ("show", False), ("show_map", False), ("showMap", False), ("get_x", False),
    ("showalter_index", True), ("reader", True), ("plotting_position", True)])
def test_names_with_side_effects(name, wanted):
    assert Recorder([])._wanted(f"lib.{name}", name) is wanted


def test_patterns_that_match_nothing(lib, record):
    recorder = record(select=["bad", "+typo"], exclude=["other"])
    assert recorder.notes == ["samecall_select: typo matches no function",
                              "samecall_exclude: other matches no function"]


def test_parameters_with_compiled_functions(lib):
    shared = (lib.ufunc,)
    holder = {"a": lib.ufunc, "b": shared, "c": (1, shared),
              "d": functools.partial(lib.ufunc), "e": [lib.ufunc], "f": lib.bad}
    before = dict(holder)
    recorder = Recorder(["reclib"], compiled=True)
    recorder.install(containers=[holder])
    assert holder["a"] is lib.ufunc
    assert holder["b"][0] is lib.ufunc
    assert holder["b"] is holder["c"][1]
    assert holder["d"].func is lib.ufunc
    assert holder["e"] is before["e"]
    assert holder["f"] is before["f"]
    recorder.restore()
    assert all(holder[k] is v for k, v in before.items())


def test_replacement_by_a_test_is_kept(lib, record):
    recorder = record(compiled=True)
    lib.ufunc = mine = lambda x: x
    recorder.restore()
    assert lib.ufunc is mine


def test_late_import_gets_the_original_back(lib, record):
    original = lib.ufunc
    recorder = record(compiled=True)
    late = types.ModuleType("late")
    late.ufunc = lib.ufunc
    sys.modules["late"] = late
    try:
        recorder.restore()
    finally:
        del sys.modules["late"]
    assert late.ufunc is original


# --- nothing outside may change

def replaced(recorder):
    return recorder.skipped.get(recording.REPLACED, set())


@pytest.mark.parametrize("start", [
    lambda lib, mp: mock.patch.object(lib, "REGISTRY"),
    lambda lib, mp: mock.patch.dict(lib.REGISTRY, a=1),
    lambda lib, mp: mock.patch.multiple(lib, REGISTRY=1, Callable=2),
    lambda lib, mp: mp.context(),
])
def test_active_patches_stop_the_recording(lib, record, start):
    recorder = record()
    with start(lib, pytest.MonkeyPatch) as patch:
        if isinstance(patch, pytest.MonkeyPatch):
            lib.decorated(X)  # nothing replaced yet
            assert not replaced(recorder)
            patch.setenv("SAMECALL_TEST", "1")
        lib.bad(X)
        assert replaced(recorder) == {"reclib.bad"}
        assert "reclib.bad" not in recorder.targets
    lib.bad(X)
    assert "reclib.bad" in recorder.targets


def test_patches_by_decorator_and_start(lib, record):
    recorder = record()

    @mock.patch.object(lib, "REGISTRY")
    def patched(_):
        lib.bad(X)
    patched()
    assert replaced(recorder) == {"reclib.bad"}

    @mock.patch.dict(lib.REGISTRY, a=1)
    def patched_dict():
        lib.Model.static(X)
    patched_dict()
    assert "reclib.Model.static" in replaced(recorder)
    patcher = mock.patch.object(lib, "REGISTRY")
    patcher.start()
    lib.decorated(X)
    assert "reclib.decorated" in replaced(recorder)
    patcher.stop()
    assert not recorder.targets


def test_failed_patch_is_not_active(lib, record):
    recorder = record()
    with pytest.raises(AttributeError), mock.patch.object(lib, "nothing"):
        pass
    with pytest.raises(ModuleNotFoundError), mock.patch("not_there.at_all"):
        pass
    lib.bad(X)
    assert "reclib.bad" in recorder.targets


def test_replaced_by_hand(lib, record):
    recorder = record()
    original, lib.get_data = lib.get_data, lambda x: x
    lib.bad(X)
    lib.get_data = original
    assert replaced(recorder) == {"reclib.bad"}


@pytest.mark.parametrize("keep", [True, False])
def test_patches_from_before(lib, record, keep):
    """Plugins such as pytest-mock patch something for the whole run."""
    patcher = mock.patch.object(lib, "REGISTRY")
    patcher.start()
    try:
        recorder = record()
        lib.bad(X)
        if not keep:
            patcher.stop()
        result = merge([recorder.replay()])
    finally:
        if keep:
            patcher.stop()
    assert result.functions == ({"reclib.bad"} if keep else set())


@pytest.mark.parametrize("action", [
    lambda d: shutil.rmtree(d, ignore_errors=True),
    lambda d: (d / "new.txt").write_text("x"),
    lambda d: os.system("echo > " + str(d / "new.txt")),
])
def test_refused_operations(lib, record, tmp_path, action):
    """Also if the function hides the error, there is no finding from such a call."""
    folder = tmp_path / "precious"
    folder.mkdir()
    armed = []

    def careless(x):
        if armed:
            try:
                action(folder)
            except OSError:
                pass
        return np.insert(x, 0, x.mean())
    careless.__module__ = "reclib"
    lib.careless = careless
    recorder = record()
    lib.careless(X)
    lib.bad(X)
    armed.append(1)
    result = merge([recorder.replay()])
    assert folder.exists()
    assert not list(folder.iterdir())
    assert result.functions == {"reclib.bad"}
    assert result.skipped[recording.REFUSED] == ["reclib.careless"]
    assert {f.function for f in result.findings} == {"reclib.bad"}


def test_max_examples(lib, record):
    recorder = record(max_examples=1)
    lib.bad(X)
    lib.bad(X[:2])
    lib.bad(X.astype("float32"))
    result = merge([recorder.replay()], 1)
    assert result.stats["calls"] == 1
    assert result.skipped[recording.MORE] == ["reclib.bad"]


@pytest.mark.parametrize("swallow", [(), BaseException])
def test_time_limit_stops_a_slow_call(lib, swallow):
    def slow(x):
        try:
            while x[0] == 1 and slow.block:
                time.sleep(0.01)
        except swallow:
            return x * 2
        return x
    slow.block = False
    slow.__module__ = "reclib"
    lib.slow, lib.last = slow, lib.decorate(lib.bad)  # replayed in this order
    recorder = Recorder(["reclib"])
    recorder.install()
    lib.bad(X)
    lib.slow(X)
    lib.last(X)
    recorder.restore()
    slow.block = True
    start = time.monotonic()
    result = merge([recorder.replay(seconds=0.5)])
    assert time.monotonic() - start < 5
    assert result.functions == {"reclib.bad"}
    assert result.not_replayed == ["reclib.last", "reclib.slow"]
    time.sleep(1.2)  # nothing strikes later


@pytest.mark.parametrize("error", [SystemExit, GeneratorExit, pytest.skip.Exception])
def test_replay_survives_exits(lib, record, error):
    recorder = record()
    lib.bad(X)
    lib.decorated(X)
    target = recorder.targets["reclib.bad"]
    (example,) = target.examples.values()

    def stop(x):
        raise error
    example.func = stop
    result = merge([recorder.replay()])
    assert result.stats["skipped: call fails when repeated"] == 1
    assert "reclib.decorated" in {f.function for f in result.findings}


def test_bug_in_a_check_is_counted(lib, record, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError
    monkeypatch.setattr(recording, "check_call", broken)
    recorder = record()
    lib.bad(X)
    result = merge([recorder.replay()])
    assert result.stats["skipped: replay stopped by RuntimeError"] == 1


def test_ctrl_c_during_replay(lib, record):
    recorder = record()
    lib.bad(X)
    lib.decorated(X)
    (example,) = recorder.targets["reclib.bad"].examples.values()

    def stop(x):
        raise KeyboardInterrupt
    example.func = stop
    result = merge([recorder.replay()])
    assert result.interrupted
    assert result.not_replayed == ["reclib.bad", "reclib.decorated"]


def test_merge_equals_one_process(lib):
    calls = [X, X.astype("float32"), X.astype(int), X.reshape(1, 3), X * 2, X[:1]]

    def run(share, limit=3):
        recorder = Recorder(["reclib"], max_examples=limit)
        recorder.install()
        for i in share:
            recorder.position = i
            lib.bad(calls[i])
        recorder.restore()
        return recorder.replay()
    alone = merge([run(range(6))], 3)
    split = merge([run([1, 3, 5]), run([0, 2, 4])], 3)
    assert alone.findings == split.findings != []
    assert alone.stats == split.stats
    assert alone.functions == split.functions


def test_weigh():
    loop = []
    loop.append(loop)
    assert weigh(loop) == 32
    assert weigh({"a": X}) >= X.nbytes
    assert weigh([1.0] * 100_000) >= 800_000
    for value in (np.broadcast_to(1.0, 2**40), [[1]] * 3 + [[i] for i in range(30_000)]):
        with pytest.raises(recording._TooLarge):
            weigh(value)
    with pytest.raises(recording._CannotCopy):
        weigh([mock.Mock()])


def test_total_memory_is_limited(lib, monkeypatch, record):
    monkeypatch.setattr(recording, "MAX_TOTAL_BYTES", 200)  # before the recording
    recorder = record()
    lib.bad(X)
    lib.decorated(X)
    assert merge([recorder.replay()]).skipped[recording.TOO_LARGE] == ["reclib.decorated"]


def test_recording_again_after_a_replay(lib, record):
    # Python 3.11 used to hang here
    for _ in range(2):
        recorder = record()
        lib.bad(X)
        assert keys(recorder) == {"reclib.bad:integer"}


def test_no_late_interruption(lib, record):
    exec("busy = False\ndef spin(x):\n    while busy: pass\n    return x",  # noqa: S102
         vars(lib))
    recorder = record()
    lib.spin(X)
    recorder.restore()
    lib.busy = True
    result = recorder.replay(seconds=0.3)
    assert [call["replayed"] for call in result["calls"]] == [False]
    lib.busy = False
    for _ in range(10**5):  # a late one would arrive here
        pass
    recorder = record()
    lib.spin(X)
    assert keys(recorder) == set()


@pytest.mark.parametrize("copies", [False, True])
def test_object_configured_to_work_in_place(lib, record, copies):
    exec("class Scaler:\n    def __init__(self, copy): self.copy = copy\n"  # noqa: S102
         "    def transform(self, x, copy=None):\n        x *= 2\n        return x",
         vars(lib))
    recorder = record()
    lib.Scaler(copies).transform(np.arange(3.0))
    expected = {"reclib.Scaler.transform:mutation"} if copies else set()
    assert {k for k in keys(recorder) if k.endswith("mutation")} == expected
