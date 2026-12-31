"""The plugin inside real pytest runs."""
import json
import xml.etree.ElementTree as ET

import pytest

LIBRARY = """
import numpy as np

def bad(x):
    return np.insert(x, 0, x.mean())

def good(x):
    return np.asarray(x) * 2
"""
TESTS = """
import numpy as np
import mylib
from mylib import good

def test_bad():
    assert mylib.bad(np.array([1.0, 2.0, 4.0]))[0] > 2

def test_good():
    assert good(np.array([1.0]))[0] == 2
"""
FAILING = "\ndef test_fails():\n    assert mylib.good(1.0) == 0\n"
ON = "--samecall=mylib"
BASELINE = "--samecall-baseline=base.json"


@pytest.fixture
def project(pytester):
    pytester.makepyfile(mylib=LIBRARY, test_mylib=TESTS)
    pytester.syspathinsert()
    return pytester


@pytest.fixture
def run(pytester):
    """Run pytest inside this process, on small projects that import mylib."""
    def run(*args, **files):
        if files:
            pytester.makepyfile(**files)
            pytester.syspathinsert()
        return pytester.runpytest(*args)
    return run


def findings(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return [(f["function"], f["check"], f["argument"]) for f in data["findings"]]


# --- basics

def test_off_by_default(project):
    result = project.runpytest()
    assert result.ret == 0
    result.stdout.no_fnmatch_line("*= samecall =*")


def test_finding_fails_the_run(project):
    result = project.runpytest(ON, "--samecall-json=out.json")
    assert result.ret == 1
    result.stdout.fnmatch_lines(["mylib.bad [[]integer[]] x: *may be intended)",
                                 "1 findings, 0 ignored: 2 functions, 2 calls, *"])
    assert findings(project.path / "out.json") == [("mylib.bad", "integer", "x")]


def test_time_limit_is_reported(project):
    result = project.runpytest(ON, "--samecall-time=-1")
    result.stdout.fnmatch_lines(["2 calls NOT replayed: * (mylib.bad, mylib.good)"])


@pytest.mark.parametrize("workers", [(), ("-n2",)])
@pytest.mark.parametrize("name, source", [("nosuchmodule", None), ("broken", "1/0"),
                                          ("leaves", "raise SystemExit(3)")])
def test_module_that_cannot_be_imported(project, workers, name, source):
    if source:
        project.makepyfile(**{name: source})
    result = project.runpytest_subprocess(f"--samecall={name}", *workers)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert f"--samecall={name}" in result.stdout.str() + result.stderr.str()


def test_wrapper_kept_by_the_library_does_not_record_during_replay(run):
    result = run(ON, mylib="""
import numpy as np
kept = {}

def inner(x):
    return np.asarray(x) * 2

def outer(x):
    return kept["f"](x) if "f" in kept else inner(x)
""", test_mylib="""
import numpy as np
import mylib

def test_outer():
    mylib.kept["f"] = mylib.inner
    mylib.outer(np.array([1.0, 2.0]))
""")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["0 findings, 0 ignored: 1 functions, 1 calls, *"])


def test_huge_inputs_are_not_copied(run):
    result = run(ON, mylib="def shape(x): return x.shape[0]", test_mylib="""
import numpy as np
import mylib

def test_shape():
    assert mylib.shape(np.broadcast_to(1.0, 2**45)) == 2**45
""")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["functions with calls too large to copy: 1 (mylib.shape)"])


def test_verbose_groups_by_function_with_code(project):
    result = project.runpytest(ON, "-v")
    result.stdout.fnmatch_lines([
        "mylib.bad", "  [[]integer[]] x: *", "      from mylib import bad"])
    project.runpytest(ON).stdout.no_fnmatch_line("*from mylib import bad*")


# --- what is covered

PACKAGE = {
    "mypkg/__init__": "",
    "mypkg/calc": LIBRARY,
    "mypkg/sub/__init__": "",
    "mypkg/sub/deep": LIBRARY,
    "mypkg/broken": "import surely_not_installed",
    "mypkg/exits": "raise SystemExit(3)",
    "mypkg/_private": LIBRARY,
    "mypkg/tests/__init__": "",
    "mypkg/tests/test_it": "raise RuntimeError('must not be imported')",
}


@pytest.fixture
def package(pytester):
    for name, source in PACKAGE.items():
        path = pytester.path / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    pytester.makepyfile(test_pkg="""
import numpy as np
from mypkg import calc, _private
from mypkg.sub import deep

def test_all():
    for module in calc, deep, _private:
        module.bad(np.array([1.0, 2.0, 4.0]))
""")
    pytester.syspathinsert()
    return pytester


@pytest.mark.parametrize("workers", [(), ("-n2",)])
def test_recursive(package, workers):
    result = package.runpytest_subprocess(
        "--samecall=mypkg", "--samecall-recursive", "--samecall-json=o.json", "test_pkg.py",
        *workers)
    assert result.ret == 1
    assert findings(package.path / "o.json") == [
        ("mypkg.calc.bad", "integer", "x"), ("mypkg.sub.deep.bad", "integer", "x")]
    for line in ("could not import mypkg.broken: ModuleNotFoundError: *",
                 "could not import mypkg.exits: SystemExit: 3"):
        result.stdout.fnmatch_lines([line])
    assert result.stdout.str().count("could not import") == 2


def test_not_recursive(package):
    result = package.runpytest("--samecall=mypkg", "test_pkg.py")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "no function to check" in result.stderr.str()


@pytest.mark.parametrize("workers", [(), ("-n2",)])
def test_select_that_matches_nothing(project, workers):
    result = project.runpytest_subprocess(ON, "--samecall-select=nothing", *workers)
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "no function to check" in result.stdout.str() + result.stderr.str()


def test_nothing_was_called(project):
    result = project.runpytest(ON, "--samecall-select=good", "-k", "bad")
    result.stdout.fnmatch_lines(["WARNING: nothing was checked, *1 covered functions*"])


def test_methods_and_lazy_functions(run):
    result = run(ON, mylib="""
import numpy as np

class Model:
    def __init__(self):
        self.seen = np.zeros(1)
    def fit(self, x):
        self.seen += x.sum()
        return self
    def predict(self, x):
        return np.insert(x, 0, x.mean())
    @classmethod
    def make(cls, x):
        return np.insert(x, 0, x.mean())

async def later():
    pass

def numbers():
    yield 1
""", test_mylib="""
import numpy as np
from mylib import Model, numbers

def test_model():
    x = np.array([1.0, 2.0, 4.0])
    assert Model().fit(x).seen == 7
    Model().predict(x)
    Model.make(x)
    assert list(numbers()) == [1]
""")
    result.assert_outcomes(passed=1)
    assert result.ret == 1
    result.stdout.fnmatch_lines([
        "mylib.Model.make [[]integer[]] x: *", "mylib.Model.predict [[]integer[]] x: *",
        "2 findings, 0 ignored: 3 functions, 3 calls, *",
        "async and generator functions: 2 (mylib.later, mylib.numbers)"])


def test_parametrized_functions(run, pytester):
    result = run(ON, "--samecall-json=o.json", mylib=LIBRARY + """
def direct(x): return bad(x)
def nested(x): return bad(x)
def fixture(x): return bad(x)
def listed(x): return bad(x)
def in_class(x): return bad(x)
""", test_mylib="""
import functools
import numpy as np
import pytest
import mylib

X = np.array([1.0, 2.0, 4.0])
FUNCTIONS = [mylib.listed]
EXPECTED = {mylib.direct: 4}

@pytest.mark.parametrize("func", [mylib.direct])
def test_direct(func):
    assert func(X).size == EXPECTED[func]
    assert func is mylib.direct

@pytest.mark.parametrize("case", [(1, [functools.partial(mylib.nested)])])
def test_nested(case):
    case[1][0](X)

@pytest.fixture(params=[mylib.fixture])
def func(request):
    return request.param

def test_fixture(func):
    func(X)

def test_listed():
    FUNCTIONS[0](X)

class TestClass:
    function = staticmethod(mylib.in_class)
    def test_it(self):
        self.function(X)
""")
    result.assert_outcomes(passed=5)
    assert {f[0] for f in findings(pytester.path / "o.json")} == {
        f"mylib.{n}" for n in ("direct", "nested", "fixture", "listed", "in_class")}


def test_shared_fixture_is_set_up_once(run):
    result = run(ON, mylib=LIBRARY, test_mylib="""
import pytest
import mylib
count = []

@pytest.fixture(scope="module", params=[(mylib.good, 1)])
def case(request):
    count.append(1)
    return request.param

def test_one(case): pass
def test_two(case): assert len(count) == 1
""")
    result.assert_outcomes(passed=2)


def test_doctests_and_conftest_helpers(run):
    result = run(ON, "--doctest-modules", "--samecall-json=o.json",
                 mylib='''
def documented(x):
    """
    >>> documented(1.0)
    2.0
    """
    return x * 2

def helped(x):
    return x * 2
''', conftest="""
import pytest
from mylib import helped

@pytest.fixture
def value():
    return helped(1.0)
""", test_mylib="def test_value(value): assert value == 2")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["0 findings, 0 ignored: 2 functions, 2 calls, *"])


def test_functions_are_restored(run):
    source = """
import mylib
SAVED = [mylib.compiled, mylib.good]
def pytest_runtest_call():
    print("same", mylib.compiled is SAVED[0], mylib.good is SAVED[1])
def pytest_unconfigure():
    print("restored", mylib.compiled is SAVED[0])
"""
    result = run(ON, "-s", "--samecall-compiled", conftest=source, test_mylib=TESTS,
                 mylib=LIBRARY + "\ncompiled = np.frompyfunc(abs, 1, 1)\n")
    result.stdout.fnmatch_lines(["*same False True", "restored True"])


PICKY = """
import inspect
import pickle
import sys
import warnings
import numpy as np
import pytest
import mylib
from mylib import plain, recurse, REGISTRY, Plug
TABLE = Plug.table

def test_recursion():
    assert recurse(600) == 600

def test_origin_of_warnings():
    with pytest.warns(DeprecationWarning) as caught:
        mylib.warner(1)
    assert caught[0].filename == __file__

def test_identity():
    assert REGISTRY["plain"] is plain
    pickle.dumps(REGISTRY["plain"])
    assert pickle.loads(pickle.dumps(plain)) is plain

def test_process_pool():
    assert mylib.pool("plain", [1, 2]) == [1, 2]

def test_shared_table():
    Plug.register("new", 3)
    assert "new" in TABLE

def test_inspection():
    assert inspect.getfullargspec(plain).args == ["x", "k"]
    assert plain.__defaults__ == (1,)
    assert plain.__code__.co_argcount == 2

def test_default():
    mylib.default(np.array([1.0, 2.0]), mylib.MISSING)
"""
PICKY_LIBRARY = """
import warnings
import numpy as np
MISSING = object()

def plain(x, k=1):
    return np.asarray(x) * k

def recurse(n):
    return 0 if n == 0 else 1 + recurse(n - 1)

def warner(x):
    warnings.warn("old", DeprecationWarning, stacklevel=2)
    return x

def default(x, d=MISSING):
    return x * 2 if d is MISSING else x // 3

REGISTRY = {"plain": plain}

class Plug:
    table = {}
    @classmethod
    def register(cls, name, f):
        cls.table[name] = f
Plug.register("plain", plain)

def pool(name, xs):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1) as p:
        return [int(v) for v in p.map(REGISTRY[name], xs)]
"""


@pytest.mark.parametrize("extra", [(), ("-n2",), ("--samecall-compiled",)],
                         ids=["plain", "xdist", "compiled"])
def test_tests_do_not_notice_the_recording(pytester, extra):
    pytester.makepyfile(mylib=PICKY_LIBRARY, test_mylib=PICKY)
    result = pytester.runpytest_subprocess(ON, "--samecall-report-only", *extra)
    result.assert_outcomes(passed=7)
    result.stdout.fnmatch_lines(["functions that tried to write files, *: 1 (mylib.pool)"])


# --- nothing outside may change

@pytest.mark.parametrize("workers", [(), ("-n2",)])
def test_mocked_operations_are_not_repeated(pytester, workers):
    """This once deleted a directory. Everything here is below the temporary one."""
    precious = pytester.mkdir("precious")
    (precious / "file").write_text("x")
    pytester.makepyfile(mylib="""
import shutil
import numpy as np

def _send(x):
    open("sent.txt", "w").close()

def clean(path):
    shutil.rmtree(path)
    return 1

def total(x):
    _send(x)
    return x.sum()

def export(x):
    np.savetxt("out.csv", x)
    return x.sum()

def patched(x):
    return x.sum()
""", test_mylib="""
from unittest import mock
import numpy as np
import mylib
X = np.array([1.0, 2.0])

def test_clean():
    with mock.patch("shutil.rmtree"):
        mylib.clean("precious")

def test_total(monkeypatch):
    monkeypatch.setattr(mylib, "_send", print)
    mylib.total(X)

def test_started():
    patcher = mock.patch("mylib._send")
    patcher.start()
    mylib.patched(X)
    patcher.stop()

def test_by_hand():
    import shutil
    original, shutil.rmtree = shutil.rmtree, print
    try:
        mylib.clean("precious")
    finally:
        shutil.rmtree = original

def test_export():
    import os
    mylib.export(X)
    os.remove("out.csv")
""")
    result = pytester.runpytest_subprocess(ON, *workers)
    result.assert_outcomes(passed=5)
    assert result.ret == 0
    assert (precious / "file").exists()
    assert not list(pytester.path.glob("*.csv")) + list(pytester.path.glob("sent.txt"))
    result.stdout.fnmatch_lines([
        "functions that tried to write files, *: 2 (mylib.clean, mylib.export)"])
    result.stdout.fnmatch_lines([
        "functions with calls that are not repeated, *: 3 (mylib.clean, *patched, *total)"])


def test_pytest_mock(project):
    pytest.importorskip("pytest_mock")
    project.makepyfile(test_mylib=TESTS.replace(
        "test_bad():", "test_bad(mocker):\n    mocker.patch('mylib.np.sum')"))
    result = project.runpytest_subprocess(ON)
    result.stdout.fnmatch_lines(["0 findings, 0 ignored: 1 functions, 1 calls, *"])
    result.stdout.fnmatch_lines(["functions with calls that are not repeated, *(mylib.bad)"])


def test_fixtures_of_other_plugins(project):
    project.makepyfile(test_mylib=TESTS.replace("test_bad()", "test_bad(requests_mock)")
                       + """
import pytest

@pytest.fixture
def requests_mock():
    pass
""")
    result = project.runpytest(ON)
    assert result.ret == 0
    result.stdout.fnmatch_lines(["functions with calls that are not repeated, *(mylib.bad)"])


@pytest.mark.parametrize("workers", [(), ("-n2",)])
def test_crash_during_replay(project, workers):
    """Neither a green result nor functions that stay replaced."""
    project.makeconftest("""
import mylib
from samecall import recording
original = mylib.good

def crash(self, *args, **kwargs):
    raise RuntimeError("boom")
recording.Recorder.replay = crash

def pytest_unconfigure():
    assert mylib.good is original
""")
    result = project.runpytest_subprocess(ON, *workers)
    assert result.ret == pytest.ExitCode.INTERNAL_ERROR
    result.stdout.fnmatch_lines(["ERROR: *internal error: RuntimeError: boom"])


def test_marker(project):
    project.makepyfile(test_mylib=TESTS.replace(
        "def test_bad", "import pytest\n@pytest.mark.samecall_skip\ndef test_bad"))
    result = project.runpytest(ON, "--strict-markers")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["0 findings, 0 ignored: 1 functions, 1 calls, *",
                                 "tests marked samecall_skip: 1"])
    assert project.runpytest("--strict-markers").ret == 0


# --- options

@pytest.mark.parametrize("line, status, expected", [
    ("mylib.bad:integer  # by design", 0, "0 findings, 1 ignored: *"),
    ("mylib.*:int*", 0, "0 findings, 1 ignored: *"),
    ("mylib.bad:integer:x", 0, "0 findings, 1 ignored: *"),
    ("mylib.bad", 0, "0 findings, 1 ignored: *"),
    ("mylib.bad:integer:y", 1, "samecall_ignore: mylib.bad:integer:y matches nothing"),
    ("mylib.good:*", 1, "samecall_ignore: mylib.good:[*] matches nothing"),
    ("mylib.typo:*", 1, "samecall_ignore: mylib.typo:[*] matches nothing (no such *)"),
])
def test_ignore(project, line, status, expected):
    project.makeini(f"[pytest]\nsamecall_ignore =\n    {line}")
    result = project.runpytest(ON)
    assert result.ret == status
    result.stdout.fnmatch_lines([expected])


@pytest.mark.parametrize("words, expected", [
    (["default"], "default"),
    (["all"], "all"),
    (["+order"], "default order"),
    (["default", "order"], "default order"),
    (["integer,readonly"], "integer readonly"),
    (["integer, order"], "integer order"),
    (["integer", "+order"], "integer order"),
])
def test_parse_checks(words, expected):
    from samecall.forms import CHECKS, DEFAULT_CHECKS
    from samecall.plugin import parse_checks
    groups = {"default": DEFAULT_CHECKS, "all": CHECKS}
    wanted = {c for w in expected.split() for c in groups.get(w, (w,))}
    assert parse_checks(words) == tuple(c for c in CHECKS if c in wanted)


def test_checks_option_wins_over_ini(project):
    project.makeini("[pytest]\nsamecall_checks = readonly")
    assert project.runpytest(ON).ret == 0
    assert project.runpytest(ON, "--samecall-checks=integer,list").ret == 1


@pytest.mark.parametrize("option", [
    "--samecall-checks=nonsense", "--samecall-checks=", "--samecall-max-examples=0",
    "--samecall-update-baseline", BASELINE])
def test_wrong_options(project, option):
    assert project.runpytest(ON, option).ret == pytest.ExitCode.USAGE_ERROR


def test_max_examples(project):
    project.makepyfile(test_mylib="""
import numpy as np
import mylib

def test_shapes():
    for n in range(1, 5):
        mylib.good(np.ones((1,) * n))
""")
    result = project.runpytest(ON, "--samecall-max-examples=2")
    result.stdout.fnmatch_lines(["0 findings, 0 ignored: 1 functions, 2 calls, *",
                                 "functions with more examples than *: 1 (mylib.good)"])


@pytest.mark.parametrize("args, ini, functions", [
    ([], "", {"bad"}),
    (["--samecall-select=+get_*"], "", {"bad", "get_x"}),
    (["--samecall-select=get_*"], "", {"get_x"}),
    ([], "samecall_select = +get_x", {"bad", "get_x"}),
    (["--samecall-exclude=b*", "--samecall-select=+get_x"], "", {"get_x"}),
    ([], "samecall_exclude = mylib.bad  # slow", set()),
])
def test_select_and_exclude(run, pytester, args, ini, functions):
    pytester.makeini(f"[pytest]\n{ini}")
    run(ON, *args, "--samecall-json=o.json",
        mylib=LIBRARY + "\ndef get_x(x): return bad(x)\n", test_mylib="""
import numpy as np
import mylib

def test_both():
    mylib.get_x(np.array([1.0, 2.0, 4.0]))
    mylib.bad(np.array([1.0, 2.0, 4.0]))
""")
    assert {f[0] for f in findings(pytester.path / "o.json")} == {
        f"mylib.{name}" for name in functions}


@pytest.mark.parametrize("fmt, start", [
    ("text", "mylib.bad [integer]"), ("markdown", "# samecall"), ("sarif", "{"),
    ("junit", "<?xml")])
def test_formats(project, fmt, start):
    result = project.runpytest(ON, f"--samecall-format={fmt}",
                               "--samecall-output=reports/out.txt")
    assert result.ret == 1
    text = (project.path / "reports" / "out.txt").read_text(encoding="utf-8")
    assert text.startswith(start)
    assert "mylib.bad" in text
    if fmt == "sarif":
        assert len(json.loads(text)["runs"][0]["results"]) == 1
    if fmt == "junit":
        assert ET.fromstring(text).get("failures") == "1"
    result.stdout.fnmatch_lines(["1 findings, 0 ignored: *"])
    result = project.runpytest(ON, f"--samecall-format={fmt}")
    assert start in result.stdout.str()


@pytest.mark.parametrize("fmt", ["text", "markdown", "json", "sarif", "junit"])
def test_notes_are_in_the_file_reports(package, fmt):
    package.runpytest("--samecall=mypkg", "--samecall-recursive", "test_pkg.py",
                      f"--samecall-format={fmt}", "--samecall-output=out")
    text = (package.path / "out").read_text(encoding="utf-8").replace("\\", "")
    assert "could not import mypkg.broken" in text


def test_reason_after_pytest_exit(project):
    project.makepyfile(test_mylib=TESTS + "\ndef test_z():\n    import pytest\n"
                       "    pytest.exit('enough')\n")
    result = project.runpytest(ON, "--samecall-output=out")
    text = (project.path / "out").read_text() + result.stdout.str()
    assert text.count("2 calls NOT replayed: the run was stopped") == 2
    assert "time limit" not in text


def test_output_that_cannot_be_written(project):
    project.mkdir("folder")
    result = project.runpytest(ON, "--samecall-output=folder", "--samecall-report-only")
    assert result.ret == pytest.ExitCode.INTERNAL_ERROR
    result.stdout.fnmatch_lines(["ERROR: cannot write *folder*"])


def test_output_is_relative_to_the_start(project):
    project.makepyfile(test_mylib=TESTS.replace(
        "def test_bad():", "def test_bad(tmp_path):\n    import os; os.chdir(tmp_path)"))
    project.runpytest_subprocess(ON, "--samecall-json=out.json")
    assert (project.path / "out.json").exists()


# --- baseline

def test_baseline(project):
    path = project.path / "base.json"
    result = project.runpytest(ON, BASELINE, "--samecall-update-baseline")
    assert result.ret == 0
    assert findings(path) == [("mylib.bad", "integer", "x")]
    result = project.runpytest(ON, BASELINE)
    assert result.ret == 0
    result.stdout.fnmatch_lines(["0 findings, 0 ignored, 1 in the baseline: *"])

    # a new finding, while an old one does not occur any more
    data = json.loads(path.read_text())
    data["findings"] = [dict(data["findings"][0], function="mylib.good")]
    path.write_text(json.dumps(data))
    result = project.runpytest(ON, BASELINE)
    assert result.ret == 1
    result.stdout.fnmatch_lines(["1 findings, 0 ignored, 0 in the baseline: *",
                                 "baseline: mylib.good:integer x no longer occurs*"])
    result = project.runpytest(ON, BASELINE, "--samecall-update-baseline")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["baseline: 1 entries written, 1 removed"])
    assert findings(path) == [("mylib.bad", "integer", "x")]


def test_baseline_of_a_partial_run(project):
    project.runpytest(ON, BASELINE, "--samecall-update-baseline")
    for extra in (["-k", "good"], ["--samecall-time=-1"], ["--samecall-checks=list"]):
        result = project.runpytest(ON, BASELINE, "--samecall-update-baseline", *extra)
        result.stdout.fnmatch_lines(["baseline: 1 entries did not occur, but this run *"])
        assert findings(project.path / "base.json") == [("mylib.bad", "integer", "x")]


SAME_FUNCTION = TESTS + """
def test_other():
    mylib.bad(np.array([[1.0, 1.0]]))
"""


@pytest.mark.parametrize("more, options", [
    ("", ["-k", "other"]),
    ("", ["test_mylib.py::test_other"]),
    ("", ["test_more.py"]),
    ("\ndef test_bad():\n    assert False\n", []),
    ("\ndef test_bad():\n    pytest.exit('enough')\n", []),
    ("\ndef test_bad():\n    pytest.exit('enough', returncode=0)\n", []),
])
@pytest.mark.parametrize("update", [True, False])
def test_only_a_complete_run_removes_entries(project, more, options, update):
    project.makepyfile(test_mylib=SAME_FUNCTION, test_more=SAME_FUNCTION.replace(
        "def test_bad", "def _unused"))
    project.runpytest_subprocess(ON, BASELINE, "--samecall-update-baseline")
    before = (project.path / "base.json").read_text()
    assert "mylib.bad" in before
    if more:  # the call with the finding is gone
        project.makepyfile(test_mylib="import pytest\n" + SAME_FUNCTION.replace(
            "def test_bad", "def _unused") + more)
    result = project.runpytest_subprocess(
        ON, BASELINE, *options, *["--samecall-update-baseline"] * update)
    assert (project.path / "base.json").read_text() == before
    result.stdout.no_fnmatch_line("*no longer occurs*")


def test_broken_baseline(project):
    (project.path / "base.json").write_text("[]")
    assert project.runpytest(ON, BASELINE).ret == pytest.ExitCode.USAGE_ERROR


# --- exit status, alone and with two workers

GOOD_ONLY = TESTS.split("def test_bad")[0] + "def test_good" + TESTS.split("def test_good")[1]
STATUS = [  # tests, options, expected status alone, with xdist
    ("finding", TESTS, [], 1, 1),
    ("report only", TESTS, ["--samecall-report-only"], 0, 0),
    ("clean", GOOD_ONLY, [], 0, 0),
    ("failed", GOOD_ONLY + FAILING, [], 1, 1),
    ("failed, report only", TESTS + FAILING, ["--samecall-report-only"], 1, 1),
    ("collection error", TESTS + "\nimport nosuchthing\n", [], 2, 1),
    ("continue after it", TESTS + "\nimport nosuchthing\n",
     ["--continue-on-collection-errors", "--samecall-report-only"], 1, 1),
    ("stop at first failure", FAILING.join([TESTS, ""]), ["-x"], 1, 2),
    ("no tests", "import mylib", [], 5, 5),
    ("all deselected", TESTS, ["-k", "nothing"], 5, 5),
    ("collect only", TESTS, ["--collect-only"], 0, 0),
    ("time is over", TESTS, ["--samecall-time=-1"], 0, 0),
]


@pytest.mark.parametrize("workers", [[], ["-n2"]], ids=["alone", "xdist"])
@pytest.mark.parametrize("tests, options, alone, xdist", [s[1:] for s in STATUS],
                         ids=[s[0] for s in STATUS])
def test_exit_status(project, tests, options, alone, xdist, workers):
    project.makepyfile(test_mylib=tests)
    plain = [o for o in options if "samecall" not in o]
    without = project.runpytest_subprocess(*plain, *workers)
    result = project.runpytest_subprocess(ON, *options, *workers)
    assert result.ret == (xdist if workers else alone)
    assert result.parseoutcomes() == without.parseoutcomes()
    if result.ret != 1 or "--samecall-report-only" in options:
        assert result.ret == without.ret


def test_stop_at_first_failure_still_replays(project):
    project.makepyfile(test_mylib=TESTS + FAILING)
    result = project.runpytest(ON, "-x")
    result.stdout.fnmatch_lines(["1 findings, *"])


@pytest.mark.parametrize("workers", [[], ["-n2"]], ids=["alone", "xdist"])
def test_interrupted_run(project, workers):
    project.makepyfile(test_mylib=TESTS + "\ndef test_stop():\n    raise KeyboardInterrupt\n")
    result = project.runpytest_subprocess(ON, *workers)
    assert result.ret == pytest.ExitCode.INTERRUPTED


# --- xdist

def test_xdist_gives_the_same_report(project):
    project.makepyfile(test_mylib=TESTS + """
import pytest

@pytest.mark.parametrize("n", range(1, 12))
def test_many(n):
    mylib.bad(np.arange(3.0).reshape((1,) * (n % 8) + (3,)) + n)

@pytest.mark.samecall_skip
def test_marked():
    mylib.good([1])
""")
    reports = {}
    for workers in ("0", "2"):
        result = project.runpytest_subprocess(
            ON, "-n", workers, "--samecall-json=out.json", BASELINE + workers,
            "--samecall-update-baseline")
        assert result.ret == 0
        result.assert_outcomes(passed=14)
        assert result.stdout.str().count("= samecall =") == 1
        report = json.loads((project.path / "out.json").read_text())
        report["base"] = json.loads((project.path / f"base.json{workers}").read_text())
        reports[workers] = report
    assert reports["0"]["base"]["findings"]
    assert reports["0"] == reports["2"]


def test_dist_without_workers(project):
    """``--dist`` is common in addopts, and does nothing without ``-n``."""
    project.makeini("[pytest]\naddopts = --dist loadscope")
    result = project.runpytest_subprocess(ON, BASELINE, "--samecall-update-baseline")
    result.stdout.fnmatch_lines(["*: 2 functions, 2 calls, *"])
    assert findings(project.path / "base.json") == [("mylib.bad", "integer", "x")]
    assert project.runpytest_subprocess(ON, "-n2").ret == 1


def test_crashed_worker_is_mentioned(project):
    project.makepyfile(test_mylib=TESTS + "\ndef test_crash():\n    import os; os._exit(1)\n")
    result = project.runpytest_subprocess(ON, "-n2")
    assert result.ret == 1
    result.stdout.fnmatch_lines(["worker gw* ended without a report; *"])
