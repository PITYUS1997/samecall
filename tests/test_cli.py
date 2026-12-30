import json
import logging
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import samecall
from samecall import cli
from samecall.forms import CHECKS, DEFAULT_CHECKS

LIBRARY = '''
"""A library.

>>> module_level(np.array([1.0]))
array([2.])
"""
import numpy as np


def module_level(x):
    return np.asarray(x) * 2


def bad(x):
    """
    >>> import numpy as np
    >>> bad(np.array([1.0, 2.0, 4.0]))[0] > 2
    True
    """
    return np.insert(x, 0, x.mean())


def good(x):
    """
    >>> from mylib import good
    >>> for i in range(2):
    ...     good(np.array([1.0]))
    """
    return np.asarray(x) * 2


def breaks(x):
    """
    >>> undefined_name
    >>> raise SystemExit
    >>> breaks(np.array([1.0]))
    >>> int("a")
    Traceback (most recent call last):
    ValueError: expected
    >>> breaks(1 / 0)  # doctest: +SKIP
    """
    return 1.0


def no_example(x):
    return x


def write_file(x):
    """
    >>> _ = open("left_behind.txt", "w").write("x")
    >>> write_file(1.0)
    """


class Thing:
    """
    >>> Thing().method()
    """

    def method(self):
        """
        >>> only_in_method(np.array([1.0, 2.0]))
        """


def only_in_method(x):
    return float(np.sum(x))
'''


@pytest.fixture
def library(tmp_path):
    (tmp_path / "mylib.py").write_text(LIBRARY)
    (tmp_path / "clean.py").write_text(
        'def twice(x):\n    """\n    >>> twice(1.0)\n    """\n    return x * 2\n')
    (tmp_path / "broken.py").write_text("print('noise')\nraise RuntimeError('no luck')\n")
    (tmp_path / "empty.py").write_text("x = 1\n")
    package = tmp_path / "package"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from ._private import shared\ndef top(x): return x\n")
    (package / "_private.py").write_text(
        'def shared(x):\n    """\n    >>> shared(1.5)\n    """\n    return int(x) / 2\n')
    (package / "sub.py").write_text(
        "from ._private import shared\n"
        'def inner(x):\n    """\n    >>> inner(2.0)\n    """\n    return x / 2\n')
    (package / "failing.py").write_text("import nosuchmodule\n")
    (package / "test_something.py").write_text("raise RuntimeError\n")
    return tmp_path


def run(folder, *options):
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, "-m", "samecall", *options], cwd=folder,
                          capture_output=True, text=True, encoding="utf-8",
                          env=environment, check=False)


def report(folder, *options):
    result = run(folder, *options, "--format", "json")
    assert result.returncode in (0, 1), result.stderr
    return json.loads(result.stdout)


def test_findings_give_exit_code_1(library):
    result = run(library, "mylib")
    assert result.returncode == 1, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].startswith("mylib.bad [integer] x: ")
    assert "1 findings, 0 ignored: 5 functions, 5 calls," in result.stdout
    assert "functions without a usable example: 1" in lines
    assert "functions skipped because of their name: 1" in lines
    assert "examples marked +SKIP: 1" in lines
    assert "docstrings with a failing example: 1" in lines
    # the unknown name and the exit, but not the documented error
    assert "examples that failed: 2" in lines
    # nothing was written to the project
    assert not (library / "left_behind.txt").exists()


def test_failing_docstrings_are_named(library):
    skipped = report(library, "mylib")["skipped"]
    (failure,) = skipped["docstrings with a failing example"]
    assert failure.startswith("mylib.breaks: NameError")


def test_snippet_reproduces_the_finding(library):
    (finding,) = report(library, "mylib")["findings"]
    result = subprocess.run([sys.executable, "-c", finding["snippet"]], cwd=library,
                            env={**os.environ, "PYTHONPATH": str(library)},
                            capture_output=True, text=True, check=True)
    first, second = result.stdout.splitlines()
    assert "2.33" in first
    assert second == "[2 1 2 4]"


def test_no_findings_give_exit_code_0(library):
    result = run(library, "clean")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("0 findings, 0 ignored: 1 functions, 1 calls,")


def test_report_only(library):
    result = run(library, "mylib", "--report-only")
    assert result.returncode == 0
    assert "1 findings" in result.stdout


@pytest.mark.parametrize(("options", "message"), [
    ((), "MODULE"),
    (("nosuchmodule",), "nosuchmodule"),
    (("broken",), "no luck"),
    (("empty",), "no public functions"),
    (("clean", "--checks", "typo"), "typo"),
    (("clean", "--checks", ""), "unknown check"),
    (("clean", "--format", "yaml"), "yaml"),
    (("clean", "--output", "missing/report.txt"), "cannot write"),
    (("clean", "--time", "soon"), "soon"),
])
def test_usage_errors_give_exit_code_2(library, options, message):
    result = run(library, *options)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


def test_help_warns_that_docstrings_are_executed(library):
    result = run(library, "--help")
    assert result.returncode == 0
    assert "executes the code in the docstrings" in result.stdout


def test_version_and_list_checks(library):
    assert run(library, "--version").stdout.strip() == f"samecall {samecall.__version__}"
    lines = run(library, "--list-checks").stdout.splitlines()
    assert [line.split()[0] for line in lines] == list(CHECKS)
    marked = {line.split()[0] for line in lines if line.endswith("(not run by default)")}
    assert marked == set(CHECKS) - set(DEFAULT_CHECKS)


def test_checks_option(library):
    stats = report(library, "mylib", "--checks", "readonly, list")["stats"]
    assert {name for name in stats if name in CHECKS} == {"readonly", "list"}
    assert cli._checks("all") == tuple(CHECKS)


def test_output_file(library):
    result = run(library, "mylib", "--format", "junit", "--output", "report.xml")
    assert (result.returncode, result.stdout) == (1, "")
    assert ET.parse(library / "report.xml").getroot().attrib["failures"] == "1"


def test_sarif_names_the_file(library):
    result = run(library, "mylib", "--format", "sarif")
    (found,) = json.loads(result.stdout)["runs"][0]["results"]
    place = found["locations"][0]["physicalLocation"]
    assert place["artifactLocation"]["uri"] == "mylib.py"


def test_time_limit_is_reported(library):
    result = run(library, "mylib", "--time", "-1")
    assert result.returncode == 0
    assert "docstrings NOT run: 7" in result.stdout
    assert "the time limit was reached" in result.stdout


def test_recursive(library):
    assert report(library, "package")["functions"] == 1
    data = report(library, "package", "--recursive")
    assert data["functions"] == 2
    assert data["skipped"]["submodules that cannot be imported"] == 1
    # offered by two modules, reported once and under the shorter name
    assert {f["function"] for f in data["findings"]} <= {"package.shared"}


def test_functions_and_state_are_restored(library, monkeypatch):
    # its own name: other tests in this process import another mylib
    (library / "mylib.py").rename(library / "restored_example.py")
    monkeypatch.syspath_prepend(library)
    monkeypatch.chdir(library)
    import restored_example
    before, state = restored_example.bad, np.random.get_state()[1].copy()
    findings, _, _ = cli.check_modules(["restored_example"])
    assert [f.key for f in findings] == ["restored_example.bad:integer"]
    assert restored_example.bad is before
    assert Path.cwd() == library
    np.testing.assert_array_equal(state, np.random.get_state()[1])


def test_recorder_counts_what_it_cannot_copy():
    recorder = cli.Recorder()

    def f(*args):
        return len(args)

    recorder.add(f, "f")
    wrapper = recorder.wrappers[f]
    recorder.recording = True
    assert wrapper(i for i in range(3)) == 1
    wrapper(np.broadcast_to(1.0, 2**45))
    wrapper(([1.0], [1.0, 2.0]))  # rows of different lengths
    wrapper(([1.0], [1.0, 2.0]))
    assert recorder.not_copied == {"f"}
    assert recorder.too_large == {"f"}
    assert [args for _, _, args, _ in recorder.pending] == [(([1.0], [1.0, 2.0]),)]


def test_recorder_ignores_calls_made_by_the_library():
    recorder = cli.Recorder()
    recorder.add(abs_value := lambda x: abs(x), "inner")
    recorder.add(lambda x: recorder.wrappers[abs_value](x), "outer")
    recorder.recording = True
    recorder.wrappers[list(recorder.functions)[1]](1.0)
    assert [name for _, name, _, _ in recorder.pending] == ["outer"]


def test_random_examples_give_the_same_data_every_time(tmp_path, monkeypatch):
    (tmp_path / "random_example.py").write_text(
        'import numpy as np\nseen = []\ndef f(x):\n    """\n'
        '    >>> f(np.random.default_rng().random() + np.random.random())\n    """\n'
        "    seen.append(x)\n    return x\n")
    monkeypatch.syspath_prepend(tmp_path)
    import random_example
    original = np.random.default_rng
    for _ in range(2):
        cli.check_modules(["random_example"], checks=("list",))
    seen = random_example.seen
    assert len(seen) >= 4
    assert len(set(seen)) == 1
    assert np.random.default_rng is original


def test_recorder_skips_views_outside_their_memory():
    recorder = cli.Recorder()

    def f(x):
        return x.shape

    recorder.add(f, "f")
    recorder.recording = True
    view = np.lib.stride_tricks.as_strided(np.zeros(4), (1_000_000,), (8,))
    assert recorder.wrappers[f](view) == (1_000_000,)
    assert recorder.not_copied == {"f"}
    assert recorder.pending == []


def test_view_outside_its_memory_in_an_example_is_counted(tmp_path):
    (tmp_path / "outside.py").write_text(
        "import numpy as np\ndef size(x):\n"
        '    """\n    >>> from numpy.lib.stride_tricks import as_strided\n'
        "    >>> size(as_strided(np.zeros(4), (1_000_000,), (8,)))\n"
        '    """\n    return x.size\n')
    skipped = report(tmp_path, "outside")["skipped"]
    assert skipped["functions with calls that cannot be copied"] == 1


def test_size_of_arrays_inside_objects():
    class Box:
        def __init__(self, content):
            self.content = content
            self.me = self

    huge = np.broadcast_to(1.0, 2**45)
    for value in (huge, [huge], {"a": huge}, Box(huge), Box([Box(huge)])):
        assert cli._size(value) >= 2**48
    assert cli._size(Box(1)) == cli._size(np.sum) == cli._size(np) == 0


def test_logging_in_examples_leaves_no_handler():
    before = logging.root.handlers[:]
    logging.root.handlers.clear()
    try:
        with cli._sandbox():
            logging.warning("this creates a handler")  # noqa: LOG015
            assert logging.root.handlers
        assert logging.root.handlers == []
    finally:
        logging.root.handlers[:] = before


@pytest.fixture
def parent(tmp_path):
    package = tmp_path / "parentlib"
    package.mkdir()
    (package / "__init__.py").write_text("from .calc import trunc, cached\n")
    (package / "calc.py").write_text(
        'import functools\nimport numpy as np\n'
        'def trunc(x):\n    """\n    >>> import parentlib\n'
        '    >>> parentlib.trunc(np.array([1.0, 2.0]))\n    """\n'
        '    x = np.array(x)\n    x[0] = 1.5\n    return x\n'
        '@functools.lru_cache\n'
        'def cached(x):\n    """\n    >>> cached(3.0)\n    >>> cached.cache_clear()\n'
        '    """\n    return x / 2 if isinstance(x, float) else x // 2\n'
        'class Table:\n    def __call__(self):\n        return 1\n'
        'table = Table()\n')
    return tmp_path


def test_calls_through_the_parent_package_and_cached_functions(parent):
    data = report(parent, "parentlib.calc")
    assert [f["key"] for f in data["findings"]] == [
        "parentlib.calc.cached:integer", "parentlib.calc.trunc:integer"]
    assert data["skipped"] == {"public callables that are not functions": 1}


def test_repeated_calls_cannot_write_or_delete(tmp_path):
    (tmp_path / "writer.py").write_text(
        'import os\nimport numpy as np\n'
        'def log(x, path):\n    """\n'
        '    >>> log(np.array([1.0, 2.0]), os.environ["LOG"])\n    """\n'
        '    with open(path, "a") as file:\n        file.write("x")\n'
        '    return np.full_like(x, 1.5)\n'
        'def careful(x, path):\n    """\n'
        '    >>> careful(np.array([1.0, 2.0]), os.environ["LOG"])\n    """\n'
        '    try:\n        open(path, "a").close()\n'
        '    except OSError:\n        return np.full_like(x, 1.5)\n    return x\n'
        'def late(x):\n    """\n    >>> late(np.array([1.0, 2.0]))\n    """\n'
        '    if len(seen) == 1:\n        import late_import\n'
        '    seen.append(1)\n    return x\nseen = []\n')
    (tmp_path / "late_import.py").write_text("")
    log = tmp_path / "log.txt"
    environment = {**os.environ, "LOG": str(log)}
    environment.pop("PYTHONDONTWRITEBYTECODE", None)
    result = subprocess.run(
        [sys.executable, "-m", "samecall", "writer", "--format", "json"], cwd=tmp_path,
        env=environment, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert log.read_text() == "x"  # by the example, not by the repeated calls
    data = json.loads(result.stdout)
    assert data["functions"] == 1
    skipped = "skipped: writes files, starts programs or uses the network"
    assert data["stats"][skipped] == 2
