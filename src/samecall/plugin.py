"""pytest plugin: record the calls the tests make, then replay them."""
import json
import sys
import types
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from . import __version__
from .forms import CHECKS, DEFAULT_CHECKS
from .recording import Recorder, Result, merge
from .report import FORMATS, render


def pytest_addoption(parser):
    group = parser.getgroup("samecall")
    group.addoption("--samecall", action="append", default=[], metavar="MODULE",
                    help="check the public functions of this module (repeatable)")
    group.addoption("--samecall-recursive", action="store_true",
                    help="cover the public submodules as well")
    group.addoption("--samecall-checks", metavar="A,B",
                    help="checks to run: names, 'default', 'all', or '+name' to add "
                         "one to the default")
    group.addoption("--samecall-select", action="append", default=[], metavar="PATTERN",
                    help="only functions with a matching name; '+PATTERN' adds functions "
                         "that are left out by default, such as '+get_*' (repeatable)")
    group.addoption("--samecall-exclude", action="append", default=[], metavar="PATTERN",
                    help="leave out functions with a matching name (repeatable)")
    group.addoption("--samecall-compiled", action="store_true",
                    help="also record compiled functions and functools.partial objects; "
                         "puts a stand-in in their place, which can disturb tests that "
                         "compare identity or the origin of warnings")
    group.addoption("--samecall-max-examples", type=int, default=6, metavar="N",
                    help="different calls to keep per function (default: 6)")
    group.addoption("--samecall-time", type=float, default=60, metavar="SECONDS",
                    help="stop replaying after this time (default: 60)")
    group.addoption("--samecall-report-only", action="store_true",
                    help="do not fail the run because of findings")
    group.addoption("--samecall-baseline", metavar="FILE",
                    help="fail only on findings that are not in FILE")
    group.addoption("--samecall-update-baseline", action="store_true",
                    help="write the present findings to the baseline file")
    group.addoption("--samecall-format", choices=FORMATS, default="text",
                    help="format of the report (default: text)")
    group.addoption("--samecall-output", metavar="FILE",
                    help="write the report to FILE instead of the terminal")
    group.addoption("--samecall-json", metavar="FILE", help="write findings to FILE")
    parser.addini("samecall_checks", "checks to run, as in --samecall-checks",
                  type="args", default=["default"])
    parser.addini("samecall_ignore", "accepted findings, as function:check or "
                  "function:check:argument; * and ? are allowed",
                  type="linelist", default=[])
    parser.addini("samecall_select", "as --samecall-select", type="linelist", default=[])
    parser.addini("samecall_exclude", "as --samecall-exclude", type="linelist",
                  default=[])


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "samecall_skip: do not record the calls of this test for samecall")
    if config.getoption("samecall") and not config.option.collectonly:
        config.pluginmanager.register(SamecallPlugin(config), "samecall-recorder")


def _lines(config, name):
    """The entries of an ini option without comments."""
    entries = (line.split("#")[0].strip() for line in config.getini(name))
    return [entry for entry in entries if entry]


def parse_checks(words):
    """Turn words such as 'default', 'all', 'order' and '+order' into check names."""
    words = " ".join(words).replace(",", " ").split()
    groups = {"default": DEFAULT_CHECKS, "all": CHECKS}
    unknown = {w.removeprefix("+") for w in words} - set(CHECKS) - set(groups)
    if unknown or not words:
        raise pytest.UsageError(
            f"unknown samecall checks: {sorted(unknown)}; "
            f"use default, all, or some of {', '.join(CHECKS)}")
    if all(w.startswith("+") for w in words):
        words = ["default", *words]
    chosen = set()
    for word in words:
        word = word.removeprefix("+")
        chosen.update(groups.get(word, (word,)))
    return tuple(c for c in CHECKS if c in chosen)


# Fixtures and markers of plugins that replace something in their own way.
REPLACING_FIXTURES = {
    "aioresponses", "class_mocker", "freezer", "fs", "fs_class", "fs_module",
    "fs_session", "httpx_mock", "mocked_aws", "mocker", "module_mocker",
    "package_mocker", "requests_mock", "respx_mock", "session_mocker", "time_machine",
    "vcr", "vcr_cassette"}
REPLACING_MARKERS = {"freeze_time", "respx", "responses", "time_machine", "vcr"}


def _replaces(item):
    """mocker uses unittest.mock and is seen there, so it is no reason on its own."""
    fixtures = {f for f in REPLACING_FIXTURES if not f.endswith("mocker")}
    return (not fixtures.isdisjoint(getattr(item, "fixturenames", ()))
            or any(item.get_closest_marker(name) for name in REPLACING_MARKERS))


def _identity(finding):
    return finding.function, finding.check, finding.argument


def _read_baseline(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {(f["function"], f["check"], f["argument"]) for f in data["findings"]}
    except FileNotFoundError:
        raise pytest.UsageError(f"--samecall-baseline: {path} does not exist; create it "
                                "with --samecall-update-baseline") from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise pytest.UsageError(
            f"--samecall-baseline: cannot read {path}: {error!r}") from None


class SamecallPlugin:
    """One object per process: alone, as an xdist worker, or as the xdist controller."""

    def __init__(self, config):
        self.config = config
        option = config.getoption
        self.worker = hasattr(config, "workerinput")
        cli = option("samecall_checks")
        self.checks = parse_checks([cli] if cli is not None
                                   else config.getini("samecall_checks"))
        self.max_examples = option("samecall_max_examples")
        if self.max_examples < 1:
            raise pytest.UsageError("--samecall-max-examples must be at least 1")
        # relative to where pytest was started; tests may change the directory
        self.start = Path(config.invocation_params.dir)
        self.baseline_path = self._path("samecall_baseline")
        self.update = option("samecall_update_baseline")
        if self.update and not self.baseline_path:
            raise pytest.UsageError(
                "--samecall-update-baseline needs --samecall-baseline=FILE")
        self.baseline = set()
        if self.baseline_path and not (self.update and not self.baseline_path.exists()):
            self.baseline = _read_baseline(self.baseline_path)

        self.recorder = Recorder(
            option("samecall"), recursive=option("samecall_recursive"),
            select=option("samecall_select") + _lines(config, "samecall_select"),
            exclude=option("samecall_exclude") + _lines(config, "samecall_exclude"),
            max_examples=self.max_examples, compiled=option("samecall_compiled"))
        self.parts = []
        self.positions = {}
        self.marked = 0
        self.ran = 0
        self.deselected = 0
        self.result = None  # stays None if there is nothing to report
        self.ignored = 0
        self.known = 0
        self.stopped_functions = set()
        self.notes = []
        self.errors = []  # these fail the run, also with --samecall-report-only

    @property
    def controller(self):
        """Whether xdist runs the tests elsewhere. ``--dist`` alone does not say so."""
        return not self.worker and self.config.pluginmanager.hasplugin("dsession")

    def _path(self, name):
        value = self.config.getoption(name)
        return self.start / value if value else None

    # --- recording

    # Patch only after collection: some projects look functions up by identity
    # while their test modules are being imported.
    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        if self.controller:
            return
        self.positions = {item: i for i, item in enumerate(session.items)}
        tests = [item.module for item in session.items if getattr(item, "module", None)]
        containers = []
        for item in session.items:
            if hasattr(item, "callspec"):
                containers.append(item.callspec.params)
            if hasattr(item, "dtest") and hasattr(item.dtest, "globs"):
                containers.append(item.dtest.globs)
        try:
            self.recorder.install(tests + self._helper_modules(), containers)
        except KeyboardInterrupt:
            raise
        except BaseException as error:  # a module may call sys.exit
            raise pytest.UsageError(
                f"--samecall={','.join(self.recorder.modules)}: "
                f"{type(error).__name__}: {error}") from error
        if not self.recorder.known:
            self.recorder.restore()
            why = "; ".join(f"{reason}: {len(labels)}"
                            for reason, labels in self.recorder.skipped.items())
            raise pytest.UsageError(
                f"--samecall={','.join(self.recorder.modules)}: no function to check"
                + (f" ({why})" if why else "")
                + "; see --samecall-recursive, --samecall-select, --samecall-compiled")

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def _helper_modules(self):
        """Other modules of the project, such as conftest files."""
        root = self.config.rootpath
        helpers = []
        for module in list(sys.modules.values()):
            file = (getattr(module, "__file__", None)
                    if isinstance(module, types.ModuleType) else None)
            if (isinstance(file, str) and "site-packages" not in file
                    and Path(file).is_relative_to(root)):
                helpers.append(module)
        return helpers

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        self.recorder.next_test(self.positions.get(item, 0), _replaces(item))
        active = self.recorder.active
        if item.get_closest_marker("samecall_skip") is not None:
            self.marked += 1
            self.recorder.active = False
        try:
            result = yield
            self.ran += 1  # not if pytest.exit() ends it
            return result
        finally:
            self.recorder.active = active

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node, error):
        """xdist, in the controller: a worker is done."""
        text = getattr(node, "workeroutput", {}).get("samecall")
        if text is None:
            self.notes.append(f"worker {node.gateway.id} ended without a report; "
                              "the calls of its tests are missing")
            return
        part = json.loads(text)
        if "error" in part:
            self.errors.append(f"worker {node.gateway.id}: {part['error']}")
        else:
            self.parts.append(part)

    # --- replaying

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session):
        status = session.exitstatus
        # pytest.exit() can set any number
        stopped = status not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED,
                                 pytest.ExitCode.NO_TESTS_COLLECTED)
        try:
            self.recorder.restore()
            if status == pytest.ExitCode.USAGE_ERROR:
                return
            if not self.controller:
                part = self.recorder.replay(
                    self.checks, self.config.getoption("samecall_time"), run=not stopped)
                self.parts = [{**part, "marked": self.marked, "ran": self.ran,
                               "deselected": self.deselected}]
            if self.worker:
                self.config.workeroutput["samecall"] = json.dumps(self.parts[0])
                return
            self.result = merge(self.parts, self.max_examples)
            self.marked = sum(part["marked"] for part in self.parts)
            # xdist workers finish their work before the controller stops
            stopped = stopped and not (self.controller and self.parts)
            complete = (
                status == pytest.ExitCode.OK and not session.testsfailed
                and not any(part["deselected"] for part in self.parts)
                and sum(part["ran"] for part in self.parts) >= session.testscollected
                and not self._only_some_files())
            self._judge(stopped, complete)
        except Exception as error:
            text = f"internal error: {type(error).__name__}: {error}"
            if self.worker:
                self.config.workeroutput["samecall"] = json.dumps({"error": text})
                return
            self.errors.append(text)
            self.result = self.result or Result()
        if status not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            return
        if self.result.interrupted:
            session.exitstatus = pytest.ExitCode.INTERRUPTED
        elif status == pytest.ExitCode.OK:
            if self.errors:
                session.exitstatus = pytest.ExitCode.INTERNAL_ERROR
            elif self.result.findings and not self.config.getoption(
                    "samecall_report_only"):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_unconfigure(self):
        self.recorder.restore()

    def _only_some_files(self):
        """Files or single tests were named on the command line."""
        source = getattr(self.config, "args_source", None)
        return getattr(source, "name", "ARGS") == "ARGS" and any(
            "::" in arg or arg.endswith(".py") for arg in map(str, self.config.args))

    def _judge(self, stopped, complete):
        """Take out accepted findings and write the files."""
        result = self.result
        self.notes += result.notes
        if stopped or result.interrupted:
            # the reports explain not_replayed with the time limit
            self.notes.append(f"{len(result.not_replayed)} calls NOT replayed: "
                              "the run was stopped")
            self.stopped_functions = set(result.not_replayed)
            result.not_replayed = []
        elif not result.functions:
            self.notes.append("WARNING: nothing was checked, because the tests of this run "
                              f"called none of the {result.covered} covered functions "
                              "in a way that could be repeated")
        kept, accepted = self._apply_ignore(result.findings)
        self.ignored = len(accepted)
        if self.baseline_path:
            kept = self._apply_baseline(kept, accepted, stopped, complete)
        result.findings = kept
        for option, fmt in (("samecall_json", "json"),
                            ("samecall_output", self.config.getoption("samecall_format"))):
            path = self._path(option)
            if path:
                self._write(path, self._render(fmt))

    def _apply_ignore(self, findings):
        kept, accepted, used = [], [], set()
        patterns = _lines(self.config, "samecall_ignore")
        for finding in findings:
            names = (finding.key, f"{finding.key}:{finding.argument}")
            hits = {p for p in patterns for n in names
                    if fnmatchcase(n, p if ":" in p else p + ":*")}
            used |= hits
            (accepted if hits else kept).append(finding)
        for pattern in dict.fromkeys(patterns):
            if pattern in used:
                continue
            function = pattern.split(":")[0]
            called = any(fnmatchcase(f, function) for f in self.result.functions)
            self.notes.append(f"samecall_ignore: {pattern} matches nothing" + (
                "" if called else " (no such function was replayed in this run)"))
        return kept, accepted

    def _apply_baseline(self, findings, accepted, stopped, complete):
        checked = (self.result.functions - set(self.result.not_replayed)
                   - self.stopped_functions)
        present = {_identity(f) for f in findings}
        missing = self.baseline - present - {_identity(f) for f in accepted}
        # only a complete run can show that a finding is gone
        gone = {e for e in missing
                if complete and e[0] in checked and e[1] in self.checks}
        unknown = missing - gone
        if unknown:
            self.notes.append(f"baseline: {len(unknown)} entries did not occur, but this "
                              "run did not check everything")
        if self.update and stopped:
            self.notes.append("baseline: not updated, the run stopped early")
        elif self.update:
            entries = sorted(present | unknown)
            self._write(self.baseline_path, json.dumps({"version": 1, "findings": [
                dict(zip(("function", "check", "argument"), e)) for e in entries]},
                indent=2) + "\n")
            self.notes.append(f"baseline: {len(entries)} entries written, "
                              f"{len(gone)} removed")
            self.baseline = present
        else:
            self.notes += [f"baseline: {f}:{c} {a} no longer occurs; remove it with "
                           "--samecall-update-baseline" for f, c, a in sorted(gone)]
        self.known = len(present & self.baseline)
        return [f for f in findings if _identity(f) not in self.baseline]

    def _render(self, fmt):
        skipped = dict(self.result.skipped)
        if self.marked:
            skipped["tests marked samecall_skip"] = self.marked
        meta = {"functions": len(self.result.functions), "ignored": self.ignored,
                "baseline": self.known, "not_replayed": len(self.result.not_replayed),
                "skipped": skipped, "version": __version__, "root": str(self.config.rootpath),
                "notes": self.notes + [f"ERROR: {error}" for error in self.errors]}
        return render(self.result.findings, self.result.stats, meta, fmt)

    def _write(self, path, text):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError as error:
            self.errors.append(f"cannot write {path}: {error}")

    # --- terminal

    def pytest_terminal_summary(self, terminalreporter):
        if self.result is None or self.worker:
            return
        out = terminalreporter
        out.section("samecall")
        fmt = self.config.getoption("samecall_format")
        if fmt != "text" and not self.config.getoption("samecall_output"):
            for line in self._render(fmt).splitlines():
                out.line(line)
        else:
            self._print(out, verbose=self.config.option.verbose > 0)
        for error in self.errors:
            out.line(f"ERROR: {error}", red=True)

    def _print(self, out, verbose):
        def names(labels):
            labels = list(dict.fromkeys(labels))
            shown = labels if verbose else labels[:4]
            more = f", and {len(labels) - len(shown)} more" if labels[len(shown):] else ""
            return ", ".join(shown) + more

        result = self.result
        previous = None
        for f in result.findings:
            if not verbose:
                out.line(str(f))
                continue
            if f.function != previous:
                out.line(f.function, bold=True)
                previous = f.function
            out.line(f"  [{f.check}] {f.argument}: {f.detail}")
            for line in f.snippet.splitlines():
                out.line(f"      {line}".rstrip())
        known = f", {self.known} in the baseline" if self.baseline_path else ""
        compared = sum(result.stats[c] for c in CHECKS)
        out.line(f"{len(result.findings)} findings, {self.ignored} ignored{known}: "
                 f"{len(result.functions)} functions, {result.stats['calls']} calls, "
                 f"{compared} comparisons")
        if result.not_replayed:
            out.line(f"{len(result.not_replayed)} calls NOT replayed: time limit reached, "
                     f"raise --samecall-time ({names(result.not_replayed)})")
        for note in self.notes:
            out.line(note)
        for reason, labels in result.skipped.items():
            out.line(f"{reason}: {len(labels)} ({names(labels)})")
        if self.marked:
            out.line(f"tests marked samecall_skip: {self.marked}")
        for name, n in sorted(result.stats.items()):
            if ":" in name and n:
                out.line(f"{name}: {n} calls")
