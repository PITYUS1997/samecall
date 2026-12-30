import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import threading

import pytest

from samecall.guard import BlockedOperation, no_side_effects


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "a.txt").write_text("old")
    return tmp_path / "keep"


@pytest.mark.parametrize("action", [
    lambda d: shutil.rmtree(d),
    lambda d: os.remove(d / "a.txt"),
    lambda d: (d / "a.txt").unlink(),
    lambda d: (d / "a.txt").write_text("new"),
    lambda d: open(d / "a.txt", "a"),
    lambda d: open(d / "a.txt", "r+"),
    lambda d: open(d / "b.txt", "x"),
    lambda d: os.open(d / "a.txt", os.O_WRONLY | os.O_TRUNC),
    lambda d: os.rename(d / "a.txt", d / "b.txt"),
    lambda d: os.replace(d / "a.txt", d / "b.txt"),
    lambda d: shutil.copy(d / "a.txt", d / "b.txt"),
    lambda d: shutil.move(d / "a.txt", d / "b.txt"),
    lambda d: (d / "sub").mkdir(),
    lambda d: os.truncate(d / "a.txt", 0),
    lambda d: tempfile.mkstemp(dir=d),
    lambda d: os.system("echo hello"),
    lambda d: os.chdir(d),
    lambda d: subprocess.run([sys.executable, "-c", ""]),
    lambda d: socket.create_connection(("127.0.0.1", 9)),
])
def test_refused_and_nothing_happens(folder, action):
    before = os.getcwd()
    with no_side_effects() as refused, pytest.raises(BlockedOperation):
        action(folder)
    assert refused
    assert os.getcwd() == before
    assert [p.name for p in folder.iterdir()] == ["a.txt"]
    assert (folder / "a.txt").read_text() == "old"


def test_reading_and_computing_are_allowed(folder):
    with no_side_effects() as refused:
        assert (folder / "a.txt").read_text() == "old"
        assert os.listdir(folder) == ["a.txt"]
        with open(os.devnull, "w") as file:
            file.write("x")
        import wave  # noqa: F401
    assert refused == []


def test_everything_is_allowed_afterwards(folder):
    with no_side_effects(), no_side_effects():
        pass
    (folder / "a.txt").write_text("new")
    assert (folder / "a.txt").read_text() == "new"


def test_other_threads_are_covered(folder):
    errors = []

    def work():
        try:
            pathlib.Path(folder / "a.txt").unlink()
        except OSError as error:
            errors.append(error)
    with no_side_effects():
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
    assert isinstance(errors[0], BlockedOperation)


def test_late_import_is_not_counted(tmp_path, monkeypatch):
    (tmp_path / "late_module.py").write_text("value = 1")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    with no_side_effects() as refused:
        import late_module
    assert late_module.value == 1
    assert refused == []
    assert not sys.dont_write_bytecode
