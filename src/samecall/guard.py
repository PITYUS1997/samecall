"""Stop repeated calls from changing anything outside the process.

A test may replace `shutil.rmtree` or a network client by a mock. When the call
is repeated later, the mock is gone. Python reports such operations through
audit events before they happen, so they can be refused.

This is a safety net, not a sandbox: compiled code that calls the operating
system directly (h5py, pyarrow, polars) does not raise audit events, and files
that are already open can still be written.
"""
import contextlib
import os
import sys
import threading

_BLOCKED = frozenset(["os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.link", "os.symlink", "os.truncate", "os.chmod", "os.chown", "os.utime", "os.setxattr", "os.removexattr", "os.kill", "os.killpg", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.startfile", "os.startfile/2", "os.fork", "os.forkpty", "os.putenv", "os.unsetenv", "os.chdir", "os.chflags", "os.lockf", "shutil.rmtree", "shutil.move", "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree", "shutil.make_archive", "shutil.unpack_archive", "shutil.chown", "subprocess.Popen", "pty.spawn", "signal.pthread_kill", "socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr", "urllib.Request", "http.client.connect", "smtplib.connect", "ftplib.connect", "imaplib.open", "poplib.connect", "telnetlib.Telnet.open", "webbrowser.open", "sqlite3.connect", "tempfile.mkstemp", "tempfile.mkdtemp", "winreg.CreateKey", "winreg.DeleteKey", "winreg.DeleteValue", "winreg.SetValue", "_winapi.CreateProcess", "_winapi.TerminateProcess", "_winapi.CreateFile", "_winapi.CreateNamedPipe"])
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_NULL = {os.devnull, "nul", "NUL"}


class BlockedOperation(PermissionError):
    """A repeated call tried to change something outside the process."""


_lock = threading.Lock()
_active = 0
_installed = False
_bytecode = False
_seen = []


def _hook(event, args):
    if not _active:
        return
    if event == "open":
        path, mode, flags = args
        # Descriptors were opened before.
        writes = (isinstance(mode, str) and set(mode) & set("wax+")) or (
            mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS)
        if isinstance(path, int) or not writes or path in _NULL:
            return
    elif event not in _BLOCKED:
        return
    _seen.append(event)
    raise BlockedOperation(f"samecall does not repeat this operation: {event}")


@contextlib.contextmanager
def no_side_effects():
    """Refuse writing files, deleting, starting programs and using the network.

    Yields a list that receives the names of the refused operations.
    """
    global _active, _bytecode, _installed
    with _lock:
        if not _installed:
            sys.addaudithook(_hook)
            _installed = True
        if not _active:
            _bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True  # a late import is no side effect
        _active += 1
    start = len(_seen)
    refused = []
    try:
        yield refused
    finally:
        with _lock:
            _active -= 1
            refused.extend(_seen[start:])
            if not _active:
                _seen.clear()
                sys.dont_write_bytecode = _bytecode
