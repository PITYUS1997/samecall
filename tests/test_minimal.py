"""The core with nothing but NumPy and pytest installed.

The other tests of the core import the optional packages.
"""
import subprocess
import sys

import numpy as np
import pytest

from samecall import check_call
from samecall.forms import CHECKS

X = np.array([3.5, 1.25, 7.75, 2.0])
OPTIONAL = ("pandas", "pint", "polars", "scipy", "xarray")


def keep_dtype(x):
    result = np.zeros_like(np.asarray(x))
    result[...] = 1.5
    return result


def double(x):
    return x * 2


def write_first(x):
    x[0] = 0
    return 1.0


def memory_order(x):
    return x.ravel(order="K").copy()


@pytest.mark.parametrize(("function", "value", "check"), [
    (keep_dtype, X, "integer"),
    (double, X, "list"),
    (write_first, X, "readonly"),
    (write_first, X, "mutation"),
    (memory_order, np.arange(6.0).reshape(2, 3), "layout"),
])
def test_default_checks_find_a_defect(function, value, check):
    before = value.copy()
    (finding,) = check_call(function, (value,), checks=[check])
    assert (finding.check, finding.argument) == (check, "x")
    np.testing.assert_array_equal(value, before)


@pytest.mark.parametrize("function", [np.sin, np.mean, np.cumsum, np.sort])
def test_all_checks_run_on_correct_functions(function):
    default = check_call(function, (X,))
    assert default == []
    check_call(function, (X,), checks=CHECKS)


def test_optional_packages_are_not_needed():
    code = (
        "import sys\n"
        f"for name in {OPTIONAL}: sys.modules[name] = None  # importing them now fails\n"
        "import numpy as np\n"
        "from samecall import CHECKS, check_call\n"
        "x = np.array([1.0, 2.0, 4.0])\n"
        "print(sorted({f.check for f in check_call(np.insert, (x, 0, 0.5))}))\n"
        "check_call(np.cumsum, (x,), checks=CHECKS)\n")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            check=False)
    assert result.stdout.strip() == "['integer']", result.stderr
