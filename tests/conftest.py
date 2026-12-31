import gc
import sys

import pytest

pytest_plugins = ["pytester"]


if sys.platform == "darwin":

    @pytest.fixture(autouse=True)
    def _gc_between_tests():
        yield
        gc.collect()
