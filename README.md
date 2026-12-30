# samecall

**Same numbers, different form: the answer should not change.**

`samecall` is a pytest plugin for scientific Python libraries. It watches the
calls your tests already make, repeats them with the same numbers in another
form, and reports every function whose answer changes. You write no new tests.

```
pytest --samecall=mylib.calc
```
```
================================ samecall ================================
mylib.calc.profile [integer] temperature: 295.28255 became 295.15
1 findings, 0 ignored: 42 functions, 118 calls, 604 comparisons
```

## What it checks

| Check | Question |
|---|---|
| `integer` | Is `[20, 15]` treated like `[20.0, 15.0]`? |
| `list` | Is a list treated like the same array? |
| `readonly` | Does the function work on an array it may not write to? |
| `layout` | Does Fortran order or a view such as `x[::2]` give the same answer? |
| `series` | Is a pandas Series treated like the same array? |
| `timeunit` | Is a time index in seconds treated like one in nanoseconds? |
| `mutation` | Is the caller's input left unchanged? |

These run by default. The others are off, because some correct functions fail
them: `float32`, `scalar`, `elementwise`, `order`, `nan`, `timezone`, `index` and
`byteorder`. Try them with `--samecall-checks=+order`. `byteorder` can crash
Python if compiled code does not handle such arrays.

It understands NumPy arrays, masked arrays, pandas, xarray, polars, SciPy sparse
matrices and pint quantities. Only NumPy and pytest are required.

## Real examples

MetPy 1.7.1, the same sounding with temperatures in whole °C, once stored as
floats and once as integers. No error, no warning:

```
surface_based_cape_cin   floats: CIN = -126.82 J/kg
                         integers: CIN = -113.29 J/kg
```

SciPy 1.18.1, an integer matrix in Fortran order (fixed in the development
version):

```python
A = np.array([[1, 2], [3, 4]]).T
P, L, U = scipy.linalg.lu(A)
P @ L @ U                 # [[12, 17], [2, 4]], but A is [[1, 3], [2, 4]]
```

## Trial on real projects

Run on the projects' own tests with the default checks, 2026-12-30:

| Project | Calls | Comparisons | Findings | Marked "may be intended" |
|---|---|---|---|---|
| MetPy 1.7.1 (`calc`) | 395 | 2979 | 14 | 5 |
| pvlib (development version) | 708 | 4091 | 2 | 0 |
| SciPy 1.18.1 (5 modules) | 5714 | 27280 | 22 | 9 |
| scikit-learn 1.10.0 (part) | 788 | 3468 | 7 | 0 |
| PyWavelets 1.8.0 | 312 | 860 | 5 | 0 |
| astropy 8.0.3 (`stats`, `convolution`) | 218 | 885 | 1 | 0 |
| statsmodels 0.15.0 (part) | 487 | 1447 | 0 | 0 |
| networkx 3.7 (part) | 254 | 30 | 0 | 0 |

- **Not every finding is a defect.** Several were confirmed separately with a small
  script; the rest have not all been examined.
- The filters against false alarms were tuned on these projects, so expect more
  noise elsewhere.
- All 47,266 tests in 214 files ended the same with and without `samecall`.
- On 640 calls of functions believed to be correct, 5 gave a finding. Of 73
  functions with a planted defect, 66 were found.

## Use

Not on PyPI yet. From a checkout, with Python 3.11 or later:

```
pip install -e .
pytest --samecall=mylib.calc --samecall=mylib.stats
```

No tests? The examples in the docstrings can be used instead:

```
python -m samecall mylib.calc
```

| Option | Meaning |
|---|---|
| `--samecall=MODULE` | check the public functions of this module; repeatable |
| `--samecall-recursive` | also its public submodules |
| `--samecall-checks=A,B` | names, `default`, `all`, or `+name` to add one |
| `--samecall-select`, `--samecall-exclude` | choose functions by pattern |
| `--samecall-compiled` | also compiled functions, see the limits |
| `--samecall-max-examples=N` | calls kept per function, default 6 |
| `--samecall-time=SECONDS` | time limit for the replay, default 60 |
| `--samecall-report-only` | report, but do not fail the run |
| `--samecall-baseline=FILE` | fail only on findings that are not in the file |
| `--samecall-update-baseline` | write the present findings to that file |
| `--samecall-format`, `--samecall-output` | text, Markdown, JSON, SARIF or JUnit |

`pytest -v` adds runnable code to a finding where possible. Test classes,
`unittest` tests and `pytest-xdist` work.

Accept a finding that is intended in `pytest.ini`:

```ini
[pytest]
samecall_ignore =
    mylib.filters.smooth:integer   # returns the input dtype by design
```

`@pytest.mark.samecall_skip` leaves out the calls of one test. One call can also
be checked directly:

```python
from samecall import check_call
check_call(np.insert, (np.array([1.0, 2.0]), 0, 1.5))
```

## Safety

Functions are called again several times, after the test has ended.

- While a call is repeated, Python code cannot write or delete files, start
  programs or use the network. Such calls are counted as skipped.
- Calls made while `monkeypatch` or `unittest.mock` replaced something are not
  repeated.
- **This is a safety net, not a sandbox.** Compiled libraries such as h5py and
  pyarrow, files that are already open, and `ctypes` get past it. A replacement
  made by hand (`shutil.rmtree = fake`) is not noticed. Do not point `samecall` at
  modules whose job is to change something outside Python.

## Limits

- **A finding is a question, not a verdict.** Some functions depend on the input
  type on purpose. Check each one by hand before you report it anywhere.
- No finding does not mean no defect. Only functions that your tests call directly
  are checked, with the values they use, and the report lists what was left out.
- It needs pytest. Suites that only run with another tool are not supported.
- For the `integer` check the example values are rounded first.
- Text results, and lists or dicts that grow, are not compared.
- Compiled functions are left out unless you ask for them. They need a stand-in,
  which can disturb tests that compare identity or the origin of warnings.
- `partialmethod`, `singledispatchmethod` and other callable objects are not covered.
- An endless loop in a repeated call is stopped in Python code from 3.12 on, but not
  in compiled code. On Python 3.11 recording is also slower.
- Tested on Windows with Python 3.11, 3.13 and 3.14. Linux and macOS have not been
  tested yet.

## License

MIT
