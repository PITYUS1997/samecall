# Contributing

## Run the tests

```
python -m venv .venv
.venv/bin/python -m pip install -e ".[test]" ruff
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

On Windows the folder is `.venv\Scripts` instead of `.venv/bin`. Without the
optional packages, `tests/test_minimal.py` still tests the core.

## Rules

[DESIGN.md](DESIGN.md) says which file does what, which file may import which,
and which interfaces are fixed. In short:

1. A missed defect is better than a false alarm. A check that some correct
   functions break on purpose is not run by default.
2. Only NumPy and pytest are required. Other packages are optional and are not
   imported unless the user already did.
3. Nothing is skipped silently. Count it and show it.
4. Every feature has a test that fails without it.

## Report a false alarm

False alarms are bugs. Please include the function, the version of its library,
the line `samecall` printed, and the code from the Markdown report if there is
any.

## Add a check

Add it to `CHECKS` in `forms.py` and a sentence to `DESCRIPTIONS` in
`report.py`. Try it on a few real projects before it joins `DEFAULT_CHECKS`, and
write the numbers in the pull request.

## Release

Set the same version in `pyproject.toml` and `src/samecall/__init__.py`, date the
section in `CHANGELOG.md`, and push a tag such as `v0.1.0`.
