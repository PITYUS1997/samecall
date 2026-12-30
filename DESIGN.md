# Design

Idea: record the calls that a project's own tests make, repeat them with the
same numbers in another form, report changed answers. A finding is a question.

| File | Job | May import |
|---|---|---|
| `compare.py` | recognise containers, flatten and compare results | - |
| `forms.py` | `CHECKS`, `DEFAULT_CHECKS`, `variants(value, checks)` | compare |
| `core.py` | `Finding`, `check_call(...)`: run, copy, mutate, filter | compare, forms, report |
| `report.py` | `make_snippet(...)`, text, markdown, JSON, SARIF, JUnit | - |
| `guard.py` | `no_side_effects()`: refuse writing, deleting, programs, network | - |
| `recording.py` | `Recorder`: watch functions, keep calls, replay them | core, guard |
| `plugin.py` | pytest options, baseline, xdist, output | recording, report |
| `cli.py` | `python -m samecall`: replay docstring examples | core, guard, report |

Fixed interfaces:

- `variants(value, checks)` yields `(check, reference, changed)`.
- `check_call(func, args=(), kwargs=None, *, name=None, checks=DEFAULT_CHECKS,
  rtol=1e-6, stats=None) -> list[Finding]`. It never raises because of the
  checked function, and never changes the caller's inputs or random state.
- `Finding(function, check, argument, detail, snippet="")`; `key` is
  `"function:check"`.
- `make_snippet(function, args, kwargs, slot, reference, changed) -> str`
  returns runnable code that shows the difference, or `""` if the values cannot
  be written as short code. `slot` is a position or a keyword.

Rules:

1. Prefer a missed defect to a false alarm. A check that some correct functions
   break on purpose is opt-in: in `CHECKS`, not in `DEFAULT_CHECKS`.
2. Only NumPy and pytest are required. Everything else is optional and is
   detected without importing it if the user has not imported it.
3. Nothing is skipped silently: count it in `stats` and show it.
4. Every feature has a test that fails without it.
5. A replay only ever runs inside `no_side_effects()`.
6. Recording must not change the outcome of any test of the checked project.
