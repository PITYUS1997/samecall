# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project uses [semantic versioning](https://semver.org/).

## [Unreleased]

First release, planned as 0.1.0.

### Added

- `pytest --samecall=MODULE`: records the calls that the tests make, repeats them
  with the same numbers in another form, and reports changed answers.
- `python -m samecall MODULE`: does the same with the calls in docstring examples,
  for projects without tests.
- `check_call` for checking one call directly.
- Reports as text, Markdown, JSON, SARIF and JUnit.
- Runnable code for a finding, if its values are short enough.
- Repeated calls cannot write files, start programs or use the network from Python
  code, and calls made while something was mocked are not repeated.
- A baseline file, and patterns to select or leave out functions.
