"""
run_all.py - Run the verification tests and print a pass/fail table per code and level
======================================================================================

    python verification/run_all.py                    every test (or F5 in Spyder)
    python verification/run_all.py -m "not slow"      skip the slow tests
    python verification/run_all.py kite/unit          only one folder (path inside verification/)
    python verification/run_all.py -v                 one line per test

LEVELS (one folder per level)
    system/              all codes together, through values.json
    <code>/subsystem/    one code against independent references
    <code>/module/       one package of a code, e.g. kite/model or kite/wind
    <code>/unit/         one function, e.g. geometry() or weibull_bin_probabilities()
    with <code> = wind, turbine, kite or battery

Tests use pytest: files named test_*.py holding functions named test_*() with plain assert
statements. Settings (package path, the 'slow' marker) are in pytest.ini in the repo root.

The table counts per folder: passed, failed, skipped (values not computed yet) and xfail
(known gaps: tests marked as expected to fail, with the reason in the test).
"""

import sys
from collections import defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
LEVELS = ('system', 'subsystem', 'module', 'unit')


class _Results:
    """pytest plugin: counts passed, failed, skipped and xfail tests per (code, level) folder."""

    def __init__(self):
        self.counts = defaultdict(lambda: dict(passed=0, failed=0, skipped=0, xfail=0))

    def pytest_runtest_logreport(self, report):
        if report.when == 'call' or (report.when == 'setup' and not report.passed):
            parts = Path(report.nodeid.split('::')[0]).parts      # verification/<code>/<level>/...
            code = parts[1] if len(parts) > 2 else '-'
            level = 'system' if code == 'system' else (parts[2] if len(parts) > 3 and parts[2] in LEVELS else '-')
            known_gap = hasattr(report, 'wasxfail') and report.outcome == 'skipped'
            self.counts[(code, level)]['xfail' if known_gap else report.outcome] += 1


def main(args):
    # Folders given on the command line are inside verification/; default: everything
    paths = [str(HERE / a) for a in args if not a.startswith('-') and (HERE / a).exists()]
    options = [a for a in args if str(HERE / a) not in paths]
    results = _Results()
    code = pytest.main(options + (paths or [str(HERE)]), plugins=[results])

    if code == pytest.ExitCode.NO_TESTS_COLLECTED:
        print('\nNo tests yet.')
        return 0
    order = {lv: i for i, lv in enumerate(LEVELS)}
    print(f'\n{"code":<10}{"level":<12}{"passed":>8}{"failed":>8}{"skipped":>9}{"xfail":>7}')
    for (c, lv), n in sorted(results.counts.items(), key=lambda kv: (kv[0][0] != 'system', kv[0][0],
                                                                       order.get(kv[0][1], 9))):
        print(f'{c:<10}{lv:<12}{n["passed"]:>8}{n["failed"]:>8}{n["skipped"]:>9}{n["xfail"]:>7}')
    return int(code)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
