import os, sys, warnings
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "validation")):
    if p not in sys.path:
        sys.path.insert(0, p)
np.seterr(over="ignore")
# The species-centred CPU engine's per-segment state check is opt-in for users (review of 6 Dec 2026); the suite runs
# with it on, so every test that reads out["consistent"] keeps the tripwire. EZG_CHECK_STATE=0 overrides.
os.environ.setdefault("EZG_CHECK_STATE", "1")
# The lazy dictionary's memory guard (nf.lazy_model, KNOWN_ISSUES #45) reads this process's memory, and a whole-suite
# pytest process holds what every earlier test left (18-20 GB after ~1,090 tests): on a host with <= 32 GB the guard's
# default (half of physical memory) tripped in tests that build 2-5 species. The suite runs with the guard off;
# tests/test_nf.py::test_dictionary_guard_names_compact clears this variable and checks the guard itself. It reads memory
# only, so walkers are the same with it on or off. Set EZ_LAZY_MAX_GB to run the suite with a limit.
os.environ.setdefault("EZ_LAZY_MAX_GB", "0")
warnings.filterwarnings("ignore", category=RuntimeWarning)


# Per-test watchdog (review of 6 Dec 2026): a test that runs past EZG_TEST_TIMEOUT seconds (default 1800; 0 = off)
# ends the run instead of hanging it - a clock fault in a compiled walker loops forever, and a Numba loop cannot be
# interrupted by a signal, so the process exits (faulthandler, exit=True, exit code 1). pytest captures stderr and cannot
# report a process that exits, so the test's id and every thread's traceback go to EZG_TEST_TIMEOUT_LOG (default
# <tmp>/ezgillespz_test_hang.txt).
# pytest-timeout is not a dependency; when it is installed and given --timeout it takes precedence.
import faulthandler
import tempfile
import pytest

_TIMEOUT = float(os.environ.get("EZG_TEST_TIMEOUT", "1800"))
_HANG_LOG = os.environ.get("EZG_TEST_TIMEOUT_LOG", os.path.join(tempfile.gettempdir(), "ezgillespz_test_hang.txt"))


@pytest.fixture(autouse=True)
def _ezg_test_watchdog(request):
    cfg = request.config
    if _TIMEOUT <= 0 or (cfg.pluginmanager.hasplugin("timeout") and cfg.getoption("timeout", None)):
        yield
        return
    log = open(_HANG_LOG, "w")                 # one pending timer per process: the log names the test, then the dump
    log.write("ezgillespz test watchdog: %s ran past %g s (EZG_TEST_TIMEOUT); every thread's traceback follows\n"
              % (request.node.nodeid, _TIMEOUT))
    log.flush()
    faulthandler.dump_traceback_later(_TIMEOUT, exit=True, file=log)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
        log.close()
