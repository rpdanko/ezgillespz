"""A higher Python recursion limit while numba compiles a generated walker.

numba's SSA pass (numba.core.ssa, _find_def_from_top / _find_def_from_bottom) looks for a variable's definition by calling
itself once or twice per block up the dominator tree. A walker with many functional rates is one long chain of blocks
(every rate adds the branches of its if() and a range check), so a few dozen rates (40 rates with three conditions
each) are enough for the default limit of 1,000 to end the compile in "RecursionError: maximum recursion depth
exceeded". These calls are Python to Python and use no C stack
(CPython 3.11 and later). The limit is bounded: a compile that recurses without end still stops."""
import contextlib
import sys
import threading

LIMIT = 20000                 # nf.bngl_front's parser uses the same
_lock = threading.Lock()
_open, _old = 0, 0


@contextlib.contextmanager
def deep_recursion(force=False):
    """The interpreter's recursion limit at LIMIT or above until the last open block closes. The limit belongs to the whole
    interpreter, so overlapping compiles in several threads are counted and only the last one restores it. On Python 3.10
    a Python call uses the C stack, so the limit stays as it is (a deep compile ends in RecursionError, not in a crash)
    unless force=True."""
    global _open, _old
    if sys.version_info < (3, 11) and not force:
        yield
        return
    with _lock:
        if _open == 0:
            _old = sys.getrecursionlimit()
            sys.setrecursionlimit(max(_old, LIMIT))
        _open += 1
    try:
        yield
    finally:
        with _lock:
            _open -= 1
            if _open == 0:
                sys.setrecursionlimit(_old)
