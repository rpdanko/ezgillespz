"""
A copy of the compact kernel with every array index cast to unsigned, made by rewriting compact_kernel.py's
source when asked for (the file itself is not changed).

Why: Python allows negative indices (a[-1] is the last element), so for every index that could be negative
Numba adds "if the index is below zero, add the length". The kernel never uses negative indices. An unsigned
index cannot be negative, and Numba then leaves that handling out. Results are identical.
"""
import ast, types
from . import compact_kernel as ck


_Unsigned = ck._Unsigned          # the CPU engine now uses unsigned indices by default (CpuEngine5(..., unsigned=True));
                                  # this module is kept for the before/after benchmark (benchmarks/index_bench.py)


_MADE = {}


def make(name="compact_kernel_unsigned"):
    """The module compact_kernel with unsigned indices in its kernels (build5). Same classes and functions."""
    if name not in _MADE:
        tree = ast.parse(open(ck.__file__).read())
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name == "build5":
                _Unsigned().visit(n)
        mod = types.ModuleType(name)
        mod.__file__ = ck.__file__
        mod.__package__ = ck.__package__        # the copy keeps the package's relative imports
        mod._SOURCE = ast.unparse(tree)         # variants of this copy are built from its own source
        exec(compile(ast.fix_missing_locations(tree), name, "exec"), mod.__dict__)
        _MADE[name] = mod
    return _MADE[name]
