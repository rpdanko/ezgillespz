"""
The T-cell receptor model (models/nfsim/tcr.xml, Chylek et al. 2014) for a different fraction of a cell.

The model simulates a subvolume: Fx = 0.02 of one cell (67,042 molecules). Every copy number and every bimolecular rate
constant is a parameter expression in Fx (copy numbers proportional to Fx, bimolecular constants to 1/Fx), so another
cell fraction is the same file with Fx changed and every parameter value worked out again from its expression.

  python -m ezgillespz.nf.tcr_fx 0.1 [out.xml]
"""
import math, os, re, sys

from .. import MODELS_DIR
from ..network import param_value
SRC = os.path.join(MODELS_DIR, "nfsim", "tcr.xml")
_PAR = re.compile(r'(<Parameter id="([^"]+)" type="Constant" value=")([^"]*)(" expr=")([^"]*)("/>)')


def make(fx, out=None):
    """Writes the model for cell fraction fx; returns (path, number of molecules)."""
    text = open(SRC, encoding="utf-8").read()
    env = {}

    def get(nm):
        try:
            return env[nm]
        except KeyError:
            raise NameError(nm) from None

    def sub(m):
        name, expr = m.group(2), m.group(5)
        if name == "Fx":
            expr = repr(float(fx))
        val = param_value(expr, get)                    # BioNetGen's grammar, no eval (audit 1 Dec A1)
        env[name] = val
        return m.group(1) + repr(val) + m.group(4) + expr + m.group(6)
    text = _PAR.sub(sub, text)
    # molecules at the start: the seed species' concentrations (parameter names) times their molecule counts
    molecules = 0
    for m in re.finditer(r'<Species id="S\d+"\s+concentration="([^"]+)" name="([^"]+)"', text):
        conc = param_value(m.group(1), get)
        molecules += int(round(conc)) * (m.group(2).count(".") + 1)
    if out is None:
        out = os.path.join(MODELS_DIR, "nfsim", "tcr_fx%g.xml" % fx)
    if fx != 0.02 or out != SRC:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text.replace('<model id="x_tcr">', '<model id="x_tcr_fx%g">' % fx))
    return out, molecules


if __name__ == "__main__":
    p, n = make(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
    print("%s: %d molecules" % (p, n))
