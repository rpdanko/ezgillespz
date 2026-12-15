"""Reaction-centred kernel (build2 / walk2): a firing that empties three or more species at once must not leave a
stale positive rate on a reaction whose partner it emptied (adversarial review 16 Nov 2026). The
kernel kept only two "just ran out" registers, so with A=B=C=D=1, R1 A+B+C+D->F, R2 B+C->E, R2 kept firing from
B=C=0 and drove both to -1."""
import numpy as np
import pytest

import ezgillespz as gg
from ezgillespz import network as nbm

_NET = """begin parameters
  1 k1 1.0
  2 k2 %s
end parameters
begin species
  1 A() 1
  2 B() 1
  3 C() 1
  4 D() 1
  5 E() 0
  6 F() 0
end species
begin reactions
  1 %s 6 k1
  2 2,3 5 k2
end reactions
"""


@pytest.mark.parametrize("r1", ["1,2,3,4", "1,2,3"])
@pytest.mark.parametrize("kind", ["reaction-centred", "species-centred", "compact", "generated"])
def test_no_negative_counts_after_multi_empty(kind, r1):
    m = nbm.NetModel(_NET % ("1e-3", r1), "four_empty")
    m.set_scale(40)
    o = gg.make_engine(m, kind, "cpu").segment(gg.tile(m.x0, 1000), 7, 50.0)
    assert (o["X"] >= 0).all(), "%d walkers with a negative count" % int((o["X"] < 0).any(axis=1).sum())
    assert o.get("consistent", True) is True
