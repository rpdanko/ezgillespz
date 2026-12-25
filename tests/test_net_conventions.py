"""Parameter-name conventions of the development engine that the package's NetModel must not misread:
a rate that is exactly a parameter named inst_* is an instantaneous reaction - refused, since read as a
constant it is a different model; nv_* is a volume-free rate - kept as a constant and given volume class 0 by growth."""
import numpy as np
import pytest

from ezgillespz import network as nbm
from ezgillespz.growth import volume_classes

_NET = """
begin parameters
  1 %s 1000.0
  2 kd 1.0
end parameters
begin species
  1 A() 3
  2 B() 3
  3 C() 0
end species
begin reactions
  1 1,2 3 %s
  2 3 0 kd
end reactions
"""


def test_inst_rate_is_refused():
    with pytest.raises(ValueError, match="instantaneous"):
        nbm.NetModel(_NET % ("inst_cx", "inst_cx"), "inst_probe")


def test_other_parameter_names_are_constants():
    m = nbm.NetModel(_NET % ("kcx", "kcx"), "plain")
    assert m.rates[0] == 1000.0 and not m.volume_free.any()
    assert list(volume_classes(m)) == [1, 0]


def test_nv_rate_is_a_constant_with_volume_class_0():
    m = nbm.NetModel(_NET % ("nv_cx", "nv_cx"), "nv_probe")
    assert m.rates[0] == 1000.0
    assert list(m.volume_free) == [True, False]
    assert list(volume_classes(m)) == [0, 0]
