import struct

import numpy as np
import pytest

from ezgillespz._backend import _MetalPair, _pack_metal_scalar


@pytest.mark.parametrize(
    "msl_type, value, expected",
    [
        ("ulong", np.uint64(2**63 + 7), struct.pack("<Q", 2**63 + 7)),
        ("ulong", 2**64 - 1, struct.pack("<Q", 2**64 - 1)),
        ("long", np.int64(-(2**63)), struct.pack("<q", -(2**63))),
        ("long", -1, struct.pack("<q", -1)),
        ("uint", np.uint32(0xFEDCBA98), struct.pack("<I", 0xFEDCBA98)),
        ("int", -2147483648, struct.pack("<i", -2147483648)),
        ("float", np.float64(1.25), struct.pack("<f", 1.25)),
        ("bool", True, struct.pack("<?", True)),
        ("uchar", 255, struct.pack("<B", 255)),
        ("ushort", 65535, struct.pack("<H", 65535)),
        ("short", -32768, struct.pack("<h", -32768)),
    ],
)
def test_metal_scalar_uses_declared_type(msl_type, value, expected):
    assert _pack_metal_scalar(msl_type, value) == expected


def test_metal_scalar_rejects_unknown_type():
    with pytest.raises(TypeError, match="unsupported MSL scalar type"):
        _pack_metal_scalar("half", 1.0)


def test_pair_writes_declared_mixed_scalar_types_to_owned_slots():
    class FakeMetalArray:
        def __init__(self):
            self.data = np.zeros(24, dtype=np.uint8)

        def copy_to_host(self):
            raise AssertionError("scalar writer must not read the shared buffer back")

    pair = object.__new__(_MetalPair)
    pair.s_off = {"u": 0, "i": 8, "f": 16}
    pair.s_types = {"u": "ulong", "i": "long", "f": "float"}
    storage = FakeMetalArray()
    pair._scalar_view = storage.data
    pair.scal = storage

    pair._write_scalars({"u": np.uint64(2**63 + 9), "i": -1, "f": np.float64(1.5)})

    assert storage.data[:8].tobytes() == struct.pack("<Q", 2**63 + 9)
    assert storage.data[8:16].tobytes() == struct.pack("<q", -1)
    assert storage.data[16:20].tobytes() == struct.pack("<f", 1.5)


@pytest.mark.parametrize("value", [-1, 2**64])
def test_metal_ulong_rejects_out_of_range_values(value):
    with pytest.raises(struct.error):
        _pack_metal_scalar("ulong", value)
