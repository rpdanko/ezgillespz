"""network.pick_device: an all-digit GPU name ('5070') is matched against the device names, not read as an index.

Found in testing: --device 5070 selected GPU number 5070 and cuda.select_device raised
IndexError, which scripts that catch it logged as 'no GPU'. No GPU is needed: cuda is replaced by a stand-in.
"""
import types

import pytest

from ezgillespz import network


def fake_cuda(monkeypatch, names):
    chosen = []
    gpus = [types.SimpleNamespace(name=n.encode()) for n in names]
    monkeypatch.setattr(network, "cuda", types.SimpleNamespace(gpus=gpus, select_device=chosen.append))
    return chosen


@pytest.mark.parametrize("want, names, idx", [
    ("5070", ["NVIDIA GeForce RTX 5070 Ti"], 0),                       # a model number on a one-GPU machine
    ("5060", ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060"], 1),
    ("0", ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060"], 0),  # small digit strings still index
    ("1", ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060"], 1),
    (1, ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060"], 1),
    ("rtx 5070", ["NVIDIA GeForce RTX 5060", "NVIDIA GeForce RTX 5070 Ti"], 1),
    (None, ["NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5060"], 1),  # default prefers a 5060
    (None, ["NVIDIA GeForce RTX 5070 Ti"], 0),
])
def test_pick_device(monkeypatch, want, names, idx):
    chosen = fake_cuda(monkeypatch, names)
    got, seen = network.pick_device(want)
    assert got == idx and chosen == [idx] and seen == names
