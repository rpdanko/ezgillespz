"""repro_hash.write_atomic: a transient OSError on the write (Windows: a scanner holding the file) is retried, a reader
never sees a half-written file, and a lasting failure still raises."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import repro_hash  # noqa: E402


def test_writes_and_replaces(tmp_path):
    p = str(tmp_path / "r.json")
    repro_hash.write_atomic(p, json.dumps({"a": 1}))
    repro_hash.write_atomic(p, json.dumps({"a": 2}))
    assert json.load(open(p)) == {"a": 2}
    assert os.listdir(tmp_path) == ["r.json"]                 # no temporary file left behind


def test_transient_error_is_retried(tmp_path, monkeypatch):
    p = str(tmp_path / "r.json")
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) < 3:
            raise OSError(22, "Invalid argument", dst)       # what the gate saw
        real(src, dst)

    monkeypatch.setattr(repro_hash.os, "replace", flaky)
    repro_hash.write_atomic(p, "x", wait=0)
    assert len(calls) == 3 and open(p).read() == "x"
    assert os.listdir(tmp_path) == ["r.json"]


def test_lasting_error_raises_and_keeps_old_file(tmp_path, monkeypatch):
    p = str(tmp_path / "r.json")
    repro_hash.write_atomic(p, "old")

    def broken(src, dst):
        raise OSError(22, "Invalid argument", dst)

    monkeypatch.setattr(repro_hash.os, "replace", broken)
    with pytest.raises(OSError):
        repro_hash.write_atomic(p, "new", tries=3, wait=0)
    assert open(p).read() == "old"                            # the last good file stays whole
    assert os.listdir(tmp_path) == ["r.json"]


def test_planted_fault_no_retry_would_fail(tmp_path, monkeypatch):
    """Control: with tries=1 the same transient error is not absorbed - the retry is what the fix adds."""
    p = str(tmp_path / "r.json")
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) < 2:
            raise OSError(22, "Invalid argument", dst)
        real(src, dst)

    monkeypatch.setattr(repro_hash.os, "replace", flaky)
    with pytest.raises(OSError):
        repro_hash.write_atomic(p, "x", tries=1, wait=0)
