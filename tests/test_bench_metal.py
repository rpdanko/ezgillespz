import numpy as np
import json

from benchmarks import bench_metal
from benchmarks.bench_metal import _same, _write_json_record


def test_same_requires_each_walker_state_and_event_count_to_match():
    cpu = {"X": np.array([[1], [2], [3], [4]]), "events": np.array([10, 20, 30, 40])}
    metal = {"X": np.array([[1], [2], [9], [4]]), "events": np.array([10, 21, 30, 40])}

    assert _same(cpu, metal).tolist() == [True, False, False, True]


def test_jsonl_append_preserves_prior_benchmark_records(tmp_path):
    path = tmp_path / "bench_metal.jsonl"
    _write_json_record(path, {"run": 1})
    _write_json_record(path, {"run": 2}, append=True)

    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"run": 1}, {"run": 2}]


def test_backend_label_stays_metal_when_cuda_is_also_available(monkeypatch):
    monkeypatch.setattr(bench_metal._metal, "is_available", lambda: True)
    monkeypatch.setattr(bench_metal._metal, "device_name", lambda: "test Apple GPU")

    assert bench_metal.backend_name() == "Metal (test Apple GPU)"


def test_benchmark_covers_all_public_network_engine_kinds_and_reports_rule_gap():
    assert bench_metal.KINDS == ("generated", "compact", "species-centred", "reaction-centred")
    assert any(gap["surface"] == "root-rule" and gap["status"] == "not_run"
               for gap in bench_metal.COVERAGE_GAPS)
