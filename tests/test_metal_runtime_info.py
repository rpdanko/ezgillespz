from ezgillespz import _metal


class _FakeRuntime:
    def mrt_device_recommended_max_working_set_size(self):
        return 123456

    def mrt_device_current_allocated_size(self):
        return 654321

    def mrt_live_buffer_bytes(self):
        return 987

    def mrt_pipeline_thread_execution_width(self, _pipe):
        return 32

    def mrt_pipeline_max_total_threads_per_threadgroup(self, _pipe):
        return 512

    def mrt_pipeline_static_threadgroup_memory_length(self, _pipe):
        return 64


def test_device_info_reports_distinct_device_and_runtime_memory(monkeypatch):
    monkeypatch.setattr(_metal, "_get_lib", lambda: _FakeRuntime())
    monkeypatch.setattr(_metal, "_get_device", lambda: 1)
    monkeypatch.setattr(_metal, "device_name", lambda: "test Apple GPU")

    assert _metal.device_info() == {
        "name": "test Apple GPU",
        "recommended_max_working_set_size": 123456,
        "current_allocated_size": 654321,
        "live_buffer_bytes": 987,
    }


def test_pipeline_info_uses_compiled_pipeline_limits(monkeypatch):
    monkeypatch.setattr(_metal, "_get_lib", lambda: _FakeRuntime())

    assert _metal.pipeline_info(42) == {
        "thread_execution_width": 32,
        "max_total_threads_per_threadgroup": 512,
        "static_threadgroup_memory_length": 64,
    }


def test_runtime_cache_does_not_load_newer_library_from_another_source(tmp_path, monkeypatch):
    from pathlib import Path
    from subprocess import CompletedProcess

    source = tmp_path / "_metal_rt.m"
    source.write_text("first ABI")
    old = tmp_path / "libmetalrt.dylib"
    old.write_text("legacy library built for a different ABI")

    def compile_runtime(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).write_bytes(source.read_bytes())
        return CompletedProcess(cmd, 0)

    monkeypatch.setattr(_metal, "_SRC", str(source))
    monkeypatch.setattr(_metal, "_LIB", str(old))
    monkeypatch.setattr(_metal.subprocess, "run", compile_runtime)

    first = Path(_metal._maybe_compile())
    assert first.read_text() == "first ABI"
    source.write_text("second ABI")
    second = Path(_metal._maybe_compile())
    assert second != first
    assert second.read_text() == "second ABI"
    assert first.read_text() == "first ABI"
