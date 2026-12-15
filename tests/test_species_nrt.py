"""The species-centred kernel's CPU drivers are compiled with numba's reference counting off (species_kernel._cpu_jit;
SK_NRT=1 at import builds them with it on, as before). The walker allocates nothing, so the two builds must give the
same final states, event counts and peak totals for the same seeds: run each build in its own interpreter (the flag is
read at import) and compare every array."""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CHILD = r"""
import hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import ezgillespz as gg
from ezgillespz import species_kernel as sk
out = {"nrt": sk._CPU_NRT}
for name, n in (("birth_death", 512), ("erk_activation", 256), ("egfr_net", 128), ("multisite_phos", 128)):
    m = gg.load_net(os.path.join(sys.argv[1], "models", name + ".net"))
    tau = gg.prepare(m, 400)
    r = sk.CpuEngine3(m).segment(gg.tile(m.x0, n), 11, tau, chunks=2, count=True)
    h = hashlib.sha256()
    for k in ("X", "events", "max_total", "counts"):
        h.update(np.ascontiguousarray(r[k]).tobytes())
    out[name] = [h.hexdigest(), int(r["events"].sum()), bool(r["consistent"])]
print("RESULT " + json.dumps(out))
"""


def _run(nrt):
    env = dict(os.environ)
    env.pop("SK_NRT", None)
    if nrt:
        env["SK_NRT"] = "1"
    env["NUMBA_DISABLE_CUDA"] = "1"
    p = subprocess.run([sys.executable, "-c", CHILD, REPO], capture_output=True, text=True, env=env, timeout=1800)
    assert p.returncode == 0, p.stderr[-2000:]
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])


def test_cpu_nrt_off_equals_nrt_on():
    on, off = _run(True), _run(False)
    assert on.pop("nrt") is True and off.pop("nrt") is False
    for name in on:
        assert on[name][2] and off[name][2], name                       # trees consistent after the walk
        assert on[name][1] > 0, name                                    # something fired
        assert on[name] == off[name], (name, on[name], off[name])
