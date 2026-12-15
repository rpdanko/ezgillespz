"""
rebop's compiled mode: its `define_system!` Rust macro turns a reaction network into straight-line Rust at compile
time (every rate recomputed each event in double precision, then a chain of comparisons to find the reaction).
This is rebop's fastest path and the like-for-like comparison for our generated-code kernel; the Python bindings
(rebop_bench.py) go through rebop's interpreted path instead.

Needs a Rust toolchain (cargo) and network access to crates.io on first use. Used by rebop_bench.py when cargo is found.
"""
import os, shutil, subprocess, time
from collections import Counter
import numpy as np
from _paths import ROOT, RESULTS

MAIN = r'''#![recursion_limit = "1048576"]
#![allow(non_snake_case, unused)]
use rebop::define_system;
use std::time::Instant;

define_system! {
    ;
    Net { %(species)s }
%(reactions)s
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tau: f64 = args[2].parse().unwrap();
    let reps: usize = args[3].parse().unwrap();
    let bytes = std::fs::read(&args[1]).unwrap();
    let ns: usize = %(ns)d;
    let x: Vec<i64> = bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    let n = x.len() / ns;
    let mut sum = vec![0f64; ns];
    let mut sq = vec![0f64; ns];
    let mut s = Net::new();
    s.seed(args[4].parse().unwrap());
    let t0 = Instant::now();
    for _rep in 0..reps {
        for w in 0..n {
            let r = &x[w * ns..(w + 1) * ns];
%(load)s
            s.t = 0.0;
            s.advance_until(tau);
%(store)s
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("{} {}", dt, reps * n);
    for k in 0..ns {
        println!("{} {}", sum[k], sq[k]);
    }
}
'''

CARGO = '''[package]
name = "mb"
version = "0.1.0"
edition = "2024"

[dependencies]
rebop = "0.10.0"

[profile.release]
lto = true
codegen-units = 1
'''


def available():
    return shutil.which("cargo") is not None


def rust_source(model):
    if model.has_functions:
        raise ValueError("functional rate laws are not converted")

    def side(items):
        c = Counter(items)
        return " + ".join(("S%d" % k) if n == 1 else "%d S%d" % (n, k) for k, n in sorted(c.items()))
    R = []
    for j in range(model.nr):
        prod = [p for p in model.products[j] if not model.fixed[p]] + [r for r in model.reactants[j] if model.fixed[r]]
        R.append("    r%d: %s => %s @ %r" % (j, side(model.reactants[j]), side(prod), float(model.rates[j])))
    ns = model.ns
    return MAIN % {"species": ", ".join("S%d" % k for k in range(ns)), "reactions": "\n".join(R), "ns": ns,
                   "load": "\n".join("            s.S%d = r[%d] as isize;" % (k, k) for k in range(ns)),
                   "store": "\n".join("            sum[%d] += s.S%d as f64; sq[%d] += (s.S%d as f64) * (s.S%d as f64);" % (k, k, k, k, k) for k in range(ns))}


def build(model, workdir, timeout=1500):
    """Writes and compiles the program for one model; returns (path of the executable, seconds to compile)."""
    os.makedirs(os.path.join(workdir, "src"), exist_ok=True)
    open(os.path.join(workdir, "Cargo.toml"), "w").write(CARGO)
    open(os.path.join(workdir, "src", "main.rs"), "w").write(rust_source(model))
    env = dict(os.environ, RUST_MIN_STACK=str(1 << 30), RUSTFLAGS="-C target-cpu=native")
    t0 = time.time()
    p = subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("cargo build failed: " + p.stderr.strip().splitlines()[-1][:200])
    exe = os.path.join(workdir, "target", "release", "mb" + (".exe" if os.name == "nt" else ""))
    keep = os.path.join(workdir, "mb_%s%s" % (model.name, ".exe" if os.name == "nt" else ""))
    shutil.copy2(exe, keep)
    return keep, time.time() - t0


def run(exe, X, tau, reps=1, seed=1):
    """Runs every state in X for time tau, `reps` times over. Returns seconds, number of runs, and the mean and
    variance of every species' final count."""
    path = exe + ".states"
    np.ascontiguousarray(X, dtype="<i8").tofile(path)
    out = subprocess.run([exe, path, repr(float(tau)), str(int(reps)), str(int(seed))], capture_output=True, text=True, check=True).stdout.split("\n")
    dt, n = out[0].split()
    v = np.array([[float(a) for a in l.split()] for l in out[1:] if l.strip()])
    n = int(n)
    mean = v[:, 0] / n
    return {"seconds": float(dt), "runs": n, "mean": mean, "var": np.maximum(v[:, 1] / n - mean ** 2, 0.0)}


def timed(exe, X, tau, seconds=3.0):
    """Runs per second, best of three, each lasting about `seconds`."""
    o = run(exe, X, tau, 1)
    reps = max(1, int(seconds / max(o["seconds"], 1e-6)))
    return max((lambda q: q["runs"] / q["seconds"])(run(exe, X, tau, reps, seed=3 + k)) for k in range(3))
