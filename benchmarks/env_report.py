"""
What machine, software and job produced a set of results: written next to every suite's output, so that numbers from
different GPUs can be put in one table and traced back.

Records the git commit (read from .git directly, so it works without the git program, e.g. inside a container), the
Python packages the benchmarks depend on, the CPU and thread count, the GPU(s) Numba sees and `nvidia-smi -q`, the
Slurm job, and the exchange rate of the resource (if HPC_CREDITS_PER_GPU_HOUR is set by the job script), so that
collate.py can turn events per second into events per ACCESS credit.

Run:  python benchmarks/env_report.py [--out results/<tag>/env.json] [--no-gpu]
Also importable: env_report.collect() returns the same dictionary.
"""
import argparse, json, os, platform, shutil, socket, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout if p.returncode == 0 else None
    except Exception:
        return None


def git_info(root=ROOT):
    """Commit, branch, tag and whether the working tree differs from the commit (when git is available)."""
    g = {}
    head = os.path.join(root, ".git", "HEAD")
    try:
        ref = open(head).read().strip()
        if ref.startswith("ref: "):
            g["branch"] = ref[5:].split("/", 2)[-1]
            p = os.path.join(root, ".git", ref[5:])
            if os.path.exists(p):
                g["commit"] = open(p).read().strip()
            else:                                              # packed refs
                for line in open(os.path.join(root, ".git", "packed-refs")):
                    if line.strip().endswith(ref[5:]):
                        g["commit"] = line.split()[0]
        else:
            g["commit"] = ref
    except Exception as e:
        g["error"] = repr(e)
    if shutil.which("git"):
        d = _run(["git", "-C", root, "describe", "--tags", "--always", "--dirty"])
        if d:
            g["describe"] = d.strip()
        s = _run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
        if s is not None:
            g["dirty"] = bool(s.strip())
    return g


def packages():
    out = {"python": sys.version.split()[0], "executable": sys.executable}
    for mod in ("numpy", "numba", "numba_cuda", "llvmlite", "bngsim", "rbe", "westpa", "scipy"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = None
    return out


def cpu_info():
    c = {"machine": platform.machine(), "platform": platform.platform(), "processor": platform.processor(),
         "logical_cpus": os.cpu_count(), "hostname": socket.gethostname()}
    try:
        c["affinity_cpus"] = len(os.sched_getaffinity(0))      # what Slurm actually gave the job
    except Exception:
        pass
    try:
        for line in open("/proc/cpuinfo"):
            k = line.split(":")[0].strip().lower()
            if k in ("model name", "cpu part", "hardware") and "model" not in c:
                c["model"] = line.split(":", 1)[1].strip()
        for line in open("/proc/meminfo"):
            if line.startswith(("MemTotal", "MemAvailable")):
                c[line.split(":")[0]] = int(line.split()[1]) * 1024
    except Exception:
        pass
    if "model" not in c:
        lscpu = _run(["lscpu"])
        if lscpu:
            for line in lscpu.splitlines():
                if line.startswith("Model name"):
                    c["model"] = line.split(":", 1)[1].strip()
    try:
        import numba
        c["numba_threads"] = numba.config.NUMBA_NUM_THREADS
    except Exception:
        pass
    return c


def gpu_info():
    g = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    q = _run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,clocks.max.sm,clocks.max.mem,"
              "power.limit,ecc.mode.current,mig.mode.current,compute_mode,pci.bus_id", "--format=csv,noheader"])
    if q:
        g["nvidia_smi"] = [s.strip() for s in q.strip().splitlines()]
    full = _run(["nvidia-smi", "-q"])
    if full:
        g["nvidia_smi_q"] = full
    try:
        from numba import cuda
        if cuda.is_available():
            devs = []
            for d in cuda.gpus:
                with d:
                    dev = cuda.get_current_device()
                    name = getattr(dev, "name", "simulated device")
                    name = name.decode() if isinstance(name, bytes) else str(name)
                    try:
                        free, total = cuda.current_context().get_memory_info()
                    except Exception:
                        free = total = 0
                    devs.append({"name": name,
                                 "compute_capability": ".".join(map(str, getattr(dev, "compute_capability", ()))),
                                 "multiprocessors": getattr(dev, "MULTIPROCESSOR_COUNT", 0),
                                 "memory_total_GB": total / 2 ** 30, "memory_free_GB": free / 2 ** 30})
            g["numba_devices"] = devs
            try:
                from numba.cuda.cudadrv import runtime, driver
                g["cuda_runtime"] = ".".join(map(str, runtime.runtime.get_version()))
                g["cuda_driver"] = driver.driver.get_version()
            except Exception as e:
                g["cuda_version_error"] = repr(e)
        else:
            g["numba_devices"] = []
    except Exception as e:
        g["numba_error"] = repr(e)
    g["simulator"] = os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"
    return g


def slurm_info():
    keys = ("SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_NODELIST",
            "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_GPUS", "SLURM_GPUS_PER_NODE", "SLURM_MEM_PER_NODE",
            "SLURM_CLUSTER_NAME", "SLURM_SUBMIT_DIR")
    return {k: os.environ[k] for k in keys if k in os.environ}


def site_info():
    """Set by hpc/slurm/*.sbatch: which ACCESS resource this is and what it charges."""
    keys = ("HPC_SITE", "HPC_GPU", "HPC_TAG", "HPC_CREDITS_PER_GPU_HOUR", "HPC_CREDITS_PER_CORE_HOUR", "HPC_SUITE",
            "HPC_PASS", "HPC_MAX_LAUNCH_SECONDS")
    return {k: os.environ[k] for k in keys if k in os.environ}


def collect(gpu=True):
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S %z"), "git": git_info(), "packages": packages(),
            "cpu": cpu_info(), "gpu": gpu_info() if gpu else None, "slurm": slurm_info(), "site": site_info(),
            "env": {k: os.environ.get(k) for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_CACHE_DIR",
                                                   "EZGILLESPZ_RESULTS", "NUMBA_ENABLE_CUDASIM")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="JSON file (default: env.json in EZGILLESPZ_RESULTS or results/)")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()
    out = args.out or os.path.join(os.environ.get("EZGILLESPZ_RESULTS", os.path.join(ROOT, "results")), "env.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    R = collect(gpu=not args.no_gpu)
    with open(out, "w") as f:
        json.dump(R, f, indent=1)
    g = R["gpu"] or {}
    devs = g.get("numba_devices") or []
    print("commit   %s%s" % (R["git"].get("commit", "?")[:12], " (dirty)" if R["git"].get("dirty") else ""))
    print("python   %s, numpy %s, numba %s, numba-cuda %s, bngsim %s" % (
        R["packages"]["python"], R["packages"]["numpy"], R["packages"]["numba"], R["packages"]["numba_cuda"],
        R["packages"]["bngsim"]))
    print("cpu      %s, %s, %s CPUs usable, numba threads %s" % (
        R["cpu"].get("model", "?"), R["cpu"]["machine"], R["cpu"].get("affinity_cpus", R["cpu"]["logical_cpus"]),
        R["cpu"].get("numba_threads")))
    for d in devs:
        print("gpu      %s (cc %s, %d SMs, %.1f GB)" % (d["name"], d["compute_capability"], d["multiprocessors"],
                                                     d["memory_total_GB"]))
    if not devs and not args.no_gpu:
        print("gpu      none visible to Numba (%s)" % (g.get("numba_error") or "cuda.is_available() is False"))
    if g.get("cuda_runtime"):
        print("cuda     runtime %s, driver %s" % (g["cuda_runtime"], g.get("cuda_driver")))
    if R["slurm"]:
        print("slurm    job %s on %s (%s)" % (R["slurm"].get("SLURM_JOB_ID"), R["slurm"].get("SLURM_JOB_NODELIST"),
                                            R["slurm"].get("SLURM_JOB_PARTITION")))
    print("wrote    %s" % out)


if __name__ == "__main__":
    main()
