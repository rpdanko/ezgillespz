"""
Generate as you go: the rule-level kernel with tables that a rule engine fills on demand, starting from the model's
seed species alone. No network is generated.

What the kernel reads, and where it comes from here
  pattern counts (mm, sig_*, dg_*)  per species, from the engine (centre counts of every rule's reactant patterns), worked
                                    out when the species is first seen
  dictionary (H_*, e_cum, e_rx)     per (rule, species, species): the reactions it can give, weighted by the number of
                                    places the rule's reaction centre can go; filled when a walker first needs the entry
  reactions (sp, si, sv, dm_*, dd_*) the copy-number changes of each reaction and the net change of the pattern sums,
                                    added with the dictionary entry that first produces the reaction

A walker that needs an entry not yet in the dictionary stops before the event, leaving its copy numbers, time and
random state as they were (rule_kernel, resume=True). The host fills the entries asked for and relaunches; the walker
then makes exactly the event it had drawn. (Drawing again instead would bias the choice against the outcomes that
needed the engine.)

Rates: a one-pattern rule fires at k x (centre count) / g, a two-pattern rule at k x (M1 x M2 - D) / g, where g is the
number of ways the rule's symmetries permute its reaction centre (rbengine.rule_automorphisms); the kernel's constant is
k / g. Each dictionary entry is checked when it is filled: its reactions' weights must add up to the count the kernel
used to choose it. Rule applications BioNetGen rejects (wrong number of products, include/exclude_products, a bond
broken inside a ring) have rate zero in its network; here they stay in the pattern count and fire a null reaction
(reactants -> reactants) with the missing weight. Adding events that change nothing does not change the law of the
process (the state's trajectory), only the event count.
"""
import math, os, sys, time
import numpy as np
import numba as nb
from .._cuda import cuda                           # the stand-in when numba-cuda cannot load

from . import rule_kernel as rk
from .rule_kernel import NONE, EMPTY, _mix_py, _sort_slots
from ..species_kernel import seeds_for, F
from . import rbe_bridge

I32 = np.int32
MAX_RULES = (1 << (64 - rk.KEY_RULE)) - 1     # kernel rules (1023 with rbe 0.5's key layout)

# The dictionary guard (LazyRuleModel.fill). The dictionary keeps every species and entry ever seen until compact()
# renumbers it, so a long chain of segments on a model that keeps making new species (a long template with many
# positions, a polymer) grows without bound; without a guard the Rust allocator aborts the process, or the machine runs
# out of memory first. fill() raises DictionaryMemoryError (1) once this process's private memory passes MAX_GB
# (None = half of this machine's physical memory, 0 = guard off, or a number of GB; the environment variable
# EZ_LAZY_MAX_GB overrides it), or (2) once the machine's available memory falls below MIN_FREE of its physical memory
# while this process holds more than a quarter of it (other programs share the machine). It reads memory only: walkers
# are unchanged with it on or off.
MAX_GB = None
MIN_FREE = 0.05


class DictionaryMemoryError(MemoryError):
    """The lazy dictionary passed the memory guard (MAX_GB / EZ_LAZY_MAX_GB, MIN_FREE); see compact()."""


def private_gb():
    """This process's private memory in GB - Windows: its commit charge (what an allocation fails on); elsewhere: its
    resident set (Linux /proc). None if it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                    (k, ctypes.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                   "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            return c.PagefileUsage / 2 ** 30 if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2 ** 20
    except Exception:
        pass
    return None


def _machine_gb():
    """(physical, available) memory of this machine in GB; None for what cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                      "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys / 2 ** 30, m.ullAvailPhys / 2 ** 30
            return None, None
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        avail = None
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) / 2 ** 20
        return total, avail
    except Exception:
        return None, None


def physical_gb():
    """This machine's physical memory in GB, or None."""
    return _machine_gb()[0]


def available_gb():
    """This machine's available memory in GB, or None."""
    return _machine_gb()[1]


def max_gb():
    """The dictionary guard's limit in GB (0: off): EZ_LAZY_MAX_GB, else MAX_GB, else half of physical memory."""
    v = os.environ.get("EZ_LAZY_MAX_GB", "").strip()
    if v:
        return float(v)
    if MAX_GB is not None:
        return float(MAX_GB)
    p = physical_gb()
    return 0.5 * p if p else 0.0


_APPEND = ("sig_ptr", "sig_pat", "sig_m", "dg_ptr", "dg_rule", "dg_w", "e_cum", "e_rx", "sp", "si", "sv",
           "dm_ptr", "dm_pat", "dm_val", "dd_ptr", "dd_rule", "dd_val")      # the tables that only grow at their end


class _Grow:
    """A growing array (amortised doubling) of one dtype."""

    def __init__(self, dtype, cap=1024):
        self.a = np.zeros(cap, dtype); self.n = 0

    def extend(self, vals):
        vals = np.asarray(vals, self.a.dtype); k = len(vals)
        if self.n + k > len(self.a):
            b = np.zeros(max(2 * len(self.a), self.n + k), self.a.dtype); b[:self.n] = self.a[:self.n]; self.a = b
        self.a[self.n:self.n + k] = vals; self.n += k

    def append(self, v):
        self.extend([v])

    def view(self, at_least_one=True):
        return self.a[:max(self.n, 1 if at_least_one else 0)]


def _number(text, env):
    """A parameter value, rate constant or seed amount: a number or an expression of parameters (BioNetGen's syntax)."""
    try:
        return float(text)
    except (TypeError, ValueError):
        pass
    from .. import bng_expr
    tree = bng_expr.parse(str(text), lambda name, called: ("num", float(env[name])) if name in env else None)
    if tree[0] != "num":
        raise ValueError("cannot evaluate %r" % (text,))
    return float(tree[1])


def _zero_safe_constants(k_eff, bits):
    """rule_constants for rules some of whose constants are 0 (a local rate law's value can be): those get K = 0."""
    k_eff = np.asarray(k_eff, float)
    K = np.zeros(len(k_eff), np.uint64); S = np.zeros(len(k_eff), np.int32); L = np.full(len(k_eff), np.uint64((1 << 64) - 1)); rr = 0.0
    nz = k_eff > 0
    if nz.any():
        K[nz], S[nz], L[nz], rr = rk.rule_constants(k_eff[nz], bits)
    return K, S, L, rr


_KIND = {1: "local", 2: "arrhenius", 3: "arrhenius_rejected", 4: "arrhenius_error", 5: "arrhenius_pair"}


def _segment_checks(tau, chunks, budget):
    """segment()'s scalar arguments (sweep 29 Nov L1: chunks=-2 never returned, as 28 Nov N2 for the network engines)."""
    from .._inputs import segment_args
    segment_args(None, 0, tau, chunks)
    if isinstance(budget, bool) or int(budget) != budget or budget < 0:
        raise ValueError("segment: budget must be a whole number >= 0, got %r" % (budget,))


def _rule_inputs(t):
    """One kernel rule's inputs from rbe's lazy_rule_inputs: None for a rule without a local or Arrhenius law, else a
    list of one or two per-pattern dicts {"kind", "locals" (per factor, its local values), "dw" (energy-pattern
    changes)}. The rule's value: the product of the patterns' local-law values; or the Arrhenius rate of dw
    (arrhenius / arrhenius_pair: exp(-(Ea + phi sum_e Gf_e dw_e)), sum over e with dw_e != 0 in pattern order);
    arrhenius_rejected: 0."""
    k1, l1, d1, k2, l2, d2 = t
    if k1 == 0:
        return None
    out = [dict(kind=_KIND[k1], locals=[list(v) for v in l1], dw=list(d1))]
    if k2:
        out.append(dict(kind=_KIND[k2], locals=[list(v) for v in l2], dw=list(d2)))
    return out


class LazyRuleModel:
    """The rule-level kernel's tables, grown on demand by the Rust rule engine. Interface as rule_kernel.RuleModel where
    the kernels need it (R, P, p1, p2, half, K, L, scale_bits, set_scale, static())."""

    def __init__(self, xml_path, amount=1.0, backend="rust", model=None, class_inputs=False):
        """model: an rbengine.Model-shaped object used instead of reading xml_path (rules built
        elsewhere); xml_path then only names the model.
        class_inputs: key the classes of local and one-reactant Arrhenius rules by what their value is computed from
        (the local values their factors read; the reaction's energy-pattern changes dw) instead of by the value at
        the model's parameters, and keep those inputs per kernel rule in rule_inputs (None for a rule without a local
        or Arrhenius law), so a caller can evaluate every kernel rule's constant at other parameter values.
        Two matches whose inputs differ but whose values agree get two kernel rules instead of one; where no two
        classes agreed in value the kernel rules, their order and the walkers are the same as with the default False."""
        self.backend = backend
        self.class_inputs = bool(class_inputs)
        self.xml_path, self.amount = xml_path, amount               # kept for compact(): a fresh model of the same file
        self._model_src = model                                       # (or of the same model object)
        self.eng, self.model = rbe_bridge.engine(xml_path, allow=("rate law Function", "rate law FunctionProduct", "rate law MM", "rate law Arrhenius",
                                                                  "rate law Sat", "rate law Hill", "TotalRate"), model=model)
        self.name = os.path.splitext(os.path.basename(xml_path))[0]
        if model is None and not self.model.rules:            # sweep 29 Nov Q7: an SBML file loaded as an empty rule model
            raise ValueError("%s has no BioNetGen reaction rules: the lazy engine reads BNG-XML (an SBML file goes "
                             "through ezgillespz.sbml)" % os.path.basename(str(xml_path)))
        env = {}
        for k, v in self.model.params.items():
            env[k] = _number(v, env)
        self.env = env
        rules = self.model.rules
        from . import local_law
        is_fn = [r.ratelaw["type"] in ("Function", "FunctionProduct", "MM", "Sat", "Hill") for r in rules]
        arrh = [r.ratelaw["type"] == "Arrhenius" for r in rules]       # energy: a rate per reaction, by energy class
        k_all = [1.0 if f or a else _number(r.k, env) if r.k else 0.0 for r, f, a in zip(rules, is_fn, arrh)]
        bad = [rules[i].name for i, k in enumerate(k_all) if not (k >= 0.0 and math.isfinite(k))]
        if bad:                                                        # as network.py does (sweep 1 Dec L5): never drop it
            raise ValueError("%s: rule(s) %s have a negative or non-finite rate constant"
                             % (os.path.basename(str(xml_path)), ", ".join(bad)))
        self.base_rules = [i for i, k in enumerate(k_all) if k > 0]  # a rule with a zero rate constant never fires
                                                                       # (a functional one is kept: its function may not stay 0)
        # kernel rules: first every kept rule without a local rate law; a rule with one (local functions) gets one kernel
        # rule per class of its matches, added by the engine as species show them (_sync_rules)
        self.local_rules = [i for i in self.base_rules if local_law.is_local(rules[i]) or arrh[i]]
        self.keep = [i for i in self.base_rules if i not in set(self.local_rules)]
        self.R = R = len(self.keep)
        if R >= MAX_RULES:                                             # the rule's bits of a dictionary key (all ones would make EMPTY)
            raise ValueError("more than %d rules with nonzero rates: the dictionary key holds %d bits of rule" % (MAX_RULES - 1, 64 - rk.KEY_RULE))
        self.rule_names = [rules[i].name for i in self.keep]
        self.k = np.array([k_all[i] for i in self.keep])
        self.g = np.array([rules[i].centre_group for i in self.keep], float)
        self.k_eff = self.k / self.g
        self.p1, self.p2 = np.full(R, -1, I32), np.full(R, -1, I32)
        self.col = {}                                                 # (engine rule, pattern) -> kernel pattern column
        P = 0
        for r, i in enumerate(self.keep):
            n = len(rules[i].reactants)
            if not 1 <= n <= 2:
                raise ValueError("rule %s has %d reactant patterns; one or two are handled" % (rules[i].name, n))
            for pi in range(n):
                (self.p1 if pi == 0 else self.p2)[r] = P; self.col[(i, pi)] = P; P += 1
        self.P_rules = P
        self.fn = None
        if any(is_fn[i] for i in self.keep) or self.local_rules:       # functional rate laws: observables as extra columns
                                                                       # (local rate laws: the kernels' column -> rules lists)
            from . import fn_kernel
            self.fn = fn_kernel.FnLaws(self.model, env, self.keep, P, self.p1, self.p2)
            P += self.fn.n_obs
        self.P = P
        self.half = np.zeros(R, I32)
        self.shift = np.zeros(R, I32)                                  # per-rule extra fixed-point shift (set_scale)
        self.kr = {i: r for r, i in enumerate(self.keep)}
        self.two = np.nonzero(self.p2 >= 0)[0]
        if self.local_rules and backend != "rust":
            raise ValueError("local rate laws: the Rust backend only")
        self.base_kernel = list(range(R))                              # kernel rule -> base rule (index into base_rules)
        self.kval = np.ones(R)                                         # kernel rule -> its local rate law's value (1: none)
        self.rule_inputs = [None] * R                                  # kernel rule -> what kval is computed from (class_inputs)
        self.shape_version = 0                                         # changes when kernel rules or columns are added
        if backend == "rust":                                         # the tables live in the Rust engine (lazy.rs)
            if self.class_inputs:
                try:
                    p1r, p2r, gr = self.eng.lazy_init(list(self.base_rules), list(self.fn.obs) if self.fn is not None else None,
                                                      class_inputs=True)
                except TypeError as e:
                    raise RuntimeError("class_inputs=True needs rbe with lazy_init(class_inputs=) (nfengine/rust, Nov 2026); "
                                       "rebuild rbe: %s" % e)
            else:
                p1r, p2r, gr = self.eng.lazy_init(list(self.base_rules), list(self.fn.obs) if self.fn is not None else None)
            assert list(p1r) == list(self.p1) and list(p2r) == list(self.p2) and list(gr) == list(self.g)
            self.base_kernel = [self.base_rules.index(i) for i in self.keep]
            P = self.P = int(self.eng.lazy_shape()[2])                 # columns per row (room for local classes' columns)
            self._tables, self._version = None, -1
            # host copies of the Rust tables, grown by appending what is new (lazy_delta); the hash index is patched
            self._mir = {n: _Grow(np.uint32 if n == "e_cum" else I32) for n in _APPEND}
            self._mir_mm = np.zeros((1024, P), np.uint16); self._mir_ns = 0
            self._hk = self._he0 = self._htot = None
            self._h_gen = (1 << 64) - 1                                # forces a whole copy of the hash index first
            self.h_epoch = 0                                          # changes when the hash index is rebuilt
            self.h_log = []                                           # slots written since then, one array per update
            self.copy_seconds = 0.0
        # species tables
        self._mm = np.zeros((1024, P), np.uint16)
        self.sig_ptr, self.sig_pat, self.sig_m = _Grow(I32), _Grow(I32), _Grow(I32)
        self.dg_ptr, self.dg_rule, self.dg_w = _Grow(I32), _Grow(I32), _Grow(I32)
        self.sig_ptr.append(0); self.dg_ptr.append(0)
        self._ns = 0
        # reactions and dictionary
        self.sp, self.si, self.sv = _Grow(I32), _Grow(I32), _Grow(I32)
        self.dm_ptr, self.dm_pat, self.dm_val = _Grow(I32), _Grow(I32), _Grow(I32)
        self.dd_ptr, self.dd_rule, self.dd_val = _Grow(I32), _Grow(I32), _Grow(I32)
        for g_ in (self.sp, self.dm_ptr, self.dd_ptr):
            g_.append(0)
        self.rx_index = {}                                            # (reactant ids, product ids) -> reaction
        self.rx_list = []
        self.e_cum, self.e_rx = _Grow(np.uint32), _Grow(I32)
        self.entries = {}                                             # key -> (e0, total)
        self._entry_rx = {}                                            # key -> [(reaction, weight)]
        self.H_key = np.full(1 << 12, EMPTY, np.uint64); self.H_e0 = np.zeros(1 << 12, I32); self.H_tot = np.zeros(1 << 12, np.uint32)
        self.scale_bits = None
        self.stats = {"engine_seconds": 0.0, "entries": 0, "fills": 0, "reactions": 0}
        # seed species
        x0 = {}
        for cx, conc, nm in self.model.seeds:
            sid = self.eng.add_species(_bngl(cx))
            if cx.mols and cx.mols[0][0] == rbe_bridge.rb.SOURCE:   # the hidden source of 0 -> X rules: one copy, whatever the amount
                x0[sid] = 1
                continue
            x0[sid] = x0.get(sid, 0) + int(round(_number(conc, env) * amount))
        self._register_new()
        self.x0 = {s: c for s, c in x0.items() if c != 0}                 # (a fixed species may be seeded with 0 copies)
        self._sync_rules()

    def _sync_rules(self):
        """Take in the kernel rules and columns the engine added for local rate laws' new classes: each kernel rule's
        columns, g and value (its constant is value / g, in fixed point as any rule's). Their sums are zero in every
        walker when they are added (the species that show a new class are not held by any walker yet)."""
        if self.backend != "rust" or not self.local_rules:
            return False
        R, ncol, npc, shape = self.eng.lazy_shape()
        if R == self.R and npc == self.P:
            return False
        if R > self.R:
            if R >= MAX_RULES:
                raise ValueError("local rate laws: more than %d kernel rules (classes of matches); the dictionary key holds %d bits of rule"
                                 % (MAX_RULES - 1, 64 - rk.KEY_RULE))
            kb, p1, p2, g, kv = self.eng.lazy_rules(self.R)
            if self.class_inputs:
                self.rule_inputs.extend(_rule_inputs(x) for x in self.eng.lazy_rule_inputs(self.R))
            else:
                self.rule_inputs.extend([None] * (R - self.R))
            rules = self.model.rules
            for b, a, c, gg, v in zip(kb, p1, p2, g, kv):
                er = self.base_rules[b]
                self.keep.append(er); self.base_kernel.append(int(b)); self.rule_names.append("%s{%.6g}" % (rules[er].name, v))
            n0 = self.R
            self.p1 = np.concatenate([self.p1, np.asarray(p1, I32)]); self.p2 = np.concatenate([self.p2, np.asarray(p2, I32)])
            self.g = np.concatenate([self.g, np.asarray(g, float)]); self.kval = np.concatenate([self.kval, np.asarray(kv, float)])
            self.k = np.concatenate([self.k, np.asarray(kv, float)]); self.k_eff = self.k / self.g
            self.half = np.concatenate([self.half, np.zeros(R - n0, I32)]); self.shift = np.concatenate([self.shift, np.zeros(R - n0, I32)])
            self.R = R
            self.two = np.nonzero(self.p2 >= 0)[0]
            if self.scale_bits is not None:                            # the new rules' constants on the current scale
                K, S, L, rr = rk.rule_constants(self.k_eff[n0:], self.scale_bits) if (self.k_eff[n0:] > 0).all() else _zero_safe_constants(self.k_eff[n0:], self.scale_bits)
                self.K = np.concatenate([self.K, K]); self.shift[n0:] = S; self.L = np.concatenate([self.L, L])
                self.rate_rounding = max(self.rate_rounding, rr)
        if npc != self.P:                                              # wider rows: the host copy of mm again, whole
            self.P = int(npc)
            full = np.asarray(self.eng.lazy_mm()).reshape(-1, self.P)
            self._mir_mm = np.zeros((max(1024, 2 * len(full)), self.P), np.uint16)
            self._mir_mm[:len(full)] = full
            self._mir_ns = len(full)
            self._version = -1
        self._p_rule = None; self._fnt = None
        if self.fn is not None:
            self.fn.extend(self.R)
        self.shape_version += 1
        return True

    # ---- species
    def add_species(self, bngl):
        """Id of a species given in BioNetGen's notation (added to the tables if new)."""
        s = self.eng.add_species(bngl)
        self._register_new()
        return s

    def _register_new(self):
        """Pattern counts for every species the engine knows and the tables do not yet."""
        if self.backend == "rust":
            self.eng.lazy_register()
            if getattr(self, "base_kernel", None) is not None and hasattr(self, "_mir"):
                self._sync_rules()
            return
        n = self.eng.n_species()
        while self._ns < n:
            s = self._ns
            if s >= NONE:
                raise ValueError("too many species for the dictionary key")
            if s >= len(self._mm):
                b = np.zeros((2 * len(self._mm), self.P), np.uint16); b[:len(self._mm)] = self._mm; self._mm = b
            for er, pi, c in self.eng.centre_counts(s):
                col = self.col.get((er, pi))
                if col is not None:
                    if c > 65535:
                        raise ValueError("a pattern matches one species more than 65,535 times")
                    self._mm[s, col] = c
            nz = np.nonzero(self._mm[s])[0]
            self.sig_pat.extend(nz); self.sig_m.extend(self._mm[s, nz]); self.sig_ptr.append(self.sig_pat.n)
            for r in self.two:
                w = int(self._mm[s, self.p1[r]]) * int(self._mm[s, self.p2[r]])
                if w:
                    self.dg_rule.append(r); self.dg_w.append(w)
            self.dg_ptr.append(self.dg_rule.n)
            self._ns += 1

    # ---- reactions
    def _reaction(self, reac, prods):
        """Index of the reaction reactants -> products, added with its copy-number and pattern-sum changes if new."""
        key = (tuple(sorted(reac)), tuple(sorted(prods)))
        j = self.rx_index.get(key)
        if j is not None:
            return j
        dv = {}
        for s in reac:
            dv[s] = dv.get(s, 0) - 1
        for s in prods:
            dv[s] = dv.get(s, 0) + 1
        dv = {s: v for s, v in dv.items() if v}
        cs = np.array(sorted(dv), np.int64); vs = np.array([dv[s] for s in cs], np.int64)
        self.si.extend(cs); self.sv.extend(vs); self.sp.append(self.si.n)
        a = vs @ self._mm[cs].astype(np.int64) if len(cs) else np.zeros(self.P, np.int64)
        nz = np.nonzero(a)[0]
        self.dm_pat.extend(nz); self.dm_val.extend(a[nz]); self.dm_ptr.append(self.dm_pat.n)
        if len(self.two) and len(cs):
            mm = self._mm[cs].astype(np.int64)
            b = vs @ (mm[:, self.p1[self.two]] * mm[:, self.p2[self.two]]); nz = np.nonzero(b)[0]
            self.dd_rule.extend(self.two[nz]); self.dd_val.extend(b[nz])
        self.dd_ptr.append(self.dd_rule.n)
        j = len(self.rx_list); self.rx_index[key] = j; self.rx_list.append(key)
        self.stats["reactions"] += 1
        return j

    # ---- dictionary
    def fill(self, keys):
        """Fill the dictionary entries for the given kernel keys (rule << KEY_RULE | species << KEY_SP | species)."""
        t0 = time.perf_counter()
        if self.backend == "rust":
            self.eng.lazy_fill(np.ascontiguousarray(np.asarray(keys, np.uint64)))
            self._sync_rules()
            v, ns, ne, nr = self.eng.lazy_state()
            self.stats["entries"], self.stats["reactions"] = ne, nr
            self.stats["fills"] += 1
            self.stats["engine_seconds"] += time.perf_counter() - t0
            self._guard()
            return
        for key in keys:
            key = int(key)
            if key in self.entries:
                continue
            r = key >> rk.KEY_RULE; a = (key >> rk.KEY_SP) & NONE; b = key & NONE
            er = self.keep[r]
            got = {}
            if b == NONE:
                orients = [[a]]
                need = int(self._mm[a, self.p1[r]])
            elif a == b:
                orients = [[a, a]]
                need = int(self._mm[a, self.p1[r]]) * int(self._mm[a, self.p2[r]])
            else:
                orients = [[a, b], [b, a]]
                need = int(self._mm[a, self.p1[r]]) * int(self._mm[b, self.p2[r]]) + int(self._mm[b, self.p1[r]]) * int(self._mm[a, self.p2[r]])
            for ids in orients:
                c1 = self._mm[ids[0], self.p1[r]]; c2 = self._mm[ids[1], self.p2[r]] if len(ids) > 1 else 1
                if c1 == 0 or c2 == 0:
                    continue
                for prods, mult in self.eng.reactions(er, ids):
                    got[tuple(prods)] = got.get(tuple(prods), 0.0) + mult
            self._register_new()
            items = sorted(got.items())
            w = [int(round(m * self.g[r])) for _, m in items]
            integral = not any(abs(m * self.g[r] - wi) > 1e-9 for (_, m), wi in zip(items, w))
            if integral and sum(w) < need:            # rejected applications: a null reaction (see the module notes)
                items.append((tuple(sorted([a] if b == NONE else [a, b])), 0.0)); w.append(need - sum(w))
            if not integral or sum(w) != need:
                raise ValueError("rule %s on species %s: the reactions' weights add up to %s, the kernel's count is %d"
                                 % (self.rule_names[r], [self.eng.key(i) for i in orients[0]], sum(w), need))
            reac = [a] if b == NONE else [a, b]
            e0 = self.e_cum.n
            self.e_cum.extend(np.cumsum(w)); self.e_rx.extend([self._reaction(reac, list(p)) for p, _ in items])
            self.entries[key] = (e0, sum(w))
            self._entry_rx[key] = list(zip([self.rx_index[(tuple(sorted(reac)), tuple(sorted(p)))] for p, _ in items], w))
            self._insert(key, e0, sum(w))
            self.stats["entries"] += 1
        self.stats["fills"] += 1
        self.stats["engine_seconds"] += time.perf_counter() - t0
        self._guard()

    def _guard(self):
        """The dictionary guard (MAX_GB, MIN_FREE): raise DictionaryMemoryError, naming the way out, instead of letting
        the dictionary take the machine's memory. Reads memory only."""
        lim = max_gb()
        if not lim:
            return
        now = private_gb()
        if now is None:
            return
        why = None
        if now > lim:
            why = "over the limit %.1f GB (lazy_model.MAX_GB / EZ_LAZY_MAX_GB)" % lim
        else:
            ph, av = _machine_gb()
            if ph and av is not None and av < MIN_FREE * ph and now > 0.25 * ph:
                why = ("while the machine has %.1f GB available, under %g %% of its %.1f GB (lazy_model.MIN_FREE)"
                       % (av, 100 * MIN_FREE, ph))
        if why:
            raise DictionaryMemoryError(
                "lazy dictionary: %d species, %d entries; this process holds %.1f GB %s. The dictionary keeps every "
                "species ever seen until it is compacted: call lazy_model.compact(lm, states) between segments (the same "
                "process, species renumbered; docs/KNOWN_ISSUES.md #45), use shorter segments, or run through nf.machine, "
                "which compacts past gc_cap species (we_lazy.LazyWeightedEnsemble: gc_cap=)." % (self.ns, self.stats.get("entries", 0), now, why))

    def _insert(self, key, e0, tot):
        if 2 * (len(self.entries)) > len(self.H_key):                # keep the table at most half full
            size = 2 * len(self.H_key)
            self.H_key = np.full(size, EMPTY, np.uint64); self.H_e0 = np.zeros(size, I32); self.H_tot = np.zeros(size, np.uint32)
            for k, (a, t) in self.entries.items():
                self._put(k, a, t)
        else:
            self._put(key, e0, tot)

    def _put(self, key, e0, tot):
        mask = len(self.H_key) - 1
        h = int(_mix_py(key)) & mask
        while self.H_key[h] != EMPTY and int(self.H_key[h]) != key:
            h = (h + 1) & mask
        self.H_key[h] = key; self.H_e0[h] = e0; self.H_tot[h] = tot

    # ---- fixed point and the kernel's tables
    def set_scale(self, bits):
        """Fixed point as rule_kernel.RuleModel (rule_kernel.rule_constants: rules whose constant would be badly rounded
        get their own extra shift). rate_rounding: the largest relative rounding of a constant."""
        self.K, self.shift, self.L, self.rate_rounding = (rk.rule_constants(self.k_eff, bits) if (self.k_eff > 0).all()
                                                          else _zero_safe_constants(self.k_eff, bits))
        if self.fn is not None:                                       # functional rules: no constant; their counts are not
            self.L[self.fn.r_fn >= 0] = np.uint64((1 << 64) - 1)       # limited (the rate itself is checked against 2^60)
        self.scale_bits = int(bits)

    def auto_scale(self, headroom=16):
        """Choose the fixed-point scale: the initial total rate about 2^(62 - headroom), and every rate constant below
        2^61 (a rule whose large constant has no matches at the start can still fire later). Returns the bits."""
        a0 = max(self.total_rate(self.x0), 1e-3)
        bits = 62 - headroom - int(math.ceil(math.log2(a0)))
        k = np.asarray(self.k_eff, float)
        if self.fn is not None:
            k = k[np.asarray(self.fn.r_fn) < 0]
        k = k[k > 0]
        if len(k):
            bits = min(bits, 61 - int(math.ceil(math.log2(float(k.max())))))
        try:
            self.set_scale(bits)
        except ValueError as e:
            raise ValueError("rate constants from %.3g to %.3g (initial total rate %.3g) do not fit the 64-bit fixed point (%s)"
                             % (float(k.min()) if len(k) else 0, float(k.max()) if len(k) else 0, a0, e)) from None
        return bits

    def fn_tables(self):
        """The functional rate laws' tables for the kernels (fn_kernel.FN_TABLES), or () if the model has none."""
        if self.fn is None:
            return ()
        if getattr(self, "_fnt", None) is None:
            self._fnt = self.fn.tables(self.P, self.g, self.p1, self.p2)
        return self._fnt

    def sums(self, x):
        """Every pattern column's sum at state {species: copies}."""
        ids = np.array(sorted(x), np.int64); xs = np.array([x[i] for i in ids], np.int64)
        return xs @ np.asarray(self.mm)[ids].astype(np.int64)

    def total_rate(self, x):
        """Total rate of a state {species: copies} (for choosing the fixed-point scale)."""
        if not self.R or not len(x):
            return 0.0
        ids = np.array(sorted(x), np.int64); xs = np.array([x[i] for i in ids], np.int64)
        mm = self.mm
        M = xs @ mm[ids].astype(np.int64); tot = 0.0
        colval = (lambda c: float(M[c]))
        for r in range(self.R):
            if self.p2[r] < 0:
                a = float(M[self.p1[r]])
            else:
                D = float((xs * mm[ids, self.p1[r]].astype(np.int64) * mm[ids, self.p2[r]]).sum())
                a = float(M[self.p1[r]]) * float(M[self.p2[r]]) - D
            if self.fn is not None and self.fn.r_fn[r] >= 0:
                tot += self.fn.rule_rate(r, a, colval, self.g[r])
            else:
                tot += self.k_eff[r] * a
        return tot

    def _rust_tables(self):
        """The kernel's tables as numpy arrays (views of host copies that only take in what changed in Rust)."""
        v = self.eng.lazy_state()[0]
        if v != self._version:
            t0 = time.perf_counter()
            ver, ns, mm_t, tails, hgen, full, idx, key, e0, tot = self.eng.lazy_delta(self._mir_ns, [self._mir[n].n for n in _APPEND], self._h_gen)
            k = len(mm_t) // self.P if self.P else 0
            if k:
                if self._mir_ns + k > len(self._mir_mm):
                    b = np.zeros((max(2 * len(self._mir_mm), self._mir_ns + k), self.P), np.uint16); b[:self._mir_ns] = self._mir_mm[:self._mir_ns]; self._mir_mm = b
                self._mir_mm[self._mir_ns:self._mir_ns + k] = np.asarray(mm_t).reshape(k, self.P)
                self._mir_ns += k
            for n, t in zip(_APPEND, tails):
                if len(t):
                    self._mir[n].extend(t)
            if full:
                self._hk, self._he0, self._htot = np.array(key, np.uint64), np.array(e0, I32), np.array(tot, np.uint32)
                self._h_gen = int(hgen); self.h_epoch += 1; self.h_log = []
            elif len(idx):
                idx = np.asarray(idx, np.int64)
                self._hk[idx] = key; self._he0[idx] = e0; self._htot[idx] = tot
                self.h_log.append(idx)
            g = self._mir
            self._tables = (self._mir_mm[:max(self._mir_ns, 1)], g["sig_ptr"].view(), g["sig_pat"].view(), g["sig_m"].view(),
                            g["dg_ptr"].view(), g["dg_rule"].view(), g["dg_w"].view(), self._hk, self._he0, self._htot,
                            g["e_cum"].view(), g["e_rx"].view(), g["sp"].view(), g["si"].view(), g["sv"].view(),
                            g["dm_ptr"].view(), g["dm_pat"].view(), g["dm_val"].view(), g["dd_ptr"].view(), g["dd_rule"].view(), g["dd_val"].view())
            self._version = ver
            self.copy_seconds += time.perf_counter() - t0
        return self._tables

    @property
    def ns(self):
        return self.eng.lazy_state()[1] if self.backend == "rust" else self._ns

    @property
    def mm(self):
        return self._rust_tables()[0] if self.backend == "rust" else self._mm

    @property
    def version(self):
        """Changes whenever the tables do (for caching copies of them, e.g. on the GPU)."""
        return self.eng.lazy_state()[0] if self.backend == "rust" else (self._ns, self.stats["entries"], self.stats["reactions"])

    def entry_reactions(self):
        """{key: [(reaction, weight), ...]} for every dictionary entry."""
        if self.backend != "rust":
            return self._entry_rx
        t = self._rust_tables(); e_cum, e_rx = t[10], t[11]
        keys, e0s, tots = self.eng.lazy_entries()
        out = {}
        for k, e0, tot in zip(keys, e0s, tots):
            e = e0; prev = 0; lst = []
            while True:
                c = int(e_cum[e]); lst.append((int(e_rx[e]), c - prev)); prev = c; e += 1
                if c >= tot:
                    break
            out[int(k)] = lst
        return out

    def reaction(self, j):
        """(sorted reactant ids, sorted product ids) of reaction j."""
        return tuple(map(tuple, self.eng.lazy_reaction(j))) if self.backend == "rust" else self.rx_list[j]

    def static(self):
        if getattr(self, "_p_rule", None) is None:
            self._p_rule = rk.pattern_rules(self.p1, self.p2, self.P)
        cp = getattr(self, "_static_prefix", None)
        pk = (self.shape_version, self.scale_bits)
        if cp is None or cp[0] != pk or cp[1] is not self.K:
            c = np.ascontiguousarray
            prefix = (c(self.p1), c(self.p2), c(self.K), rk.half_and_shift(self.half, self.shift), c(self.L))
            self._static_prefix = (pk, self.K, prefix)
        else:
            prefix = cp[2]
        if self.backend == "rust":
            return prefix + tuple(self._rust_tables()) + (self._p_rule,)
        return prefix + (self._mm,
                self.sig_ptr.view(), self.sig_pat.view(), self.sig_m.view(), self.dg_ptr.view(), self.dg_rule.view(), self.dg_w.view(),
                self.H_key, self.H_e0, self.H_tot, self.e_cum.view(), self.e_rx.view(),
                self.sp.view(), self.si.view(), self.sv.view(), self.dm_ptr.view(), self.dm_pat.view(), self.dm_val.view(),
                self.dd_ptr.view(), self.dd_rule.view(), self.dd_val.view(), self._p_rule)


def _copies(states, ns=None):
    """Total copies of every species over all walkers (float64, exact for counts below 2^53), by one pass of bincount
    (np.unique over every slot of 65,536 walkers took seconds)."""
    held = []
    for SID, CNT, N in states:
        SID = np.asarray(SID); CNT = np.asarray(CNT)
        mask = (np.arange(SID.shape[1])[None, :] < np.asarray(N)[:, None]) & (CNT != 0)
        held.append((SID[mask], CNT[mask]))
    top = max([int(a.max()) + 1 for a, _ in held if len(a)] + [int(ns or 0), 1])
    tot = np.zeros(top, np.float64)
    for a, c in held:
        tot += np.bincount(a, weights=c.astype(np.float64), minlength=top)
    return tot


def live_species(states):
    """Sorted ids of the species any walker holds: states is a list of (SID, CNT, N) slot tables."""
    return np.nonzero(_copies(states))[0].astype(np.int64)


GC_FLOOR = 65_536                                           # gc="auto": compact once the dictionary passes
GC_RHO = 8                                                  # max(GC_FLOOR, GC_RHO x species kept at the last compaction)


def gc_threshold(kept_last, floor=None, rho=None):
    """The species count past which gc="auto" compacts the dictionary (KNOWN_ISSUES #45): max(floor, rho x kept_last),
    kept_last = the species the previous compaction kept (0 before the first). A function of the trajectory only, so
    the same seed compacts at the same points on every machine; the dictionary stays within max(floor, rho x live)
    species, and each compaction's re-add cost is at most 1 / (rho - 1) of the species work since the last one."""
    floor = GC_FLOOR if floor is None else floor
    rho = GC_RHO if rho is None else rho
    return max(int(floor), int(rho) * int(kept_last))


def compact(lm, states, order="id"):
    """Garbage-collect the dictionary: a fresh model of the same file holding only the species some walker still has,
    with the walkers' species ids renumbered. Returns (new model, new states, info).

    Every species is re-added from its canonical key (which BioNetGen's notation reads back to the same species), in
    the order of its old id, so the result does not depend on anything but the walkers' states. Pattern counts are
    worked out again for those species; dictionary entries, reactions and every species no walker holds are dropped
    and refilled on demand. The fixed-point scale is carried over. The walkers' copy numbers and slots are unchanged
    (only the ids in them), so their pattern sums are the same: the simulation is the same stochastic process, but the
    new ids order dictionary entries differently, so trajectories are not identical to an uncompacted run's.
    order "copies": the live species are re-added most abundant first (total copies over all walkers, ties by old id),
    so that a dense core (ids below the core size; a model's seed species always come first) holds the ensemble's
    commonest species."""
    t0 = time.perf_counter()
    old_ns = lm.ns
    tot = _copies(states, old_ns)
    live = np.nonzero(tot)[0].astype(np.int64)
    if order == "copies":
        live = live[np.lexsort((live, -tot[live]))]
    t_live = time.perf_counter() - t0
    new = LazyRuleModel(lm.xml_path, lm.amount, lm.backend, model=getattr(lm, "_model_src", None),
                        class_inputs=getattr(lm, "class_inputs", False))
    t1 = time.perf_counter()
    if lm.scale_bits is not None:
        new.set_scale(lm.scale_bits)
    remap = np.full(max(old_ns, len(tot)), -1, np.int64)
    if hasattr(lm.eng, "keys_of") and hasattr(new.eng, "add_species_many"):      # rbe 0.4.1: keys in one call, canonical keys in parallel
        remap[live] = np.asarray(new.eng.add_species_many(lm.eng.keys_of(live.tolist())), np.int64)
    else:
        for s in live:
            remap[s] = new.eng.add_species(lm.eng.key(int(s)))
    t_add = time.perf_counter() - t1; t1 = time.perf_counter()
    new._register_new()
    t_reg = time.perf_counter() - t1; t1 = time.perf_counter()
    out = []
    for SID, CNT, N in states:
        mask = (np.arange(SID.shape[1])[None, :] < np.asarray(N)[:, None]) & (np.asarray(CNT) != 0)
        S2 = np.where(mask, remap[np.where(mask, SID, 0)], 0).astype(SID.dtype)
        if (S2[mask] < 0).any():
            raise RuntimeError("compact: a live species was not re-added")
        out.append((S2, CNT, N))
    info = {"before": old_ns, "live": len(live), "after": new.ns, "seconds": time.perf_counter() - t0,
            "parts": {"live and copies": t_live, "species added": t_add, "pattern counts": t_reg, "walkers renumbered": time.perf_counter() - t1}}
    return new, out, info


def _bngl(cx):
    from . import rbengine as rb
    return rb.to_bngl(cx)


class LazyCpuEngine:
    """Segments of the rule-level kernel (CPU, generated rates, lean state, slots by copy number) with the dictionary
    filled on demand. State in and out as slot tables (species ids, copy numbers, slots used). chunks: each launch gives
    every walker at most tau / chunks of time (the GPU needs short launches; on the CPU 1 is best)."""

    def __init__(self, lm, C, rules="generated", species="scan", core=0, core_pick=None):
        """rules: "generated" (every rule's rate recomputed per event in straight-line code, rate constants compiled in) or
        "incr" (rule rates kept per walker and updated only for the rules whose sums an event changed, chosen through
        block sums; constants read from tables, so one compiled kernel serves every model and scale). Same results."""
        self.lm, self.C, self.rules, self.species = lm, int(C), rules, species       # species: "scan" or "bitmap" (same choices)
        self.hc = 1 << max(4, int(math.ceil(math.log2(2 * self.C))))
        self.core = int(core)                    # dense core: species with ids below this have no slots (see core_tables)
        if self.core and (species != "scan" or rules != "incr"):
            raise ValueError("core: species scan and rules incr only")
        self.core_pick = core_pick_mode(core_pick)          # "indexed": chunk sums over the core lists (the same choices)
        self._kc = (2 if self.core_pick == "indexed" else 1) if self.core else 0
        self._init, self._walk = rk.cpu_kernels_resume(lm, rules, species, "net", "lean", self.hc, core=self._kc)

    def start(self, n):
        """n walkers in the seed state, as slot tables."""
        x0 = self.lm.x0; ids = sorted(x0, key=lambda s: -x0[s])
        if len(ids) > self.C:
            raise ValueError("%d seed species do not fit %d species slots per walker (use C >= %d)" % (len(ids), self.C, len(ids)))
        if ids and x0[ids[-1]] < 0:
            raise ValueError("a seed species has %d copies (negative)" % x0[ids[-1]])
        if ids and x0[ids[0]] > 0xFFFFFFFF:
            raise ValueError("a seed species has %d copies; the kernels hold copy numbers below 2^32" % x0[ids[0]])
        SID = np.zeros((n, self.C), I32); XC = np.zeros((n, self.C), np.uint32)
        SID[:, :len(ids)] = ids; XC[:, :len(ids)] = [x0[s] for s in ids]
        return SID, XC, np.full(n, len(ids), I32)

    def segment(self, SID, XC, N, seed, tau, chunks=1, defer=False, budget=0, count=False, halves=False):
        """count: also count each walker's firings of each reaction (returned as "firings", walkers x reactions; the
        array is sized for the reactions known at the start plus a margin, so use it on a warm dictionary).
        defer: the keys missed in one launch are filled after the next launch (on the GPU, while it runs), unless
        every walker still running is waiting for one of them; the same schedule on CPU and GPU, so the dictionary
        grows in the same order and the results stay identical between the two.
        budget > 0: each launch gives every walker at most this many events (as well as at most tau / chunks of time);
        a walker that reaches it stops after its event and draws its next waiting time afresh in the next launch
        (exact: waiting times are memoryless). On the GPU this evens out the work per launch."""
        _segment_checks(tau, chunks, budget)
        lm, C = self.lm, self.C
        SID = np.array(SID, I32, order="C"); XC = np.array(XC, np.uint32, order="C"); N = np.array(N, I32)
        DC = min(self.core, lm.ns)                                   # the core for this segment: ids below DC
        if DC:
            SID, XC, N, CCORE = split_core(SID, XC, N, DC)
        _sort_slots(SID, XC, N)
        n = len(N)
        SLOT = np.empty((n, self.hc), np.uint16)
        W, ubm = ((C + 63) >> 6, 1) if self.species == "bitmap" else (1, 0)          # bitmap words per pattern
        if lm.local_rules and (ubm or halves):
            raise ValueError("local rate laws: species scan, and no halves")
        S = seeds_for(n, seed); EV = np.zeros(n, np.int64); MX = np.zeros(n, np.uint64)
        TAU = np.full(n, float(tau)); KM = np.zeros(n, np.uint64); MF = np.zeros(n, np.int8); CN = np.zeros((1, 1), np.int32)
        if count:
            CN = np.zeros((n, lm.stats["reactions"] + 4096), np.int32)
        CH = float(tau) / chunks * (1 + 1e-12)
        box = {}

        def setup():
            """The walkers' sums (M, D), rates (CUM), the core's tables, from their slots: at the start, and again when a
            local rate law's new class added kernel rules or columns (the new ones' sums are zero; the others' the same)."""
            st = lm.static()
            M = np.empty((n, lm.P), np.int64); D = np.empty((n, lm.R), np.int64)
            CUM = np.empty((n, max(rk.cum_columns(self.rules, lm.R), 1)), np.uint64)
            BM = np.zeros((n, lm.P * W) if ubm else (1, 1), np.uint64)
            Wk = W
            if DC:
                Wk, BM = DC, CCORE                                    # the kernels read the core size from W
            self._init(SID, XC, SLOT, M, D, BM, N, lm.ns, lm.P, lm.R, Wk, ubm, *st[6:12])
            pc = ()
            if DC:
                pc = core_tables(lm, DC) if self._kc == 1 else icore_tables(lm, DC)
                _core_add_cpu(BM, M, D, *st[6:12])
                if self._kc == 2:                                     # the chunk sums, then the tables in the kernels' order
                    CS = np.zeros((n, max(int(pc[3][-1]), 1)), np.uint64)
                    _icore_sums_cpu(BM, CS, pc[0], pc[1], pc[2], pc[3])
                    pc = (pc[0], pc[1], pc[2], CS) + tuple(pc[3:])
            pc = tuple(pc) + lm.fn_tables()                           # functional rate laws' tables last
            box.update(M=M, D=D, CUM=CUM, BM=BM, W=Wk, pc=pc, shape=lm.shape_version)

        setup()
        M, D, CUM, BM, W, pc = box["M"], box["D"], box["CUM"], box["BM"], box["W"], box["pc"]
        launches = misses = 0; t_kernel = 0.0; e0 = lm.stats["engine_seconds"]
        pending = None
        if halves:                                                    # two halves taking turns (halves_schedule), as the GPU does
            if n < 2:
                raise ValueError("halves: at least 2 walkers")
            cut = (0, n // 2, n)
            sl = lambda a, h: a[cut[h]:cut[h + 1]] if a.shape[0] == n else a
            dc = (int(budget) << 1) | int(bool(count))
            box = {"misses": 0, "kernel": 0.0}

            def launch(h):
                st = lm.static()
                pch = tuple(sl(a, h) if (self._kc == 2 and q == 3) else a for q, a in enumerate(pc))
                t0 = time.perf_counter()
                self._walk(*[sl(a, h) for a in (SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF)], CH, sl(CN, h), dc, C, lm.R, W,
                           F(2.0 ** -lm.scale_bits), len(st[12]) - 1, *st, *pch)
                box["kernel"] += time.perf_counter() - t0

            def finish(h):
                flag = rk.flag_of(sl(EV, h))
                missed = sl(MF, h) == 1
                box["misses"] += int(missed.sum())
                keys = np.unique(sl(KM, h)[missed]) if missed.any() else None
                return keys, int((sl(TAU, h) > 0).sum()), flag

            flag, launches = halves_schedule(launch, finish, lm.fill)
            if flag is not None:
                return {"flag": flag}
            misses, t_kernel = box["misses"], box["kernel"]
        while not halves:
            if lm.shape_version != box["shape"]:                      # new kernel rules or columns (local rate laws)
                setup()
                M, D, CUM, BM, W, pc = box["M"], box["D"], box["CUM"], box["BM"], box["W"], box["pc"]
            st = lm.static()
            t0 = time.perf_counter()
            if count and lm.stats["reactions"] > CN.shape[1]:
                raise RuntimeError("count: more reactions than the firing array holds (use a warm dictionary)")
            self._walk(SID, XC, SLOT, M, D, CUM, BM, N, S, EV, MX, TAU, KM, MF, CH, CN, (int(budget) << 1) | int(bool(count)), C, lm.R, W, F(2.0 ** -lm.scale_bits), len(st[12]) - 1, *st, *pc)
            t_kernel += time.perf_counter() - t0
            launches += 1
            if pending is not None:                                  # defer: last launch's keys, filled after this launch
                lm.fill(pending); pending = None
            flag = rk.flag_of(EV)
            if flag is not None:
                return {"flag": flag}
            missed = MF == 1
            active = TAU > 0
            if missed.any():
                misses += int(missed.sum())
                keys = np.unique(KM[missed])
                if defer and not np.array_equal(missed, active):     # some walkers can still run: fill during the next launch
                    pending = keys
                else:
                    lm.fill(keys)
            if not active.any():
                break
        if DC:
            m = merge_core(SID, XC, N, BM, C)
            if m is None:
                return {"flag": "capacity"}
            SID, XC, N = m
        return {"SID": SID, "CNT": XC, "N": N, "events": EV, "max_total": MX, "flag": None, "launches": launches,
                "walker_misses": misses, "kernel_seconds": t_kernel, "engine_seconds": lm.stats["engine_seconds"] - e0,
                "firings": CN if count else None}


def halves_schedule(launch, finish, fill):
    """Two halves of the ensemble take turns (launch size as set by the caller): while one half's launch runs, the
    entries the other half missed in its last launch are filled, so a walker that missed waits for one launch of its
    own half and the device never waits for the host. launch(h) starts half h, finish(h) waits for it and returns
    (missed keys, sorted and unique, or None; walkers of the half with time left; flag or None). The CPU engine
    runs the same schedule, so the dictionary grows in the same order and CPU and GPU stay identical."""
    pending = [None, None]
    act = [True, True]
    launches = 0
    while act[0] or act[1]:
        for h in (0, 1):
            o = 1 - h
            if not act[h]:
                continue
            launch(h)
            launches += 1
            if pending[o] is not None:                                # the other half's keys, filled while this half runs
                fill(pending[o]); pending[o] = None
            keys, n_active, flag = finish(h)
            if flag is not None:
                return flag, launches
            act[h] = n_active > 0
            if keys is not None:
                if act[o]:
                    pending[h] = keys                                 # filled during the other half's next launch
                else:
                    fill(keys)
    return None, launches


TABLE_GROWTH = 1.5             # a device table that outgrows its buffer gets one this much larger than needed (was: double the old)


def _clear_pending(cuda_):
    try:
        cuda_.current_context().deallocations.clear()
    except Exception:
        pass


def release_device_memory(cuda_):
    """Free what Numba still holds for device arrays no longer referenced (it frees lazily; a Windows card that runs
    short then pages to system memory and slows down several-fold instead of failing). Returns free bytes."""
    import gc
    gc.collect()
    try:
        ctx = cuda_.current_context()
        ctx.deallocations.clear()
        return ctx.get_memory_info()[0]
    except Exception:                                   # the CUDA simulator has neither
        return 0


_SCATTER = []
_STATUS = []
_COREADD = []


# ---- the dense core: species with ids below DC have their copy numbers at fixed positions (BM[i, c]), with no slot
# and no hash entry; the rest (the tail) keep slots. Outside segments walkers are always plain slot tables.
@nb.njit(parallel=True, cache=True)
def _core_split(SID, XC, N, DC, S2, X2, N2, CC):
    for i in nb.prange(len(N)):
        k = 0
        for a in range(N[i]):
            c = SID[i, a]
            if c < DC:
                CC[i, c] = XC[i, a]
            else:
                S2[i, k] = c; X2[i, k] = XC[i, a]; k += 1
        N2[i] = k


@nb.njit(parallel=True, cache=True)
def _core_merge(S2, X2, N2, CC, SID, XC, N, bad):
    C = SID.shape[1]
    for i in nb.prange(len(N2)):
        k = N2[i]
        for a in range(k):
            SID[i, a] = S2[i, a]; XC[i, a] = X2[i, a]
        for c in range(CC.shape[1]):
            if CC[i, c] != 0:
                if k >= C:
                    bad[i] = 1
                    break
                SID[i, k] = c; XC[i, k] = CC[i, c]; k += 1
        N[i] = k


@nb.njit(parallel=True, cache=True)
def _core_add_cpu(CC, M, D, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w):
    """The core species' share of the pattern sums and pair corrections (the init kernels count the tail only)."""
    for i in nb.prange(CC.shape[0]):
        for c in range(CC.shape[1]):
            x = np.int64(CC[i, c])
            if x != 0:
                for e in range(sig_ptr[c], sig_ptr[c + 1]):
                    M[i, sig_pat[e]] += x * np.int64(sig_m[e])
                for e in range(dg_ptr[c], dg_ptr[c + 1]):
                    D[i, dg_rule[e]] += x * np.int64(dg_w[e])


def _core_add_body(CC, M, D, sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w):
    i = cuda.grid(1)
    if i < CC.shape[0]:
        for c in range(CC.shape[1]):
            x = np.int64(CC[i, c])
            if x != 0:
                for e in range(sig_ptr[c], sig_ptr[c + 1]):
                    M[i, sig_pat[e]] += x * np.int64(sig_m[e])
                for e in range(dg_ptr[c], dg_ptr[c + 1]):
                    D[i, dg_rule[e]] += x * np.int64(dg_w[e])


def _core_add(cuda_):
    if not _COREADD:
        try:
            _COREADD.append(cuda_.jit(cache=True)(_core_add_body))
        except TypeError:
            _COREADD.append(cuda_.jit(_core_add_body))
    return _COREADD[0]


def core_tables(lm, DC):
    """Per pattern, the core species (ids below DC) that match it, in id order, and their match counts:
    (pc_ptr[P + 1], pc_c, pc_m)."""
    mm = np.asarray(lm.mm[:DC])
    p_idx, c_idx = np.nonzero(mm.T)
    ptr = np.zeros(lm.P + 1, np.int64); ptr[1:] = np.cumsum(np.bincount(p_idx, minlength=lm.P))
    pc_c = c_idx.astype(np.int32); pc_m = mm[c_idx, p_idx].astype(np.int32)
    if len(pc_c) == 0:
        pc_c = np.zeros(1, np.int32); pc_m = np.zeros(1, np.int32)
    return ptr, pc_c, pc_m


def icore_tables(lm, DC):
    """Indexed core: core_tables, plus the chunks of each pattern's core list (rule_kernel.PC_CHUNK entries each;
    pattern p's chunk sums are columns pk_ptr[p] .. pk_ptr[p + 1] - 1 of CS), and for each core species the chunk
    sums it counts in with its match count (cs_ptr[DC + 1], cs_k, cs_m):
    (pc_ptr, pc_c, pc_m, pk_ptr, cs_ptr, cs_k, cs_m)."""
    K = rk.PC_CHUNK
    pc_ptr, pc_c, pc_m = core_tables(lm, DC)
    ln = np.diff(pc_ptr)
    pk_ptr = np.zeros(lm.P + 1, np.int64); pk_ptr[1:] = np.cumsum((ln + K - 1) // K)
    ne = int(pc_ptr[-1])
    if ne:
        p_of = np.repeat(np.arange(lm.P), ln)
        chunk = pk_ptr[p_of] + (np.arange(ne) - pc_ptr[p_of]) // K
        c = pc_c[:ne].astype(np.int64)
        order = np.lexsort((chunk, c))                             # by species, then chunk
        cs_ptr = np.zeros(DC + 1, np.int64); cs_ptr[1:] = np.cumsum(np.bincount(c, minlength=DC))
        cs_k = chunk[order].astype(np.int32); cs_m = pc_m[:ne][order].astype(np.int32)
    else:
        cs_ptr = np.zeros(DC + 1, np.int64); cs_k = np.zeros(1, np.int32); cs_m = np.zeros(1, np.int32)
    return pc_ptr, pc_c, pc_m, pk_ptr, cs_ptr, cs_k, cs_m


@nb.njit(parallel=True, cache=True)
def _icore_sums_cpu(CC, CS, pc_ptr, pc_c, pc_m, pk_ptr):
    """Every walker's chunk sums from its core copy numbers."""
    K = 32
    for i in nb.prange(CC.shape[0]):
        for p in range(len(pk_ptr) - 1):
            e0 = pc_ptr[p]
            for k in range(pk_ptr[p], pk_ptr[p + 1]):
                a = e0 + (k - pk_ptr[p]) * K
                b = min(a + K, pc_ptr[p + 1])
                acc = np.uint64(0)
                for e in range(a, b):
                    acc += np.uint64(CC[i, pc_c[e]]) * np.uint64(pc_m[e])
                CS[i, k] = acc


def _icore_sums_body(CC, CS, pc_ptr, pc_c, pc_m, pk_ptr):
    i = cuda.grid(1)
    if i < CC.shape[0]:
        for p in range(len(pk_ptr) - 1):
            e0 = pc_ptr[p]
            for k in range(pk_ptr[p], pk_ptr[p + 1]):
                a = e0 + (k - pk_ptr[p]) * 32
                b = min(a + 32, pc_ptr[p + 1])
                acc = np.uint64(0)
                for e in range(a, b):
                    acc += np.uint64(CC[i, pc_c[e]]) * np.uint64(pc_m[e])
                CS[i, k] = acc


_ICORESUMS = []


def _icore_sums(cuda_):
    if not _ICORESUMS:
        try:
            _ICORESUMS.append(cuda_.jit(cache=True)(_icore_sums_body))
        except TypeError:
            _ICORESUMS.append(cuda_.jit(_icore_sums_body))
    return _ICORESUMS[0]


def core_pick_mode(pick=None):
    """The dense core's pick: "linear" (the core list scanned entry by entry) or "indexed" (chunk sums first; the same
    choices). Environment RK_CORE_PICK; default "linear"."""
    pick = pick or os.environ.get("RK_CORE_PICK", "linear")
    if pick not in ("linear", "indexed"):
        raise ValueError("core pick: linear or indexed")
    return pick


def split_core(SID, XC, N, DC):
    """(tail SID, tail XC, tail N, dense core counts)."""
    n, C = SID.shape
    S2 = np.zeros((n, C), I32); X2 = np.zeros((n, C), np.uint32); N2 = np.zeros(n, I32); CC = np.zeros((n, max(DC, 1)), np.uint32)
    _core_split(SID, XC, N, DC, S2, X2, N2, CC)
    return S2, X2, N2, CC


def merge_core(S2, X2, N2, CC, C):
    """Plain slot tables again (tail slots, then the core species held, in id order); None if a walker needs more
    than C slots."""
    n = len(N2)
    SID = np.zeros((n, C), I32); XC = np.zeros((n, C), np.uint32); N = np.zeros(n, I32); bad = np.zeros(n, np.int8)
    _core_merge(S2, X2, N2, CC, SID, XC, N, bad)
    return None if bad.any() else (SID, XC, N)


def _status_body(MF, TAU, EV, KM, cnt, keys):
    """After a launch, on the device: cnt[0] walkers stopped for a missing entry (their keys packed into keys[0:cnt[0]],
    in no particular order), cnt[1] walkers with time left, cnt[2] 1 if any walker carries a flag (negative events)."""
    i = cuda.grid(1)
    if i < MF.shape[0]:
        if TAU[i] > 0.0:
            cuda.atomic.add(cnt, 1, 1)
        if MF[i] == 1:
            j = cuda.atomic.add(cnt, 0, 1)
            keys[j] = KM[i]
        if EV[i] < 0:
            cnt[2] = 1


def _status(cuda_):
    if not _STATUS:
        try:
            _STATUS.append(cuda_.jit(cache=True)(_status_body))
        except TypeError:
            _STATUS.append(cuda_.jit(_status_body))
    return _STATUS[0]


def _scatter3_body(K, E, T, idx, kv, ev, tv):
    i = cuda.grid(1)
    if i < idx.shape[0]:
        j = idx[i]
        K[j] = kv[i]; E[j] = ev[i]; T[j] = tv[i]


def _scatter3(cuda_):
    """A kernel writing three arrays at given indices (patching the hash index on the device)."""
    if not _SCATTER:
        try:
            _SCATTER.append(cuda_.jit(cache=True)(_scatter3_body))         # kept on disk (Numba's cache)
        except TypeError:
            _SCATTER.append(cuda_.jit(_scatter3_body))
    return _SCATTER[0]


@nb.njit(parallel=True, cache=True)
def _transpose_into_2d(src, dst):
    """Cache-friendly 32x32 tiled parallel transpose `dst[j, i] = src[i, j]` on Metal shared buffers."""
    r, c = src.shape
    nr = (r + 31) >> 5
    nc = (c + 31) >> 5
    ntiles = nr * nc
    for t in nb.prange(ntiles):
        tr = (t // nc) << 5
        tc = (t % nc) << 5
        re = tr + 32
        if re > r:
            re = r
        ce = tc + 32
        if ce > c:
            ce = c
        for i in range(tr, re):
            for j in range(tc, ce):
                dst[j, i] = src[i, j]


@nb.njit(cache=True)
def _build_dr_chunk(j0, nr, base_off, dm_ptr, dm_pat, dd_ptr, dd_rule, p_rule, has_o, o_ptr, o_rule, R):
    """Build deduplicated affected-rules CSR slice for reactions j0 .. nr - 1."""
    n_new = nr - j0
    seen = np.zeros(max(R, 1), np.int32)
    ptrs = np.empty(n_new, np.int32)
    total = 0
    for k in range(n_new):
        j = j0 + k
        stamp = k + 1
        for e in range(dm_ptr[j], dm_ptr[j + 1]):
            pc = dm_pat[e]
            r = p_rule[pc]
            if r >= 0 and seen[r] != stamp:
                seen[r] = stamp
                total += 1
            if has_o:
                for e3 in range(o_ptr[pc], o_ptr[pc + 1]):
                    r2 = o_rule[e3]
                    if r2 >= 0 and seen[r2] != stamp:
                        seen[r2] = stamp
                        total += 1
        for e in range(dd_ptr[j], dd_ptr[j + 1]):
            r = dd_rule[e]
            if r >= 0 and seen[r] != stamp:
                seen[r] = stamp
                total += 1
        ptrs[k] = base_off + total
    rules = np.empty(max(total, 1), np.int32)
    pos = 0
    for k in range(n_new):
        j = j0 + k
        stamp = k + 1 + n_new
        for e in range(dm_ptr[j], dm_ptr[j + 1]):
            pc = dm_pat[e]
            r = p_rule[pc]
            if r >= 0 and seen[r] != stamp:
                seen[r] = stamp
                rules[pos] = r
                pos += 1
            if has_o:
                for e3 in range(o_ptr[pc], o_ptr[pc + 1]):
                    r2 = o_rule[e3]
                    if r2 >= 0 and seen[r2] != stamp:
                        seen[r2] = stamp
                        rules[pos] = r2
                        pos += 1
        for e in range(dd_ptr[j], dd_ptr[j + 1]):
            r = dd_rule[e]
            if r >= 0 and seen[r] != stamp:
                seen[r] = stamp
                rules[pos] = r
                pos += 1
    return ptrs, rules, total


@nb.njit(cache=True)
def _pack_hash_full(hk, he, ht, e_rx, out_u64):
    """Pack (H_key, H_e0, H_tot) into interleaved 16-byte HashEntry with tot==1 direct e_rx."""
    empty = np.uint64(0xFFFFFFFFFFFFFFFF)
    for h in range(len(hk)):
        k = hk[h]
        t = ht[h]
        e = he[h]
        if k != empty and t == 1:
            e = e_rx[e]
        out_u64[2 * h] = k
        out_u64[2 * h + 1] = np.uint64(np.uint32(e)) | (np.uint64(t) << np.uint64(32))


@nb.njit(cache=True)
def _pack_hash_idx(idx, hk, he, ht, e_rx, out_u64):
    """Patch specific HashEntry slots after incremental dictionary fill."""
    empty = np.uint64(0xFFFFFFFFFFFFFFFF)
    for q in range(len(idx)):
        h = idx[q]
        k = hk[h]
        t = ht[h]
        e = he[h]
        if k != empty and t == 1:
            e = e_rx[e]
        out_u64[2 * h] = k
        out_u64[2 * h + 1] = np.uint64(np.uint32(e)) | (np.uint64(t) << np.uint64(32))


@nb.njit(cache=True)
def _status_scan_view(MF, TAU, EV, KM, keys):
    """Unified-memory status scan over Metal shared-buffer views (zero copy, zero extra GPU dispatch)."""
    n_missed = 0
    n_active = 0
    flagged = 0
    for i in range(len(MF)):
        if TAU[i] > 0.0:
            n_active += 1
        if MF[i] == 1:
            keys[n_missed] = KM[i]
            n_missed += 1
        if EV[i] < 0:
            flagged = 1
    return n_missed, n_active, flagged


@nb.njit
def _sort_slots_serial(SID, XC, N):
    for i in range(len(N)):
        for a in range(1, N[i]):
            x = XC[i, a]
            if XC[i, a - 1] >= x:
                continue
            s = SID[i, a]; b = a - 1
            while b >= 0 and XC[i, b] < x:
                SID[i, b + 1] = SID[i, b]; XC[i, b + 1] = XC[i, b]; b -= 1
            SID[i, b + 1] = s; XC[i, b + 1] = x


_SERIAL_CPU_RESUME_CACHE = {}


def _cpu_kernels_resume_serial(lm, rules, species, hc):
    """Serial (parallel=False) CPU resume kernels for tiny tails (avoids Numba thread-pool barrier overhead)."""
    from . import kcache
    text = rk.module_text("cpu", lm, rules, species, 5, "net", "lean", hc, "aos", True)
    text = text.replace("prange(", "range(").replace("parallel=True", "parallel=False")
    pair = _SERIAL_CPU_RESUME_CACHE.get(text)
    if pair is None:
        fn = getattr(lm, "fn", None) is not None and rules == "incr"
        mod = kcache.module(text, "cpuser_%s_%s%s" % (rules, species, "_fn" if fn else ""))
        pair = (mod.run_init, mod.run_walk)
        _SERIAL_CPU_RESUME_CACHE[text] = pair
    return pair


def _rows(d, r0, r1):
    """Rows r0..r1 of table d's host view, to write. A HIP array (_hip_nf) has its own device memory: it notes the rows
    and sends only those; a Metal array is shared memory."""
    note = getattr(d, "rows_to_write", None)
    return d._mapped_view()[r0:r1] if note is None else note(r0, r1)


def _slots(d, idx):
    """Table d's whole host view, of which only the rows idx will be written."""
    note = getattr(d, "slots_to_write", None)
    return d._mapped_view() if note is None else note(idx)


def _select_nf_backend(backend=None):
    """Resolve the GPU backend for LazyGpuEngine: 'cuda', 'metal' or 'hip'."""
    from .. import _backend
    if backend is not None:
        b = str(backend).lower()
        if b in ("cuda", "metal"):
            return b
        if b in ("hip", "amd", "rocm"):
            return "hip"
        raise ValueError("unknown GPU backend %r; use 'cuda', 'metal', 'hip' or None" % (backend,))
    b = _backend.get_backend("auto")
    if b is None:
        from .._backend import no_gpu_error
        raise no_gpu_error()
    return b.name


class LazyGpuEngine(LazyCpuEngine):
    """The same on the GPU (CUDA, Apple Metal, or AMD through HIP, which runs the Metal path): one thread per walker
    (lanes=1) or a cooperative group of lanes per walker (lanes=2..32); each launch gives every walker at most
    tau / chunks of time; walkers that miss stop on the GPU while the others go on; between launches the host fills the
    missed entries and updates the tables."""

    def __init__(self, lm, C, layout="auto", tpb=128, tail=None, rules="generated", lanes=1, species="scan", update=None, maxreg=None, unroll=None, scan=None, core=0,
                 core_pick=None, backend=None):
        """tail: once at most this many walkers are still running (default: max(512, walkers / 64)), they are finished on
        the CPU (16 threads beat a nearly idle GPU there); the result is the same walker for walker.
        lanes: GPU lanes per walker (1: one thread per walker; 2-32: a group of lanes works on one walker's events
        together, coop_rule_kernel.py; needs rules "incr" and one row per walker, layout "aos").
        update (lanes above 1): "split" (default; the sums and rule rates shared over the lanes) or "lane0" (the group's
        first lane does all of the update); environment RK_COOP_UPDATE. maxreg: registers per thread cap for the lanes
        kernel (0: none, the default; environment RK_MAXREG). unroll: groups of lanes' slots the scan reads per step
        (1, 2, 4 or 8; default 4; environment RK_SCAN_UNROLL). scan: "lane" (default since 2026-10-05) or "groups" (lane g reads slots g, G + g, ...)
        ("lane": lane g reads unroll consecutive slots; one prefix sum per step); environment RK_SCAN_LAYOUT.
        None of these changes the results.
        core > 0 (lanes above 1, scan, rules "incr"): the dense core (species with ids below core have their copy
        numbers at fixed positions, no slots); the walkers are finished on the GPU (tail 0)."""
        self.core = int(core)
        self.core_pick = core_pick_mode(core_pick)
        self._kc = (2 if self.core_pick == "indexed" else 1) if self.core else 0
        if self.core:
            if lanes < 2 or species != "scan" or rules != "incr":
                raise ValueError("core: lanes above 1, species scan, rules incr")
            tail = 0
        if getattr(lm, "local_rules", None):                          # (the CPU finish does not follow new kernel rules)
            tail = 0
        self.backend_name = _select_nf_backend(backend)
        self.lm, self.C, self.tpb, self.tail, self.rules, self.lanes, self.species = lm, int(C), tpb, tail, rules, int(lanes), species
        if self.lanes > 1 and species not in ("scan", "bitmap"):
            raise ValueError("lanes per walker above 1: species search scan or bitmap")
        self._cinit, self._cwalk = None, None
        self._cinit_s, self._cwalk_s = None, None
        self._cfin_ws = None
        self.hc = 1 << max(4, int(math.ceil(math.log2(2 * self.C))))
        if self.lanes > 1:
            if rules != "incr":
                raise ValueError("lanes per walker above 1 need rules 'incr'")
            self.layout = "aos"
            self.update = update or os.environ.get("RK_COOP_UPDATE", "split")
            self.maxreg = int(maxreg if maxreg is not None else os.environ.get("RK_MAXREG", "0") or 0)
            self.unroll = int(unroll if unroll is not None else os.environ.get("RK_SCAN_UNROLL", "4") or 4)
            self.scan = scan or os.environ.get("RK_SCAN_LAYOUT", "lane")
        else:
            if layout == "auto":
                # functional and local rate laws need one row per walker (rule_kernel._fn_of; segment's local-rule
                # check): "auto" picks "aos" for them instead of a layout the kernel then refuses. Other models keep
                # soa / sums. (speed_bench --lanes 1 lost every functional model to this, suite run 19 Oct 2026.)
                one_row = getattr(lm, "fn", None) is not None or bool(getattr(lm, "local_rules", None))
                layout = "aos" if one_row else ("soa" if self.C <= rk.AUTO_SOA_SLOTS else "sums")
            self.layout = layout
        self._dev, self._dev_version = None, None
        self._buf = None
        self._tbl_ptrs = None
        self._scal_buf = None
        self._metal_mm_dtype = None
        self.audit = None          # a list: one record per launch is appended to it (costs a copy of the event counts per launch)
        self.upload_seconds = 0.0
        self._host_path = "cuda" if self.backend_name == "cuda" else "metal"        # HIP takes the Metal host code
        if self._host_path == "metal":
            self.cuda = None
            if self.backend_name == "hip":
                from . import _hip_nf as _metal                    # the same calls, on HIP arrays and converted kernels
                _metal.check_device()
                self.tpb = max(32, (int(tpb) + 31) // 32 * 32)     # whole waves: a walker's lanes never span two
            else:
                from .. import _metal
            from . import _metal_nf
            self._metal = _metal
            self._metal_nf = _metal_nf
            self._mm8 = os.environ.get("RK_MM8", "1") not in ("0", "")
            mm_dt = np.uint8 if (self._mm8 and int(np.asarray(lm.mm).max(initial=0)) <= 255) else np.uint16
            if mm_dt == np.uint16:
                self._mm8 = False
            self._compile_metal(mm_dt)
            self._tbl_ptrs = _metal.device_array(_metal_nf.N_TABLE_SLOTS, np.uint64)
            self._scal_buf = _metal.device_array(_metal_nf.SCALAR_NBYTES, np.uint8)
            self._dcs_dummy = _metal.device_array((1, 1), np.uint64)
            self._ws = None
            self._dr_ptr_buf = None
            self._dr_rule_buf = None
            self._dr_nr = 0
            self._dr_len = 0
            self._dr_shape = None
            self._const_ver = None
            self._buf_epoch = 0
            self._hsize = 1
            self._dfn_cache = None  # (shape_version, tuple[MetalArray, ...])
        else:
            from numba import cuda
            self.cuda = cuda
            if self.lanes > 1:
                from . import coop_rule_kernel as coop_kernel
                self._init, self._walk = coop_kernel.coop_kernels_resume(lm, self.lanes, self.hc, species, self.update, self.maxreg, self.unroll, self.scan,
                                                                         core=self._kc)
            else:
                self._init, self._walk = rk.gpu_kernels_resume(lm, rules, species, "net", "lean", self.hc, self.layout)
        # the CPU kernel that finishes the last walkers of a segment: compiled now when CPU tail is enabled
        if self.tail != 0:
            self._cinit, self._cwalk = rk.cpu_kernels_resume(lm, rules, species, "net", "lean", self.hc, core=self._kc)

    def _can_use_slab(self, DC: int = 0, halves: bool = False) -> bool:
        if self._host_path != "metal" or self.lanes != 1 or self._kc != 0 or DC != 0 or halves:
            return False
        if getattr(self.lm, "local_rules", None):
            return False
        fn_laws = rk._fn_of(self.lm, self.rules, self.layout)
        if fn_laws is not None and fn_laws.laws:
            return False
        raw = os.environ.get("EZG_METAL_NF_SLAB", "auto").strip().lower()
        if raw in ("0", "off", "false", "none"):
            return False
        return True

    def _compile_metal(self, mm_dtype):
        mm_dtype = np.dtype(mm_dtype)
        if self._metal_mm_dtype == mm_dtype:
            return
        if self.lanes > 1:
            self._init, self._walk = self._metal_nf.metal_kernels_coop(
                self.lm, self.lanes, self.hc, self.species, self.update,
                self.unroll, self.scan, core=self._kc, mm_dtype=mm_dtype)
            self._slab_kernels = None
        else:
            self._init, self._walk = self._metal_nf.metal_kernels_1lane(
                self.lm, self.rules, self.species, "net", "lean", self.hc,
                self.layout, core=self._kc, mm_dtype=mm_dtype)
            self._slab_kernels = None
        self._init, self._walk = self._kernel(self._init), self._kernel(self._walk)
        self._metal_mm_dtype = mm_dtype
        self._walk_fc_cache = {}
        self._slab_walk_fc_cache = {}

    def _kernel(self, k):
        """A kernel of _metal_nf for this engine's device: itself on Metal, converted on HIP."""
        return k if self.backend_name == "metal" else self._metal.kernel(k)

    def _get_slab_kernels(self):
        if self._slab_kernels is None or getattr(self, "_slab_C", None) != self.C:
            ks = self._metal_nf.metal_kernels_1lane_slab(
                self.lm, self.C, self.hc, self.rules, self.species, mm_dtype=self._metal_mm_dtype)
            self._slab_kernels = tuple(self._kernel(k) for k in ks[:3]) + tuple(ks[3:])
            self._slab_C = self.C
            self._slab_walk_fc_cache = {}
        return self._slab_kernels

    def _walk_metal_spec(self, do_count: int, budget: int, skip_cum_init: bool = False, slab: bool = False):
        """Return function-constant-specialized Metal walk kernel for current model/launch parameters."""
        lm = self.lm
        fc_do_count = 1 if (do_count & 1) else 0
        fc_has_budget = 1 if budget > 0 else 0
        fc_has_shift = 1 if int(np.asarray(lm.shift).max(initial=0)) > 0 else 0
        sb = int(lm.scale_bits)
        fc_fused_invs = 1 if (-30 <= sb <= 120) else 0
        nb = (int(lm.R) + rk.INCR_BLOCK - 1) // rk.INCR_BLOCK
        max_reg_nb = 8 if self.lanes == 1 else (self.lanes if self.update == "split" else 0)
        fc_reg_nb = nb if (self.rules == "incr" and 1 <= nb <= max_reg_nb) else 0
        fc_skip = 1 if (skip_cum_init and self.rules == "incr") else 0
        key = (fc_do_count, fc_has_budget, fc_has_shift, fc_fused_invs, fc_reg_nb, fc_skip)
        cache = self._slab_walk_fc_cache if slab else self._walk_fc_cache
        k = cache.get(key)
        if k is None:
            base_k = self._get_slab_kernels()[1] if slab else self._walk
            k = base_k.specialize((
                (0, fc_do_count), (1, fc_has_budget), (2, fc_has_shift),
                (3, fc_fused_invs), (4, fc_reg_nb), (5, fc_skip),
            ))
            cache[key] = k
        return k

    def _release_ws(self):
        ws = getattr(self, "_ws", None)
        if ws is not None:
            _, bufs = ws
            seen = set()
            for a in bufs.values():
                if hasattr(a, "release") and a is not getattr(self, "_dcs_dummy", None) and id(a) not in seen:
                    seen.add(id(a))
                    a.release()
            self._ws = None

    def release(self):
        """Explicitly release persistent GPU buffers held by this engine."""
        if getattr(self, "_host_path", None) != "metal":
            return
        self._release_ws()
        seen = set()
        for lst in (self._buf, self._dev):
            if lst:
                for a in lst:
                    if a is not None and id(a) not in seen:
                        seen.add(id(a))
                        a.release()
        dfn_c = getattr(self, "_dfn_cache", None)
        if dfn_c is not None:
            for a in dfn_c[1]:
                if a is not None and id(a) not in seen:
                    seen.add(id(a))
                    a.release()
            self._dfn_cache = None
        self._buf = None
        self._dev = None
        self._dev_version = None
        for attr in ("_tbl_ptrs", "_scal_buf", "_dcs_dummy", "_dr_ptr_buf", "_dr_rule_buf"):
            a = getattr(self, attr, None)
            if a is not None and id(a) not in seen:
                seen.add(id(a))
                a.release()
                setattr(self, attr, None)
        self._dr_nr = 0
        self._dr_len = 0
        self._dr_shape = None
        self._const_ver = None
        self._buf_epoch = 0

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    def _tables_metal(self):
        """Synchronize dynamically growing model tables into packed AoS Metal shared buffers (16 buffers)."""
        lm, mt, mnf = self.lm, self._metal, self._metal_nf
        v = lm.version
        sh_ver = (lm.shape_version, lm.scale_bits)
        if v == self._dev_version and self._dev is not None and self._const_ver == sh_ver:
            return self._dev
        t0 = time.perf_counter()
        st = lm.static()
        reallocated = False
        if self._dev is None:
            # 16 packed Metal buffers:
            #  0: r_meta (RuleMeta[R])   1: mm (ns, P)        2..4: sig_ptr/pat/m   5..7: dg_ptr/rule/w
            #  8: H (HashEntry[hsize])   9: e_cum            10: e_rx              11: rx_ptr (nr+1, 4)
            # 12: sisv (n_si, 2)        13: dm_pv (n_dm, 2)  14: dd_rv (n_dd, 2)   15: dr_rule (dr_len)
            self._dev = [None] * 16
            self._buf = [None] * 16
            self._up  = [0] * 16
            self._hepoch = None
            self._hlog = 0
            self._const_ver = None
            self._dr_nr = 0
            self._dr_len = 0
            self._dr_shape = None
            reallocated = True

        def _as_c(arr, dt=None):
            if isinstance(arr, np.ndarray) and arr.flags.c_contiguous and (dt is None or arr.dtype == dt):
                return arr
            return np.ascontiguousarray(arr, dt) if dt is not None else np.ascontiguousarray(arr)

        # Helper to grow/append a 1-D or 2-D buffer slot `slot` without per-launch slicing
        def _sync_1d(slot, arr):
            nonlocal reallocated
            a = _as_c(arr)
            n = len(a)
            d = self._buf[slot]
            if d is None or n > d.shape[0] or d.dtype != a.dtype or d.shape[1:] != a.shape[1:]:
                if d is not None:
                    d.release()
                cap = max(int(n * TABLE_GROWTH) + 16, 16)
                d = mt.device_array((cap,) + a.shape[1:], a.dtype, zero=False)
                _rows(d, 0, n)[:] = a
                self._buf[slot] = d
                self._dev[slot] = d
                reallocated = True
            else:
                s0 = self._up[slot] if self._up[slot] >= 2 else 0
                if n > s0:
                    _rows(d, s0, n)[:] = a[s0:n]
            self._up[slot] = n

        def _sync_pair_i32(slot, a_raw, b_raw):
            nonlocal reallocated
            a = _as_c(a_raw, np.int32)
            b = _as_c(b_raw, np.int32)
            n = len(a)
            d = self._buf[slot]
            if d is None or n > d.shape[0]:
                if d is not None:
                    d.release()
                cap = max(int(n * TABLE_GROWTH) + 16, 16)
                d = mt.device_array((cap, 2), np.int32, zero=False)
                mv = _rows(d, 0, n)
                mv[:, 0] = a
                mv[:, 1] = b
                self._buf[slot] = d
                self._dev[slot] = d
                reallocated = True
            else:
                s0 = self._up[slot] if self._up[slot] >= 2 else 0
                if n > s0:
                    mv = _rows(d, s0, n)
                    mv[:, 0] = a[s0:n]
                    mv[:, 1] = b[s0:n]
            self._up[slot] = n

        # Slot 0: packed RuleMeta[R] (32 bytes each), updated only when shape/scale changes
        if self._const_ver != sh_ver or self._dev[0] is None:
            R = len(st[0])
            rm_arr = np.empty(max(R, 1), dtype=mnf.RULE_META_DTYPE)
            if R > 0:
                rm_arr["p1"][:R] = st[0]
                rm_arr["p2"][:R] = st[1]
                rm_arr["half"][:R] = st[3]
                rm_arr["pad"][:R] = 0
                rm_arr["K"][:R] = st[2]
                rm_arr["L"][:R] = st[4]
            if self._dev[0] is not None and self._dev[0].shape == (len(rm_arr),) and self._dev[0].dtype == mnf.RULE_META_DTYPE:
                self._dev[0].copy_from(rm_arr)
            else:
                if self._dev[0] is not None:
                    self._dev[0].release()
                self._dev[0] = mt.to_device(rm_arr)
                reallocated = True

        # Slot 1: mm (uint8 while max <= 255, else uint16)
        a_mm = _as_c(st[5])
        n_mm = len(a_mm)
        d_mm = self._buf[1]
        if self._mm8 and d_mm is not None and d_mm.dtype == np.uint8:
            s0 = self._up[1] if self._up[1] >= 2 else 0
            if n_mm > s0 and int(a_mm[s0:n_mm].max(initial=0)) > 255:
                self._mm8 = False
        elif self._mm8 and int(a_mm.max(initial=0)) > 255:
            self._mm8 = False
        want_mm = np.dtype(np.uint8) if self._mm8 else a_mm.dtype
        if want_mm != self._metal_mm_dtype:
            self._compile_metal(want_mm)
        conv_mm = (lambda x: x.astype(want_mm)) if want_mm != a_mm.dtype else (lambda x: x)
        if d_mm is None or n_mm > d_mm.shape[0] or d_mm.dtype != want_mm or d_mm.shape[1:] != a_mm.shape[1:]:
            if d_mm is not None:
                d_mm.release()
            cap = max(int(n_mm * TABLE_GROWTH) + 16, 16)
            d_mm = mt.device_array((cap,) + a_mm.shape[1:], want_mm, zero=False)
            _rows(d_mm, 0, n_mm)[:] = conv_mm(a_mm)
            self._buf[1] = d_mm
            self._dev[1] = d_mm
            reallocated = True
        else:
            s0 = self._up[1] if self._up[1] >= 2 else 0
            if n_mm > s0:
                _rows(d_mm, s0, n_mm)[:] = conv_mm(a_mm[s0:n_mm])
        self._up[1] = n_mm

        # Slots 2..7: sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w
        for slot, st_i in ((2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (7, 11)):
            _sync_1d(slot, st[st_i])

        # Slots 9..10: e_cum, e_rx
        _sync_1d(9, st[15])
        e_rx_arr = _as_c(st[16], np.int32)
        _sync_1d(10, e_rx_arr)

        # Slot 8: packed 16-byte HashEntry[hsize] (stored as (hsize, 2) uint64; tot==1 stores e_rx[e0] directly!)
        hk = _as_c(st[12], np.uint64)
        he = _as_c(st[13], np.int32)
        ht = _as_c(st[14], np.uint32)
        log = getattr(lm, "h_log", None)
        if log is None or self._hepoch != lm.h_epoch or self._dev[8] is None or self._dev[8].shape[0] != len(hk):
            if self._dev[8] is not None:
                self._dev[8].release()
            dH = mt.device_array((len(hk), 2), np.uint64, zero=False)
            _pack_hash_full(hk, he, ht, e_rx_arr, dH._mapped_view().ravel())
            self._dev[8] = dH
            self._hsize = len(hk)
            self._hepoch = getattr(lm, "h_epoch", None)
            self._hlog = len(log) if log is not None else 0
            reallocated = True
        elif len(log) > self._hlog:
            idx = np.unique(np.concatenate(log[self._hlog:]))
            self._hlog = len(log)
            if len(idx) > len(hk) // 8:
                _pack_hash_full(hk, he, ht, e_rx_arr, self._dev[8]._mapped_view().ravel())
            else:
                _pack_hash_idx(idx, hk, he, ht, e_rx_arr, _slots(self._dev[8], idx).ravel())

        # Slots 12..14: packed int2 pairs (si, sv), (dm_pat, dm_val), (dd_rule, dd_val)
        _sync_pair_i32(12, st[18], st[19])
        _sync_pair_i32(13, st[21], st[22])
        _sync_pair_i32(14, st[24], st[25])

        # Slots 11 & 15: packed int4 rx_ptr (.x=sp, .y=dm_ptr, .z=dd_ptr, .w=dr_ptr) + deduplicated dr_rule
        sp_arr = _as_c(st[17], np.int32)
        dm_ptr = _as_c(st[20], np.int32)
        dd_ptr = _as_c(st[23], np.int32)
        nr = len(dm_ptr) - 1
        if self._dr_shape != lm.shape_version or self._buf[11] is None:
            self._dr_nr = 0
            self._dr_len = 0
            self._dr_shape = lm.shape_version
        d_rp = self._buf[11]
        if d_rp is None or nr + 1 > d_rp.shape[0]:
            cap_p = max(int((nr + 1) * TABLE_GROWTH) + 16, 16)
            new_p = mt.device_array((cap_p, 4), np.int32, zero=False)
            pv = _rows(new_p, 0, self._dr_nr + 1)
            if d_rp is not None and self._dr_nr > 0:
                pv[:] = d_rp._mapped_view()[:self._dr_nr + 1]
                d_rp.release()
            else:
                pv[0, :] = 0
                if d_rp is not None:
                    d_rp.release()
            self._buf[11] = new_p
            self._dev[11] = new_p
            d_rp = new_p
            reallocated = True
        if self._buf[15] is None:
            d_dr0 = mt.device_array(16, np.int32, zero=True)
            self._buf[15] = d_dr0
            self._dev[15] = d_dr0
            reallocated = True
        if nr > self._dr_nr:
            fn_t = lm.fn_tables()
            has_o = 1 if len(fn_t) == 4 else 0
            o_ptr = _as_c(fn_t[2], np.int32) if has_o else np.zeros(1, np.int32)
            o_rule = _as_c(fn_t[3], np.int32) if has_o else np.zeros(1, np.int32)
            ptrs_new, rules_new, n_add = _build_dr_chunk(
                self._dr_nr, nr, self._dr_len,
                dm_ptr, _as_c(st[21], np.int32),
                dd_ptr, _as_c(st[24], np.int32),
                _as_c(st[26], np.int32),
                has_o, o_ptr, o_rule, int(lm.R),
            )
            j0 = self._dr_nr
            pv = _rows(d_rp, j0 + 1, nr + 1)
            pv[:, 0] = sp_arr[j0 + 1:nr + 1]
            pv[:, 1] = dm_ptr[j0 + 1:nr + 1]
            pv[:, 2] = dd_ptr[j0 + 1:nr + 1]
            pv[:, 3] = ptrs_new
            if n_add > 0:
                need = self._dr_len + n_add
                d_dr = self._buf[15]
                if need > d_dr.shape[0]:
                    cap_r = max(int(need * TABLE_GROWTH) + 16, 16)
                    new_r = mt.device_array(cap_r, np.int32, zero=False)
                    if self._dr_len > 0:
                        _rows(new_r, 0, self._dr_len)[:] = d_dr._mapped_view()[:self._dr_len]
                    d_dr.release()
                    self._buf[15] = new_r
                    self._dev[15] = new_r
                    d_dr = new_r
                    reallocated = True
                _rows(d_dr, self._dr_len, need)[:] = rules_new[:n_add]
                self._dr_len = need
            self._dr_nr = nr

        # Update Metal 3 gpuAddress pointer slots 0..15 ONLY when a buffer was allocated/grown
        if reallocated:
            ptrs = self._tbl_ptrs._mapped_view()
            for i in range(16):
                ptrs[i] = self._dev[i].gpu_address
            self._buf_epoch += 1
        self._const_ver = sh_ver
        self._dev_version = v
        self.upload_seconds += time.perf_counter() - t0
        return self._dev

    def _tables(self):
        """The tables on the device. Every table but the hash index only grows at its end, so only the new tail is
        uploaded (into device buffers that grow by doubling); the hash index is patched slot by slot from the model's
        log of written slots, or uploaded whole when it was rebuilt."""
        lm, cuda = self.lm, self.cuda
        v = lm.version
        if v == self._dev_version:
            return self._dev
        t0 = time.perf_counter()
        st = lm.static()
        if self._dev is None:
            self._dev = [None] * len(st); self._buf = [None] * len(st); self._up = [0] * len(st); self._hepoch = None; self._hlog = 0
            self._mm8 = os.environ.get("RK_MM8", "1") not in ("0", "")
        for i, a in enumerate(st):
            a = np.ascontiguousarray(a)
            if i < 5 or i == len(st) - 1:                               # rule constants, and the column -> rule map (p_rule,
                                                                        # changed in place when kernel rules are added):
                if not hasattr(self, "_const_host"):                    # uploaded again only when they change
                    self._const_host = {}
                h = self._const_host.get(i)
                if self._dev[i] is None or h is None or h.shape != a.shape or not np.array_equal(h, a):
                    self._dev[i] = cuda.to_device(a)
                    self._const_host[i] = a.copy()
                continue
            if i in (12, 13, 14):
                continue
            n = len(a); d = self._buf[i]
            want = a.dtype
            if i == 5:                                                  # species x pattern counts: one byte each while they fit
                if self._mm8 and d is not None and d.dtype == np.uint8:
                    s0 = self._up[i] if self._up[i] >= 2 else 0
                    if n > s0 and int(a[s0:n].max(initial=0)) > 255:
                        self._mm8 = False
                elif self._mm8 and int(a.max(initial=0)) > 255:
                    self._mm8 = False
                want = np.dtype(np.uint8) if self._mm8 else a.dtype
            conv = (lambda x: x.astype(want)) if want != a.dtype else (lambda x: x)
            if d is None or n > d.shape[0] or d.dtype != want or d.shape[1:] != a.shape[1:]:
                if d is not None:                                       # the old buffer goes before the new one is made
                    d = None; self._buf[i] = None; self._dev[i] = None
                    _clear_pending(cuda)
                cap = max(int(n * TABLE_GROWTH) + 16, 16)
                d = cuda.device_array((cap,) + a.shape[1:], want)
                d[:n].copy_to_device(conv(a))
                self._buf[i] = d
            else:
                s0 = self._up[i] if self._up[i] >= 2 else 0            # a length-1 table may be the empty table's placeholder
                if n > s0:
                    d[s0:n].copy_to_device(conv(a[s0:n]))
            self._up[i] = n
            self._dev[i] = d[:n]
        hk, he, ht = st[12], st[13], st[14]
        log = getattr(lm, "h_log", None)
        if log is None or self._hepoch != lm.h_epoch or self._dev[12] is None or self._dev[12].shape[0] != len(hk):
            self._dev[12] = self._dev[13] = self._dev[14] = None
            _clear_pending(cuda)
            self._dev[12], self._dev[13], self._dev[14] = cuda.to_device(hk), cuda.to_device(he), cuda.to_device(ht)
            self._hepoch = getattr(lm, "h_epoch", None); self._hlog = len(log) if log is not None else 0
        elif len(log) > self._hlog:
            idx = np.unique(np.concatenate(log[self._hlog:]))
            self._hlog = len(log)
            if len(idx) > len(hk) // 8:
                self._dev[12].copy_to_device(hk); self._dev[13].copy_to_device(he); self._dev[14].copy_to_device(ht)
            else:
                k = len(idx)
                _scatter3(cuda)[(k + 127) // 128, 128](self._dev[12], self._dev[13], self._dev[14], cuda.to_device(idx),
                                                        cuda.to_device(np.ascontiguousarray(hk[idx])), cuda.to_device(np.ascontiguousarray(he[idx])),
                                                        cuda.to_device(np.ascontiguousarray(ht[idx])))
        self._dev_version = v
        self.upload_seconds += time.perf_counter() - t0
        return self._dev

    def segment(self, SID, XC, N, seed, tau, chunks=1, defer=False, budget=0, halves=False, _nocopy=False):
        """defer, budget: as LazyCpuEngine.segment; the deferred fill runs on the host while the next launch runs on the GPU.
        halves: the two halves of the ensemble take turns (halves_schedule): one half's launch runs while the host fills
        the other half's missed entries; the CPU engine with halves=True gives the same results."""
        _segment_checks(tau, chunks, budget)
        if self._host_path == "metal":
            return self._segment_metal(SID, XC, N, seed, tau, chunks=chunks, defer=defer, budget=budget, halves=halves, _nocopy=_nocopy)
        self._budget = int(budget)
        cuda, lm, C = self.cuda, self.lm, self.C
        T0 = time.perf_counter()
        release_device_memory(cuda)                                  # the last segment's walker arrays
        SID = np.array(SID, I32, order="C"); XC = np.array(XC, np.uint32, order="C"); N = np.array(N, I32)
        DC = min(self.core, lm.ns)                                   # the core for this segment: ids below DC
        if DC:
            SID, XC, N, CCORE = split_core(SID, XC, N, DC)
        _sort_slots(SID, XC, N)
        n = len(N)
        tr = rk.LAYOUTS[self.layout]
        shp = lambda name, k: (k, n) if name in tr else (n, k)
        put = lambda name, a: cuda.to_device(np.ascontiguousarray(a.T) if name in tr else a)
        get = lambda name, d: np.ascontiguousarray(d.copy_to_host().T) if name in tr else d.copy_to_host()
        dSID = put("SID", SID); dXC = put("XC", XC); dN = cuda.to_device(N)
        dSLOT = cuda.device_array(shp("SLOT", self.hc), np.uint16)
        W, ubm = ((C + 63) >> 6, 1) if self.species == "bitmap" else (1, 0)
        if lm.local_rules and (ubm or halves or self.layout != "aos"):
            raise ValueError("local rate laws: species scan, layout aos, no halves")
        dS = cuda.to_device(seeds_for(n, seed)); dEV = cuda.to_device(np.zeros(n, np.int64)); dMX = cuda.to_device(np.zeros(n, np.uint64))
        dTAU = cuda.to_device(np.full(n, float(tau))); dKM = cuda.to_device(np.zeros(n, np.uint64)); dMF = cuda.to_device(np.zeros(n, np.int8))
        dCN = cuda.to_device(np.zeros((1, 1), np.int32))
        CH = float(tau) / chunks * (1 + 1e-12)
        blocks = (n + self.tpb - 1) // self.tpb
        wblocks = (n * self.lanes + self.tpb - 1) // self.tpb                 # lanes per walker: that many threads each
        dCC = cuda.to_device(CCORE) if DC else None
        gbox = {}

        def setup():
            """The walkers' sums, rates, core tables, from their slots: at the start, and again when a local rate law's new
            class added kernel rules or columns (the new ones' sums are zero, the others' the same); as the CPU's."""
            gbox.clear()
            _clear_pending(cuda)
            dM = cuda.device_array(shp("M", lm.P), np.int64)
            dD = cuda.device_array(shp("D", lm.R), np.int64); dCUM = cuda.device_array(shp("CUM", rk.cum_columns(self.rules, lm.R)) if self.rules == "incr" else (1, 1), np.uint64)
            dBM = cuda.device_array(shp("BM", lm.P * W), np.uint64) if ubm else cuda.device_array((1, 1), np.uint64)   # init clears it
            Wk = W
            dpc = ()
            if DC:                                                               # the core's copy numbers, and its shared lists
                Wk, dBM = DC, dCC
                dpc = tuple(cuda.to_device(a) for a in (core_tables(lm, DC) if self._kc == 1 else icore_tables(lm, DC)))
            dfn = tuple(cuda.to_device(a) for a in lm.fn_tables())              # functional rate laws' tables (after the core's)
            dev = self._tables()
            self._init[blocks, self.tpb](dSID, dXC, dSLOT, dM, dD, dBM, dN, lm.ns, lm.P, lm.R, Wk, ubm, *dev[6:12])
            if DC:
                _core_add(cuda)[blocks, self.tpb](dBM, dM, dD, *dev[6:12])
                if self._kc == 2:                                                # the chunk sums, then the tables in the kernels' order
                    dCS = cuda.device_array((n, max(int(dpc[3].copy_to_host()[-1]), 1)), np.uint64)
                    _icore_sums(cuda)[blocks, self.tpb](dBM, dCS, dpc[0], dpc[1], dpc[2], dpc[3])
                    dpc = (dpc[0], dpc[1], dpc[2], dCS) + tuple(dpc[3:])
            gbox.update(dM=dM, dD=dD, dCUM=dCUM, dBM=dBM, W=Wk, dpc=tuple(dpc) + dfn, shape=lm.shape_version)

        setup()
        dM, dD, dCUM, dBM, W, dpc = gbox["dM"], gbox["dD"], gbox["dCUM"], gbox["dBM"], gbox["W"], gbox["dpc"]
        launches = misses = 0; t_kernel = 0.0; e0 = lm.stats["engine_seconds"]; u0 = self.upload_seconds
        if self.audit is not None:
            a_ev = np.zeros(n, np.int64); a_active = n; a_end = None
        t_overlap = 0.0                                                          # deferred fills done while a launch ran
        t_status = t_tables = 0.0
        pending = None
        status = _status(cuda)
        dCNT = cuda.device_array(3, np.int64); dKEYS = cuda.device_array(n, np.uint64)
        zero3 = np.zeros(3, np.int64)
        sblocks = (n + 255) // 256
        cuda.synchronize(); t_setup = time.perf_counter() - T0
        if halves:
            if n < 2:
                raise ValueError("halves: at least 2 walkers")
            cut = (0, n // 2, n)
            sl = lambda a, h: a[cut[h]:cut[h + 1]] if a.shape[0] == n else a
            box = {"misses": 0, "kernel": 0.0, "status": 0.0, "tables": 0.0, "t0": 0.0, "fill_overlap": 0.0}
            dc = int(budget) << 1

            def launch(h):
                t1 = time.perf_counter(); dev = self._tables(); box["tables"] += time.perf_counter() - t1
                nh = cut[h + 1] - cut[h]
                pch = tuple(sl(a, h) if (self._kc == 2 and q == 3) else a for q, a in enumerate(dpc))
                box["t0"] = time.perf_counter()
                self._walk[(nh * self.lanes + self.tpb - 1) // self.tpb, self.tpb](
                    *[sl(a, h) for a in (dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, dTAU, dKM, dMF)], CH, dCN, dc, C, lm.R, W,
                    F(2.0 ** -lm.scale_bits), len(dev[12]) - 1, *dev, *pch)
                dCNT.copy_to_device(zero3)
                status[(nh + 255) // 256, 256](sl(dMF, h), sl(dTAU, h), sl(dEV, h), sl(dKM, h), dCNT, dKEYS)

            def fill_overlapped(keys):
                t1 = time.perf_counter(); lm.fill(keys); lm.static(); box["fill_overlap"] += time.perf_counter() - t1

            def finish(h):
                cuda.synchronize(); box["kernel"] += time.perf_counter() - box["t0"]
                t1 = time.perf_counter()
                cnt = dCNT.copy_to_host()
                flag = rk.flag_of(sl(dEV, h).copy_to_host()) if cnt[2] else None
                keys = np.unique(dKEYS[:int(cnt[0])].copy_to_host()) if cnt[0] else None
                box["misses"] += int(cnt[0])
                box["status"] += time.perf_counter() - t1
                return keys, int(cnt[1]), flag

            flag, launches = halves_schedule(launch, finish, fill_overlapped)
            if flag is not None:
                return {"flag": flag}
            t0 = time.perf_counter()
            SIDo, XCo, No = get("SID", dSID), get("XC", dXC), dN.copy_to_host()
            EV = dEV.copy_to_host()
            if DC:
                m = merge_core(SIDo, XCo, No, dBM.copy_to_host(), C)
                if m is None:
                    return {"flag": "capacity"}
                SIDo, XCo, No = m
            t_down = time.perf_counter() - t0; total = time.perf_counter() - T0
            return {"SID": SIDo, "CNT": XCo, "N": No, "events": EV, "max_total": dMX.copy_to_host(), "flag": None,
                    "launches": launches, "walker_misses": box["misses"], "kernel_seconds": box["kernel"],
                    "engine_seconds": lm.stats["engine_seconds"] - e0, "upload_seconds": self.upload_seconds - u0,
                    "cpu_tail_seconds": 0.0, "cpu_tail_walkers": 0, "cpu_tail_launches": 0, "setup_seconds": t_setup,
                    "download_seconds": t_down, "total_seconds": total, "host_seconds": total - t_setup - box["kernel"] - t_down,
                    "overlapped_fill_seconds": box["fill_overlap"], "status_seconds": box["status"], "tables_seconds": box["tables"]}
        while True:
            if lm.shape_version != gbox["shape"]:                               # new kernel rules or columns (local rate laws)
                cuda.synchronize()
                dM = dD = dCUM = dpc = None
                setup()
                dM, dD, dCUM, dBM, W, dpc = gbox["dM"], gbox["dD"], gbox["dCUM"], gbox["dBM"], gbox["W"], gbox["dpc"]
            t1 = time.perf_counter(); dev = self._tables(); t_tables += time.perf_counter() - t1
            cuda.synchronize(); t0 = time.perf_counter()
            self._walk[wblocks, self.tpb](dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, dTAU, dKM, dMF, CH, dCN, int(budget) << 1, C, lm.R, W,
                                         F(2.0 ** -lm.scale_bits), len(dev[12]) - 1, *dev, *dpc)
            if pending is not None:                                              # defer: fill last launch's keys while this one runs,
                t1 = time.perf_counter(); lm.fill(pending); pending = None       # and get the tables' new rows ready on the host
                lm.static(); t_overlap += time.perf_counter() - t1
            dCNT.copy_to_device(zero3)
            status[sblocks, 256](dMF, dTAU, dEV, dKM, dCNT, dKEYS)
            cuda.synchronize(); t_kernel += time.perf_counter() - t0
            launches += 1
            t1 = time.perf_counter()
            cnt = dCNT.copy_to_host()
            if self.audit is not None:                                           # per launch: events per walker, time
                t_k = time.perf_counter() - t0
                ev_now = dEV.copy_to_host(); d = ev_now - a_ev; a_ev = ev_now
                self.audit.append({"kernel": t_k, "gap": (t0 - a_end) if a_end is not None else 0.0, "active": a_active,
                                   "missed": int(cnt[0]), "left": int(cnt[1]), "ev_sum": int(d[d > 0].sum()), "ev_max": int(d.max()),
                                   "ev_mean": float(d.sum()) / max(a_active, 1)})
                a_active = int(cnt[1]); a_end = time.perf_counter()
            n_missed, n_active, flagged = int(cnt[0]), int(cnt[1]), int(cnt[2])
            if flagged:
                flag = rk.flag_of(dEV.copy_to_host())
                if flag is not None:
                    return {"flag": flag}
            keys = None
            if n_missed:
                misses += n_missed
                keys = np.unique(dKEYS[:n_missed].copy_to_host())
            t_status += time.perf_counter() - t1
            if keys is not None:
                if defer and n_missed != n_active:                               # missed walkers are a subset of active ones
                    pending = keys
                else:
                    lm.fill(keys)
            if n_active == 0:
                break
            if n_active <= (self.tail if self.tail is not None else max(512, n // 64)):
                TAU = dTAU.copy_to_host()
                active = np.nonzero(TAU > 0)[0]
                t0 = time.perf_counter()                                         # pending goes to the tail: filled after its first launch
                SIDh, XCh, Nh, Sh, EVh, MXh = get("SID", dSID), get("XC", dXC), dN.copy_to_host(), dS.copy_to_host(), dEV.copy_to_host(), dMX.copy_to_host()
                t_down = time.perf_counter() - t0
                t0 = time.perf_counter()
                tl = self._cpu_finish(SIDh, XCh, Nh, Sh, EVh, MXh, TAU, CH, active, pending=pending, defer=defer)
                cpu_tail = time.perf_counter() - t0
                if tl["flag"] is not None:
                    return {"flag": tl["flag"]}
                total = time.perf_counter() - T0
                return {"SID": SIDh, "CNT": XCh, "N": Nh, "events": EVh, "max_total": MXh, "flag": None, "launches": launches,
                        "walker_misses": misses + tl["misses"], "kernel_seconds": t_kernel, "engine_seconds": lm.stats["engine_seconds"] - e0,
                        "upload_seconds": self.upload_seconds - u0, "cpu_tail_seconds": cpu_tail, "cpu_tail_walkers": len(active), "cpu_tail_launches": tl["launches"],
                        "setup_seconds": t_setup, "download_seconds": t_down, "total_seconds": total,
                        "host_seconds": total - t_setup - t_kernel - t_down - cpu_tail, "overlapped_fill_seconds": t_overlap,
                        "status_seconds": t_status, "tables_seconds": t_tables}
        t0 = time.perf_counter()
        EV = dEV.copy_to_host()
        flag = rk.flag_of(EV)
        if flag is not None:
            return {"flag": flag}
        SIDo, XCo, No = get("SID", dSID), get("XC", dXC), dN.copy_to_host()
        if DC:
            m = merge_core(SIDo, XCo, No, dBM.copy_to_host(), C)
            if m is None:
                return {"flag": "capacity"}
            SIDo, XCo, No = m
        out = {"SID": SIDo, "CNT": XCo, "N": No, "events": EV, "max_total": dMX.copy_to_host(), "flag": None,
               "launches": launches, "walker_misses": misses, "kernel_seconds": t_kernel, "engine_seconds": lm.stats["engine_seconds"] - e0,
               "upload_seconds": self.upload_seconds - u0, "cpu_tail_seconds": 0.0, "cpu_tail_walkers": 0, "cpu_tail_launches": 0}
        t_down = time.perf_counter() - t0; total = time.perf_counter() - T0
        out.update(setup_seconds=t_setup, download_seconds=t_down, total_seconds=total, host_seconds=total - t_setup - t_kernel - t_down,
                   overlapped_fill_seconds=t_overlap, status_seconds=t_status, tables_seconds=t_tables)
        return out

    def _segment_metal(self, SID, XC, N, seed, tau, chunks=1, defer=False, budget=0, halves=False, _nocopy=False):
        """Apple Metal implementation of LazyGpuEngine.segment with 100% CPU-vs-Metal parity, and AMD's (_hip_nf).

        On Metal the host's views are the device's memory. On HIP they are copies, so this code says what it does with
        them: `wrote(a, ...)` after writing through a view it kept, `_mapped_view()` for a view to read or write now.
        Only the status arrays (marked `eager`) are up to date in a kept view after a launch."""
        self._budget = int(budget)
        mt, mnf, lm, C = self._metal, self._metal_nf, self.lm, self.C
        wrote = getattr(mt, "wrote", lambda *arrays: None)
        if self._tbl_ptrs is None:
            self._tbl_ptrs = mt.device_array(mnf.N_TABLE_SLOTS, np.uint64)
        if self._scal_buf is None:
            self._scal_buf = mt.device_array(mnf.SCALAR_NBYTES, np.uint8)
        if self._dcs_dummy is None:
            self._dcs_dummy = mt.device_array((1, 1), np.uint64)
        T0 = time.perf_counter()
        DC = min(self.core, lm.ns)
        tr = rk.LAYOUTS[self.layout]
        n = len(N)
        shp = lambda name, k: (k, n) if name in tr else (n, k)

        def get(name, d):
            if name in tr:
                out = np.empty((d.shape[1], d.shape[0]), d.dtype)
                _transpose_into_2d(d._mapped_view(), out)
                return out
            return d.copy_to_host()

        W, ubm = ((C + 63) >> 6, 1) if self.species == "bitmap" else (1, 0)
        if lm.local_rules and (ubm or halves or self.layout != "aos"):
            raise ValueError("local rate laws: species scan, layout aos, no halves")

        use_slab = self._can_use_slab(DC=DC, halves=halves)
        if use_slab:
            tr = ()
            slab_init_k, _slab_walk_base, slab_unpack_k, slab_stride_c, slab_offs_c = self._get_slab_kernels()

        ws_key = (n, C, self.hc, DC, self.layout, use_slab)
        if self._ws is None or self._ws[0] != ws_key:
            self._release_ws()
            dSID = mt.device_array(shp("SID", C), np.int32, zero=False)
            dXC  = mt.device_array(shp("XC", C), np.uint32, zero=False)
            dN   = mt.device_array(n, np.int32, zero=False)
            dS   = mt.device_array(n, np.uint64, zero=False)
            dEV  = mt.device_array(n, np.int64, zero=False)
            dMX  = mt.device_array(n, np.uint64, zero=False)
            dTAU = mt.device_array(n, np.float64, zero=False)
            dKM  = mt.device_array(n, np.uint64, zero=False)
            dMF  = mt.device_array(n, np.int8, zero=False)
            if self.backend_name == "hip":
                for a in (dEV, dTAU, dKM, dMF):                    # read after every launch (_status_scan_view)
                    a.eager = True
            ws = {
                "dSID": dSID, "dXC": dXC, "dN": dN,
                "dSLOT": None if use_slab else mt.device_array(shp("SLOT", self.hc), np.uint16, zero=False),
                "dS": dS, "dEV": dEV, "dMX": dMX, "dTAU": dTAU, "dKM": dKM, "dMF": dMF,
                "dCN":  mt.device_array((1, 1), np.int32, zero=True),
                "dCC":  mt.device_array((n, max(DC, 1)), np.uint32, zero=False) if DC else None,
                "dSID_v": dSID._mapped_view(), "dXC_v": dXC._mapped_view(), "dN_v": dN._mapped_view(),
                "dS_v": dS._mapped_view(), "dEV_v": dEV._mapped_view(), "dMX_v": dMX._mapped_view(),
                "dTAU_v": dTAU._mapped_view(), "dKM_v": dKM._mapped_view(), "dMF_v": dMF._mapped_view(),
                "keys_scratch": np.empty(max(n, 1), np.uint64),
                "pr_key": None,
                "dM": None, "dD": None, "dCUM": None, "dBM": None,
                "dSLAB": None, "slab_stride": 0, "slab_offs": None,
            }
            self._ws = (ws_key, ws)
        else:
            ws = self._ws[1]

        dSID, dXC, dN, dSLOT = ws["dSID"], ws["dXC"], ws["dN"], ws["dSLOT"]
        dS, dEV, dMX, dTAU = ws["dS"], ws["dEV"], ws["dMX"], ws["dTAU"]
        dKM, dMF, dCN, dCC = ws["dKM"], ws["dMF"], ws["dCN"], ws["dCC"]
        sid_v, xc_v, n_v = ws["dSID_v"], ws["dXC_v"], ws["dN_v"]
        ev_v, mx_v, tau_v, km_v, mf_v = ws["dEV_v"], ws["dMX_v"], ws["dTAU_v"], ws["dKM_v"], ws["dMF_v"]
        sort_fn = _sort_slots_serial if n <= 256 else _sort_slots

        # Zero-copy unified-memory input staging (1 copy + in-place sort for non-transposed SID/XC)
        if DC == 0 and "SID" not in tr and "XC" not in tr:
            dSID.copy_from(SID)
            dXC.copy_from(XC)
            dN.copy_from(N)
            if n > 0:
                sort_fn(sid_v, xc_v, n_v)
                wrote(dSID, dXC)
        else:
            SID_c = np.array(SID, I32, order="C")
            XC_c = np.array(XC, np.uint32, order="C")
            N_c = np.array(N, I32)
            if DC:
                SID_c, XC_c, N_c, CCORE = split_core(SID_c, XC_c, N_c, DC)
                dCC.copy_from(CCORE)
            if n > 0:
                sort_fn(SID_c, XC_c, N_c)
            if "SID" in tr:
                _transpose_into_2d(SID_c, sid_v)
                wrote(dSID)
            else:
                dSID.copy_from(SID_c)
            if "XC" in tr:
                _transpose_into_2d(XC_c, xc_v)
                wrote(dXC)
            else:
                dXC.copy_from(XC_c)
            dN.copy_from(N_c)

        dS.copy_from(seeds_for(n, seed))
        dEV.zero()
        dMX.zero()
        tau_v.fill(float(tau))
        wrote(dTAU)
        dMF.zero()

        CH = float(tau) / chunks * (1 + 1e-12)
        blocks = (n + self.tpb - 1) // self.tpb
        wblocks = (n * self.lanes + self.tpb - 1) // self.tpb
        scal_view = self._scal_buf._mapped_view()
        keys_scratch = ws["keys_scratch"]
        gbox = {}

        def _release_gbox():
            a_cs = gbox.get("dCS")
            if a_cs is not None and a_cs is not self._dcs_dummy:
                a_cs.release()
            for a in gbox.get("dpc_core", ()):
                if a is not None:
                    a.release()
            gbox.clear()

        def _make_res(dev):
            res = [a for a in dev if a is not None]
            res.extend(gbox["dpc_core"])
            res.extend(gbox["dfn"])
            return res

        def setup(defer_init=False):
            _release_gbox()
            pr_key = (lm.P, lm.R, W, ubm, self.rules)
            if use_slab:
                if ws["pr_key"] != pr_key:
                    old_slab = ws.get("dSLAB")
                    if old_slab is not None:
                        old_slab.release()
                    ntiles = (n + 31) // 32
                    ws["dSLAB"] = mt.device_array((max(ntiles * slab_stride_c, 128),), np.uint8,
                                                  storage_mode=mt.STORAGE_PRIVATE, zero=False)
                    ws["slab_stride"] = slab_stride_c
                    ws["slab_offs"] = slab_offs_c
                    ws["pr_key"] = pr_key
                dSLAB = ws["dSLAB"]
                dM = dD = dCUM = dBM = None
            else:
                if ws["pr_key"] != pr_key:
                    for kb in ("dM", "dD", "dCUM", "dBM"):
                        old = ws.get(kb)
                        if old is not None and old is not dCC:
                            old.release()
                    ws["dM"] = mt.device_array(shp("M", lm.P), np.int64, zero=False)
                    ws["dD"] = mt.device_array(shp("D", lm.R), np.int64, zero=False)
                    ws["dCUM"] = mt.device_array(shp("CUM", rk.cum_columns(self.rules, lm.R)) if self.rules in ("incr", "table") else (1, 1), np.uint64, zero=False)
                    ws["dBM"] = dCC if DC else (mt.device_array(shp("BM", lm.P * W), np.uint64, zero=False) if ubm else mt.device_array((1, 1), np.uint64, zero=True))
                    ws["pr_key"] = pr_key
                dM, dD, dCUM, dBM = ws["dM"], ws["dD"], ws["dCUM"], ws["dBM"]
                dSLAB = None
            Wk = DC if DC else W
            dpc_core = ()
            dCS = self._dcs_dummy
            ptrs = self._tbl_ptrs._mapped_view()
            ptrs[mnf.SLOT_CORE_BASE:mnf.N_TABLE_SLOTS] = 0
            if DC:
                host_core = core_tables(lm, DC) if self._kc == 1 else icore_tables(lm, DC)
                dpc_core = tuple(mt.to_device(np.ascontiguousarray(a)) for a in host_core)
                for idx_c, arr_c in enumerate(dpc_core):
                    ptrs[mnf.SLOT_CORE_BASE + idx_c] = arr_c.gpu_address
                if self._kc == 2:
                    nchunks = max(int(host_core[3][-1]), 1)
                    dCS = mt.device_array((n, nchunks), np.uint64, zero=False)
            dfn_c = getattr(self, "_dfn_cache", None)
            if dfn_c is None or dfn_c[0] != lm.shape_version:
                if dfn_c is not None:
                    for old_f in dfn_c[1]:
                        if old_f is not None:
                            old_f.release()
                dfn = tuple(mt.to_device(np.ascontiguousarray(a)) for a in lm.fn_tables())
                self._dfn_cache = (lm.shape_version, dfn)
            else:
                dfn = dfn_c[1]
            for idx_f, arr_f in enumerate(dfn):
                ptrs[mnf.SLOT_FN_BASE + idx_f] = arr_f.gpu_address
            dev = self._tables_metal()

            if use_slab:
                init_ops = [
                    (slab_init_k, blocks, self.tpb, (dSID, dXC, dSLAB, dN, self._tbl_ptrs, self._scal_buf)),
                ]
            else:
                init_ops = [
                    (self._init, blocks, self.tpb, (dSID, dXC, dSLOT, dM, dD, dBM, dN, self._tbl_ptrs, self._scal_buf)),
                ]
                if DC:
                    init_ops.append((self._kernel(mnf.metal_core_add_kernel()), blocks, self.tpb, (dBM, dM, dD, self._tbl_ptrs, self._scal_buf)))
                    if self._kc == 2:
                        init_ops.append((self._kernel(mnf.metal_icore_sums_kernel()), blocks, self.tpb, (dBM, dCS, self._tbl_ptrs, self._scal_buf)))

            gbox.update(dM=dM, dD=dD, dCUM=dCUM, dBM=dBM, dSLAB=dSLAB, dCS=dCS, W=Wk,
                        dpc_core=dpc_core, dfn=dfn, shape=lm.shape_version, pending_init=init_ops)

            if not defer_init:
                sb = int(lm.scale_bits)
                invs_f = float(F(2.0 ** -sb))
                invs_eff_f = float(F(2.0 ** (sb - 30))) if (-30 <= sb <= 120) else 1.0
                if use_slab:
                    so = ws["slab_offs"]
                    mnf.pack_scalars_into(
                        scal_view,
                        nwalkers=n, C=C, R=lm.R, W=Wk, P=lm.P, ns=lm.ns, use_bm=ubm,
                        hmask=dev[8].shape[0] - 1, do_count=0, CH=CH, invs=invs_f, invs_eff=invs_eff_f,
                        mm_d1=dev[1].shape[1],
                        SID_d1=dSID.shape[1], XC_d1=dXC.shape[1],
                        SLOT_d1=self.hc, SLOT_d0=self.hc,
                        CNT_d1=dCN.shape[1],
                        tile_stride=ws["slab_stride"],
                        off_SID=so["SID"], off_XC=so["XC"], off_SLOT=so["SLOT"],
                        off_M=so["M"], off_D=so["D"], off_CUM=so["CUM"], off_BM=so["BM"],
                    )
                else:
                    mnf.pack_scalars_into(
                        scal_view,
                        nwalkers=n, C=C, R=lm.R, W=Wk, P=lm.P, ns=lm.ns, use_bm=ubm,
                        hmask=dev[8].shape[0] - 1, do_count=0, CH=CH, invs=invs_f, invs_eff=invs_eff_f,
                        mm_d1=dev[1].shape[1],
                        SID_d1=dSID.shape[1], XC_d1=dXC.shape[1],
                        SLOT_d1=dSLOT.shape[1], SLOT_d0=dSLOT.shape[0],
                        M_d1=dM.shape[1], D_d1=dD.shape[1], CUM_d1=dCUM.shape[1],
                        BM_d1=dBM.shape[1], CNT_d1=dCN.shape[1], CS_d1=dCS.shape[1],
                    )
                wrote(self._scal_buf)
                cb_init = mt.submit_batch_res(init_ops, resources=_make_res(dev))
                mt.wait_cb(cb_init)
                gbox["pending_init"] = None

        try:
            setup(defer_init=(not halves))
            dM, dD, dCUM, dBM, dCS, Wk = gbox["dM"], gbox["dD"], gbox["dCUM"], gbox["dBM"], gbox["dCS"], gbox["W"]
            launches = misses = 0
            t_kernel = t_gpu = 0.0
            e0 = lm.stats["engine_seconds"]; u0 = self.upload_seconds
            if self.audit is not None:
                a_ev = np.zeros(n, np.int64); a_active = n; a_end = None
            t_overlap = t_status = t_tables = 0.0
            pending = None
            t_setup = time.perf_counter() - T0
            sb = int(lm.scale_bits)
            invs_f32 = float(F(2.0 ** -sb))
            invs_eff_f32 = float(F(2.0 ** (sb - 30))) if (-30 <= sb <= 120) else 1.0
            dc = int(budget) << 1

            if halves:
                if n < 2:
                    raise ValueError("halves: at least 2 walkers")
                cut = (0, n // 2, n)
                box = {"misses": 0, "kernel": 0.0, "gpu": 0.0, "status": 0.0, "tables": 0.0, "fill_overlap": 0.0, "cb": None, "t0": 0.0}
                cum_valid_h = [False, False]
                halves_arrs = (dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, dTAU, dKM, dMF,
                               dCN, dCS, self._tbl_ptrs, self._scal_buf)

                def launch(h):
                    t1 = time.perf_counter(); dev = self._tables_metal(); box["tables"] += time.perf_counter() - t1
                    c0 = cut[h]
                    nh = cut[h + 1] - c0
                    walk_k = self._walk_metal_spec(dc, budget, skip_cum_init=cum_valid_h[h])
                    cum_valid_h[h] = True
                    mnf.pack_scalars_into(
                        scal_view,
                        nwalkers=nh, C=C, R=lm.R, W=Wk, P=lm.P, ns=lm.ns, use_bm=ubm,
                        hmask=self._hsize - 1, do_count=dc, CH=CH, invs=invs_f32, invs_eff=invs_eff_f32,
                        mm_d1=dev[1].shape[1],
                        SID_d1=dSID.shape[1], XC_d1=dXC.shape[1],
                        SLOT_d1=dSLOT.shape[1], SLOT_d0=dSLOT.shape[0],
                        M_d1=dM.shape[1], D_d1=dD.shape[1], CUM_d1=dCUM.shape[1],
                        BM_d1=dBM.shape[1], CNT_d1=dCN.shape[1], CS_d1=dCS.shape[1],
                        w_off=c0,
                    )
                    wrote(self._scal_buf)
                    box["t0"] = time.perf_counter()
                    box["cb"] = mt.submit_res(
                        walk_k, (nh * self.lanes + self.tpb - 1) // self.tpb, self.tpb,
                        halves_arrs, resources=_make_res(dev)
                    )

                def fill_overlapped(keys):
                    t1 = time.perf_counter(); lm.fill(keys); lm.static(); box["fill_overlap"] += time.perf_counter() - t1

                def finish(h):
                    gs = mt.wait_cb(box["cb"])
                    box["cb"] = None
                    box["kernel"] += time.perf_counter() - box["t0"]
                    if gs:
                        box["gpu"] += gs
                    t1 = time.perf_counter()
                    c0, c1 = cut[h], cut[h + 1]
                    n_m, n_a, flg = _status_scan_view(
                        dMF._mapped_view()[c0:c1], dTAU._mapped_view()[c0:c1],
                        dEV._mapped_view()[c0:c1], dKM._mapped_view()[c0:c1], keys_scratch
                    )
                    flag = rk.flag_of(dEV._mapped_view()[c0:c1]) if flg else None
                    keys = np.unique(keys_scratch[:n_m]) if n_m else None
                    box["misses"] += int(n_m)
                    box["status"] += time.perf_counter() - t1
                    return keys, int(n_a), flag

                flag, launches = halves_schedule(launch, finish, fill_overlapped)
                if flag is not None:
                    return {"flag": flag}
                t0 = time.perf_counter()
                SIDo, XCo, No = get("SID", dSID), get("XC", dXC), dN.copy_to_host()
                EV = dEV.copy_to_host()
                if DC:
                    m = merge_core(SIDo, XCo, No, dBM.copy_to_host(), C)
                    if m is None:
                        return {"flag": "capacity"}
                    SIDo, XCo, No = m
                t_down = time.perf_counter() - t0; total = time.perf_counter() - T0
                return {"SID": SIDo, "CNT": XCo, "N": No, "events": EV, "max_total": dMX.copy_to_host(), "flag": None,
                        "launches": launches, "walker_misses": box["misses"], "kernel_seconds": box["kernel"],
                        "gpu_kernel_seconds": box["gpu"],
                        "engine_seconds": lm.stats["engine_seconds"] - e0, "upload_seconds": self.upload_seconds - u0,
                        "cpu_tail_seconds": 0.0, "cpu_tail_walkers": 0, "cpu_tail_launches": 0, "setup_seconds": t_setup,
                        "download_seconds": t_down, "total_seconds": total, "host_seconds": total - t_setup - box["kernel"] - t_down,
                        "overlapped_fill_seconds": box["fill_overlap"], "status_seconds": box["status"], "tables_seconds": box["tables"]}

            prep_walk = None
            prep_epoch = -1
            prep_k = None
            cum_valid = False
            dSLAB = gbox.get("dSLAB")
            if use_slab:
                walk_arrs = (dSLAB, dN, dS, dEV, dMX, dTAU, dKM, dMF, dCN, self._tbl_ptrs, self._scal_buf, dSID, dXC)
            else:
                walk_arrs = (dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, dTAU, dKM, dMF,
                             dCN, dCS, self._tbl_ptrs, self._scal_buf)

            def _unpack_slab_if_needed():
                if use_slab:
                    slab_unpack_k[blocks, self.tpb](dSLAB, dSID, dXC, self._scal_buf)

            while True:
                if lm.shape_version != gbox["shape"]:
                    setup(defer_init=True)
                    dM, dD, dCUM, dBM, dCS, Wk = gbox["dM"], gbox["dD"], gbox["dCUM"], gbox["dBM"], gbox["dCS"], gbox["W"]
                    dSLAB = gbox.get("dSLAB")
                    if use_slab:
                        walk_arrs = (dSLAB, dN, dS, dEV, dMX, dTAU, dKM, dMF, dCN, self._tbl_ptrs, self._scal_buf, dSID, dXC)
                    else:
                        walk_arrs = (dSID, dXC, dSLOT, dM, dD, dCUM, dBM, dN, dS, dEV, dMX, dTAU, dKM, dMF,
                                     dCN, dCS, self._tbl_ptrs, self._scal_buf)
                    prep_walk = None
                    cum_valid = False
                t1 = time.perf_counter(); dev = self._tables_metal(); t_tables += time.perf_counter() - t1
                walk_k = self._walk_metal_spec(dc, budget, skip_cum_init=cum_valid, slab=use_slab)
                cum_valid = True
                if use_slab:
                    so = ws["slab_offs"]
                    mnf.pack_scalars_into(
                        scal_view,
                        nwalkers=n, C=C, R=lm.R, W=Wk, P=lm.P, ns=lm.ns, use_bm=ubm,
                        hmask=self._hsize - 1, do_count=dc, CH=CH, invs=invs_f32, invs_eff=invs_eff_f32,
                        mm_d1=dev[1].shape[1],
                        SID_d1=dSID.shape[1], XC_d1=dXC.shape[1],
                        SLOT_d1=self.hc, SLOT_d0=self.hc,
                        CNT_d1=dCN.shape[1],
                        tile_stride=ws["slab_stride"],
                        off_SID=so["SID"], off_XC=so["XC"], off_SLOT=so["SLOT"],
                        off_M=so["M"], off_D=so["D"], off_CUM=so["CUM"], off_BM=so["BM"],
                    )
                else:
                    mnf.pack_scalars_into(
                        scal_view,
                        nwalkers=n, C=C, R=lm.R, W=Wk, P=lm.P, ns=lm.ns, use_bm=ubm,
                        hmask=self._hsize - 1, do_count=dc, CH=CH, invs=invs_f32, invs_eff=invs_eff_f32,
                        mm_d1=dev[1].shape[1],
                        SID_d1=dSID.shape[1], XC_d1=dXC.shape[1],
                        SLOT_d1=dSLOT.shape[1], SLOT_d0=dSLOT.shape[0],
                        M_d1=dM.shape[1], D_d1=dD.shape[1], CUM_d1=dCUM.shape[1],
                        BM_d1=dBM.shape[1], CNT_d1=dCN.shape[1], CS_d1=dCS.shape[1],
                    )
                wrote(self._scal_buf)
                t0 = time.perf_counter()
                pend_init = gbox.get("pending_init")
                if pend_init:
                    res_all = _make_res(dev)
                    cb = mt.submit_batch_res(
                        pend_init + [(walk_k, wblocks, self.tpb, walk_arrs)],
                        resources=res_all,
                    )
                    gbox["pending_init"] = None
                else:
                    if prep_walk is None or prep_k is not walk_k:
                        prep_walk = mt.PreparedResDispatch(walk_k, wblocks, self.tpb, walk_arrs, resources=_make_res(dev))
                        prep_k = walk_k
                        prep_epoch = self._buf_epoch
                    elif prep_epoch != self._buf_epoch:
                        prep_walk.update_resources(_make_res(dev))
                        prep_epoch = self._buf_epoch
                    cb = prep_walk.submit()

                # True async CPU-GPU overlap: run deferred Rust fill while GPU executes k_walk!
                if pending is not None:
                    t1 = time.perf_counter(); lm.fill(pending); pending = None
                    lm.static(); t_overlap += time.perf_counter() - t1

                gs = mt.wait_cb(cb)
                t_k = time.perf_counter() - t0
                t_kernel += t_k
                if gs:
                    t_gpu += gs
                launches += 1
                t1 = time.perf_counter()
                n_missed, n_active, flagged = _status_scan_view(mf_v, tau_v, ev_v, km_v, keys_scratch)
                if self.audit is not None:
                    ev_now = ev_v.copy(); d_ev = ev_now - a_ev; a_ev = ev_now
                    self.audit.append({"kernel": t_k, "gap": (t0 - a_end) if a_end is not None else 0.0, "active": a_active,
                                       "missed": int(n_missed), "left": int(n_active), "ev_sum": int(d_ev[d_ev > 0].sum()),
                                       "ev_max": int(d_ev.max()), "ev_mean": float(d_ev.sum()) / max(a_active, 1)})
                    a_active = int(n_active); a_end = time.perf_counter()
                if flagged:
                    flag = rk.flag_of(ev_v)
                    if flag is not None:
                        return {"flag": flag}
                keys = None
                if n_missed:
                    misses += int(n_missed)
                    keys = np.unique(keys_scratch[:n_missed])
                t_status += time.perf_counter() - t1
                if keys is not None:
                    if defer and n_missed != n_active:
                        pending = keys
                    else:
                        lm.fill(keys)
                if n_active == 0:
                    break
                if n_active <= (self.tail if self.tail is not None else max(512, n // 64)):
                    active = np.nonzero(tau_v > 0)[0]
                    t0 = time.perf_counter()                                     # pending goes to the tail: filled after its first launch
                    _unpack_slab_if_needed()
                    if _nocopy and DC == 0 and "SID" not in tr and "XC" not in tr:
                        SIDh, XCh, Nh, Sh, EVh, MXh, TAU = (a._mapped_view() for a in (dSID, dXC, dN, dS, dEV, dMX, dTAU))
                    else:
                        TAU = tau_v.copy()
                        SIDh, XCh, Nh, Sh, EVh, MXh = get("SID", dSID), get("XC", dXC), dN.copy_to_host(), dS.copy_to_host(), dEV.copy_to_host(), dMX.copy_to_host()
                    t_down = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    tl = self._cpu_finish(SIDh, XCh, Nh, Sh, EVh, MXh, TAU, CH, active, pending=pending, defer=defer)
                    cpu_tail = time.perf_counter() - t0
                    if tl["flag"] is not None:
                        return {"flag": tl["flag"]}
                    total = time.perf_counter() - T0
                    return {"SID": SIDh, "CNT": XCh, "N": Nh, "events": EVh, "max_total": MXh, "flag": None, "launches": launches,
                            "walker_misses": misses + tl["misses"], "kernel_seconds": t_kernel, "gpu_kernel_seconds": t_gpu,
                            "engine_seconds": lm.stats["engine_seconds"] - e0,
                            "upload_seconds": self.upload_seconds - u0, "cpu_tail_seconds": cpu_tail, "cpu_tail_walkers": len(active), "cpu_tail_launches": tl["launches"],
                            "setup_seconds": t_setup, "download_seconds": t_down, "total_seconds": total,
                            "host_seconds": total - t_setup - t_kernel - t_down - cpu_tail, "overlapped_fill_seconds": t_overlap,
                            "status_seconds": t_status, "tables_seconds": t_tables}

            t0 = time.perf_counter()
            # When use_slab=True and n_active == 0, every finished walker already wrote SID/XC back inside k_walk_slab!
            if _nocopy and DC == 0 and "SID" not in tr and "XC" not in tr:
                EV = ev_v
                flag = rk.flag_of(EV)
                if flag is not None:
                    return {"flag": flag}
                SIDo, XCo, No, MXo = (a._mapped_view() for a in (dSID, dXC, dN, dMX))
            else:
                EV = dEV.copy_to_host()
                flag = rk.flag_of(EV)
                if flag is not None:
                    return {"flag": flag}
                SIDo, XCo, No = get("SID", dSID), get("XC", dXC), dN.copy_to_host()
                if DC:
                    m = merge_core(SIDo, XCo, No, dBM.copy_to_host(), C)
                    if m is None:
                        return {"flag": "capacity"}
                    SIDo, XCo, No = m
                MXo = dMX.copy_to_host()
            out = {"SID": SIDo, "CNT": XCo, "N": No, "events": EV, "max_total": MXo, "flag": None,
                   "launches": launches, "walker_misses": misses, "kernel_seconds": t_kernel, "gpu_kernel_seconds": t_gpu,
                   "engine_seconds": lm.stats["engine_seconds"] - e0,
                   "upload_seconds": self.upload_seconds - u0, "cpu_tail_seconds": 0.0, "cpu_tail_walkers": 0, "cpu_tail_launches": 0}
            t_down = time.perf_counter() - t0; total = time.perf_counter() - T0
            out.update(setup_seconds=t_setup, download_seconds=t_down, total_seconds=total, host_seconds=total - t_setup - t_kernel - t_down,
                       overlapped_fill_seconds=t_overlap, status_seconds=t_status, tables_seconds=t_tables)
            return out
        finally:
            _release_gbox()

    def _cpu_finish(self, SID, XC, N, S, EV, MX, TAU, CH, idx, pending=None, defer=False):
        """Run the walkers idx to the end of their time on the CPU, from the state the GPU left them in (no re-sorting
        of slots, the same time budget per launch), and write them back into the arrays given.
        pending, defer: the GPU's last deferred keys and its defer flag; the tail keeps LazyCpuEngine.segment's schedule
        (pending filled after the next launch, a launch's misses deferred unless every running walker missed), so the
        dictionary grows in the same order as on the CPU engine and species ids stay identical."""
        lm = self.lm
        k = len(idx)
        use_serial = (k <= 64)
        if use_serial:
            cinit, cwalk = _cpu_kernels_resume_serial(lm, self.rules, self.species, self.hc)
        else:
            if self._cwalk is None:
                self._cinit, self._cwalk = rk.cpu_kernels_resume(lm, self.rules, self.species, "net", "lean", self.hc)
            cinit, cwalk = self._cinit, self._cwalk
        sid = np.ascontiguousarray(SID[idx]); xc = np.ascontiguousarray(XC[idx]); nn = np.ascontiguousarray(N[idx])
        ss = np.ascontiguousarray(S[idx]); ev = np.ascontiguousarray(EV[idx]); mx = np.ascontiguousarray(MX[idx]); tau = np.ascontiguousarray(TAU[idx])
        W, ubm = ((self.C + 63) >> 6, 1) if self.species == "bitmap" else (1, 0)
        ncum = max(rk.cum_columns(self.rules, lm.R), 1)
        ws_sig = (lm.P, lm.R, W, ubm, self.hc, ncum)
        cws = getattr(self, "_cfin_ws", None)
        if cws is None or cws["sig"] != ws_sig or cws["cap"] < k:
            cap = max(k, 64)
            cws = {
                "sig": ws_sig, "cap": cap,
                "SLOT": np.empty((cap, self.hc), np.uint16),
                "M": np.empty((cap, lm.P), np.int64),
                "D": np.empty((cap, lm.R), np.int64),
                "CUM": np.empty((cap, ncum), np.uint64),
                "BM": np.zeros((cap, lm.P * W), np.uint64) if ubm else np.zeros((1, 1), np.uint64),
                "KM": np.empty(cap, np.uint64),
                "MF": np.zeros(cap, np.int8),
                "CN": np.zeros((1, 1), np.int32),
                "keys": np.empty(cap, np.uint64),
            }
            self._cfin_ws = cws
        SLOT = cws["SLOT"][:k]; M = cws["M"][:k]; D = cws["D"][:k]; CUM = cws["CUM"][:k]
        BM = cws["BM"][:k] if ubm else cws["BM"]
        KM = cws["KM"][:k]; MF = cws["MF"][:k]; CN = cws["CN"]; keys_buf = cws["keys"]
        MF.fill(0)
        st = lm.static()
        cinit(sid, xc, SLOT, M, D, BM, nn, lm.ns, lm.P, lm.R, W, ubm, *st[6:12])
        launches = misses = 0
        budget_arg = getattr(self, "_budget", 0) << 1
        invs_f = F(2.0 ** -lm.scale_bits)
        while True:
            st = lm.static()
            cwalk(sid, xc, SLOT, M, D, CUM, BM, nn, ss, ev, mx, tau, KM, MF, CH, CN, budget_arg, self.C, lm.R, W, invs_f, len(st[12]) - 1, *st, *lm.fn_tables())
            launches += 1
            if pending is not None:                                  # defer: last launch's keys, filled after this launch
                lm.fill(pending); pending = None
            n_missed, n_active, flagged = _status_scan_view(MF, tau, ev, KM, keys_buf)
            if flagged:
                flag = rk.flag_of(ev)
                if flag is not None:
                    return {"flag": flag}
            if n_missed:
                misses += int(n_missed)
                keys = np.unique(keys_buf[:n_missed])
                if defer and n_missed != n_active:                   # missed walkers are a subset of running ones
                    pending = keys
                else:
                    lm.fill(keys)
            if n_active == 0:
                break
        SID[idx], XC[idx], N[idx], S[idx], EV[idx], MX[idx], TAU[idx] = sid, xc, nn, ss, ev, mx, tau
        return {"flag": None, "launches": launches, "misses": misses}
