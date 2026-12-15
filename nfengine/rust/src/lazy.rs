//! The rule-level kernel's tables, grown on demand (generate as you go). Mirrors lazy_model.LazyRuleModel's
//! Python implementation exactly (same fill order, same hash layout), so the kernel gives identical results with
//! either; this one is about ten times faster to fill.
//!
//! Per species: pattern counts (mm row, sig lists, dg lists). Per reaction: copy-number changes (sp, si, sv) and net
//! change of the pattern sums (dm, dd). Per dictionary entry (rule, species, species): the reactions it can give and
//! their weights (e_cum, e_rx), found through an open-addressing table (H_key, H_e0, H_tot).

use crate::fast::{hash_of, FastMap, FastSet, HashIndex};
use crate::{Core, Prod};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

pub const NONE_SP: u64 = (1 << 27) - 1;
/// Dictionary keys: rule << RULE_SHIFT | species << SP_SHIFT | species (27-bit species ids, kernel rules below 1023).
pub const RULE_SHIFT: u32 = 54;
pub const SP_SHIFT: u32 = 27;
pub const EMPTY: u64 = u64::MAX;

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Kernel rules and pattern columns. A rule without a local rate law is one kernel rule with one column per reactant
/// pattern, fixed at the start. A rule with a local rate law (BioNetGen's local functions) is split by class: the value
/// of its factor on each pattern's match. Each class of a pattern gets its own column (the centre count of the matches
/// of that class) and each pair of classes its own kernel rule, whose constant is the rule's value at those classes;
/// classes, columns and kernel rules are added when a species first shows them, so a new kernel rule's sums are zero
/// in every walker (no walker holds the new species yet) and the rates already in use do not change.
#[derive(Default)]
pub struct Lazy {
    pub keep: Vec<usize>,          // base rule -> engine rule
    pub local: Vec<bool>,          // base rule has a local rate law
    pub kbase: Vec<usize>,         // kernel rule -> base rule
    pub kval: Vec<f64>,            // kernel rule -> value of its local rate law at its classes (1 without one)
    pub kin: Vec<(crate::ClassIn, crate::ClassIn)>, // kernel rule -> what its value is computed from (class_inputs; kind 0 otherwise)
    pub cin: FastMap<usize, crate::ClassIn>, // class column -> its inputs and value (class_inputs on)
    pub p1: Vec<i32>,
    pub p2: Vec<i32>,
    pub g: Vec<f64>,
    pub col: FastMap<(usize, usize), usize>,
    pub colv: Vec<[i32; 2]>,      // engine rule -> kernel column of its first and second pattern (-1: none or by class)
    pub two: Vec<usize>,          // kernel rules (fixed ones) with two patterns
    pub np: usize,                // columns per row of mm (room for class columns to come)
    pub ncol: usize,              // columns in use
    pub obs: Vec<usize>,          // observables whose weights are the columns obs0 .. obs0 + obs.len()
    pub obs0: usize,
    pub ccol: FastMap<(usize, usize, u64), usize>, // (base rule, pattern, class) -> column
    pub ccols: Vec<[Vec<(usize, u64)>; 2]>,          // per base rule: its class columns (column, class) per pattern
    pub kr_of: FastMap<(usize, usize, usize), usize>, // (base rule, column, column or MAX) -> kernel rule
    pub reps: FastMap<usize, (u32, crate::engine::Emb)>, // class column of a two-reactant Arrhenius rule -> a match of its class
    pub emb_cls: FastMap<(u32, usize, usize), Vec<(u32, u64)>>, // (species, base rule, pattern) -> its places (embedding, class)
    pub ecnt: Vec<Vec<i64>>, // per species: energy-pattern weights (models with energy patterns)
    pub shape: u64,               // changes when kernel rules or columns are added
    // species
    pub ns: usize,
    pub mm: Vec<u16>, // ns x np, row-major
    pub sig_ptr: Vec<i32>,
    pub sig_pat: Vec<i32>,
    pub sig_m: Vec<i32>,
    pub dg_ptr: Vec<i32>,
    pub dg_rule: Vec<i32>,
    pub dg_w: Vec<i32>,
    // reactions
    pub sp: Vec<i32>,
    pub si: Vec<i32>,
    pub sv: Vec<i32>,
    pub dm_ptr: Vec<i32>,
    pub dm_pat: Vec<i32>,
    pub dm_val: Vec<i32>,
    pub dd_ptr: Vec<i32>,
    pub dd_rule: Vec<i32>,
    pub dd_val: Vec<i32>,
    pub rx_index: HashIndex<(Vec<u32>, Vec<u32>)>,
    pub rx_list: Vec<(Vec<u32>, Vec<u32>)>,
    // dictionary
    pub e_cum: Vec<u32>,
    pub e_rx: Vec<i32>,
    pub entries: FastMap<u64, (i32, u32)>,
    pub order: Vec<u64>, // entries in the order they were filled
    pub h_key: Vec<u64>,
    pub h_e0: Vec<i32>,
    pub h_tot: Vec<u32>,
    pub h_dirty: Vec<u32>, // hash slots written since the last export
    pub h_gen: u64,        // changes when the hash table is rebuilt (resized)
    pub version: u64,
    pub detail: [f64; 8], // finer split: intern loop, product sets, table rows (parallel), adding rows, entries+hash, -, -, -
    pub timing: [f64; 6], // seconds in fill: planning, rule application (parallel), interning, pattern counts of new species, tables, calls
}

impl Lazy {
    /// keep: the rules (engine rule indices); those without a local rate law become the first kernel rules, in this
    /// order, with their columns; then the observables' columns (obs); class columns and kernel rules follow as found.
    pub fn new(core: &Core, keep: Vec<usize>, obs: Vec<usize>) -> Result<Lazy, String> {
        let mut lz = Lazy { keep, obs, ..Default::default() };
        lz.colv = vec![[-1, -1]; core.model.rules.len()];
        let mut p = 0usize;
        for (b, &er) in lz.keep.clone().iter().enumerate() {
            let rule = &core.model.rules[er];
            let n = rule.reactants.len();
            if !(1..=2).contains(&n) {
                return Err(format!("rule {} has {} reactant patterns; one or two are handled", rule.name, n));
            }
            let local = !rule.local.is_empty() || rule.arrh.is_some(); // energy: classes as a local rate law's
            lz.local.push(local);
            lz.ccols.push([vec![], vec![]]);
            if local {
                continue;
            }
            lz.kbase.push(b);
            lz.kval.push(1.0);
            lz.kin.push(Default::default());
            lz.p1.push(-1);
            lz.p2.push(-1);
            let kr = lz.kbase.len() - 1;
            for pi in 0..n {
                if pi == 0 {
                    lz.p1[kr] = p as i32;
                } else {
                    lz.p2[kr] = p as i32;
                }
                lz.col.insert((er, pi), p);
                lz.colv[er][pi] = p as i32;
                p += 1;
            }
            lz.g.push(rule.centre_group as f64);
        }
        lz.obs0 = p;
        lz.ncol = p + lz.obs.len();
        lz.np = lz.ncol + if lz.local.iter().any(|&l| l) { 64 } else { 0 };
        let r = lz.kbase.len();
        lz.two = (0..r).filter(|&k| lz.p2[k] >= 0).collect();
        lz.sig_ptr.push(0);
        lz.dg_ptr.push(0);
        lz.sp.push(0);
        lz.dm_ptr.push(0);
        lz.dd_ptr.push(0);
        lz.h_key = vec![EMPTY; 1 << 12];
        lz.h_e0 = vec![0; 1 << 12];
        lz.h_tot = vec![0; 1 << 12];
        Ok(lz)
    }

    fn m(&self, s: usize, c: usize) -> i64 {
        self.mm[s * self.np + c] as i64
    }

    /// The class of a class column (from ccols).
    fn class_of_col(&self, c: usize) -> u64 {
        for cc in &self.ccols {
            for v in cc.iter() {
                if let Some(&(_, k)) = v.iter().find(|x| x.0 == c) {
                    return k;
                }
            }
        }
        1.0f64.to_bits()
    }

    /// Pattern counts for every species the engine knows and the tables do not yet. Each new species' row, signature
    /// and pair weights are worked out in parallel and added in order.
    pub fn register_new(&mut self, core: &Core) -> Result<(), String> {
        let n = core.species.len();
        if self.ns >= n {
            return Ok(());
        }
        if n as u64 > NONE_SP {
            return Err("too many species for the dictionary key".into());
        }
        let (np, colv, two, p1, p2, obs, obs0) = (self.np, &self.colv, &self.two, &self.p1, &self.p2, &self.obs, self.obs0);
        let (keep, localv) = (&self.keep, &self.local);
        // per species: the fixed columns, the observables, and for each rule with a local rate law its classes per pattern
        type Row = (Vec<u16>, Vec<(i32, i32)>, Vec<(usize, usize, Vec<(u64, u32, Option<crate::engine::Emb>)>)>, Vec<(usize, usize, Vec<(u32, u64)>)>, Vec<i64>);
        let rows: Vec<Result<Row, String>> = (self.ns..n)
            .into_par_iter()
            .map(|s| {
                let mut row = vec![0u16; np];
                if !obs.is_empty() {
                    let cx = &core.species[s];
                    let bt = cx.by_type(core.model.mol_types.len());
                    for (j, &oi) in obs.iter().enumerate() {
                        let v = core.obs_value(oi, cx, &bt);
                        if v > 65535 {
                            return Err("an observable's weight on one species is above 65,535".to_string());
                        }
                        row[obs0 + j] = v as u16;
                    }
                }
                for (er, pi, c) in core.centre_counts(s as u32) {
                    let col = if pi < 2 { colv[er as usize][pi as usize] } else { -1 };
                    if col >= 0 {
                        if c > 65535 {
                            return Err("a pattern matches one species more than 65,535 times".to_string());
                        }
                        row[col as usize] = c as u16;
                    }
                }
                let mut dg = vec![];
                for &r in two {
                    let w = row[p1[r] as usize] as i64 * row[p2[r] as usize] as i64;
                    if w != 0 {
                        dg.push((r as i32, w as i32));
                    }
                }
                let mut cl = vec![];
                let mut lists = vec![];
                for (b, &er) in keep.iter().enumerate() {
                    if !localv[b] {
                        continue;
                    }
                    let rule = &core.model.rules[er];
                    for pi in 0..rule.reactants.len() {
                        // each place's class once (kept for the fill); counts per class in order of first appearance,
                        // and for a two-reactant Arrhenius rule each class's representative match (its pair rates)
                        let (embs, list) = core.class_list(er, pi, s as u32);
                        let arrh2 = rule.arrh.is_some() && rule.reactants.len() == 2;
                        let mut v: Vec<(u64, u32, Option<crate::engine::Emb>)> = vec![];
                        for &(i, k) in &list {
                            match v.iter_mut().find(|x| x.0 == k) {
                                Some(x) => x.1 += 1,
                                None => v.push((k, 1, if arrh2 || core.class_inputs { Some(embs[i as usize].clone()) } else { None })),
                            }
                        }
                        if v.iter().any(|x| x.1 > 65535) {
                            return Err("a pattern matches one species more than 65,535 times".to_string());
                        }
                        if !v.is_empty() {
                            cl.push((b, pi, v));
                            lists.push((b, pi, list));
                        }
                    }
                }
                let ec = if core.model.energy.is_empty() { vec![] } else { core.energy_counts(&core.species[s]).unwrap_or_default() };
                Ok((row, dg, cl, lists, ec))
            })
            .collect();
        for res in rows {
            let s_id = self.ns as u32; // the species this row is for
            let (mut row, mut dg, cl, lists, ec) = res?;
            for (b, pi, list) in lists {
                self.emb_cls.insert((s_id, b, pi), list);
            }
            self.ecnt.push(ec);
            if row.len() < self.np {                     // the stride grew (class columns) since the row was made
                row.resize(self.np, 0);
            }
            if !cl.is_empty() {
                // class columns (new ones added in this order), then the species' counts in them
                let mut mine: Vec<(usize, usize, usize, u32)> = vec![]; // (base, pattern, column, count)
                for (b, pi, v) in cl {
                    for (k, c, e) in v {
                        let col = self.class_column(core, b, pi, k, e.map(|e| (s_id, e)))?;
                        mine.push((b, pi, col, c));
                    }
                }
                if row.len() < self.np {
                    row.resize(self.np, 0);
                }
                for &(_, _, col, c) in &mine {
                    row[col] = c as u16;
                }
                // pair counts of the species' own class pairs (two-pattern rules)
                for &(b, pa, ca, xa) in &mine {
                    if pa != 0 {
                        continue;
                    }
                    for &(b2, pb, cb, xb) in &mine {
                        if b2 == b && pb == 1 {
                            let r = self.kr_of[&(b, ca, cb)];
                            dg.push((r as i32, (xa as i64 * xb as i64) as i32));
                        }
                    }
                }
            }
            self.mm.extend_from_slice(&row);
            for (c, &v) in row.iter().enumerate() {
                if v != 0 {
                    self.sig_pat.push(c as i32);
                    self.sig_m.push(v as i32);
                }
            }
            self.sig_ptr.push(self.sig_pat.len() as i32);
            for (r, w) in dg {
                self.dg_rule.push(r);
                self.dg_w.push(w);
            }
            self.dg_ptr.push(self.dg_rule.len() as i32);
            self.ns += 1;
        }
        Ok(())
    }

    /// The column of (base rule b, pattern pi, class k), added if new, with the kernel rules it makes: alone for a
    /// one-pattern rule, with every class column of the other pattern for a two-pattern rule. Rows of mm get more room
    /// (a wider stride) when the columns outgrow it.
    /// A two-reactant Arrhenius rule's class is an energy neighbourhood (Core::energy_class), not a factor: each
    /// pair of classes gets the rate of the reaction its representative matches give (rep: this class's).
    fn class_column(&mut self, core: &Core, b: usize, pi: usize, k: u64, rep: Option<(u32, crate::engine::Emb)>) -> Result<usize, String> {
        if let Some(&c) = self.ccol.get(&(b, pi, k)) {
            return Ok(c);
        }
        let arrh2 = {
            let rule = &core.model.rules[self.keep[b]];
            rule.arrh.is_some() && rule.reactants.len() == 2
        };
        if arrh2 && rep.is_none() {
            return Err("class_column: a two-reactant Arrhenius class without a representative".into());
        }
        // the class's value: its key's bits (classes by value), or computed from its representative match (class_inputs)
        let inputs = core.class_inputs && !arrh2;
        let val = if inputs {
            let (s, e) = rep.as_ref().ok_or("class_column: a class without a representative (class_inputs)")?;
            let cx = &core.species[*s as usize];
            let bt = cx.by_type(core.model.mol_types.len());
            let ci = core.class_detail(&core.model.rules[self.keep[b]], pi, cx, &bt, e);
            let v = ci.value;
            self.cin.insert(self.ncol, ci);
            v
        } else {
            f64::from_bits(k)
        };
        if !arrh2 && val.is_nan() {
            return Err(format!("rule {}: a match's rate could not be evaluated", core.model.rules[self.keep[b]].name));
        }
        let c = self.ncol;
        self.ncol += 1;
        if self.ncol > self.np {
            let np2 = (2 * self.np).max(self.ncol + 64);
            let mut mm2 = vec![0u16; self.ns * np2];
            for s in 0..self.ns {
                mm2[s * np2..s * np2 + self.np].copy_from_slice(&self.mm[s * self.np..(s + 1) * self.np]);
            }
            self.mm = mm2;
            self.np = np2;
        }
        self.ccol.insert((b, pi, k), c);
        self.ccols[b][pi].push((c, k));
        if let Some(r) = rep {
            self.reps.insert(c, r);
        }
        let er = self.keep[b];
        let rule = &core.model.rules[er];
        let g = rule.centre_group as f64;
        let add = |lz: &mut Lazy, c1: usize, c2: Option<usize>, v: f64, kin: (crate::ClassIn, crate::ClassIn)| {
            let r = lz.kbase.len();
            lz.kbase.push(b);
            lz.kval.push(v);
            lz.kin.push(kin);
            lz.p1.push(c1 as i32);
            lz.p2.push(c2.map(|x| x as i32).unwrap_or(-1));
            lz.g.push(g);
            lz.kr_of.insert((b, c1, c2.unwrap_or(usize::MAX)), r);
        };
        let cin_of = |lz: &Lazy, col: usize| -> crate::ClassIn { if inputs { lz.cin.get(&col).cloned().unwrap_or_default() } else { Default::default() } };
        if rule.reactants.len() == 1 {
            let kin = (cin_of(self, c), Default::default());
            add(self, c, None, val, kin);
        } else {
            let other: Vec<(usize, u64)> = self.ccols[b][1 - pi].clone();
            for (c2, k2) in other {
                let mut kin: (crate::ClassIn, crate::ClassIn) = Default::default();
                let v = if arrh2 {
                    let (ra, rb) = if pi == 0 { (&self.reps[&c], &self.reps[&c2]) } else { (&self.reps[&c2], &self.reps[&c]) };
                    if core.class_inputs {
                        let (v, dw) = core.pair_arrh_dw(er, (ra.0, &ra.1), (rb.0, &rb.1))?;
                        kin.0 = crate::ClassIn { kind: 5, locals: vec![], dw, value: v };
                        v
                    } else {
                        core.pair_arrh(er, (ra.0, &ra.1), (rb.0, &rb.1))?
                    }
                } else if inputs {
                    let (a, b2) = (cin_of(self, c), cin_of(self, c2));
                    let v = val * b2.value;                 // = f64::from_bits(k) * f64::from_bits(k2) when keyed by value
                    kin = if pi == 0 { (a, b2) } else { (b2, a) };
                    v
                } else {
                    f64::from_bits(k) * f64::from_bits(k2)
                };
                if !v.is_finite() {
                    return Err(format!("rule {}: a rate of {} for a pair of classes", rule.name, v));
                }
                if pi == 0 {
                    add(self, c, Some(c2), v, kin);
                } else {
                    add(self, c2, Some(c), v, kin);
                }
            }
        }
        self.shape += 1;
        Ok(c)
    }

    /// A reaction's rows (read only, so safe in parallel): copy-number changes by species, net change of each pattern
    /// sum, and of each two-pattern rule's correction, all in ascending order with zeros left out. Worked out from the
    /// species' sparse signatures; the same numbers as summing over every pattern and rule.
    fn reaction_rows(&self, reac: &[u32], prods: &[u32], fixed: &[bool]) -> RxRows {
        let mut dv: BTreeMap<u32, i64> = BTreeMap::new();
        for &s in reac {
            if !fixed[s as usize] {
                *dv.entry(s).or_insert(0) -= 1;
            }
        }
        for &s in prods {
            if !fixed[s as usize] {
                *dv.entry(s).or_insert(0) += 1;
            }
        }
        let dv: Vec<(u32, i64)> = dv.into_iter().filter(|&(_, v)| v != 0).collect();
        let mut dm: Vec<(i32, i64)> = vec![];
        let mut dd: Vec<(i32, i64)> = vec![];
        for &(s, v) in &dv {
            let s = s as usize;
            for k in self.sig_ptr[s] as usize..self.sig_ptr[s + 1] as usize {
                dm.push((self.sig_pat[k], v * self.sig_m[k] as i64));
            }
            for k in self.dg_ptr[s] as usize..self.dg_ptr[s + 1] as usize {
                let r = self.dg_rule[k] as usize;
                dd.push((r as i32, v * self.m(s, self.p1[r] as usize) * self.m(s, self.p2[r] as usize)));
            }
        }
        RxRows { dv: dv.into_iter().map(|(s, v)| (s as i32, v as i32)).collect(), dm: merge(dm), dd: merge(dd) }
    }

    /// Index of reaction reac -> prods (both sorted; h = rx_hash of them), if known.
    #[inline]
    fn find_reaction(&self, reac: &[u32], prods: &[u32], h: u64) -> Option<u32> {
        self.rx_index.get(h, |j| {
            let (a, b) = &self.rx_list[j as usize];
            a.as_slice() == reac && b.as_slice() == prods
        }, || (reac.to_vec(), prods.to_vec()))
    }

    fn push_reaction(&mut self, key: (Vec<u32>, Vec<u32>), h: u64, rows: RxRows) -> u32 {
        for (s, v) in rows.dv {
            self.si.push(s);
            self.sv.push(v);
        }
        self.sp.push(self.si.len() as i32);
        for (c, v) in rows.dm {
            self.dm_pat.push(c);
            self.dm_val.push(v);
        }
        self.dm_ptr.push(self.dm_pat.len() as i32);
        for (r, v) in rows.dd {
            self.dd_rule.push(r);
            self.dd_val.push(v);
        }
        self.dd_ptr.push(self.dd_rule.len() as i32);
        let j = self.rx_list.len() as u32;
        self.rx_index.insert(h, || key.clone(), j);
        self.rx_list.push(key);
        j
    }

    fn put(&mut self, key: u64, e0: i32, tot: u32) {
        let mask = self.h_key.len() - 1;
        let mut h = (mix(key) as usize) & mask;
        while self.h_key[h] != EMPTY && self.h_key[h] != key {
            h = (h + 1) & mask;
        }
        self.h_key[h] = key;
        self.h_e0[h] = e0;
        self.h_tot[h] = tot;
        self.h_dirty.push(h as u32);
    }

    fn insert(&mut self, key: u64, e0: i32, tot: u32) {
        if 2 * self.entries.len() > self.h_key.len() {
            let size = 2 * self.h_key.len();
            self.h_key = vec![EMPTY; size];
            self.h_e0 = vec![0; size];
            self.h_tot = vec![0; size];
            let order = std::mem::take(&mut self.order);
            for &k in &order {
                let (a, t) = self.entries[&k];
                self.put(k, a, t);
            }
            self.order = order;
            self.h_gen += 1;
            self.h_dirty.clear();
        } else {
            self.put(key, e0, tot);
        }
    }

    /// Fill the dictionary entries for the given kernel keys (rule << 54 | species << 27 | species). Everything that
    /// only reads (planning, matching and applying rules, canonical keys, finding products already known, weights,
    /// the rows of reactions not seen before) runs in parallel over the keys; new species, new reactions and entries
    /// are then added in the order a one-thread fill would add them, so the tables are the same whatever the number
    /// of threads, and the same as before this was parallel.
    pub fn fill(&mut self, core: &mut Core, keys: &[u64]) -> Result<usize, String> {
        let t_start = Instant::now();
        self.timing[5] += 1.0;
        let mut seen: FastSet<u64> = FastSet::default();
        let new: Vec<u64> = keys.iter().copied().filter(|k| !self.entries.contains_key(k) && seen.insert(*k)).collect();
        // what each key needs: rule, orientations of its species, and the count the kernel used to choose it
        let plans: Vec<Plan> = {
            let me = &*self;
            new.par_iter()
                .map(|&key| {
                    let r = (key >> RULE_SHIFT) as usize;
                    let a = ((key >> SP_SHIFT) & NONE_SP) as u32;
                    let b = (key & NONE_SP) as u32;
                    let (c1, c2) = (me.p1[r] as usize, if me.p2[r] >= 0 { me.p2[r] as usize } else { 0 });
                    let (orients, need): (Vec<Vec<u32>>, i64) = if b as u64 == NONE_SP {
                        (vec![vec![a]], me.m(a as usize, c1))
                    } else if a == b {
                        (vec![vec![a, a]], me.m(a as usize, c1) * me.m(a as usize, c2))
                    } else {
                        (vec![vec![a, b], vec![b, a]], me.m(a as usize, c1) * me.m(b as usize, c2) + me.m(b as usize, c1) * me.m(a as usize, c2))
                    };
                    let active = orients
                        .iter()
                        .filter(|ids| me.m(ids[0] as usize, c1) != 0 && (ids.len() < 2 || me.m(ids[1] as usize, c2) != 0))
                        .cloned()
                        .collect();
                    let base = me.kbase[r];
                    let classes = if me.local[base] {
                        let k1 = me.class_of_col(me.p1[r] as usize);
                        let k2 = if me.p2[r] >= 0 { me.class_of_col(me.p2[r] as usize) } else { 1.0f64.to_bits() };
                        Some([k1, k2])
                    } else {
                        None
                    };
                    // the classes' places from the species' lists (made when each species was first seen)
                    let sel = classes.and_then(|want| {
                        let act: &Vec<Vec<u32>> = &active;
                        act.iter()
                            .map(|ids| {
                                ids.iter()
                                    .enumerate()
                                    .map(|(p, &sid)| {
                                        me.emb_cls.get(&(sid, base, p)).map(|l| l.iter().filter(|x| x.1 == want[p]).map(|x| x.0).collect::<Vec<u32>>())
                                    })
                                    .collect::<Option<Vec<Vec<u32>>>>()
                            })
                            .collect::<Option<Vec<Vec<Vec<u32>>>>>()
                    });
                    Plan { key, r, er: me.keep[base], a, b, orients, active, need, classes, sel }
                })
                .collect()
        };
        self.timing[0] += t_start.elapsed().as_secs_f64();
        let t1 = Instant::now();
        // engine work in parallel (nothing is changed); products already known come back as their ids
        let results: Vec<Result<Vec<(Vec<Prod>, Vec<(Vec<u32>, f64)>)>, String>> = {
            let core_ro: &Core = core;
            plans
                .par_iter()
                .map(|pl| match &pl.sel {
                    Some(sel) => pl.active.iter().zip(sel).map(|(ids, s)| core_ro.reactions_selected(pl.er, ids, s)).collect(),
                    None => pl.active.iter().map(|ids| core_ro.reactions_readonly(pl.er, ids, pl.classes)).collect(),
                })
                .collect()
        };
        self.timing[1] += t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        // new species added in order (only those not known before this call reach the species map)
        let mut resolved: Vec<Vec<(Vec<u32>, Vec<(Vec<u32>, f64)>)>> = Vec::with_capacity(results.len());
        for res in results {
            let res = res?;
            let mut v = Vec::with_capacity(res.len());
            for (prods, out) in res {
                let ids: Vec<u32> = prods
                    .into_iter()
                    .map(|p| match p {
                        Prod::Known(i) => i,
                        Prod::New(k, h, cx) => core.intern_keyed(k, h, cx),
                    })
                    .collect();
                v.push((ids, out));
            }
            resolved.push(v);
        }
        self.detail[0] += t2.elapsed().as_secs_f64();
        let t2b = Instant::now();
        // per key, the product sets and their multiplicities (in parallel; summed in the same order as one thread)
        let gots: Vec<Vec<(Vec<u32>, f64)>> = resolved
            .into_par_iter()
            .map(|v| {
                let mut got: BTreeMap<Vec<u32>, f64> = BTreeMap::new();
                for (ids, out) in v {
                    for (ks, m) in out {
                        let mut p: Vec<u32> = ks.iter().map(|&k| ids[k as usize]).collect();
                        p.sort_unstable();
                        *got.entry(p).or_insert(0.0) += m;
                    }
                }
                got.into_iter().collect()
            })
            .collect();
        self.detail[1] += t2b.elapsed().as_secs_f64();
        self.timing[2] += t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        self.register_new(core)?;
        self.timing[3] += t3.elapsed().as_secs_f64();
        let t4 = Instant::now();
        // weights, checks and reaction rows in parallel ...
        let preps: Vec<Result<Prep, String>> = {
            let me = &*self;
            let core_ro: &Core = core;
            plans
                .par_iter()
                .zip(gots.into_par_iter())
                .map(|(pl, items)| {
                    let g = me.g[pl.r];
                    let mut items = items;
                    let mut w: Vec<i64> = items.iter().map(|(_, m)| (m * g).round() as i64).collect();
                    let mut tot: i64 = w.iter().sum();
                    let mut reac: Vec<u32> = if pl.b as u64 == NONE_SP { vec![pl.a] } else { vec![pl.a, pl.b] };
                    reac.sort_unstable();
                    // Matches whose application BioNetGen rejects (product count, include/exclude_products, a bond
                    // broken inside a ring) have rate zero there; here they stay in the pattern count and fire a null
                    // reaction (reactants -> reactants). Events that change nothing leave the process's law unchanged.
                    let integral = !items.iter().zip(&w).any(|((_, m), &wi)| (m * g - wi as f64).abs() > 1e-9);
                    if integral && tot < pl.need {
                        items.push((reac.clone(), 0.0));
                        w.push(pl.need - tot);
                        tot = pl.need;
                    }
                    if core_ro.model.rules[pl.er].arrh.is_some() {
                        // the kernel chose this entry at the kernel rule's rate: each reaction must have exactly it
                        let kv = me.kval[pl.r];
                        for (b, _) in items.iter() {
                            if *b == reac {
                                continue; // the null reaction (rejected applications)
                            }
                            let have = |v: &Vec<u32>| v.iter().all(|&i| (i as usize) < me.ecnt.len() && !me.ecnt[i as usize].is_empty());
                            let v = if have(&reac) && have(b) {
                                let rc: Vec<&Vec<i64>> = reac.iter().map(|&i| &me.ecnt[i as usize]).collect();
                                let pc: Vec<&Vec<i64>> = b.iter().map(|&i| &me.ecnt[i as usize]).collect();
                                core_ro.arrh_from_counts(pl.er, &rc, &pc)?
                            } else {
                                core_ro.arrh_of(pl.er, &reac, b)?
                            };
                            if v.to_bits() != kv.to_bits() {
                                return Err(format!(
                                    "rule {} on species {:?}: a reaction's Arrhenius rate {} differs from its energy class's {} (energy classes too coarse)",
                                    core_ro.model.rules[pl.er].name,
                                    pl.orients[0].iter().map(|&i| core_ro.keys[i as usize].clone()).collect::<Vec<_>>(),
                                    v,
                                    kv
                                ));
                            }
                        }
                    }
                    if !integral || tot != pl.need {
                        return Err(format!(
                            "rule {} on species {:?}: the reactions' weights add up to {}, the kernel's count is {}",
                            core_ro.model.rules[pl.er].name,
                            pl.orients[0].iter().map(|&i| core_ro.keys[i as usize].clone()).collect::<Vec<_>>(),
                            tot,
                            pl.need
                        ));
                    }
                    let rx = items
                        .into_iter()
                        .map(|(mut b, _)| {
                            b.sort_unstable();
                            let h = rx_hash(&reac, &b);
                            match me.find_reaction(&reac, &b, h) {
                                Some(j) => RxRef::Known(j),
                                None => {
                                    let rows = me.reaction_rows(&reac, &b, &core_ro.fixed);
                                    RxRef::New((reac.clone(), b), h, rows)
                                }
                            }
                        })
                        .collect();
                    Ok(Prep { w, tot, rx })
                })
                .collect()
        };
        self.detail[2] += t4.elapsed().as_secs_f64();
        let t4b = Instant::now();
        let mut te = 0.0;
        // ... then added key by key, in order
        let mut added = 0;
        for (pl, prep) in plans.iter().zip(preps) {
            let prep = prep?;
            let e0 = self.e_cum.len() as i32;
            let mut c = 0i64;
            for wi in &prep.w {
                c += wi;
                self.e_cum.push(c as u32);
            }
            for rx in prep.rx {
                let j = match rx {
                    RxRef::Known(j) => j,
                    RxRef::New(key, h, rows) => match self.find_reaction(&key.0, &key.1, h) {
                        Some(j) => j, // new earlier in this call
                        None => self.push_reaction(key, h, rows),
                    },
                };
                self.e_rx.push(j as i32);
            }
            let te0 = Instant::now();
            self.entries.insert(pl.key, (e0, prep.tot as u32));
            self.order.push(pl.key);
            self.insert(pl.key, e0, prep.tot as u32);
            te += te0.elapsed().as_secs_f64();
            added += 1;
        }
        self.detail[3] += t4b.elapsed().as_secs_f64() - te;
        self.detail[4] += te;
        self.version += 1;
        self.timing[4] += t4.elapsed().as_secs_f64();
        Ok(added)
    }
}

/// What a key needs: rule, orientations of its species, and the count the kernel used to choose it.
struct Plan {
    key: u64,
    r: usize,
    er: usize,
    a: u32,
    b: u32,
    orients: Vec<Vec<u32>>,
    active: Vec<Vec<u32>>,
    need: i64,
    classes: Option<[u64; 2]>, // a local rate law's classes on the kernel rule's two patterns
    sel: Option<Vec<Vec<Vec<u32>>>>, // per active orientation, per pattern: the embeddings of those classes (emb_cls)
}

/// A reaction's rows: (species, change), (pattern, change of its sum), (two-pattern rule, change of its correction).
struct RxRows {
    dv: Vec<(i32, i32)>,
    dm: Vec<(i32, i32)>,
    dd: Vec<(i32, i32)>,
}

/// A key's weights and its reactions.
struct Prep {
    w: Vec<i64>,
    tot: i64,
    rx: Vec<RxRef>,
}

/// A reaction of a key: its index if known before this call, else (reactants, products), their hash and its rows.
enum RxRef {
    Known(u32),
    New((Vec<u32>, Vec<u32>), u64, RxRows),
}

#[inline]
fn rx_hash(reac: &[u32], prods: &[u32]) -> u64 {
    hash_of(&(reac, prods))
}

/// Sum the values of equal indices; ascending indices, zeros left out. The input is a few ascending runs (one per
/// species), which the standard library's stable sort finds and merges in about linear time.
fn merge(mut v: Vec<(i32, i64)>) -> Vec<(i32, i32)> {
    v.sort_by_key(|x| x.0);
    let mut out = Vec::with_capacity(v.len());
    let mut i = 0;
    while i < v.len() {
        let c = v[i].0;
        let mut acc = 0i64;
        while i < v.len() && v[i].0 == c {
            acc += v[i].1;
            i += 1;
        }
        if acc != 0 {
            out.push((c, acc as i32));
        }
    }
    out
}
