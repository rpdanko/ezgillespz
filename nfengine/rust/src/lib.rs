//! rbe: rule engine for BioNetGen models, with Python bindings.
//!
//! The engine keeps a table of complexes (species), each with its canonical key. Python hands over the model as JSON
//! (from the XML reader in rbengine.py) and then asks for species by their BioNetGen strings, for the reactions of a
//! rule on given species, for pattern counts of a species, or for a whole round of rule application.

pub mod canon;
pub mod cx;
pub mod engine;
pub mod fast;
pub mod lazy;
pub mod model;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyArrayMethods};
use rayon::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::collections::HashMap;

use cx::Cx;
use model::Model;

// The engine makes and frees many small vectors (embeddings, canonical keys, product lists); the system allocators
// (glibc's, Windows' heap) spend about half the fill's instructions on them. mimalloc is several times cheaper per call
// and keeps per-thread free lists, so the parallel parts no longer contend.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// A product complex found by a read-only rule application: already in the species table, or new.
pub enum Prod {
    Known(u32),
    New(String, u64, Cx), // key, its hash, complex
}

pub struct Core {
    pub model: Model,
    pub species: Vec<Cx>,
    pub keys: Vec<String>,
    pub by_key: fast::HashIndex<String>,
    pub leaves: usize,
    pub fixed_keys: std::collections::HashSet<String>, // canonical keys of fixed species ($): no reaction changes their copies
    pub fixed: Vec<bool>,                               // per species id
    /// Classes of matches keyed by their INPUTS instead of their value:
    /// a local rate law's class is the vector of local values its factors read on the match, a one-reactant Arrhenius
    /// rule's the dw vector of its reaction (ClassIn); a two-reactant Arrhenius rule keeps its energy class. Off (the
    /// default): classes by value, as before. Set by Engine.lazy_init(class_inputs=...).
    pub class_inputs: bool,
}

/// What a class of matches is computed from (Core::class_detail): kind 1 a local rate law (locals: per factor on the
/// pattern, in rule order, the local values it reads), 2 a one-reactant Arrhenius rule (dw: the energy-pattern weight
/// changes of its reaction), 3 the same rejected by BioNetGen (no reaction: value 0), 4 the same whose reaction could
/// not be evaluated (value NaN), 5 a two-reactant Arrhenius pair (dw of the representatives' reaction); 0 none (a rule
/// without a local rate law). value: the class's rate factor at the model's own parameters, bit for bit the value the
/// value-keyed classes use.
#[derive(Clone, Debug, Default)]
pub struct ClassIn {
    pub kind: u8,
    pub locals: Vec<Vec<f64>>,
    pub dw: Vec<i64>,
    pub value: f64,
}

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl ClassIn {
    /// The class key of these inputs (class_inputs on): a 64-bit hash of the kind and every input, in order.
    pub fn key(&self) -> u64 {
        let mut h = mix64(0x636c_6173_7369_6e00 ^ self.kind as u64);
        for f in &self.locals {
            h = mix64(h ^ (f.len() as u64).wrapping_mul(0xA24BAED4963EE407));
            for v in f {
                h = mix64(h ^ v.to_bits());
            }
        }
        h = mix64(h ^ (self.dw.len() as u64).wrapping_mul(0x9FB21C651E98DF25));
        for &d in &self.dw {
            h = mix64(h ^ d as u64);
        }
        h
    }
}

impl Core {
    pub fn intern(&mut self, cx: Cx) -> u32 {
        let (k, leaves) = canon::key(&self.model, &cx);
        self.leaves += leaves;
        let h = fast::hash_of(k.as_str());
        self.intern_keyed(k, h, cx)
    }

    /// Id of the species with canonical key k (hash h = fast::hash_of(k.as_str())), if known.
    #[inline]
    pub fn find_key(&self, k: &str, h: u64) -> Option<u32> {
        self.by_key.get(h, |i| self.keys[i as usize] == k, || k.to_string())
    }

    /// Add a complex whose canonical key (and its hash) is already known; returns its id.
    pub fn intern_keyed(&mut self, k: String, h: u64, cx: Cx) -> u32 {
        if let Some(i) = self.find_key(&k, h) {
            return i;
        }
        let i = self.species.len() as u32;
        self.species.push(cx);
        self.by_key.insert(h, || k.clone(), i);
        self.fixed.push(self.fixed_keys.contains(&k));
        self.keys.push(k);
        i
    }

    /// Reactions of rule r on species ids without changing anything (safe to run in parallel): the product complexes,
    /// in the order first met, each either already known (its id) or new (its key and complex, to be added in order
    /// later), and per product set (local indices, sorted) the multiplicity.
    pub fn reactions_readonly(&self, r: usize, ids: &[u32], classes: Option<[u64; 2]>) -> Result<(Vec<Prod>, Vec<(Vec<u32>, f64)>), String> {
        let rule = &self.model.rules[r];
        let cxs: Vec<&Cx> = ids.iter().map(|&i| &self.species[i as usize]).collect();
        let embs: Vec<Vec<engine::Emb>> = cxs.iter().enumerate().map(|(pi, cx)| engine::reactant_embeddings(&self.model, rule, pi, cx, &self.by_type(cx))).collect();
        let erefs: Vec<&Vec<engine::Emb>> = embs.iter().collect();
        let mut pending: Vec<Prod> = vec![];
        let mut tmp: fast::FastMap<String, u32> = fast::FastMap::default();
        let model = &self.model;
        let bts: Vec<Vec<Vec<u32>>> = cxs.iter().map(|cx| self.by_type(cx)).collect();
        let mut accept = |chosen: &[&engine::Emb]| -> bool {
            match classes {
                None => true,
                Some(want) => (0..chosen.len()).all(|p| self.class_of(rule, p, cxs[p], &bts[p], chosen[p]) == want[p]),
            }
        };
        let out = engine::reactions(model, rule, &cxs, &erefs, |p| {
            let (k, _) = canon::key(model, p);
            if let Some(&i) = tmp.get(&k) {
                return i;
            }
            let i = tmp.len() as u32;
            let h = fast::hash_of(k.as_str());
            pending.push(match self.find_key(&k, h) {
                Some(id) => Prod::Known(id),
                None => Prod::New(k.clone(), h, p.clone()),
            });
            tmp.insert(k, i);
            i
        }, &mut accept)?;
        Ok((pending, out))
    }

    /// An observable's value local to a match: on the whole species (root None), or rooted at molecule `root` of the
    /// species (the observable pattern's first molecule on it; BioNetGen's molecule-scoped observable, Observable::match
    /// with a root).
    pub fn local_value(&self, oi: usize, cx: &Cx, bt: &[Vec<u32>], root: Option<u32>) -> f64 {
        let root = match root {
            None => return self.obs_value(oi, cx, bt) as f64,
            Some(m) => m,
        };
        let o = &self.model.observables[oi];
        let mut v = 0.0;
        for p in &o.patterns {
            let n = engine::embeddings(&self.model, p, cx, bt).iter().filter(|e| e.mols[0] == root).count() as u32;
            if o.species {
                let hit = match p.rel { Some((r, q)) => r.holds(n, q), None => n > 0 };
                v += hit as u32 as f64;
            } else {
                v += n as f64;
            }
        }
        v
    }

    /// A local rate law's class of an embedding of pattern pi: the product of the law's factors on that pattern,
    /// evaluated on the match (1.0 if none), as f64 bits. For an Arrhenius rate law: on one reactant, the rate of the
    /// reaction the match gives (0 if BioNetGen rejects it); on two, the energy class of the match (energy_class).
    pub fn class_of(&self, rule: &model::Rule, pi: usize, cx: &Cx, bt: &[Vec<u32>], e: &engine::Emb) -> u64 {
        if self.class_inputs && !(rule.arrh.is_some() && rule.reactants.len() == 2) {
            return self.class_detail(rule, pi, cx, bt, e).key();
        }
        if let Some(a) = rule.arrh {
            if rule.reactants.len() == 1 {
                return match engine::apply(&self.model, rule, &[cx], &[e]) {
                    Ok(Some(prods)) => {
                        let pr: Vec<&Cx> = prods.iter().collect();
                        match self.energy_dw(&[cx], &pr) {
                            Ok(dw) => self.arrh_value(&a, &dw).to_bits(),
                            Err(_) => f64::NAN.to_bits(),
                        }
                    }
                    Ok(None) => 0.0f64.to_bits(),
                    Err(_) => f64::NAN.to_bits(),
                };
            }
            return self.energy_class(rule, pi, cx, e);
        }
        let mut v = 1.0f64;
        for f in rule.local.iter().filter(|f| f.p == pi) {
            let vals: Vec<f64> = f.locals.iter().map(|&(oi, mi)| self.local_value(oi, cx, bt, mi.map(|i| e.mols[i]))).collect();
            v *= f.eval(&vals);
        }
        v.to_bits()
    }

    /// class_of's inputs and value (ClassIn) of an embedding of pattern pi: for a local rate law the local values each
    /// factor on the pattern reads and the product of the factors (the same arithmetic, in the same order, as class_of's
    /// value); for a one-reactant Arrhenius rule the dw vector of its reaction and its rate. Not for a two-reactant
    /// Arrhenius rule (its class is an energy neighbourhood; Core::pair_arrh_dw gives a pair's dw).
    pub fn class_detail(&self, rule: &model::Rule, pi: usize, cx: &Cx, bt: &[Vec<u32>], e: &engine::Emb) -> ClassIn {
        if let Some(a) = rule.arrh {
            return match engine::apply(&self.model, rule, &[cx], &[e]) {
                Ok(Some(prods)) => {
                    let pr: Vec<&Cx> = prods.iter().collect();
                    match self.energy_dw(&[cx], &pr) {
                        Ok(dw) => {
                            let value = self.arrh_value(&a, &dw);
                            ClassIn { kind: 2, locals: vec![], dw, value }
                        }
                        Err(_) => ClassIn { kind: 4, value: f64::NAN, ..Default::default() },
                    }
                }
                Ok(None) => ClassIn { kind: 3, value: 0.0, ..Default::default() },
                Err(_) => ClassIn { kind: 4, value: f64::NAN, ..Default::default() },
            };
        }
        let mut v = 1.0f64;
        let mut locals = vec![];
        for f in rule.local.iter().filter(|f| f.p == pi) {
            let vals: Vec<f64> = f.locals.iter().map(|&(oi, mi)| self.local_value(oi, cx, bt, mi.map(|i| e.mols[i]))).collect();
            v *= f.eval(&vals);
            locals.push(vals);
        }
        ClassIn { kind: 1, locals, dw: vec![], value: v }
    }

    /// Energy pattern weights of a complex: per energy pattern, its matches divided by its automorphisms
    /// (BioNetGen's EnergyPattern::update).
    pub fn energy_counts(&self, cx: &Cx) -> Result<Vec<i64>, String> {
        let bt = self.by_type(cx);
        let mut out = Vec::with_capacity(self.model.energy.len());
        for ep in &self.model.energy {
            let n = if engine::may_match(&ep.pat, &bt) { engine::embeddings(&self.model, &ep.pat, cx, &bt).len() as u32 } else { 0 };
            if n % ep.aut != 0 {
                return Err(format!("an energy pattern matches {} times, not a multiple of its {} automorphisms", n, ep.aut));
            }
            out.push((n / ep.aut) as i64);
        }
        Ok(out)
    }

    /// Change of each energy pattern's weight from reactants to products (BioNetGen's EnergyPattern::getStoich).
    pub fn energy_dw(&self, reac: &[&Cx], prods: &[&Cx]) -> Result<Vec<i64>, String> {
        let mut dw = vec![0i64; self.model.energy.len()];
        for cx in prods {
            for (d, w) in dw.iter_mut().zip(self.energy_counts(cx)?) {
                *d += w;
            }
        }
        for cx in reac {
            for (d, w) in dw.iter_mut().zip(self.energy_counts(cx)?) {
                *d -= w;
            }
        }
        Ok(dw)
    }

    /// An Arrhenius rate: exp(-(ea + phi * dG)), dG summed over the energy patterns in order (RateLaw::evaluate_local).
    pub fn arrh_value(&self, a: &model::Arrh, dw: &[i64]) -> f64 {
        let mut dg = 0.0f64;
        for (ep, &d) in self.model.energy.iter().zip(dw) {
            if d != 0 {
                dg += ep.gf * d as f64;
            }
        }
        (-(a.ea + a.phi * dg)).exp()
    }

    /// The energy class of a match of pattern pi of a two-reactant Arrhenius rule: the molecules within e_radius bonds
    /// of the matched molecules (breadth first from them, in the species' order), with types, states, bonds inside
    /// that neighbourhood, bonds leaving it, and which pattern molecule and component each matched one is; hashed.
    /// Every energy pattern match that the reaction makes or breaks lies within e_radius - 1 bonds of the matched
    /// molecules, so two matches with the same neighbourhood on each side give the same dG with any partner. If the
    /// rule deletes molecules on this side, the whole species is part of the class.
    pub fn energy_class(&self, rule: &model::Rule, pi: usize, cx: &Cx, e: &engine::Emb) -> u64 {
        if self.model.energy.is_empty() {
            return 0;
        }
        use std::fmt::Write;
        let mut s = String::new();
        if rule.deletes[pi] {
            s.push_str(&canon::key(&self.model, cx).0);
            s.push('|');
        }
        let n = cx.nm();
        let cm = cx.comp_mol();
        let none = u32::MAX;
        let mut idx = vec![none; n];
        let mut order: Vec<usize> = vec![];
        let mut dist: Vec<usize> = vec![];
        for &m in &e.mols {
            let m = m as usize;
            if idx[m] == none {
                idx[m] = order.len() as u32;
                order.push(m);
                dist.push(0);
            }
        }
        let mut h = 0;
        while h < order.len() {
            let (m, d) = (order[h], dist[h]);
            h += 1;
            if d >= self.model.e_radius {
                continue;
            }
            for c in cx.first[m]..cx.first[m + 1] {
                let q = cx.partner[c as usize];
                if q != model::NONE {
                    let m2 = cm[q as usize] as usize;
                    if idx[m2] == none {
                        idx[m2] = order.len() as u32;
                        order.push(m2);
                        dist.push(d + 1);
                    }
                }
            }
        }
        let mut pmol = vec![none; n];
        for (i, &m) in e.mols.iter().enumerate() {
            pmol[m as usize] = i as u32;
        }
        let mut pcomp: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for (f, &c) in e.comps.iter().enumerate() {
            pcomp.insert(c, f as u32);
        }
        for &m in &order {
            let _ = write!(s, "{}", cx.mt[m]);
            if pmol[m] != none {
                let _ = write!(s, "@{}", pmol[m]);
            }
            s.push('(');
            for c in cx.first[m]..cx.first[m + 1] {
                let _ = write!(s, "{}", cx.state[c as usize]);
                if let Some(f) = pcomp.get(&c) {
                    let _ = write!(s, "#{}", f);
                }
                let q = cx.partner[c as usize];
                if q == model::NONE {
                    s.push('-');
                } else {
                    let m2 = cm[q as usize] as usize;
                    if idx[m2] == none {
                        s.push('o');
                    } else {
                        let _ = write!(s, ">{}.{}", idx[m2], q - cx.first[m2]);
                    }
                }
                s.push(',');
            }
            s.push(')');
        }
        fast::hash_of(s.as_str())
    }

    /// Every place rule r's pattern pi can put its part of the reaction centre on species id, with its class: the
    /// species' embeddings, and [(index of the first embedding at that place, class)] in order (the places BioNetGen
    /// keeps, as centre_count_rep). class_counts and class_counts_rep summarize this; the lazy dictionary keeps it per
    /// species, so its fill takes each class's embeddings without classifying them again.
    pub fn class_list(&self, r: usize, pi: usize, id: u32) -> (Vec<engine::Emb>, Vec<(u32, u64)>) {
        let rule = &self.model.rules[r];
        let cx = &self.species[id as usize];
        let bt = self.by_type(cx);
        let e = engine::reactant_embeddings(&self.model, rule, pi, cx, &bt);
        let list = engine::centre_places(rule, pi, &e).into_iter().map(|i| (i as u32, self.class_of(rule, pi, cx, &bt, &e[i]))).collect();
        (e, list)
    }

    /// reactions_readonly with each pattern's embeddings given by index (sel[p], into reactant_embeddings of ids[p]):
    /// the places of one class (from class_list), so no class is computed here.
    pub fn reactions_selected(&self, r: usize, ids: &[u32], sel: &[Vec<u32>]) -> Result<(Vec<Prod>, Vec<(Vec<u32>, f64)>), String> {
        let rule = &self.model.rules[r];
        let cxs: Vec<&Cx> = ids.iter().map(|&i| &self.species[i as usize]).collect();
        let embs: Vec<Vec<engine::Emb>> = cxs
            .iter()
            .enumerate()
            .map(|(pi, cx)| {
                let all = engine::reactant_embeddings(&self.model, rule, pi, cx, &self.by_type(cx));
                sel[pi].iter().map(|&i| all[i as usize].clone()).collect()
            })
            .collect();
        let erefs: Vec<&Vec<engine::Emb>> = embs.iter().collect();
        let mut pending: Vec<Prod> = vec![];
        let mut tmp: fast::FastMap<String, u32> = fast::FastMap::default();
        let model = &self.model;
        let mut accept = |_: &[&engine::Emb]| -> bool { true };
        let out = engine::reactions(model, rule, &cxs, &erefs, |p| {
            let (k, _) = canon::key(model, p);
            if let Some(&i) = tmp.get(&k) {
                return i;
            }
            let i = tmp.len() as u32;
            let h = fast::hash_of(k.as_str());
            pending.push(match self.find_key(&k, h) {
                Some(id) => Prod::Known(id),
                None => Prod::New(k.clone(), h, p.clone()),
            });
            tmp.insert(k, i);
            i
        }, &mut accept)?;
        Ok((pending, out))
    }

    /// The Arrhenius rate of rule r's reaction from energy-pattern weights already counted (per species, summed).
    pub fn arrh_from_counts(&self, r: usize, reac: &[&Vec<i64>], prods: &[&Vec<i64>]) -> Result<f64, String> {
        let a = self.model.rules[r].arrh.ok_or("arrh_from_counts: no Arrhenius rate law")?;
        let mut dw = vec![0i64; self.model.energy.len()];
        for c in prods {
            for (d, w) in dw.iter_mut().zip(c.iter()) {
                *d += w;
            }
        }
        for c in reac {
            for (d, w) in dw.iter_mut().zip(c.iter()) {
                *d -= w;
            }
        }
        Ok(self.arrh_value(&a, &dw))
    }

    /// Centre counts by class of rule r's pattern pi on species id: [(class, count)] in order of first appearance.
    pub fn class_counts(&self, r: usize, pi: usize, id: u32) -> Vec<(u64, u32)> {
        let rule = &self.model.rules[r];
        let cx = &self.species[id as usize];
        let bt = self.by_type(cx);
        let e = engine::reactant_embeddings(&self.model, rule, pi, cx, &bt);
        engine::centre_count_by(rule, pi, &e, |emb| self.class_of(rule, pi, cx, &bt, emb))
    }

    /// class_counts with each class's representative: the first embedding of that class.
    pub fn class_counts_rep(&self, r: usize, pi: usize, id: u32) -> Vec<(u64, u32, engine::Emb)> {
        let rule = &self.model.rules[r];
        let cx = &self.species[id as usize];
        let bt = self.by_type(cx);
        let e = engine::reactant_embeddings(&self.model, rule, pi, cx, &bt);
        engine::centre_count_rep(rule, pi, &e, |emb| self.class_of(rule, pi, cx, &bt, emb))
            .into_iter()
            .map(|(k, c, i)| (k, c, e[i].clone()))
            .collect()
    }

    /// The Arrhenius rate of rule r applied to two matches (species id and embedding, one per reactant pattern): the
    /// value of a two-reactant kernel rule at the energy classes of its representatives.
    pub fn pair_arrh(&self, r: usize, m1: (u32, &engine::Emb), m2: (u32, &engine::Emb)) -> Result<f64, String> {
        let rule = &self.model.rules[r];
        let a = rule.arrh.ok_or("pair_arrh: no Arrhenius rate law")?;
        let (c1, c2) = (&self.species[m1.0 as usize], &self.species[m2.0 as usize]);
        match engine::apply(&self.model, rule, &[c1, c2], &[m1.1, m2.1])? {
            Some(prods) => {
                let pr: Vec<&Cx> = prods.iter().collect();
                let dw = self.energy_dw(&[c1, c2], &pr)?;
                Ok(self.arrh_value(&a, &dw))
            }
            None => Err(format!(
                "rule {}: the representative matches of an energy class pair give no reaction (BioNetGen rejects it), so the pair's rate is unknown",
                rule.name
            )),
        }
    }

    /// pair_arrh with the pair's dw vector (class_inputs: what a two-reactant kernel rule's constant is computed from).
    pub fn pair_arrh_dw(&self, r: usize, m1: (u32, &engine::Emb), m2: (u32, &engine::Emb)) -> Result<(f64, Vec<i64>), String> {
        let rule = &self.model.rules[r];
        let a = rule.arrh.ok_or("pair_arrh_dw: no Arrhenius rate law")?;
        let (c1, c2) = (&self.species[m1.0 as usize], &self.species[m2.0 as usize]);
        match engine::apply(&self.model, rule, &[c1, c2], &[m1.1, m2.1])? {
            Some(prods) => {
                let pr: Vec<&Cx> = prods.iter().collect();
                let dw = self.energy_dw(&[c1, c2], &pr)?;
                Ok((self.arrh_value(&a, &dw), dw))
            }
            None => Err(format!(
                "rule {}: the representative matches of an energy class pair give no reaction (BioNetGen rejects it), so the pair's rate is unknown",
                rule.name
            )),
        }
    }

    /// The Arrhenius rate of rule r's reaction from species reac to species prods (ids).
    pub fn arrh_of(&self, r: usize, reac: &[u32], prods: &[u32]) -> Result<f64, String> {
        let a = self.model.rules[r].arrh.ok_or("arrh_of: no Arrhenius rate law")?;
        let rc: Vec<&Cx> = reac.iter().map(|&i| &self.species[i as usize]).collect();
        let pc: Vec<&Cx> = prods.iter().map(|&i| &self.species[i as usize]).collect();
        Ok(self.arrh_value(&a, &self.energy_dw(&rc, &pc)?))
    }

    fn by_type(&self, cx: &Cx) -> Vec<Vec<u32>> {
        cx.by_type(self.model.mol_types.len())
    }

    /// Reactions of rule r on species ids (one per reactant pattern).
    pub fn rule_reactions(&mut self, r: usize, ids: &[u32]) -> Result<Vec<(Vec<u32>, f64)>, String> {
        let cxs: Vec<Cx> = ids.iter().map(|&i| self.species[i as usize].clone()).collect();
        let embs: Vec<Vec<engine::Emb>> = {
            let rule = &self.model.rules[r];
            cxs.iter().enumerate().map(|(pi, cx)| engine::reactant_embeddings(&self.model, rule, pi, cx, &self.by_type(cx))).collect()
        };
        self.reactions_with(r, &cxs, &embs)
    }

    fn reactions_with(&mut self, r: usize, cxs: &[Cx], embs: &[Vec<engine::Emb>]) -> Result<Vec<(Vec<u32>, f64)>, String> {
        let refs: Vec<&Cx> = cxs.iter().collect();
        let erefs: Vec<&Vec<engine::Emb>> = embs.iter().collect();
        // products are interned after the rule is applied (the model is borrowed during the call)
        let mut pending: Vec<Cx> = vec![];
        let res = {
            let rule = &self.model.rules[r];
            let mut tmp: HashMap<String, u32> = HashMap::new();
            let model = &self.model;
            let mut leaves = 0;
            let out = engine::reactions(model, rule, &refs, &erefs, |p| {
                let (k, l) = canon::key(model, p);
                leaves += l;
                let n = tmp.len() as u32;
                *tmp.entry(k).or_insert_with(|| {
                    pending.push(p.clone());
                    n
                })
            }, &mut |_| true)?;
            self.leaves += leaves;
            out
        };
        let ids: Vec<u32> = pending.into_iter().map(|p| self.intern(p)).collect();
        Ok(res.into_iter().map(|(ks, m)| {
            let mut v: Vec<u32> = ks.iter().map(|&k| ids[k as usize]).collect();
            v.sort_unstable();
            (v, m)
        }).collect())
    }

    /// Observable oi's weight on complex cx (molecules by type bt): Molecules, the number of embeddings of each pattern,
    /// summed; Species, as BioNetGen's Observable::match, one for each pattern that matches (or whose quantifier, e.g.
    /// ==2 on the number of matches, holds).
    pub fn obs_value(&self, oi: usize, cx: &Cx, bt: &[Vec<u32>]) -> u64 {
        let o = &self.model.observables[oi];
        if o.species {
            o.patterns.iter().map(|p| {
                let n = engine::embeddings(&self.model, p, cx, bt).len() as u32;
                let hit = match p.rel { Some((r, q)) => r.holds(n, q), None => n > 0 };
                hit as u64
            }).sum()
        } else {
            o.patterns.iter().map(|p| engine::embeddings(&self.model, p, cx, bt).len() as u64).sum()
        }
    }

    /// Pattern counts of a species for every rule reactant pattern it matches: (rule, pattern, count).
    pub fn centre_counts(&self, id: u32) -> Vec<(u32, u32, u32)> {
        let cx = &self.species[id as usize];
        let bt = self.by_type(cx);
        let mut sc = engine::Scratch::new(cx);
        let mut out = vec![];
        for (r, rule) in self.model.rules.iter().enumerate() {
            for (pi, p) in rule.reactants.iter().enumerate() {
                if !engine::may_match(p, &bt) || !engine::allowed(&self.model, rule, pi, cx, &bt) {
                    continue;
                }
                let e = engine::embeddings_with(&self.model, p, cx, &bt, &mut sc);
                let c = engine::centre_count(rule, pi, &e);
                if c > 0 {
                    out.push((r as u32, pi as u32, c as u32));
                }
            }
        }
        out
    }

    /// One round of rule application to the given species and every pair of them, as BioNetGen's
    /// generate_network({max_iter=>1}) does: (rule, sorted reactant ids, sorted product ids, factor).
    pub fn round(&mut self, ids: &[u32]) -> Result<Vec<(u32, Vec<u32>, Vec<u32>, f64)>, String> {
        let mut out: HashMap<(u32, Vec<u32>, Vec<u32>), f64> = HashMap::new();
        let cxs: Vec<Cx> = ids.iter().map(|&i| self.species[i as usize].clone()).collect();
        let bts: Vec<Vec<Vec<u32>>> = cxs.iter().map(|c| self.by_type(c)).collect();
        for r in 0..self.model.rules.len() {
            let np = self.model.rules[r].reactants.len();
            // embeddings of each pattern in each species
            let mut matches: Vec<Vec<(usize, Vec<engine::Emb>)>> = vec![];
            for pi in 0..np {
                let rule = &self.model.rules[r];
                let mut lst = vec![];
                for (j, cx) in cxs.iter().enumerate() {
                    let e = engine::reactant_embeddings(&self.model, rule, pi, cx, &bts[j]);
                    if !e.is_empty() {
                        lst.push((j, e));
                    }
                }
                matches.push(lst);
            }
            let combos: Vec<Vec<usize>> = match np {
                1 => (0..matches[0].len()).map(|a| vec![a]).collect(),
                2 => {
                    let mut v = vec![];
                    for a in 0..matches[0].len() {
                        for b in 0..matches[1].len() {
                            v.push(vec![a, b]);
                        }
                    }
                    v
                }
                n => return Err(format!("rules with {} reactants are not supported", n)),
            };
            for combo in combos {
                let sel: Vec<(usize, &Vec<engine::Emb>)> = combo.iter().enumerate().map(|(pi, &a)| (matches[pi][a].0, &matches[pi][a].1)).collect();
                let rc: Vec<Cx> = sel.iter().map(|(j, _)| cxs[*j].clone()).collect();
                let re: Vec<Vec<engine::Emb>> = sel.iter().map(|(_, e)| (*e).clone()).collect();
                let mut reac: Vec<u32> = sel.iter().map(|(j, _)| ids[*j]).collect();
                reac.sort_unstable();
                for (prods, m) in self.reactions_with(r, &rc, &re)? {
                    *out.entry((r as u32, reac.clone(), prods)).or_insert(0.0) += m;
                }
            }
        }
        Ok(out.into_iter().map(|((r, a, b), f)| (r, a, b, f)).collect())
    }
}

#[pyclass]
struct Engine {
    core: Core,
    lazy: Option<lazy::Lazy>,
}

fn arr<'py, T: numpy::Element + Copy + Default>(py: Python<'py>, v: &[T]) -> Bound<'py, PyArray1<T>> {
    if v.is_empty() {
        vec![T::default()].into_pyarray_bound(py)
    } else {
        v.to_vec().into_pyarray_bound(py)
    }
}

#[pymethods]
impl Engine {
    #[new]
    fn new(model_json: &str) -> PyResult<Self> {
        let mut model = Model::from_json(model_json).map_err(PyValueError::new_err)?;
        let mut fixed_keys = std::collections::HashSet::new();
        for s in model.fixed.clone() {
            let cx = Cx::parse(&mut model, &s).map_err(PyValueError::new_err)?;
            fixed_keys.insert(canon::key(&model, &cx).0);
        }
        Ok(Engine {
            core: Core { model, species: vec![], keys: vec![], by_key: fast::HashIndex::default(), leaves: 0, fixed_keys, fixed: vec![], class_inputs: false },
            lazy: None,
        })
    }

    /// Is species id fixed ($ in BioNetGen: no reaction changes its copy number)?
    fn is_fixed(&self, id: u32) -> bool {
        self.core.fixed[id as usize]
    }

    /// Add (or find) a species written in BioNetGen's language; returns its id.
    fn add_species(&mut self, bngl: &str) -> PyResult<u32> {
        let cx = Cx::parse(&mut self.core.model, bngl).map_err(PyValueError::new_err)?;
        Ok(self.core.intern(cx))
    }

    /// Add (or find) many species written in BioNetGen's language (e.g. canonical keys), in order; returns their ids.
    /// Parsing is serial, canonical keys are worked out in parallel, interning follows the given order: the same ids
    /// and the same engine state as calling add_species on each in turn.
    fn add_species_many(&mut self, bngl: Vec<String>) -> PyResult<Vec<u32>> {
        let mut cxs = Vec::with_capacity(bngl.len());
        for s in &bngl {
            cxs.push(Cx::parse(&mut self.core.model, s).map_err(PyValueError::new_err)?);
        }
        let model = &self.core.model;
        let keyed: Vec<(String, usize)> = cxs.par_iter().map(|cx| canon::key(model, cx)).collect();
        let mut ids = Vec::with_capacity(keyed.len());
        for (cx, (k, leaves)) in cxs.into_iter().zip(keyed) {
            self.core.leaves += leaves;
            let h = fast::hash_of(k.as_str());
            ids.push(self.core.intern_keyed(k, h, cx));
        }
        Ok(ids)
    }

    /// Canonical keys of the species ids, in order.
    fn keys_of(&self, ids: Vec<u32>) -> Vec<String> {
        ids.iter().map(|&i| self.core.keys[i as usize].clone()).collect()
    }

    /// Canonical key of a species written in BioNetGen's language, without adding it.
    fn key_of(&mut self, bngl: &str) -> PyResult<String> {
        let cx = Cx::parse(&mut self.core.model, bngl).map_err(PyValueError::new_err)?;
        Ok(canon::key(&self.core.model, &cx).0)
    }

    fn key(&self, id: u32) -> String {
        self.core.keys[id as usize].clone()
    }

    fn n_species(&self) -> usize {
        self.core.species.len()
    }

    fn n_rules(&self) -> usize {
        self.core.model.rules.len()
    }

    fn rule_name(&self, r: usize) -> String {
        self.core.model.rules[r].name.clone()
    }

    fn rule_k(&self, r: usize) -> String {
        self.core.model.rules[r].k.clone()
    }

    fn rule_n_reactants(&self, r: usize) -> usize {
        self.core.model.rules[r].reactants.len()
    }

    /// Orderings compared by the canonical-key search so far (a measure of symmetry work).
    fn search_leaves(&self) -> usize {
        self.core.leaves
    }

    /// Reactions of rule r on species ids: list of (product ids, multiplicity).
    fn reactions(&mut self, r: usize, ids: Vec<u32>) -> PyResult<Vec<(Vec<u32>, f64)>> {
        self.core.rule_reactions(r, &ids).map_err(PyValueError::new_err)
    }

    /// A local rate law's classes on rule r's pattern pi in species id: [(class value, centre count)].
    fn class_counts(&self, r: usize, pi: usize, id: u32) -> Vec<(f64, u32)> {
        self.core.class_counts(r, pi, id).into_iter().map(|(k, c)| (f64::from_bits(k), c)).collect()
    }

    /// Reactions of rule r on species ids whose matches have the given classes (k2 ignored for a one-pattern rule):
    /// list of (product ids, multiplicity).
    fn reactions_class(&mut self, r: usize, ids: Vec<u32>, k1: f64, k2: f64) -> PyResult<Vec<(Vec<u32>, f64)>> {
        let (pend, out) = self.core.reactions_readonly(r, &ids, Some([k1.to_bits(), k2.to_bits()])).map_err(PyValueError::new_err)?;
        let pids: Vec<u32> = pend.into_iter().map(|p| match p { Prod::Known(i) => i, Prod::New(k, h, cx) => self.core.intern_keyed(k, h, cx) }).collect();
        Ok(out.into_iter().map(|(ks, m)| {
            let mut v: Vec<u32> = ks.iter().map(|&k| pids[k as usize]).collect();
            v.sort_unstable();
            (v, m)
        }).collect())
    }

    /// Pattern counts of species id: list of (rule, pattern, count) for the patterns it matches.
    /// Energy pattern weights of species id (matches / automorphisms per energy pattern).
    fn energy_counts(&self, id: u32) -> PyResult<Vec<i64>> {
        self.core.energy_counts(&self.core.species[id as usize]).map_err(PyValueError::new_err)
    }

    /// The Arrhenius rate of rule r's reaction from species reac to species prods (ids; the hidden source left in or
    /// out alike, it matches no energy pattern).
    fn arrh_value(&self, r: usize, reac: Vec<u32>, prods: Vec<u32>) -> PyResult<f64> {
        let a = self.core.model.rules[r].arrh.ok_or_else(|| PyValueError::new_err("rule without an Arrhenius rate law"))?;
        let rc: Vec<&Cx> = reac.iter().map(|&i| &self.core.species[i as usize]).collect();
        let pc: Vec<&Cx> = prods.iter().map(|&i| &self.core.species[i as usize]).collect();
        let dw = self.core.energy_dw(&rc, &pc).map_err(PyValueError::new_err)?;
        Ok(self.core.arrh_value(&a, &dw))
    }

    fn centre_counts(&self, id: u32) -> Vec<(u32, u32, u32)> {
        self.core.centre_counts(id)
    }

    /// Number of embeddings of pattern pi of rule r in species id.
    fn n_embeddings(&self, r: usize, pi: usize, id: u32) -> usize {
        let cx = &self.core.species[id as usize];
        let bt = cx.by_type(self.core.model.mol_types.len());
        engine::embeddings(&self.core.model, &self.core.model.rules[r].reactants[pi], cx, &bt).len()
    }

    /// One round of rule application to the species ids and every pair of them.
    fn round(&mut self, ids: Vec<u32>) -> PyResult<Vec<(u32, Vec<u32>, Vec<u32>, f64)>> {
        self.core.round(&ids).map_err(PyValueError::new_err)
    }

    // ---- generate as you go: the kernel's tables, held and filled here (see lazy.rs)

    /// Set up the tables for the given rules (engine rule indices, in the kernel's order). Returns (p1, p2, g).
    /// obs: observables (indices) whose weights become extra pattern columns after the rules' (functional rate laws).
    /// class_inputs: key the classes of local and one-reactant Arrhenius rules by their inputs (Core::class_inputs;
    /// lazy_rule_inputs reports them); default false: by value, as before.
    #[pyo3(signature = (keep, obs=None, class_inputs=false))]
    fn lazy_init(&mut self, keep: Vec<usize>, obs: Option<Vec<usize>>, class_inputs: bool) -> PyResult<(Vec<i32>, Vec<i32>, Vec<f64>)> {
        self.core.class_inputs = class_inputs;
        let obs = obs.unwrap_or_default();
        if obs.iter().any(|&o| o >= self.core.model.observables.len()) {
            return Err(PyValueError::new_err("observable index out of range"));
        }
        let lz = lazy::Lazy::new(&self.core, keep, obs).map_err(PyValueError::new_err)?;
        let out = (lz.p1.clone(), lz.p2.clone(), lz.g.clone());
        self.lazy = Some(lz);
        Ok(out)
    }

    /// (kernel rules, columns in use, columns per row of mm, shape version): the version changes when kernel rules or
    /// columns are added (local rate laws' classes).
    fn lazy_shape(&self) -> PyResult<(usize, usize, usize, u64)> {
        let lz = self.lazy.as_ref().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        Ok((lz.kbase.len(), lz.ncol, lz.np, lz.shape))
    }

    /// Kernel rules from r0 on: (base rule, first column, second column or -1, g, value of the local rate law).
    fn lazy_rules(&self, r0: usize) -> PyResult<(Vec<usize>, Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>)> {
        let lz = self.lazy.as_ref().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        let r0 = r0.min(lz.kbase.len());
        Ok((lz.kbase[r0..].to_vec(), lz.p1[r0..].to_vec(), lz.p2[r0..].to_vec(), lz.g[r0..].to_vec(), lz.kval[r0..].to_vec()))
    }

    /// What each kernel rule from r0 on is computed from (lazy_init(class_inputs=True)): per kernel rule (kind1, locals1,
    /// dw1, kind2, locals2, dw2) - its first and second pattern column's ClassIn (kind 0: none; a two-reactant Arrhenius
    /// rule: kind1 5 with the pair's dw, kind2 0). The rule's value (lazy_rules) is value1 x value2 (local), value1
    /// (one pattern), or the Arrhenius rate of dw (kinds 2, 5): exp(-(ea + phi sum_e gf_e dw_e)), the sum over e with
    /// dw_e != 0 in pattern order. Without class_inputs every kind is 0.
    #[allow(clippy::type_complexity)]
    fn lazy_rule_inputs(&self, r0: usize) -> PyResult<Vec<(u8, Vec<Vec<f64>>, Vec<i64>, u8, Vec<Vec<f64>>, Vec<i64>)>> {
        let lz = self.lazy.as_ref().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        let r0 = r0.min(lz.kin.len());
        Ok(lz.kin[r0..].iter().map(|(a, b)| (a.kind, a.locals.clone(), a.dw.clone(), b.kind, b.locals.clone(), b.dw.clone())).collect())
    }

    /// The whole species x columns table (rows of lazy_shape()[2] columns), flat.
    fn lazy_mm<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u16>>> {
        let lz = self.lazy.as_ref().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        Ok(lz.mm.clone().into_pyarray_bound(py))
    }

    /// Pattern counts for species the tables do not hold yet (e.g. seed species just added).
    fn lazy_register(&mut self) -> PyResult<()> {
        let lz = self.lazy.as_mut().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        lz.register_new(&self.core).map_err(PyValueError::new_err)?;
        lz.version += 1;
        Ok(())
    }

    /// Fill dictionary entries for kernel keys; returns how many were new.
    fn lazy_fill(&mut self, keys: PyReadonlyArray1<u64>) -> PyResult<usize> {
        let keys: Vec<u64> = keys.as_slice()?.to_vec();
        let Engine { core, lazy } = self;
        let lz = lazy.as_mut().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        lz.fill(core, &keys).map_err(PyValueError::new_err)
    }

    /// Cumulative seconds inside lazy_fill: (planning, rule application in parallel, interning new species in order,
    /// pattern counts of new species in parallel, building the kernel's tables, number of calls).
    fn lazy_timing(&self) -> (f64, f64, f64, f64, f64, f64) {
        match &self.lazy {
            Some(lz) => (lz.timing[0], lz.timing[1], lz.timing[2], lz.timing[3], lz.timing[4], lz.timing[5]),
            None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        }
    }

    /// Finer split of the fill's serial parts (seconds): interning loop, product sets, table rows (parallel), adding
    /// rows, entries and hash index.
    fn lazy_timing_detail(&self) -> Vec<f64> {
        self.lazy.as_ref().map(|lz| lz.detail.to_vec()).unwrap_or_default()
    }

    /// (version, species, entries, reactions): the version changes whenever the tables do.
    fn lazy_state(&self) -> (u64, usize, usize, usize) {
        match &self.lazy {
            Some(lz) => (lz.version, lz.ns, lz.entries.len(), lz.rx_list.len()),
            None => (0, 0, 0, 0),
        }
    }

    /// The tables, as the kernel reads them (copies): mm (species x patterns), sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule,
    /// dg_w, H_key, H_e0, H_tot, e_cum, e_rx, sp, si, sv, dm_ptr, dm_pat, dm_val, dd_ptr, dd_rule, dd_val.
    fn lazy_tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let lz = self.lazy.as_ref().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        let rows = lz.ns.max(1);
        let mut mm = lz.mm.clone();
        mm.resize(rows * lz.np, 0);
        let mm = mm.into_pyarray_bound(py).reshape([rows, lz.np])?;
        let items: Vec<PyObject> = vec![
            mm.into_any().unbind(),
            arr(py, &lz.sig_ptr).into_any().unbind(), arr(py, &lz.sig_pat).into_any().unbind(), arr(py, &lz.sig_m).into_any().unbind(),
            arr(py, &lz.dg_ptr).into_any().unbind(), arr(py, &lz.dg_rule).into_any().unbind(), arr(py, &lz.dg_w).into_any().unbind(),
            arr(py, &lz.h_key).into_any().unbind(), arr(py, &lz.h_e0).into_any().unbind(), arr(py, &lz.h_tot).into_any().unbind(),
            arr(py, &lz.e_cum).into_any().unbind(), arr(py, &lz.e_rx).into_any().unbind(),
            arr(py, &lz.sp).into_any().unbind(), arr(py, &lz.si).into_any().unbind(), arr(py, &lz.sv).into_any().unbind(),
            arr(py, &lz.dm_ptr).into_any().unbind(), arr(py, &lz.dm_pat).into_any().unbind(), arr(py, &lz.dm_val).into_any().unbind(),
            arr(py, &lz.dd_ptr).into_any().unbind(), arr(py, &lz.dd_rule).into_any().unbind(), arr(py, &lz.dd_val).into_any().unbind(),
        ];
        Ok(PyTuple::new_bound(py, items))
    }

    /// What changed in the tables since the caller's copy: ns0 = species rows the caller holds, lens = lengths of the
    /// caller's 17 append-only arrays (sig_ptr, sig_pat, sig_m, dg_ptr, dg_rule, dg_w, e_cum, e_rx, sp, si, sv, dm_ptr,
    /// dm_pat, dm_val, dd_ptr, dd_rule, dd_val), h_gen = the hash generation the caller holds.
    /// Returns (version, ns, new mm rows (flat), [17 tails], h_gen, full, idx, key, e0, tot): with full = true the four
    /// hash arrays are whole (the table was rebuilt); otherwise they are the slots written since the last call.
    /// Every array but the hash table only grows at its end, so a caller keeping copies pays only for what is new.
    fn lazy_delta<'py>(&mut self, py: Python<'py>, ns0: usize, lens: Vec<usize>, h_gen: u64) -> PyResult<Bound<'py, PyTuple>> {
        let lz = self.lazy.as_mut().ok_or_else(|| PyValueError::new_err("lazy_init first"))?;
        if lens.len() != 17 {
            return Err(PyValueError::new_err("lens: 17 lengths"));
        }
        let tail_i32 = |v: &Vec<i32>, n: usize| -> Vec<i32> { if n <= v.len() { v[n..].to_vec() } else { vec![] } };
        let mm: Vec<u16> = if ns0 * lz.np <= lz.mm.len() { lz.mm[ns0 * lz.np..].to_vec() } else { vec![] };
        let tails: Vec<PyObject> = vec![
            tail_i32(&lz.sig_ptr, lens[0]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.sig_pat, lens[1]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.sig_m, lens[2]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dg_ptr, lens[3]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dg_rule, lens[4]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dg_w, lens[5]).into_pyarray_bound(py).into_any().unbind(),
            (if lens[6] <= lz.e_cum.len() { lz.e_cum[lens[6]..].to_vec() } else { vec![] }).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.e_rx, lens[7]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.sp, lens[8]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.si, lens[9]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.sv, lens[10]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dm_ptr, lens[11]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dm_pat, lens[12]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dm_val, lens[13]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dd_ptr, lens[14]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dd_rule, lens[15]).into_pyarray_bound(py).into_any().unbind(),
            tail_i32(&lz.dd_val, lens[16]).into_pyarray_bound(py).into_any().unbind(),
        ];
        let full = h_gen != lz.h_gen;
        let (idx, key, e0, tot): (Vec<u32>, Vec<u64>, Vec<i32>, Vec<u32>) = if full {
            ((0..lz.h_key.len() as u32).collect(), lz.h_key.clone(), lz.h_e0.clone(), lz.h_tot.clone())
        } else {
            let mut d = std::mem::take(&mut lz.h_dirty);
            d.sort_unstable();
            d.dedup();
            let key = d.iter().map(|&h| lz.h_key[h as usize]).collect();
            let e0 = d.iter().map(|&h| lz.h_e0[h as usize]).collect();
            let tot = d.iter().map(|&h| lz.h_tot[h as usize]).collect();
            (d, key, e0, tot)
        };
        if full {
            lz.h_dirty.clear();
        }
        let items: Vec<PyObject> = vec![
            lz.version.into_py(py), lz.ns.into_py(py), mm.into_pyarray_bound(py).into_any().unbind(),
            PyTuple::new_bound(py, tails).into_any().unbind(),
            lz.h_gen.into_py(py), full.into_py(py),
            idx.into_pyarray_bound(py).into_any().unbind(), key.into_pyarray_bound(py).into_any().unbind(),
            e0.into_pyarray_bound(py).into_any().unbind(), tot.into_pyarray_bound(py).into_any().unbind(),
        ];
        Ok(PyTuple::new_bound(py, items))
    }

    /// Names of the model's observables, in order.
    fn observable_names(&self) -> Vec<String> {
        self.core.model.observables.iter().map(|o| o.name.clone()).collect()
    }

    /// Observable values of species first..n_species (computed in parallel): flat, species-major (species x observables).
    /// Molecules: number of embeddings of each pattern, summed; Species: as BioNetGen, one for each pattern that
    /// matches, or whose quantifier (e.g. ==2 on the number of matches) holds.
    /// which: the observables wanted (indices; default all); the result then has that many columns, in that order.
    #[pyo3(signature = (first, which=None))]
    fn observable_values<'py>(&self, py: Python<'py>, first: usize, which: Option<Vec<usize>>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let core = &self.core;
        let n = core.species.len();
        let which: Vec<usize> = which.unwrap_or_else(|| (0..core.model.observables.len()).collect());
        if which.iter().any(|&o| o >= core.model.observables.len()) {
            return Err(PyValueError::new_err("observable index out of range"));
        }
        let no = which.len();
        let rows: Vec<Vec<f64>> = py.allow_threads(|| {
            (first.min(n)..n).into_par_iter().map(|s| {
                let cx = &core.species[s];
                let bt = cx.by_type(core.model.mol_types.len());
                which.iter().map(|&oi| core.obs_value(oi, cx, &bt) as f64).collect()
            }).collect()
        });
        let mut flat = Vec::with_capacity(rows.len() * no);
        for r in rows {
            flat.extend(r);
        }
        Ok(flat.into_pyarray_bound(py))
    }

    /// Dictionary entries in the order they were filled: (keys, e0, totals).
    fn lazy_entries(&self) -> (Vec<u64>, Vec<i32>, Vec<u32>) {
        let lz = self.lazy.as_ref().unwrap();
        let e0 = lz.order.iter().map(|k| lz.entries[k].0).collect();
        let tot = lz.order.iter().map(|k| lz.entries[k].1).collect();
        (lz.order.clone(), e0, tot)
    }

    /// Reaction j: (sorted reactant ids, sorted product ids).
    fn lazy_reaction(&self, j: usize) -> (Vec<u32>, Vec<u32>) {
        self.lazy.as_ref().unwrap().rx_list[j].clone()
    }

    /// Time the steps of handling new species, repeated `reps` times over the given ids: seconds for canonical keys,
    /// for all pattern counts, and for all one-reactant rules' reactions (with the number of reactions).
    fn time_steps(&mut self, ids: Vec<u32>, reps: usize) -> (f64, f64, f64, usize) {
        use std::time::Instant;
        let t0 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..reps {
            for &i in &ids {
                sink += canon::key(&self.core.model, &self.core.species[i as usize]).0.len();
            }
        }
        let tk = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        for _ in 0..reps {
            for &i in &ids {
                sink += self.core.centre_counts(i).len();
            }
        }
        let tc = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut n = 0;
        for _ in 0..reps {
            for &i in &ids {
                for r in 0..self.core.model.rules.len() {
                    if self.core.model.rules[r].reactants.len() == 1 {
                        n += self.core.rule_reactions(r, &[i]).map(|v| v.len()).unwrap_or(0);
                    }
                }
            }
        }
        let tr = t0.elapsed().as_secs_f64();
        if sink == usize::MAX {
            println!("{}", sink);
        }
        (tk, tc, tr, n)
    }
}

#[pymodule]
fn rbe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add("KEY_SP_SHIFT", lazy::SP_SHIFT)?;          // dictionary key layout: rule << 54 | species << 27 | species
    m.add("KEY_RULE_SHIFT", lazy::RULE_SHIFT)?;
    m.add("FEATURES", 6)?;                            // 1: Add/Delete molecules and species, include/exclude, fixed species; 2: observable columns; 3: local rate laws; 4: rejected applications as null reactions; 5: energy patterns (Arrhenius rate laws); 6: lazy_init(class_inputs=) and lazy_rule_inputs
    Ok(())
}
