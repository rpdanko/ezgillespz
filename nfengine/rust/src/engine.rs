//! Pattern matching, rule application and BioNetGen's reaction multiplicities.

use crate::cx::Cx;
use crate::model::{BondReq, Centre, Model, MolRef, Op, Pattern, Rule, SiteRef, ANYSTATE, NONE, NOSTATE};
use std::collections::{HashMap, HashSet};

/// An embedding of a pattern: molecule of the complex per pattern molecule, component of the complex per pattern
/// component (flat indices).
#[derive(Clone, Debug)]
pub struct Emb {
    pub mols: Vec<u32>,
    pub comps: Vec<u32>,
}

/// Does the complex hold enough molecules of each type the pattern needs?
pub fn may_match(p: &Pattern, by_type: &[Vec<u32>]) -> bool {
    p.need.iter().all(|&(t, k)| by_type[t as usize].len() >= k as usize)
}

struct Matcher<'a> {
    model: &'a Model,
    p: &'a Pattern,
    cx: &'a Cx,
    cm: &'a [u32],
    by_type: &'a [Vec<u32>],
    mols: Vec<u32>,
    comps: Vec<u32>,
    used_mol: Vec<bool>,
    used_comp: Vec<bool>,
    out: Vec<Emb>,
}

impl<'a> Matcher<'a> {
    fn rec_mol(&mut self, k: usize) {
        if k == self.p.order.len() {
            self.out.push(Emb { mols: self.mols.clone(), comps: self.comps.clone() });
            return;
        }
        let i = self.p.order[k];
        let t = self.p.mt[i];
        if let Some((_fa, fb)) = self.p.anchor[k] {
            let sb = self.comps[fb as usize];
            let s = self.cx.partner[sb as usize];
            if s == NONE {
                return;
            }
            let m = self.cm[s as usize];
            if self.cx.mt[m as usize] == t && !self.used_mol[m as usize] {
                self.try_mol(k, i, m);
            }
        } else {
            let cands = &self.by_type[t as usize];
            for idx in 0..cands.len() {
                let m = cands[idx];
                if !self.used_mol[m as usize] {
                    self.try_mol(k, i, m);
                }
            }
        }
    }

    fn try_mol(&mut self, k: usize, i: usize, m: u32) {
        self.mols[i] = m;
        self.used_mol[m as usize] = true;
        self.rec_comp(k, i, m, self.p.first[i]);
        self.used_mol[m as usize] = false;
        self.mols[i] = NONE;
    }

    fn rec_comp(&mut self, k: usize, i: usize, m: u32, f: u32) {
        if f == self.p.first[i + 1] {
            self.rec_mol(k + 1);
            return;
        }
        let pc = &self.p.comps[f as usize];
        let (name, state, req, pq) = (pc.name, pc.state, pc.req, pc.partner);
        let t = self.cx.mt[m as usize] as usize;
        let lo = self.cx.first[m as usize];
        let hi = self.cx.first[m as usize + 1];
        for c in lo..hi {
            if self.used_comp[c as usize] || self.model.mol_types[t].comp_name[(c - lo) as usize] != name {
                continue;
            }
            if state != NOSTATE && self.cx.state[c as usize] != state && !(state == ANYSTATE && self.cx.state[c as usize] != NOSTATE) {
                continue;
            }
            let sp = self.cx.partner[c as usize];
            let ok = match req {
                BondReq::Free => sp == NONE,
                BondReq::Any => true,
                BondReq::Bound => sp != NONE,
                BondReq::Listed => sp != NONE && (self.comps[pq as usize] == NONE || self.comps[pq as usize] == sp),
            };
            if !ok {
                continue;
            }
            self.comps[f as usize] = c;
            self.used_comp[c as usize] = true;
            self.rec_comp(k, i, m, f + 1);
            self.used_comp[c as usize] = false;
            self.comps[f as usize] = NONE;
        }
    }
}

/// Every embedding of pattern p into complex cx.
pub fn embeddings(model: &Model, p: &Pattern, cx: &Cx, by_type: &[Vec<u32>]) -> Vec<Emb> {
    if !may_match(p, by_type) {
        return vec![];
    }
    let mut sc = Scratch::new(cx);
    embeddings_with(model, p, cx, by_type, &mut sc)
}

/// What matching patterns into one complex needs besides the complex: the molecule of each component, and the
/// used-molecule and used-component marks (all false between calls). Made once per complex, it serves every pattern
/// matched into it.
pub struct Scratch {
    pub cm: Vec<u32>,
    used_mol: Vec<bool>,
    used_comp: Vec<bool>,
}

impl Scratch {
    pub fn new(cx: &Cx) -> Scratch {
        Scratch { cm: cx.comp_mol(), used_mol: vec![false; cx.nm()], used_comp: vec![false; cx.state.len()] }
    }
}

/// Every embedding of pattern p into complex cx, with the complex's scratch (from Scratch::new(cx)).
pub fn embeddings_with(model: &Model, p: &Pattern, cx: &Cx, by_type: &[Vec<u32>], sc: &mut Scratch) -> Vec<Emb> {
    if !may_match(p, by_type) {
        return vec![];
    }
    let mut mt = Matcher {
        model,
        p,
        cx,
        cm: &sc.cm,
        by_type,
        mols: vec![NONE; p.mt.len()],
        comps: vec![NONE; p.comps.len()],
        used_mol: std::mem::take(&mut sc.used_mol),
        used_comp: std::mem::take(&mut sc.used_comp),
        out: vec![],
    };
    mt.rec_mol(0);
    let out = std::mem::take(&mut mt.out);
    let (um, uc) = (std::mem::take(&mut mt.used_mol), std::mem::take(&mut mt.used_comp));
    drop(mt);
    sc.used_mol = um;
    sc.used_comp = uc;
    out
}

/// include_reactants / exclude_reactants: may complex cx (molecules by type: by_type) stand for reactant pattern pi?
pub fn allowed(model: &Model, rule: &Rule, pi: usize, cx: &Cx, by_type: &[Vec<u32>]) -> bool {
    let inc = &rule.include[pi];
    if !inc.is_empty() && !inc.iter().any(|p| !embeddings(model, p, cx, by_type).is_empty()) {
        return false;
    }
    !rule.exclude[pi].iter().any(|p| !embeddings(model, p, cx, by_type).is_empty())
}

/// Embeddings of reactant pattern pi of a rule into cx, none if the rule's include/exclude conditions bar the species.
pub fn reactant_embeddings(model: &Model, rule: &Rule, pi: usize, cx: &Cx, by_type: &[Vec<u32>]) -> Vec<Emb> {
    if !may_match(&rule.reactants[pi], by_type) || !allowed(model, rule, pi, cx, by_type) {
        return vec![];
    }
    embeddings(model, &rule.reactants[pi], cx, by_type)
}

/// A centre element's image under an embedding of its pattern: component, molecule (tagged) or the species (tagged).
#[inline]
fn centre_image(c: &Centre, e: &Emb, comp_off: u32, mol_off: u32) -> u32 {
    match c {
        Centre::Comp(s) => comp_off + e.comps[s.f as usize],
        Centre::Mol(_, i) => 0x8000_0000 | (mol_off + e.mols[*i]),
        Centre::Sp(p) => 0xC000_0000 | (*p as u32),
    }
}

/// Distinct places pattern pi of the rule can put its part of the reaction centre, by class (a local rate law's factor
/// value on the match, as f64 bits): each place takes the class of the first embedding that puts the centre there
/// (BioNetGen keeps the first of the matches with the same centre). In order of first appearance.
pub fn centre_count_by<C: FnMut(&Emb) -> u64>(rule: &Rule, pi: usize, embs: &[Emb], class: C) -> Vec<(u64, u32)> {
    centre_count_rep(rule, pi, embs, class).into_iter().map(|(k, c, _)| (k, c)).collect()
}

/// centre_count_by with, per class, the index in embs of the first embedding of that class (its representative).
pub fn centre_count_rep<C: FnMut(&Emb) -> u64>(rule: &Rule, pi: usize, embs: &[Emb], mut class: C) -> Vec<(u64, u32, usize)> {
    let els: Vec<&Centre> = rule.centre.iter().filter(|c| c.pattern() == pi).collect();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let mut out: Vec<(u64, u32, usize)> = vec![];
    for (i, e) in embs.iter().enumerate() {
        let img: Vec<u32> = els.iter().map(|c| centre_image(c, e, 0, 0)).collect();
        if seen.insert(img) {
            let k = class(e);
            match out.iter_mut().find(|x| x.0 == k) {
                Some(x) => x.1 += 1,
                None => out.push((k, 1, i)),
            }
        }
    }
    out
}

/// The places pattern pi of the rule can put its part of the reaction centre: the index of the first embedding at
/// each (BioNetGen keeps the first of the matches with the same centre), in order. The same places, in the same order,
/// as centre_count_rep and as reactions (which keeps the first combination per centre image; the images of the
/// patterns are independent, so that is the first embedding per place of each pattern).
pub fn centre_places(rule: &Rule, pi: usize, embs: &[Emb]) -> Vec<usize> {
    let els: Vec<&Centre> = rule.centre.iter().filter(|c| c.pattern() == pi).collect();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let mut out = vec![];
    for (i, e) in embs.iter().enumerate() {
        let img: Vec<u32> = els.iter().map(|c| centre_image(c, e, 0, 0)).collect();
        if seen.insert(img) {
            out.push(i);
        }
    }
    out
}

/// Distinct places pattern pi of the rule can put its part of the reaction centre (the count the rule-level kernel's
/// pattern sums use).
pub fn centre_count(rule: &Rule, pi: usize, embs: &[Emb]) -> usize {
    let els: Vec<&Centre> = rule.centre.iter().filter(|c| c.pattern() == pi).collect();
    if els.is_empty() {
        return if embs.is_empty() { 0 } else { 1 };
    }
    let mut v: Vec<Vec<u32>> = embs.iter().map(|e| els.iter().map(|c| centre_image(c, e, 0, 0)).collect()).collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

/// Apply a rule to complexes (one per reactant pattern) through the given embeddings. Returns the product complexes,
/// or None if their number differs from the rule's product patterns (with DeleteMolecules, more are allowed: the
/// pieces left by deleting molecules, as BioNetGen's RxnRule::build_reaction allows). New molecules are added after
/// the reactants' molecules, operations applied in order, then deleted molecules (and species) removed with their
/// bonds.
pub fn apply(model: &Model, rule: &Rule, cxs: &[&Cx], embs: &[&Emb]) -> Result<Option<Vec<Cx>>, String> {
    let (mut all, offs) = Cx::concat(cxs);
    let mut moffs = vec![0u32];
    for cx in cxs {
        let last = *moffs.last().unwrap();
        moffs.push(last + cx.nm() as u32);
    }
    let site = |s: &crate::model::Site| offs[s.p] + embs[s.p].comps[s.f as usize];
    let mut new_first = vec![];
    let new_mol0 = all.nm() as u32;
    for nm in &rule.new_mols {
        let f0 = all.state.len() as u32;
        new_first.push(f0);
        all.mt.push(nm.mt);
        all.state.extend_from_slice(&nm.states);
        all.partner.extend(std::iter::repeat(NONE).take(nm.states.len()));
        all.first.push(all.state.len() as u32);
        for (ci, s) in &nm.inherit {
            let v = all.state[site(s) as usize];
            all.state[(f0 + ci) as usize] = v;
        }
    }
    let siteref = |s: &SiteRef| match s {
        SiteRef::R(x) => offs[x.p] + embs[x.p].comps[x.f as usize],
        SiteRef::N(k, c) => new_first[*k] + c,
    };
    // molecules the rule deletes (marked first: a new bond may go to a site whose old partner is being deleted, as
    // BioNetGen writes a molecule replaced by a new one: Add, AddBond to the old one's partner, Delete)
    let mut dead: Vec<bool> = vec![];
    for op in &rule.ops {
        match op {
            Op::DelMol(p, i) => {
                if dead.is_empty() {
                    dead = vec![false; all.nm()];
                }
                dead[(moffs[*p] + embs[*p].mols[*i]) as usize] = true;
            }
            Op::DelSp(p) => {
                if dead.is_empty() {
                    dead = vec![false; all.nm()];
                }
                for m in moffs[*p]..moffs[*p + 1] {
                    dead[m as usize] = true;
                }
            }
            _ => {}
        }
    }
    let cm = if dead.is_empty() { vec![] } else { all.comp_mol() };
    for op in &rule.ops {
        match op {
            Op::Add(a, b) => {
                let (x, y) = (siteref(a), siteref(b));
                for &z in &[x, y] {
                    let q = all.partner[z as usize];
                    if q != NONE && !dead.is_empty() && dead[cm[q as usize] as usize] {
                        all.partner[z as usize] = NONE;
                        all.partner[q as usize] = NONE;
                    }
                }
                if all.partner[x as usize] != NONE || all.partner[y as usize] != NONE {
                    return Err(format!("AddBond on a bound site in rule {}", rule.name));
                }
                all.partner[x as usize] = y;
                all.partner[y as usize] = x;
            }
            Op::Del(a, b) => {
                let (x, y) = (site(a), site(b));
                if all.partner[x as usize] != y {
                    return Err(format!("DeleteBond on a missing bond in rule {}", rule.name));
                }
                all.partner[x as usize] = NONE;
                all.partner[y as usize] = NONE;
            }
            Op::State(a, s) => {
                let x = site(a);
                all.state[x as usize] = *s;
            }
            Op::DelMol(..) | Op::DelSp(..) => {}
        }
    }
    // where each molecule ends up (for include/exclude_products)
    let checks = !rule.product_checks.is_empty();
    let mut alive: Vec<u32> = if checks { (0..all.nm() as u32).collect() } else { vec![] };
    if !dead.is_empty() {
        if checks {
            let mut k = 0u32;
            for m in 0..all.nm() {
                if dead[m] {
                    alive[m] = NONE;
                } else {
                    alive[m] = k;
                    k += 1;
                }
            }
        }
        all = all.without(&dead);
    }
    let (prods, group) = if all.nm() == 0 { (vec![], vec![]) } else { all.split_groups() };
    if prods.len() != rule.nprod && !(rule.delete_molecules && prods.len() > rule.nprod) {
        return Ok(None);
    }
    for pc in &rule.product_checks {
        let m = match pc.rep {
            MolRef::R(p, i) => moffs[p] + embs[p].mols[i],
            MolRef::N(k) => new_mol0 + k as u32,
        };
        let m2 = alive[m as usize];
        if m2 == NONE {
            continue;
        }
        let cx = &prods[group[m2 as usize] as usize];
        let bt = cx.by_type(model.mol_types.len());
        if !pc.include.is_empty() && !pc.include.iter().any(|p| !embeddings(model, p, cx, &bt).is_empty()) {
            return Ok(None);
        }
        if pc.exclude.iter().any(|p| !embeddings(model, p, cx, &bt).is_empty()) {
            return Ok(None);
        }
    }
    Ok(Some(prods))
}

/// Reactions of a rule on the given complexes, with BioNetGen's multiplicity: embeddings that put the reaction
/// centre in the same place count once; the count is divided by the number of ways the rule's symmetries permute
/// its reaction centre. Returns (product complexes, multiplicity) per distinct product set, the products keyed by
/// the caller-supplied function.
pub fn reactions<F: FnMut(&Cx) -> u32>(model: &Model, rule: &Rule, cxs: &[&Cx], embs: &[&Vec<Emb>], mut intern: F, accept: &mut dyn FnMut(&[&Emb]) -> bool) -> Result<Vec<(Vec<u32>, f64)>, String> {
    let r = rule.reactants.len();
    if embs.iter().any(|e| e.is_empty()) {
        return Ok(vec![]);
    }
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    let mut out: HashMap<Vec<u32>, f64> = HashMap::new();
    let mut idx = vec![0usize; r];
    // offsets for centre images: a component of reactant p is offs[p] + its index, a molecule moffs[p] + its index
    let mut offs = vec![0u32];
    let mut moffs = vec![0u32];
    for cx in cxs {
        let last = *offs.last().unwrap();
        offs.push(last + cx.state.len() as u32);
        let lm = *moffs.last().unwrap();
        moffs.push(lm + cx.nm() as u32);
    }
    loop {
        let chosen: Vec<&Emb> = (0..r).map(|p| &embs[p][idx[p]]).collect();
        let img: Vec<u32> = rule.centre.iter().map(|c| { let p = c.pattern(); centre_image(c, chosen[p], offs[p], moffs[p]) }).collect();
        if seen.insert(img) && accept(&chosen) {
            if let Some(prods) = apply(model, rule, cxs, &chosen)? {
                let mut ids: Vec<u32> = prods.iter().map(|p| intern(p)).collect();
                ids.sort_unstable();
                *out.entry(ids).or_insert(0.0) += 1.0;
            }
        }
        // next combination
        let mut p = 0;
        loop {
            if p == r {
                let g = rule.centre_group as f64;
                return Ok(out.into_iter().map(|(k, v)| (k, v / g)).collect());
            }
            idx[p] += 1;
            if idx[p] < embs[p].len() {
                break;
            }
            idx[p] = 0;
            p += 1;
        }
    }
}
