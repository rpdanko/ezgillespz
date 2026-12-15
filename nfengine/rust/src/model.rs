//! The model: molecule types, patterns and rules, built from the JSON description the Python reader writes
//! (`rbe_bridge.model_json`). Names and states are interned to small integers.

use serde::Deserialize;
use std::collections::HashMap;

pub const NOSTATE: u16 = u16::MAX;
/// In a pattern: any state, but the component must have one (BioNetGen's ~?).
pub const ANYSTATE: u16 = u16::MAX - 1;
pub const NONE: u32 = u32::MAX;

#[derive(Deserialize)]
pub struct JMolType {
    pub name: String,
    pub comps: Vec<String>,
}

#[derive(Deserialize)]
pub struct JPComp {
    pub name: String,
    pub state: Option<String>,
    pub bond: String, // "0" free, "+" bound to anything, "?" either, "b<j>" listed bond j of the pattern
}

#[derive(Deserialize)]
pub struct JPMol {
    pub mtype: String,
    pub comps: Vec<JPComp>,
}

#[derive(Deserialize)]
pub struct JPattern {
    pub mols: Vec<JPMol>,
    pub bonds: Vec<[[usize; 2]; 2]>,
    #[serde(default)]
    pub rel: Option<(String, u32)>, // observables: BioNetGen's quantifier (relation, quantity) on the number of matches
}

#[derive(Deserialize)]
pub struct JOp {
    pub kind: String,      // "add", "del", "state", "newmol", "delmol", "delsp"
    pub a: [usize; 3],     // (pattern, molecule, component); new molecule k's component c: (k, c, 0) with an = true
    pub b: Option<[usize; 3]>,
    pub state: Option<String>,
    #[serde(default)]
    pub an: bool,
    #[serde(default)]
    pub bn: bool,
}

#[derive(Deserialize)]
pub struct JNewMol {
    pub mtype: String,
    pub states: Vec<Option<String>>, // per component, in molecule-type order
    #[serde(default)]
    pub inherit: Vec<(usize, [usize; 3])>, // (component, reactant site whose state it takes)
}

#[derive(Deserialize)]
pub struct JProductCheck {
    pub rep: [usize; 3], // a molecule of the product: reactant pattern's molecule (p, m, 0) or new molecule (k, 0, 0)
    #[serde(default)]
    pub new: bool,
    #[serde(default)]
    pub include: Vec<JPattern>,
    #[serde(default)]
    pub exclude: Vec<JPattern>,
}

#[derive(Deserialize)]
pub struct JCentre {
    pub k: String, // "c" component, "m" molecule, "s" species
    pub p: usize,
    #[serde(default)]
    pub m: usize,
    #[serde(default)]
    pub c: usize,
}

/// A local rate law's factor on one reactant pattern (BioNetGen's local functions): a program over local values, each
/// an observable evaluated on the matched species (m < 0) or rooted at a molecule of the match (m: the pattern's
/// molecule; BioNetGen's molecule-scoped observable).
#[derive(Deserialize)]
pub struct JFactor {
    pub p: usize,
    pub prog: Vec<(String, f64)>,
    pub locals: Vec<(usize, i64)>,
}

#[derive(Deserialize)]
pub struct JLocal {
    pub factors: Vec<JFactor>,
}

#[derive(Deserialize)]
pub struct JRule {
    pub name: String,
    pub k: Option<String>,
    pub reactants: Vec<JPattern>,
    pub nprod: usize,
    pub ops: Vec<JOp>,
    pub centre: Vec<JCentre>,
    pub centre_group: u32,
    #[serde(default)]
    pub new_mols: Vec<JNewMol>,
    #[serde(default)]
    pub delete_molecules: bool,
    #[serde(default)]
    pub include: Vec<(usize, Vec<JPattern>)>,
    #[serde(default)]
    pub exclude: Vec<(usize, Vec<JPattern>)>,
    #[serde(default)]
    pub product_checks: Vec<JProductCheck>,
    #[serde(default)]
    pub local: Option<JLocal>,
    #[serde(default)]
    pub arrh: Option<JArrh>,
}

/// An Arrhenius rate law (energy BNGL): k = exp(-(ea + phi * dG)) per reaction, dG the change of the energy patterns'
/// free energy from reactants to products; phi is already 1 - phi for a reverse rule.
#[derive(Deserialize)]
pub struct JArrh {
    pub phi: f64,
    pub ea: f64,
}

/// An energy pattern: its pattern, free energy per match, and its automorphisms (BioNetGen counts matches / autos).
#[derive(Deserialize)]
pub struct JEnergy {
    pub pattern: JPattern,
    pub gf: f64,
    pub aut: u32,
}

#[derive(Deserialize)]
pub struct JObs {
    pub name: String,
    pub kind: String, // "Molecules" (count embeddings) or "Species" (1 if any pattern matches)
    pub patterns: Vec<JPattern>,
}

#[derive(Deserialize)]
pub struct JModel {
    pub mol_types: Vec<JMolType>,
    pub rules: Vec<JRule>,
    #[serde(default)]
    pub observables: Vec<JObs>,
    #[serde(default)]
    pub fixed: Vec<String>, // fixed species ($), in BioNetGen's language
    #[serde(default)]
    pub energy: Vec<JEnergy>,
    #[serde(default)]
    pub e_radius: usize,
}

/// An energy pattern (energy BNGL).
pub struct EPattern {
    pub pat: Pattern,
    pub gf: f64,
    pub aut: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Arrh {
    pub phi: f64,
    pub ea: f64,
}

/// An observable: name, whether it counts species (true) or molecules (embeddings), its patterns.
pub struct Observable {
    pub name: String,
    pub species: bool,
    pub patterns: Vec<Pattern>,
}

pub struct MolType {
    pub name: String,
    pub comp_name: Vec<u16>, // component name id per slot, in type order
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BondReq {
    Free,
    Any,
    Bound,
    Listed,
}

#[derive(Clone, Debug)]
pub struct PComp {
    pub name: u16,
    pub state: u16, // NOSTATE: any state
    pub req: BondReq,
    pub partner: u32, // flat index of the partner pattern component for a listed bond, else NONE
}

/// A pattern: molecules with the components they constrain. Components are numbered flat (first[i]..first[i+1] for
/// molecule i). `order` lists molecules so that each, where possible, is bonded (listed bond) to an earlier one;
/// `anchor[k]` is (component of order[k], its partner in an earlier molecule).
pub struct Pattern {
    pub mt: Vec<u16>,
    pub first: Vec<u32>,
    pub comps: Vec<PComp>,
    pub comp_mol: Vec<u32>,
    pub order: Vec<usize>,
    pub anchor: Vec<Option<(u32, u32)>>,
    pub need: Vec<(u16, u16)>, // (molecule type, how many) the pattern needs
    pub rel: Option<(Rel, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rel {
    Eq,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Rel {
    pub fn holds(&self, n: u32, q: u32) -> bool {
        match self {
            Rel::Eq => n == q,
            Rel::Lt => n < q,
            Rel::Le => n <= q,
            Rel::Gt => n > q,
            Rel::Ge => n >= q,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub p: usize, // reactant pattern
    pub f: u32,   // flat component index in that pattern
}

/// A site an operation acts on: a component of a reactant pattern, or component c of new molecule k.
#[derive(Clone, Copy, Debug)]
pub enum SiteRef {
    R(Site),
    N(usize, u32),
}

#[derive(Clone, Debug)]
pub enum Op {
    Add(SiteRef, SiteRef),
    Del(Site, Site),
    State(Site, u16),
    DelMol(usize, usize), // reactant pattern, molecule of the pattern
    DelSp(usize),         // the whole species matched by this reactant pattern
}

/// An element of the reaction centre (BioNetGen's RxnRule::find_reaction_center).
#[derive(Clone, Copy, Debug)]
pub enum Centre {
    Comp(Site),
    Mol(usize, usize),
    Sp(usize),
}

impl Centre {
    pub fn pattern(&self) -> usize {
        match self {
            Centre::Comp(s) => s.p,
            Centre::Mol(p, _) => *p,
            Centre::Sp(p) => *p,
        }
    }
}

/// A molecule a rule creates: its type and every component's state (NOSTATE where the component has none).
#[derive(Clone, Debug)]
pub struct NewMol {
    pub mt: u16,
    pub states: Vec<u16>,
    pub inherit: Vec<(u32, Site)>, // components whose state is copied from a reactant component (BioNetGen's InheritList)
}

/// include_products / exclude_products on one product pattern, found through one of its molecules.
pub struct ProductCheck {
    pub rep: MolRef,
    pub include: Vec<Pattern>,
    pub exclude: Vec<Pattern>,
}

#[derive(Clone, Copy, Debug)]
pub enum MolRef {
    R(usize, usize), // reactant pattern, its molecule
    N(usize),        // new molecule
}

/// One instruction of a local factor's program (a stack machine over f64).
#[derive(Clone, Debug)]
pub enum Ins {
    Const(f64),
    Var(usize),
    Neg,
    Not,
    Bin(u8), // + - * / ^ < > <= >= == != & |  (codes 0..12)
    If,
    Min(usize),
    Max(usize),
    Call(u8), // exp ln log10 log2 sqrt abs floor ceil rint sign sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh
}

#[derive(Clone, Debug)]
pub struct Factor {
    pub p: usize,
    pub prog: Vec<Ins>,
    pub locals: Vec<(usize, Option<usize>)>, // (observable, molecule of the pattern it is rooted at; None: the species)
}

impl Factor {
    pub fn eval(&self, vals: &[f64]) -> f64 {
        let mut st: Vec<f64> = Vec::with_capacity(16);
        for ins in &self.prog {
            match ins {
                Ins::Const(v) => st.push(*v),
                Ins::Var(k) => st.push(vals[*k]),
                Ins::Neg => { let a = st.pop().unwrap(); st.push(-a) }
                Ins::Not => { let a = st.pop().unwrap(); st.push(if a == 0.0 { 1.0 } else { 0.0 }) }
                Ins::Bin(op) => {
                    let b = st.pop().unwrap();
                    let a = st.pop().unwrap();
                    let t = |c: bool| if c { 1.0 } else { 0.0 };
                    st.push(match op {
                        0 => a + b, 1 => a - b, 2 => a * b, 3 => a / b, 4 => a.powf(b),
                        5 => t(a < b), 6 => t(a > b), 7 => t(a <= b), 8 => t(a >= b), 9 => t(a == b), 10 => t(a != b),
                        11 => t(a != 0.0 && b != 0.0), _ => t(a != 0.0 || b != 0.0),
                    })
                }
                Ins::If => {
                    let b = st.pop().unwrap();
                    let a = st.pop().unwrap();
                    let c = st.pop().unwrap();
                    st.push(if c != 0.0 { a } else { b })
                }
                Ins::Min(n) | Ins::Max(n) => {
                    let k = st.len() - n;
                    let mut v = st[k];
                    for &x in &st[k + 1..] {
                        v = if matches!(ins, Ins::Min(_)) { if x < v { x } else { v } } else if x > v { x } else { v };
                    }
                    st.truncate(k);
                    st.push(v)
                }
                Ins::Call(f) => {
                    let a = st.pop().unwrap();
                    st.push(match f {
                        0 => a.exp(), 1 => a.ln(), 2 => a.log10(), 3 => a.log2(), 4 => a.sqrt(), 5 => a.abs(), 6 => a.floor(),
                        7 => a.ceil(), 8 => (a + 0.5).floor(), 9 => if a > 0.0 { 1.0 } else if a < 0.0 { -1.0 } else { 0.0 },
                        10 => a.sin(), 11 => a.cos(), 12 => a.tan(), 13 => a.asin(), 14 => a.acos(), 15 => a.atan(),
                        16 => a.sinh(), 17 => a.cosh(), 18 => a.tanh(), 19 => a.asinh(), 20 => a.acosh(), _ => a.atanh(),
                    })
                }
            }
        }
        st.pop().unwrap_or(f64::NAN)
    }
}

pub struct Rule {
    pub name: String,
    pub k: String,
    pub reactants: Vec<Pattern>,
    pub nprod: usize,
    pub ops: Vec<Op>,
    pub centre: Vec<Centre>,
    pub centre_group: u32,
    pub new_mols: Vec<NewMol>,
    pub delete_molecules: bool,
    pub include: Vec<Vec<Pattern>>, // per reactant pattern: the species must contain one of these (none: no condition)
    pub exclude: Vec<Vec<Pattern>>, // per reactant pattern: the species must contain none of these
    pub product_checks: Vec<ProductCheck>,
    pub local: Vec<Factor>, // a local rate law: its factors (none: the rule's rate does not depend on the match)
    pub arrh: Option<Arrh>, // an Arrhenius rate law (energy patterns)
    pub deletes: [bool; 2], // per reactant pattern: does the rule delete molecules or the species matched by it
}

pub struct Model {
    pub mol_types: Vec<MolType>,
    pub type_id: HashMap<String, u16>,
    pub names: Vec<String>,
    pub name_id: HashMap<String, u16>,
    pub states: Vec<String>,
    pub state_id: HashMap<String, u16>,
    pub rules: Vec<Rule>,
    pub observables: Vec<Observable>,
    pub fixed: Vec<String>,
    pub energy: Vec<EPattern>,
    pub e_radius: usize, // molecules within this many bonds of a match decide its energy class (pattern diameter + 1)
}

impl Model {
    pub fn name(&mut self, s: &str) -> u16 {
        if let Some(&i) = self.name_id.get(s) {
            return i;
        }
        let i = self.names.len() as u16;
        self.names.push(s.to_string());
        self.name_id.insert(s.to_string(), i);
        i
    }

    pub fn state(&mut self, s: &str) -> u16 {
        if let Some(&i) = self.state_id.get(s) {
            return i;
        }
        let i = self.states.len() as u16;
        self.states.push(s.to_string());
        self.state_id.insert(s.to_string(), i);
        i
    }

    pub fn from_json(text: &str) -> Result<Model, String> {
        let j: JModel = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let mut m = Model {
            mol_types: vec![],
            type_id: HashMap::new(),
            names: vec![],
            name_id: HashMap::new(),
            states: vec![],
            state_id: HashMap::new(),
            rules: vec![],
            observables: vec![],
            fixed: j.fixed.clone(),
            energy: vec![],
            e_radius: j.e_radius,
        };
        for mt in &j.mol_types {
            let cn: Vec<u16> = mt.comps.iter().map(|c| m.name(c)).collect();
            m.type_id.insert(mt.name.clone(), m.mol_types.len() as u16);
            m.mol_types.push(MolType { name: mt.name.clone(), comp_name: cn });
        }
        for r in &j.rules {
            let reactants: Vec<Pattern> = r.reactants.iter().map(|p| m.pattern(p)).collect::<Result<_, _>>()?;
            let mut new_mols = vec![];
            for nm in &r.new_mols {
                let t = *m.type_id.get(&nm.mtype).ok_or(format!("unknown molecule type {} (rule {})", nm.mtype, r.name))?;
                if nm.states.len() != m.mol_types[t as usize].comp_name.len() {
                    return Err(format!("new molecule {} in rule {}: {} component states for {} components", nm.mtype, r.name, nm.states.len(), m.mol_types[t as usize].comp_name.len()));
                }
                let states = nm.states.iter().map(|s| match s { Some(x) => m.state(x), None => NOSTATE }).collect();
                let mut inherit = vec![];
                for (ci, s) in &nm.inherit {
                    if s[0] >= reactants.len() || s[1] + 1 >= reactants[s[0]].first.len() || *ci >= nm.states.len() {
                        return Err(format!("state inheritance out of range (rule {})", r.name));
                    }
                    inherit.push((*ci as u32, Site { p: s[0], f: reactants[s[0]].first[s[1]] + s[2] as u32 }));
                }
                new_mols.push(NewMol { mt: t, states, inherit });
            }
            let np = reactants.len();
            let site = |s: &[usize; 3], reac: &Vec<Pattern>| -> Result<Site, String> {
                if s[0] >= reac.len() || s[1] + 1 >= reac[s[0]].first.len() {
                    return Err(format!("site {:?} outside the reactant patterns (rule {})", s, r.name));
                }
                Ok(Site { p: s[0], f: reac[s[0]].first[s[1]] + s[2] as u32 })
            };
            let siteref = |s: &[usize; 3], new: bool, reac: &Vec<Pattern>| -> Result<SiteRef, String> {
                if new {
                    if s[0] >= new_mols.len() || s[1] >= new_mols[s[0]].states.len() {
                        return Err(format!("new-molecule site {:?} out of range (rule {})", s, r.name));
                    }
                    Ok(SiteRef::N(s[0], s[1] as u32))
                } else {
                    Ok(SiteRef::R(site(s, reac)?))
                }
            };
            let mut ops = vec![];
            for o in &r.ops {
                match o.kind.as_str() {
                    "add" => ops.push(Op::Add(siteref(&o.a, o.an, &reactants)?, siteref(o.b.as_ref().ok_or("add: no second site")?, o.bn, &reactants)?)),
                    "del" => ops.push(Op::Del(site(&o.a, &reactants)?, site(o.b.as_ref().ok_or("del: no second site")?, &reactants)?)),
                    "state" => {
                        if o.an {
                            return Err(format!("StateChange on a new molecule (rule {})", r.name));
                        }
                        let s = m.state(o.state.as_ref().ok_or("state: no state")?);
                        ops.push(Op::State(site(&o.a, &reactants)?, s))
                    }
                    "newmol" => {}
                    "delmol" => {
                        if o.a[0] >= np || o.a[1] >= reactants[o.a[0]].mt.len() {
                            return Err(format!("delmol {:?} out of range (rule {})", o.a, r.name));
                        }
                        ops.push(Op::DelMol(o.a[0], o.a[1]))
                    }
                    "delsp" => {
                        if o.a[0] >= np {
                            return Err(format!("delsp {:?} out of range (rule {})", o.a, r.name));
                        }
                        ops.push(Op::DelSp(o.a[0]))
                    }
                    k => return Err(format!("operation {} not supported (rule {})", k, r.name)),
                }
            }
            let mut centre = vec![];
            for c in &r.centre {
                centre.push(match c.k.as_str() {
                    "c" => Centre::Comp(site(&[c.p, c.m, c.c], &reactants)?),
                    "m" => Centre::Mol(c.p, c.m),
                    "s" => Centre::Sp(c.p),
                    k => return Err(format!("centre element {} not understood (rule {})", k, r.name)),
                });
            }
            let mut include: Vec<Vec<Pattern>> = (0..np).map(|_| vec![]).collect();
            let mut exclude: Vec<Vec<Pattern>> = (0..np).map(|_| vec![]).collect();
            for (pi, ps) in &r.include {
                for p in ps {
                    let q = m.pattern(p)?;
                    include[*pi].push(q);
                }
            }
            for (pi, ps) in &r.exclude {
                for p in ps {
                    let q = m.pattern(p)?;
                    exclude[*pi].push(q);
                }
            }
            let mut product_checks = vec![];
            for pc in &r.product_checks {
                let rep = if pc.new {
                    if pc.rep[0] >= new_mols.len() {
                        return Err(format!("product check: new molecule out of range (rule {})", r.name));
                    }
                    MolRef::N(pc.rep[0])
                } else {
                    if pc.rep[0] >= np || pc.rep[1] >= reactants[pc.rep[0]].mt.len() {
                        return Err(format!("product check: molecule out of range (rule {})", r.name));
                    }
                    MolRef::R(pc.rep[0], pc.rep[1])
                };
                let include = pc.include.iter().map(|p| m.pattern(p)).collect::<Result<_, _>>()?;
                let exclude = pc.exclude.iter().map(|p| m.pattern(p)).collect::<Result<_, _>>()?;
                product_checks.push(ProductCheck { rep, include, exclude });
            }
            let mut local = vec![];
            if let Some(l) = &r.local {
                for f in &l.factors {
                    if f.p >= np {
                        return Err(format!("local factor on pattern {} (rule {})", f.p, r.name));
                    }
                    let mut prog = vec![];
                    for (op, v) in &f.prog {
                        prog.push(match op.as_str() {
                            "c" => Ins::Const(*v),
                            "v" => Ins::Var(*v as usize),
                            "neg" => Ins::Neg,
                            "not" => Ins::Not,
                            "bin" => Ins::Bin(*v as u8),
                            "if" => Ins::If,
                            "min" => Ins::Min(*v as usize),
                            "max" => Ins::Max(*v as usize),
                            "call" => Ins::Call(*v as u8),
                            x => return Err(format!("local program: {} (rule {})", x, r.name)),
                        });
                    }
                    let mut locals = vec![];
                    for &(oi, mi) in &f.locals {
                        if oi >= j.observables.len() || (mi >= 0 && mi as usize >= reactants[f.p].mt.len()) {
                            return Err(format!("local value out of range (rule {})", r.name));
                        }
                        locals.push((oi, if mi < 0 { None } else { Some(mi as usize) }));
                    }
                    local.push(Factor { p: f.p, prog, locals });
                }
            }
            let mut deletes = [false; 2];
            for o in &ops {
                match o {
                    Op::DelMol(p, _) | Op::DelSp(p) if *p < 2 => deletes[*p] = true,
                    _ => {}
                }
            }
            if r.arrh.is_some() && !local.is_empty() {
                return Err(format!("rule {}: an Arrhenius rate law with local factors", r.name));
            }
            if r.arrh.is_some() && np == 2 && !product_checks.is_empty() {
                // a kernel rule's rate comes from the classes of the two matches; include/exclude_products depend on
                // the whole product, which the classes do not fix
                return Err(format!("rule {}: an Arrhenius rate law on two reactants with include/exclude_products", r.name));
            }
            m.rules.push(Rule {
                arrh: r.arrh.as_ref().map(|a| Arrh { phi: a.phi, ea: a.ea }),
                deletes,
                name: r.name.clone(),
                k: r.k.clone().unwrap_or_default(),
                reactants,
                nprod: r.nprod,
                ops,
                centre,
                centre_group: r.centre_group.max(1),
                new_mols,
                delete_molecules: r.delete_molecules,
                include,
                exclude,
                product_checks,
                local,
            });
        }
        for o in &j.observables {
            let patterns: Vec<Pattern> = o.patterns.iter().map(|p| m.pattern(p)).collect::<Result<_, _>>()?;
            let species = match o.kind.as_str() {
                "Molecules" => false,
                "Species" => true,
                k => return Err(format!("observable {} has type {}; Molecules and Species are handled", o.name, k)),
            };
            m.observables.push(Observable { name: o.name.clone(), species, patterns });
        }
        for e in &j.energy {
            let pat = m.pattern(&e.pattern)?;
            if e.aut == 0 {
                return Err("energy pattern with no automorphisms".into());
            }
            m.energy.push(EPattern { pat, gf: e.gf, aut: e.aut });
        }
        Ok(m)
    }

    pub fn pattern(&mut self, p: &JPattern) -> Result<Pattern, String> {
        let mut mt = vec![];
        let mut first = vec![0u32];
        let mut comps = vec![];
        let mut comp_mol = vec![];
        for (i, pm) in p.mols.iter().enumerate() {
            let t = *self.type_id.get(&pm.mtype).ok_or(format!("unknown molecule type {}", pm.mtype))?;
            mt.push(t);
            for c in &pm.comps {
                let name = self.name(&c.name);
                if !self.mol_types[t as usize].comp_name.contains(&name) {
                    return Err(format!("molecule type {} has no component {}", pm.mtype, c.name));
                }
                let state = match &c.state {
                    Some(s) if s == "?" => ANYSTATE,
                    Some(s) => self.state(s),
                    None => NOSTATE,
                };
                let req = match c.bond.as_str() {
                    "0" => BondReq::Free,
                    "+" => BondReq::Bound,
                    "?" => BondReq::Any,
                    s if s.starts_with('b') => BondReq::Listed,
                    s => return Err(format!("bond requirement {} not understood", s)),
                };
                comps.push(PComp { name, state, req, partner: NONE });
                comp_mol.push(i as u32);
            }
            first.push(comps.len() as u32);
        }
        for b in &p.bonds {
            let a = first[b[0][0]] + b[0][1] as u32;
            let c = first[b[1][0]] + b[1][1] as u32;
            comps[a as usize].partner = c;
            comps[c as usize].partner = a;
        }
        // matching order: each molecule after the first bonded (listed bond) to an earlier one where possible
        let n = mt.len();
        let mut order: Vec<usize> = vec![];
        let mut anchor = vec![];
        let mut placed = vec![false; n];
        while order.len() < n {
            let mut pick = None;
            'outer: for i in 0..n {
                if placed[i] {
                    continue;
                }
                for f in first[i]..first[i + 1] {
                    let q = comps[f as usize].partner;
                    if q != NONE && placed[comp_mol[q as usize] as usize] {
                        pick = Some((i, Some((f, q))));
                        break 'outer;
                    }
                }
            }
            let (i, a) = pick.unwrap_or_else(|| ((0..n).find(|&i| !placed[i]).unwrap(), None));
            placed[i] = true;
            order.push(i);
            anchor.push(a);
        }
        let mut need: HashMap<u16, u16> = HashMap::new();
        for &t in &mt {
            *need.entry(t).or_insert(0) += 1;
        }
        let mut need: Vec<(u16, u16)> = need.into_iter().collect();
        need.sort();
        let rel = match &p.rel {
            None => None,
            Some((r, q)) => Some((
                match r.as_str() {
                    "==" | "=" => Rel::Eq,
                    "<" => Rel::Lt,
                    "<=" => Rel::Le,
                    ">" => Rel::Gt,
                    ">=" => Rel::Ge,
                    x => return Err(format!("relation {} not understood", x)),
                },
                *q,
            )),
        };
        Ok(Pattern { mt, first, comps, comp_mol, order, anchor, need, rel })
    }
}
