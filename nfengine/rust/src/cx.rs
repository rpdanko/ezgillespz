//! Complexes: molecules with their components in molecule-type order; each component has a state and at most one
//! bond. Components are numbered flat over the complex (first[m]..first[m+1] for molecule m).

use crate::model::{Model, NONE, NOSTATE};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Cx {
    pub mt: Vec<u16>,
    pub first: Vec<u32>,
    pub state: Vec<u16>,
    pub partner: Vec<u32>,
}

impl Cx {
    pub fn nm(&self) -> usize {
        self.mt.len()
    }

    pub fn comp_mol(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.state.len()];
        for m in 0..self.nm() {
            for c in self.first[m]..self.first[m + 1] {
                out[c as usize] = m as u32;
            }
        }
        out
    }

    /// Molecules of each type present: by_type[t] = molecules of type t.
    pub fn by_type(&self, ntypes: usize) -> Vec<Vec<u32>> {
        let mut out = vec![vec![]; ntypes];
        for (m, &t) in self.mt.iter().enumerate() {
            out[t as usize].push(m as u32);
        }
        out
    }

    /// Several complexes side by side as one set of molecules; returns it and the component offset of each.
    pub fn concat(parts: &[&Cx]) -> (Cx, Vec<u32>) {
        let mut out = Cx { mt: vec![], first: vec![0], state: vec![], partner: vec![] };
        let mut offs = vec![];
        for p in parts {
            let co = out.state.len() as u32;
            offs.push(co);
            out.mt.extend_from_slice(&p.mt);
            for m in 0..p.nm() {
                out.first.push(p.first[m + 1] + co);
            }
            out.state.extend_from_slice(&p.state);
            out.partner.extend(p.partner.iter().map(|&q| if q == NONE { NONE } else { q + co }));
        }
        (out, offs)
    }

    /// The complex without the molecules marked dead: their bonds to the rest are removed, the rest keep their order.
    pub fn without(&self, dead: &[bool]) -> Cx {
        let mut newc = vec![NONE; self.state.len()];
        let mut out = Cx { mt: vec![], first: vec![0], state: vec![], partner: vec![] };
        for m in 0..self.nm() {
            if dead[m] {
                continue;
            }
            for c in self.first[m]..self.first[m + 1] {
                newc[c as usize] = out.state.len() as u32;
                out.state.push(self.state[c as usize]);
            }
            out.mt.push(self.mt[m]);
            out.first.push(out.state.len() as u32);
        }
        for m in 0..self.nm() {
            if dead[m] {
                continue;
            }
            for c in self.first[m]..self.first[m + 1] {
                let q = self.partner[c as usize];
                out.partner.push(if q == NONE { NONE } else { newc[q as usize] });
            }
        }
        out
    }

    /// The connected parts (through bonds) as separate complexes, molecules kept in their order.
    pub fn split(&self) -> Vec<Cx> {
        self.split_groups().0
    }

    /// split(), and for each molecule the index of the part it went to.
    pub fn split_groups(&self) -> (Vec<Cx>, Vec<u32>) {
        let n = self.nm();
        let cm = self.comp_mol();
        let mut group = vec![u32::MAX; n];
        let mut groups: Vec<Vec<u32>> = vec![];
        for s in 0..n {
            if group[s] != u32::MAX {
                continue;
            }
            let g = groups.len() as u32;
            let mut stack = vec![s as u32];
            group[s] = g;
            let mut members = vec![];
            while let Some(m) = stack.pop() {
                members.push(m);
                for c in self.first[m as usize]..self.first[m as usize + 1] {
                    let q = self.partner[c as usize];
                    if q != NONE {
                        let m2 = cm[q as usize] as usize;
                        if group[m2] == u32::MAX {
                            group[m2] = g;
                            stack.push(m2 as u32);
                        }
                    }
                }
            }
            members.sort();
            groups.push(members);
        }
        if groups.len() == 1 {
            return (vec![self.clone()], group);
        }
        let mut out = vec![];
        for g in &groups {
            let mut newc = vec![NONE; self.state.len()];
            let mut cx = Cx { mt: vec![], first: vec![0], state: vec![], partner: vec![] };
            for &m in g {
                for c in self.first[m as usize]..self.first[m as usize + 1] {
                    newc[c as usize] = cx.state.len() as u32;
                    cx.state.push(self.state[c as usize]);
                }
                cx.mt.push(self.mt[m as usize]);
                cx.first.push(cx.state.len() as u32);
            }
            for &m in g {
                for c in self.first[m as usize]..self.first[m as usize + 1] {
                    let q = self.partner[c as usize];
                    cx.partner.push(if q == NONE { NONE } else { newc[q as usize] });
                }
            }
            out.push(cx);
        }
        (out, group)
    }

    /// Parse a species written in BioNetGen's language, e.g. Lig(l!1,l).Rec(a!1,b~Y,g~Y,g~pY). Components may be
    /// listed in any order; each goes to the first unused slot of its name in the molecule type.
    pub fn parse(model: &mut Model, s: &str) -> Result<Cx, String> {
        let mut s = s.trim();
        while s.starts_with('$') {
            s = &s[1..];
        }
        if s.starts_with('@') {
            if let Some(i) = s.find(':') {
                s = s[i + 1..].trim_start_matches(':');
            }
        }
        let mut cx = Cx { mt: vec![], first: vec![0], state: vec![], partner: vec![] };
        let mut ends: HashMap<String, Vec<u32>> = HashMap::new();
        for ms in split_top(s) {
            let open = ms.find('(').ok_or(format!("no '(' in {}", ms))?;
            let tname = &ms[..open];
            let inner = &ms[open + 1..ms.rfind(')').ok_or(format!("no ')' in {}", ms))?];
            let t = *model.type_id.get(tname).ok_or(format!("unknown molecule type {}", tname))?;
            let slots = model.mol_types[t as usize].comp_name.clone();
            let base = cx.state.len() as u32;
            let mut st = vec![NOSTATE; slots.len()];
            let mut used = vec![false; slots.len()];
            let mut bond_at: Vec<(usize, String)> = vec![];
            for cs in inner.split(',').filter(|x| !x.is_empty()) {
                let mut parts = cs.split('!');
                let head = parts.next().unwrap();
                let bonds: Vec<&str> = parts.collect();
                let (name, state) = match head.find('~') {
                    Some(i) => (&head[..i], Some(&head[i + 1..])),
                    None => (head, None),
                };
                let nid = model.name(name);
                let slot = (0..slots.len()).find(|&j| slots[j] == nid && !used[j]).ok_or(format!("molecule {} has no free component {} in {}", tname, name, s))?;
                used[slot] = true;
                if let Some(x) = state {
                    st[slot] = model.state(x);
                }
                if bonds.len() > 1 {
                    return Err(format!("component with more than one bond: {}", cs));
                }
                for b in bonds {
                    bond_at.push((slot, b.to_string()));
                }
            }
            for (slot, b) in bond_at {
                ends.entry(b).or_default().push(base + slot as u32);
            }
            cx.mt.push(t);
            cx.state.extend(st);
            cx.first.push(cx.state.len() as u32);
        }
        cx.partner = vec![NONE; cx.state.len()];
        for (b, e) in ends {
            if e.len() != 2 {
                return Err(format!("bond {} does not join two components in {}", b, s));
            }
            cx.partner[e[0] as usize] = e[1];
            cx.partner[e[1] as usize] = e[0];
        }
        Ok(cx)
    }
}

fn split_top(s: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut depth = 0i32;
    let mut start = 0;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => depth -= 1,
            '.' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}
