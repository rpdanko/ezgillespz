//! Canonical keys for complexes, without an external graph library.
//!
//! The graph has one vertex per molecule. A vertex starts with a colour from its molecule type and the names and
//! states of its free components; an edge (one per bond) carries the name and state of the component at each end.
//! Colours are refined from neighbours' colours until stable (colour refinement); if some colour class still has
//! more than one molecule, each member of the first such class is singled out in turn and the search recurses
//! (individualisation). Every way of ordering the molecules that this search reaches gives a string; the smallest is
//! the key. All choices are made from colours alone, so the key does not depend on how the complex was written.
//! Without automorphism pruning the work grows with the symmetry of the complex; fine for complexes of tens of
//! molecules, not for gels.

use crate::cx::Cx;
use crate::model::{Model, NONE, NOSTATE};

fn refine(colors: &mut Vec<u32>, adj: &[Vec<(u64, u32)>]) {
    let n = colors.len();
    let mut ncol = usize::MAX;
    loop {
        let mut sig: Vec<(u32, Vec<(u64, u32)>, usize)> = (0..n)
            .map(|v| {
                let mut s: Vec<(u64, u32)> = adj[v].iter().map(|&(l, w)| (l, colors[w as usize])).collect();
                s.sort_unstable();
                (colors[v], s, v)
            })
            .collect();
        sig.sort();
        let mut r = 0u32;
        for i in 0..n {
            if i > 0 && (sig[i].0 != sig[i - 1].0 || sig[i].1 != sig[i - 1].1) {
                r += 1;
            }
            colors[sig[i].2] = r;
        }
        let nn = r as usize + 1;
        if nn == ncol {
            break;
        }
        ncol = nn;
        if nn == n {
            break;
        }
    }
}

fn write(model: &Model, cx: &Cx, pos: &[u32]) -> String {
    let n = cx.nm();
    let cm = cx.comp_mol();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&m| pos[m]);
    let mut bondno = vec![0u32; cx.state.len()];
    let mut next = 1u32;
    let mut out = String::with_capacity(16 * n);
    for (k, &m) in order.iter().enumerate() {
        if k > 0 {
            out.push('.');
        }
        let t = cx.mt[m] as usize;
        let names = &model.mol_types[t].comp_name;
        out.push_str(&model.mol_types[t].name);
        out.push('(');
        let f0 = cx.first[m] as usize;
        let slots: Vec<usize> = (0..names.len()).collect();
        // components grouped by name in type order; within a name, a canonical order
        let mut seen_names: Vec<u16> = vec![];
        let mut first_comp = true;
        for &j in &slots {
            if seen_names.contains(&names[j]) {
                continue;
            }
            seen_names.push(names[j]);
            let mut group: Vec<usize> = slots.iter().copied().filter(|&i| names[i] == names[j]).map(|i| f0 + i).collect();
            group.sort_by_key(|&c| {
                let q = cx.partner[c];
                if q == NONE {
                    (cx.state[c], 0u32, 0u32, 0u16, 0u16, 0u32)
                } else {
                    let m2 = cm[q as usize] as usize;
                    let qslot = q as usize - cx.first[m2] as usize;
                    let qname = model.mol_types[cx.mt[m2] as usize].comp_name[qslot];
                    (cx.state[c], 1, pos[m2], qname, cx.state[q as usize], if bondno[c] == 0 { u32::MAX } else { bondno[c] })
                }
            });
            for c in group {
                if !first_comp {
                    out.push(',');
                }
                first_comp = false;
                out.push_str(&model.names[names[c - f0] as usize]);
                if cx.state[c] != NOSTATE {
                    out.push('~');
                    out.push_str(&model.states[cx.state[c] as usize]);
                }
                let q = cx.partner[c];
                if q != NONE {
                    if bondno[c] == 0 {
                        bondno[c] = next;
                        bondno[q as usize] = next;
                        next += 1;
                    }
                    out.push('!');
                    out.push_str(&bondno[c].to_string());
                }
            }
        }
        out.push(')');
    }
    out
}

fn search(model: &Model, cx: &Cx, adj: &[Vec<(u64, u32)>], mut colors: Vec<u32>, best: &mut Option<String>, leaves: &mut usize) {
    refine(&mut colors, adj);
    let n = colors.len();
    let mut count = vec![0u32; n];
    for &c in &colors {
        count[c as usize] += 1;
    }
    match (0..n).find(|&c| count[c] > 1) {
        None => {
            *leaves += 1;
            let s = write(model, cx, &colors);
            if best.as_ref().map_or(true, |b| s < *b) {
                *best = Some(s);
            }
        }
        Some(cell) => {
            for v in 0..n {
                if colors[v] as usize != cell {
                    continue;
                }
                let mut c2: Vec<u32> = colors.iter().map(|&c| 2 * c + 1).collect();
                c2[v] = 2 * colors[v];
                search(model, cx, adj, c2, best, leaves);
            }
        }
    }
}

/// The canonical key of a complex, and how many orderings the search compared.
pub fn key(model: &Model, cx: &Cx) -> (String, usize) {
    let n = cx.nm();
    let cm = cx.comp_mol();
    // initial colours: molecule type and the sorted free components (name, state)
    let mut labels: Vec<(Vec<u32>, usize)> = (0..n)
        .map(|m| {
            let t = cx.mt[m] as usize;
            let mut free: Vec<u32> = vec![];
            for c in cx.first[m]..cx.first[m + 1] {
                if cx.partner[c as usize] == NONE {
                    let slot = (c - cx.first[m]) as usize;
                    free.push(((model.mol_types[t].comp_name[slot] as u32) << 16) | cx.state[c as usize] as u32);
                }
            }
            free.sort_unstable();
            let mut l = vec![t as u32];
            l.extend(free);
            (l, m)
        })
        .collect();
    labels.sort();
    let mut colors = vec![0u32; n];
    let mut r = 0u32;
    for i in 0..n {
        if i > 0 && labels[i].0 != labels[i - 1].0 {
            r += 1;
        }
        colors[labels[i].1] = r;
    }
    // edges labelled with the name and state of the component at each end
    let mut adj: Vec<Vec<(u64, u32)>> = vec![vec![]; n];
    for m in 0..n {
        let t = cx.mt[m] as usize;
        for c in cx.first[m]..cx.first[m + 1] {
            let q = cx.partner[c as usize];
            if q == NONE {
                continue;
            }
            let m2 = cm[q as usize] as usize;
            let a = model.mol_types[t].comp_name[(c - cx.first[m]) as usize] as u64;
            let b = model.mol_types[cx.mt[m2] as usize].comp_name[(q - cx.first[m2]) as usize] as u64;
            let l = (a << 48) | ((cx.state[c as usize] as u64) << 32) | (b << 16) | cx.state[q as usize] as u64;
            adj[m].push((l, m2 as u32));
        }
    }
    let mut best = None;
    let mut leaves = 0;
    search(model, cx, &adj, colors, &mut best, &mut leaves);
    (best.unwrap(), leaves)
}
