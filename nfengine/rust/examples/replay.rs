//! Replay recorded fill batches natively (for profiling): replay <model.json> <seeds.txt> <keep.txt> <keys.bin> <ends.bin> [calls]
//! Build (needs libpython to link the bindings): RUSTFLAGS="-C link-arg=-lpython3.13" cargo build --release --example replay
use rbe::{cx::Cx, fast::HashIndex, lazy::Lazy, model::Model, Core};
use std::time::Instant;

fn u64s(p: &str) -> Vec<u64> {
    std::fs::read(p).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let model = Model::from_json(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let mut core = Core { model, species: vec![], keys: vec![], by_key: HashIndex::default(), leaves: 0 };
    for line in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let cx = Cx::parse(&mut core.model, line).unwrap();
        core.intern(cx);
    }
    let keep: Vec<usize> = std::fs::read_to_string(&a[3]).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
    let mut lz = Lazy::new(&core, keep).unwrap();
    lz.register_new(&core).unwrap();
    let keys = u64s(&a[4]);
    let ends = u64s(&a[5]);
    let calls = if a.len() > 6 { a[6].parse().unwrap() } else { ends.len() };
    let t0 = Instant::now();
    let mut st = 0usize;
    for &e in &ends[..calls] {
        lz.fill(&mut core, &keys[st..e as usize]).unwrap();
        st = e as usize;
    }
    println!("{} calls in {:.3} s; timing {:?}; detail {:?}; {} species, {} entries, {} reactions",
             calls, t0.elapsed().as_secs_f64(), lz.timing, &lz.detail[..5], core.species.len(), lz.entries.len(), lz.rx_list.len());
}
