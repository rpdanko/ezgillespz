//! A fast hasher for the engine's maps (species keys, reactions, dictionary entries). The standard library's default
//! (SipHash) guards against crafted inputs, which these maps never see, and costs several times more per byte. Words are
//! folded in as rustc's FxHash does; the result is finished with a full 64-bit mix, so the low bits the map uses for its
//! buckets depend on every input bit (plain FxHash leaves them depending on the low input bits only, which suits the
//! dictionary's keys, rule << 56 | species << 28 | species, badly).
//!
//! Only lookup speed depends on this: no table, id or order the engine produces depends on the hasher.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

const K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
pub fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[derive(Default, Clone, Copy)]
pub struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let r = chunks.remainder();
        if !r.is_empty() {
            let mut b = [0u8; 8];
            b[..r.len()].copy_from_slice(r);
            self.add(u64::from_le_bytes(b) ^ ((r.len() as u64) << 59));
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64)
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i)
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64)
    }
    #[inline]
    fn finish(&self) -> u64 {
        mix(self.0)
    }
}

pub type Fast = BuildHasherDefault<FastHasher>;
pub type FastMap<K, V> = HashMap<K, V, Fast>;
pub type FastSet<K> = HashSet<K, Fast>;

/// 64-bit hash of anything hashable (slices hash as the vectors holding them would).
#[inline]
pub fn hash_of<T: std::hash::Hash + ?Sized>(t: &T) -> u64 {
    let mut h = FastHasher::default();
    t.hash(&mut h);
    h.finish()
}

/// Index from keys to positions in a list that holds the keys: only a 64-bit hash is stored per key, so a lookup
/// needs no owned key and an insert no copy of it. Two keys sharing a hash (rare) are told apart by comparing with
/// the list (`is`); a later key with a hash already taken is kept, whole, in a small exact map.
#[derive(Default)]
pub struct HashIndex<K: std::hash::Hash + Eq> {
    by_hash: FastMap<u64, u32>,
    coll: FastMap<K, u32>,
}

impl<K: std::hash::Hash + Eq> HashIndex<K> {
    #[inline]
    pub fn get(&self, h: u64, is: impl Fn(u32) -> bool, owned: impl FnOnce() -> K) -> Option<u32> {
        match self.by_hash.get(&h) {
            None => None,
            Some(&j) if is(j) => Some(j),
            Some(_) => {
                if self.coll.is_empty() {
                    None
                } else {
                    self.coll.get(&owned()).copied()
                }
            }
        }
    }

    /// Record key -> j (the key must not be present).
    #[inline]
    pub fn insert(&mut self, h: u64, owned: impl FnOnce() -> K, j: u32) {
        match self.by_hash.entry(h) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(j);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                self.coll.insert(owned(), j);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.by_hash.len() + self.coll.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key given the same hash: the index must still keep them apart.
    #[test]
    fn collisions() {
        let list: Vec<String> = (0..50).map(|i| format!("key{}", i)).collect();
        let mut ix: HashIndex<String> = HashIndex::default();
        for (j, k) in list.iter().enumerate() {
            assert_eq!(ix.get(7, |i| list[i as usize] == *k, || k.clone()), None);
            ix.insert(7, || k.clone(), j as u32);
        }
        for (j, k) in list.iter().enumerate() {
            assert_eq!(ix.get(7, |i| list[i as usize] == *k, || k.clone()), Some(j as u32));
        }
        assert_eq!(ix.get(7, |i| list[i as usize] == "nope", || "nope".to_string()), None);
        assert_eq!(ix.len(), 50);
    }
}
