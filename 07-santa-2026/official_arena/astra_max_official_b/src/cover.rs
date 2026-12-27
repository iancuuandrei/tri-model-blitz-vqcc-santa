use crate::machine::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
#[derive(Default)]
pub struct Fast(u64);
impl Hasher for Fast {
    fn write_u64(&mut self, v: u64) {
        self.0 = v.wrapping_mul(0x9e3779b97f4a7c15);
        self.0 ^= self.0 >> 32
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = self.0.wrapping_mul(65599) ^ x as u64
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
pub type Map<T> = HashMap<u64, T, BuildHasherDefault<Fast>>;
// Exact minimum hitting set on the active neighborhood. A clause contains
// all single optional parents that could produce one mandatory value.
fn hit(mut c: Vec<u64>) -> u64 {
    c.sort_unstable_by_key(|x| (x.count_ones(), *x));
    c.dedup();
    let mut minimal = Vec::new();
    for x in c {
        if !minimal.iter().any(|&a| a & x == a) {
            minimal.push(x)
        }
    }
    let mut greedy = 0u64;
    let mut remaining = minimal.clone();
    while !remaining.is_empty() {
        let mut f = [0usize; 64];
        for &x in &remaining {
            let mut t = x;
            while t != 0 {
                f[t.trailing_zeros() as usize] += 1;
                t &= t - 1
            }
        }
        let b = 1u64 << f.iter().enumerate().max_by_key(|&(_, v)| v).unwrap().0;
        greedy |= b;
        remaining.retain(|&x| x & b == 0);
    }
    fn branch(c: &[u64], chosen: u64, best: &mut u64) {
        if c.is_empty() {
            if chosen.count_ones() < best.count_ones() {
                *best = chosen
            }
            return;
        }
        let mut packed = 0u64;
        let mut lower = chosen.count_ones();
        for &x in c {
            if packed & x == 0 {
                packed |= x;
                lower += 1
            }
        }
        if lower >= best.count_ones() {
            return;
        }
        let mut mask = c[0];
        while mask != 0 {
            let b = mask & mask.wrapping_neg();
            mask -= b;
            let rest = c.iter().copied().filter(|x| x & b == 0).collect::<Vec<_>>();
            branch(&rest, chosen | b, best);
            if lower >= best.count_ones() {
                break;
            }
        }
    }
    branch(&minimal, 0, &mut greedy);
    greedy
}
pub fn pairs(v: &[V], limit: V, mut emit: impl FnMut(Step, usize, usize)) {
    for (i, &x) in v.iter().enumerate() {
        for (j, &y) in v[..=i].iter().enumerate() {
            let (a, b) = (x.max(y), x.min(y));
            if a + b <= limit {
                emit(add(a, b), i, j)
            }
            if a > b {
                emit(sub(a, b), i, j)
            }
            if b > 1 && a <= limit / b {
                emit(mul(a, b), i, j)
            }
            if a % b == 0 {
                emit(div(a, b), i, j)
            }
        }
    }
}
#[derive(Clone, Copy)]
struct Recipe {
    a: usize,
    b: usize,
    e: Step,
}
fn make_recipes(p: &Puzzle, g: &[Step]) -> (Vec<V>, Vec<Vec<Recipe>>) {
    let mut v = p.init.clone();
    v.extend(g.iter().map(|e| e.z));
    let idx = v
        .iter()
        .enumerate()
        .map(|(i, &z)| (z, i))
        .collect::<Map<_>>();
    let mut recipes = vec![vec![]; v.len()];
    pairs(&v, p.limit, |e, a, b| {
        if let Some(&j) = idx.get(&e.z)
            && j > a
        {
            recipes[j].push(Recipe { a, b, e });
        }
    });
    (v, recipes)
}
pub fn simplify(p: &Puzzle, g: &[Step], r: &mut Rng, passes: usize) -> Prog {
    let mut best = g.to_vec();
    for k in 0..passes {
        let n = p.init.len();
        let mut h = best.clone();
        if k % 3 != 0 {
            let mut depth = Map::default();
            for &v in &p.init {
                depth.insert(v, 0);
            }
            let mut key = Map::default();
            for e in &h {
                let d = 1 + depth[&e.a].max(depth[&e.b]);
                depth.insert(e.z, d);
                key.insert(e.z, (d, r.next()));
            }
            h.sort_unstable_by_key(|e| key[&e.z]);
        }
        let (v, recipes) = make_recipes(p, &h);
        let mut idx = Map::default();
        for (i, &x) in v.iter().enumerate() {
            idx.insert(x, i);
        }
        let mut cand = (n..v.len())
            .filter(|&j| !p.goals.contains(&v[j]))
            .collect::<Vec<_>>();
        let mut protected = vec![false; v.len()];
        let mut bit = vec![0u64; v.len()];
        for (i, e) in h.iter().enumerate() {
            if recipes[n + i].len() == 1 {
                protected[idx[&e.a]] = true;
                protected[idx[&e.b]] = true;
            }
        }
        if k != 0 {
            r.shuffle(&mut cand)
        }
        let mut nopt = 0;
        for i in cand {
            if protected[i] {
                continue;
            }
            let e = h[i - n];
            let a = idx[&e.a];
            let b = idx[&e.b];
            if bit[a] | bit[b] != 0 {
                continue;
            }
            let conflict = h.iter().any(|f| {
                if f.a == v[i] || f.b == v[i] {
                    bit[idx[&f.a]] | bit[idx[&f.b]] | bit[idx[&f.z]] != 0
                } else {
                    false
                }
            });
            if conflict {
                continue;
            }
            protected[a] = true;
            protected[b] = true;
            bit[i] = 1 << nopt;
            nopt += 1;
            if nopt == 44 {
                break;
            }
        }
        let mut requirements = vec![];
        for j in n..v.len() {
            if bit[j] != 0 {
                continue;
            }
            let mut choices = 0u64;
            let mut free = false;
            for x in &recipes[j] {
                let need = bit[x.a] | bit[x.b];
                if need == 0 {
                    free = true;
                    break;
                }
                if need.is_power_of_two() {
                    choices |= need
                }
            }
            if !free {
                assert_ne!(choices, 0);
                requirements.push(choices)
            }
        }
        let chosen = hit(requirements);
        for j in n..v.len() {
            if bit[j] != 0 {
                continue;
            }
            let e = h[j - n];
            if (bit[idx[&e.a]] | bit[idx[&e.b]]) & !chosen == 0 {
                continue;
            }
            h[j - n] = recipes[j]
                .iter()
                .find(|x| (bit[x.a] | bit[x.b]) & !chosen == 0)
                .unwrap()
                .e;
        }
        let z = prune(p, &h);
        if z.len() < best.len()
            && let Some(a) = compile(p, z)
        {
            best = a.prog
        }
    }
    best
}
#[cfg(test)]
mod tests {
    #[test]
    fn cover_exact() {
        for n in 1..=7 {
            let mut r = super::Rng(781);
            for _ in 0..80 {
                let c = (0..12)
                    .map(|_| 1 + r.next() % ((1 << n) - 1))
                    .collect::<Vec<u64>>();
                let x = super::hit(c.clone());
                assert!(c.iter().all(|a| x & a != 0));
                let exact = (0u64..1 << n)
                    .filter(|m| c.iter().all(|a| m & a != 0))
                    .map(u64::count_ones)
                    .min()
                    .unwrap();
                assert_eq!(x.count_ones(), exact);
            }
        }
    }
}
