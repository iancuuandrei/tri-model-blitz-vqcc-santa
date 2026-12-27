//! Small ridge spline fitted to realized shared subgraph sizes, conditioned on the reusable bank.
use crate::{dag::*, data::*, dict::*};
use std::fmt::Write as _;
pub const D: usize = 21;
pub type Features = [f64; D];
// Shared by all sources in one immutable dictionary. Only the gravity coordinate
// depends on the active goal mask, and is overwritten on every hit.
pub struct FeatureCache {
    slots: Vec<std::cell::Cell<(V, Features)>>,
    pub hits: std::cell::Cell<usize>,
    pub calls: std::cell::Cell<usize>,
}
impl FeatureCache {
    pub fn new() -> Self {
        Self {
            slots: vec![std::cell::Cell::new((0, [0.; D])); 2048],
            hits: 0.into(),
            calls: 0.into(),
        }
    }
    #[inline]
    pub fn get(&self, x: V, d: &Dict, other: u32) -> Features {
        let slot = &self.slots[(mix(x) as usize) & 2047];
        let (tag, mut f) = slot.get();
        self.calls.set(self.calls.get() + 1);
        if tag == x {
            self.hits.set(self.hits.get() + 1);
            f[13] = other.min(6) as f64;
            return f;
        }
        let f = features(x, d, other);
        slot.set((x, f));
        f
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Model(pub Features);
#[inline]
pub fn log(v: V) -> f64 {
    (v.max(1) as f64).log2()
}
#[inline]
fn near(vals: &[V], v: V) -> V {
    let i = vals.partition_point(|&x| x < v);
    let mut d = V::MAX;
    if i < vals.len() {
        d = vals[i] - v
    }
    if i > 0 {
        d = d.min(v - vals[i - 1])
    }
    d
}
#[inline]
pub fn features(x: V, d: &Dict, other: u32) -> Features {
    debug_assert!(x != 0);
    let z = x.trailing_zeros();
    let mut u = x >> z;
    for p in [3, 5, 7, 11] {
        while u % p == 0 {
            u /= p
        }
    }
    let b = bits(x) as f64;
    let f1 = d.one.dist(x);
    let f2 = d.two.dist(x);
    let m = d.modular(x);
    let po = near(&d.powers, x);
    [
        1.,
        b,
        (b - 16.).max(0.),
        (b - 32.).max(0.),
        (b - 48.).max(0.),
        x.count_ones() as f64,
        (x ^ (3 * x)).count_ones() as f64,
        z as f64,
        log(u),
        log(1 + po),
        log(1 + f1),
        log(1 + f2),
        log(1 + m),
        other.min(6) as f64,
        (f1 == 0) as u8 as f64,
        (f2 == 0) as u8 as f64,
        (m == 0) as u8 as f64,
        log(d.b.len() as V),
        b * log(d.b.len() as V) / 8.,
        (b - log(1 + f2) - 18.).max(0.),
        (po == 0) as u8 as f64,
    ]
}
impl Model {
    pub fn load(file: &str) -> Self {
        let text = std::fs::read_to_string(file).unwrap();
        let mut w = [0.; D];
        let values = text
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        w.copy_from_slice(&values);
        Self(w)
    }
    #[inline]
    pub fn dot(&self, f: &Features) -> f64 {
        let mut y = 0.;
        for j in 0..D {
            y += self.0[j] * f[j]
        }
        y
    }
}
pub struct Fit {
    a: [[f64; D + 1]; D],
    pub n: usize,
    pub actual: usize,
    pub sizes: [usize; 3],
}
impl Fit {
    fn new() -> Self {
        Self {
            a: [[0.; D + 1]; D],
            n: 0,
            actual: 0,
            sizes: [0; 3],
        }
    }
    fn add(&mut self, x: Features, y: f64, w: f64) {
        for i in 0..D {
            let v = x[i] * w;
            for j in i..D {
                self.a[i][j] += v * x[j]
            }
            self.a[i][D] += v * y;
        }
        self.n += 1;
    }
    pub fn train(p: &Puzzle, prog: &Prog, cap: usize) -> Self {
        let g = Graph::compact(p, &decode(p, prog).unwrap());
        let mut f = Self::new();
        // Keep shared context only. A node cannot be a zero-cost training example of itself.
        let mut bank = p.start.clone();
        let mut order: Vec<_> = (g.n..g.s.len())
            .filter(|&i| g.uses[i] >= 1 && !g.goal[i])
            .collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(g.uses[i]), i));
        let cap = cap - (mix(p.idx as V) as usize % 15);
        bank.extend(
            order
                .iter()
                .take(cap.saturating_sub(bank.len()))
                .map(|&i| g.s[i].z),
        );
        let d = Dict::build(bank, p.l, &Map::default());
        let mut gravity: Map<V> = Map::default();
        for (i, &t) in p.t.iter().take(64).enumerate() {
            for &a in &d.b {
                for z in [t.abs_diff(a), t + a, t / a, t % a, a - t % a] {
                    if z > 0 && z <= p.l {
                        *gravity.entry(z).or_default() |= 1 << i
                    }
                }
            }
        }
        f.sizes = [d.b.len(), d.one.e.len(), d.two.e.len()];

        let mut seen = vec![0; g.s.len()];
        fn ancestors(g: &Graph, d: &Dict, i: usize, seen: &mut [usize], tag: usize) -> usize {
            if seen[i] == tag || d.lookup.contains_key(&g.s[i].z) {
                return 0;
            }
            seen[i] = tag;
            let [a, b] = g.input[i];
            1 + ancestors(g, d, a, seen, tag) + ancestors(g, d, b, seen, tag)
        }
        for i in g.n..g.s.len() {
            let v = g.s[i].z;
            if d.lookup.contains_key(&v) {
                continue;
            }
            let raw = ancestors(&g, &d, i, &mut seen, i + 1) as f64;
            let k = gravity
                .get(&v)
                .map_or(0, |x| x.count_ones())
                .saturating_sub(1);
            let x = features(v, &d, k);
            // Charge exactly the union of ancestors up to bank values, with no
            // truncation, pseudo-label, or substitution by a cheaper alternative.
            f.actual += 1;
            f.add(x, raw, if raw <= 2. { 0.4 } else { 1. });
        }
        f
    }
    pub fn fit(rows: Vec<Self>, file: &str) {
        let mut f = Self::new();
        let total = rows.len();
        let mut max2 = 0;
        for r in rows {
            for i in 0..D {
                for j in i..=D {
                    f.a[i][j] += r.a[i][j]
                }
            }
            f.n += r.n;
            f.actual += r.actual;
            max2 = max2.max(r.sizes[2]);
            for i in 0..3 {
                f.sizes[i] += r.sizes[i]
            }
        }
        let mut a = f.a;
        for i in 0..D {
            for j in 0..i {
                a[i][j] = a[j][i]
            }
            if i > 0 {
                a[i][i] += 0.00015 * f.n as f64;
            }
        }
        for i in 0..D {
            let k = (i..D)
                .max_by(|&u, &v| a[u][i].abs().total_cmp(&a[v][i].abs()))
                .unwrap();
            a.swap(i, k);
            let div = a[i][i];
            assert!(div.abs() > 1e-10);
            for j in i..=D {
                a[i][j] /= div
            }
            for r in 0..D {
                if r != i {
                    let q = a[r][i];
                    for j in i..=D {
                        a[r][j] -= q * a[i][j];
                    }
                }
            }
        }
        let mut s = String::new();
        for row in a {
            write!(s, "{:.16} ", row[D]).unwrap();
        }
        writeln!(
            s,
            "\nrows {total} examples {} mean_b_f1_f2 {:?} max_f2 {max2}",
            f.actual,
            f.sizes.map(|k| k / total)
        )
        .unwrap();
        println!("{s}");
        std::fs::write(file, s).unwrap();
    }
}
