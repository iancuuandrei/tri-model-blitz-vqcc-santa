//! Small ridge spline fitted to realized shared subgraph sizes, with a Bellman backup.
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
    pub fn value(&self, r: V, d: &Dict, other: u32) -> f64 {
        self.dot(&features(r, d, other)).clamp(2.05, 16.)
    }
}
pub struct Fit {
    a: [[f64; D + 1]; D],
    pub n: usize,
    pub actual: usize,
    pub boot: usize,
    pub sizes: [usize; 3],
}
impl Fit {
    fn new() -> Self {
        Self {
            a: [[0.; D + 1]; D],
            n: 0,
            actual: 0,
            boot: 0,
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
    pub fn train(p: &Puzzle, prog: &Prog, prior: Option<&Model>, cap: usize) -> Self {
        let g = Graph::compact(p, &decode(p, prog).unwrap());
        let mut f = Self::new();
        // Keep shared context only. A node cannot be a zero-cost training example of itself.
        let mut bank = p.start.clone();
        let mut order: Vec<_> = (g.n..g.s.len())
            .filter(|&i| g.uses[i] >= 1 && !g.goal[i])
            .collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(g.uses[i]), i));
        let cap = (cap * 2 / 5 + (mix(p.idx as V) as usize % (1 + cap * 3 / 5))).min(cap);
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
        let mut labels = vec![0.; g.s.len()];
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
            let mut y = raw;
            if let Some(at) = d.two.find(v) {
                y = y.min(at.cost() as f64)
            }
            let [a, b] = g.input[i];
            y = y.min(1. + labels[a] + if a != b { labels[b] } else { 0. });
            if y >= 3.0
                && let Some(prev) = prior
            {
                // Fitted value iteration on actual predecessor transitions. Anchor the
                // bootstrapped target to a realized cost to control extrapolation.
                let mut pred = 1.;
                for j in [a, b] {
                    if labels[j] > 0. {
                        pred += if labels[j] <= 2. {
                            labels[j]
                        } else {
                            prev.value(g.s[j].z, &d, 0)
                        };
                    }
                }
                if pred < y {
                    y = 0.65 * y + 0.35 * pred;
                    f.boot += 1
                }
            }
            labels[i] = y;
            f.actual += 1;
            f.add(
                x,
                y.min(16.),
                (if y < 3. { 0.30 } else { 1. }) * (if p.family.is_empty() { 1.0 } else { 0.12 }),
            );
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
            f.boot += r.boot;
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
            "\nrows {total} examples {} bootstraps {} mean_b_f1_f2 {:?} max_f2 {max2}",
            f.actual,
            f.boot,
            f.sizes.map(|k| k / total)
        )
        .unwrap();
        println!("{s}");
        std::fs::write(file, s).unwrap();
    }
}
// Grow a legitimate practice DAG with a small window. No label from the sample submission.
pub fn practice(p: &Puzzle) -> Prog {
    let mut reg = [0u8; 17];
    let mut op = vec![];
    let mut next = p.start.len() as u8;
    let m = p.l.min(16) as usize;
    for i in 1..=m {
        if let Some(j) = p.start.iter().position(|&v| v == i as V) {
            reg[i] = j as u8;
            continue;
        }
        reg[i] = next;
        op.push(if i == 1 {
            Inst(b'/', 0, 0, next)
        } else {
            Inst(b'+', reg[i / 2], reg[i - i / 2], next)
        });
        next += 1;
    }
    for &t in &p.t {
        if t <= 16 || p.start.contains(&t) {
            continue;
        }
        let mut shift = (bits(t) - 1) / 4 * 4;
        let mut a = reg[(t >> shift) as usize];
        while shift != 0 {
            shift -= 4;
            op.push(Inst(b'*', a, reg[16], next));
            a = next;
            let d = ((t >> shift) & 15) as usize;
            if d != 0 {
                op.push(Inst(b'+', a, reg[d], next))
            }
        }
    }
    assert!(decode(p, &op).is_some());
    op
}
