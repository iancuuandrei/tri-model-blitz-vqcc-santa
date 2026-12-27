//! A puzzle-wide reverse frontier: the same residual key can carry edges for many goals.
use crate::{beam::*, data::*, dict::*};
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub id: usize,
    pub edge: Edge,
    pub shift: Step,
}
impl Hit {
    pub fn cost(&self) -> usize {
        self.edge.cost() + (self.shift.z != 0) as usize
    }
    pub fn emit(&self, d: &Dict, out: &mut Vec<Step>) -> bool {
        if self.shift.z != 0 {
            out.push(self.shift)
        }
        self.edge.emit(d, out)
    }
}
pub struct Hub {
    pub key: V,
    pub hits: Vec<Hit>,
    pub score: i32,
}
#[derive(Default)]
pub struct Frontier {
    pub gravity: Map<V>,
    pub hubs: Vec<Hub>,
}
impl Frontier {
    #[cfg(test)]
    pub fn build(ts: &[V], d: &Dict, saved: &[usize], full: &Map<V>) -> Self {
        Self::collect(ts, d, saved, full, true)
    }
    pub fn collect(ts: &[V], d: &Dict, saved: &[usize], full: &Map<V>, filter: bool) -> Self {
        let mut map: Map<V> = Map::default();
        let mut routes = vec![];
        let zero = lit(0);
        let mut pairs = d.b.clone();
        pairs.extend_from_slice(ts);
        pairs.sort_unstable();
        pairs.dedup();
        let mut put = |id: usize, r: V, edge: Edge| {
            if r == 0 || r > d.l || r == ts[id] {
                return;
            }
            *map.entry(r).or_default() |= 1u64 << id;
            if saved[id] > edge.cost() {
                routes.push((
                    r,
                    Hit {
                        id,
                        edge,
                        shift: Step::default(),
                    },
                ))
            }
        };
        for (i, &t) in ts.iter().enumerate() {
            for &a in &pairs {
                if a == t {
                    continue;
                }
                let delta = a.abs_diff(t);
                put(i, delta, Edge::new(t, zero, lit(a), lit(delta), zero));
                if t + a <= d.l {
                    put(i, t + a, Edge::new(t, zero, lit(t + a), lit(a), zero))
                }
                if a <= 1 {
                    continue;
                }
                if t <= d.l / a {
                    put(i, t * a, Edge::new(t, zero, lit(t * a), zero, lit(a)))
                }
                if t < a {
                    continue;
                }
                let q = t / a;
                for u in [q, q + 1] {
                    let z = u * a;
                    if z > d.l {
                        continue;
                    }
                    let r = z.abs_diff(t);
                    if r == 0 {
                        put(i, u, Edge::new(t, lit(a), lit(u), zero, zero));
                        continue;
                    }
                    if let Some(c) = d.two.find(r) {
                        put(i, u, Edge::new(t, lit(a), lit(u), c, zero))
                    }
                    if u > 1
                        && let Some(k) = d.two.find(u)
                    {
                        put(i, r, Edge::new(t, lit(a), k, lit(r), zero))
                    }
                }
            }
        }
        // Euclidean (two-coordinate Gauss) reduction recovers rationally related latent hubs.
        for (i, &x) in ts.iter().enumerate() {
            for (j, &y) in ts.iter().enumerate() {
                if y <= x || x < 100 {
                    continue;
                }
                let (mut a, mut b) = (y, x);
                let (mut h0, mut h1, mut k0, mut k1) = (0u64, 1u64, 1u64, 0u64);
                while b != 0 {
                    let q = a / b;
                    (a, b) = (b, a % b);
                    (h0, h1) = (h1, h1.saturating_mul(q).saturating_add(h0));
                    (k0, k1) = (k1, k1.saturating_mul(q).saturating_add(k0));
                    if h1 > 4096 || k1 > 4096 {
                        break;
                    }
                    if k1 < 2 {
                        continue;
                    }
                    let (Some(m), Some(n)) = (d.two.find(k1), d.two.find(h1)) else {
                        continue;
                    };
                    for u in [x / k1, (x / k1) + 1, y / h1, (y / h1) + 1] {
                        if u < 2 || u.saturating_mul(h1) > d.l {
                            continue;
                        }
                        let r = x.abs_diff(u * k1);
                        let s = y.abs_diff(u * h1);
                        let (Some(c), Some(e)) = (
                            if r == 0 { Some(zero) } else { d.two.find(r) },
                            if s == 0 { Some(zero) } else { d.two.find(s) },
                        ) else {
                            continue;
                        };
                        put(i, u, Edge::new(x, m, lit(u), c, zero));
                        put(j, u, Edge::new(y, n, lit(u), e, zero));
                    }
                }
            }
        }
        // One additional bank operation between frontiers. Retain the bridge witness.
        let orig = routes.len();
        for j in 0..orig {
            let (r, hit) = routes[j];
            if r <= 128 || hit.cost() + 1 >= saved[hit.id] {
                continue;
            }
            for &a in d.b.iter().take(6) {
                if a >= r {
                    break;
                }
                for v in [r - a, r + a] {
                    if let Some(&m) = map.get(&v)
                        && m & !(1 << hit.id) != 0
                    {
                        let shift = Step::new(v, if v < r { b'+' } else { b'-' }, a, r);
                        *map.entry(v).or_default() |= 1 << hit.id;
                        routes.push((v, Hit { shift, ..hit }));
                    }
                }
            }
        }
        let mut pool: Map<Vec<Hit>> = Map::default();
        for (r, hit) in routes {
            if map[&r].count_ones() < 2 || full.contains_key(&r) {
                continue;
            }
            let list = pool.entry(r).or_default();
            if let Some(old) = list.iter_mut().find(|h| h.id == hit.id) {
                if hit.cost() < old.cost() {
                    *old = hit
                }
            } else {
                list.push(hit)
            }
        }
        let mut hubs = vec![];
        for (key, mut hits) in pool {
            if hits.len() < 2 {
                continue;
            }
            hits.sort_by_key(|h| std::cmp::Reverse(saved[h.id] - h.cost()));
            // T_i - T_j and T_j - T_i collide trivially. Refuse joint repairs
            // whose inverse edges already depend on each other's outputs.
            let mut selected = 0u64;
            let mut excludes = 0u64;
            hits.retain(|h| {
                if !filter {
                    return true;
                }
                let bit = 1u64 << h.id;
                let mut deps = 0;
                for a in [h.edge.m, h.edge.q, h.edge.c, h.edge.d, lit(h.shift.b)] {
                    if a.v == 0 || a.v == key || a.v == h.shift.z {
                        continue;
                    }
                    deps |= if a.key == 0 {
                        full.get(&a.v).copied().unwrap_or(!0)
                    } else {
                        d.mask(a)
                    };
                }
                if deps & (selected | bit) != 0 || excludes & bit != 0 || selected.count_ones() >= 6
                {
                    return false;
                }
                selected |= bit;
                excludes |= deps;
                true
            });
            hits.truncate(6);
            if hits.len() < 2 {
                continue;
            }
            let k = hits.len() as i32;
            let gain = hits
                .iter()
                .map(|h| (saved[h.id] - h.cost()) as i32)
                .sum::<i32>();
            let cost = d
                .two
                .find(key)
                .map_or(5 + (bits(key) as i32 * 3) / 2, |x| x.cost() as i32 * 10);
            let score = 10 * gain - cost + 2 * k * k;
            hubs.push(Hub { key, hits, score });
        }
        hubs.sort_by_key(|h| (std::cmp::Reverse(h.score), h.key));
        Self { gravity: map, hubs }
    }
}
