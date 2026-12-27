//! Exhaust short arithmetic trees around every existing value, independently of register order.
use crate::{dag::*, data::*};
#[path = "walk.rs"]
pub mod walk;
#[derive(Clone, Copy)]
struct Pair {
    a: u16,
    b: u16,
    op: u8,
    next: u32,
    z: V,
}
struct Index {
    buckets: Vec<u32>,
    pairs: Vec<Pair>,
    mask: usize,
}
#[inline(always)]
fn slot(v: V, mask: usize) -> usize {
    (v.wrapping_mul(0x9e3779b97f4a7c15) >> 20) as usize & mask
}
impl Index {
    fn new(g: &Graph, l: V) -> Self {
        let n = g.s.len();
        let size = (n * n * 4).next_power_of_two();
        let mut r = Self {
            buckets: vec![0; size],
            pairs: Vec::with_capacity(n * n * 2),
            mask: size - 1,
        };
        for i in 0..n {
            for j in 0..=i {
                let (mut a, mut b) = (g.s[i].z, g.s[j].z);
                let (mut x, mut y) = (i as u16, j as u16);
                if a < b {
                    std::mem::swap(&mut a, &mut b);
                    std::mem::swap(&mut x, &mut y)
                }
                let mut add = |op, z| {
                    let h = slot(z, r.mask);
                    r.pairs.push(Pair {
                        a: x,
                        b: y,
                        op,
                        z,
                        next: r.buckets[h],
                    });
                    r.buckets[h] = r.pairs.len() as u32;
                };
                if a + b <= l {
                    add(b'+', a + b)
                }
                if a > b {
                    add(b'-', a - b)
                }
                if let Some(z) = a.checked_mul(b).filter(|&v| v <= l) {
                    add(b'*', z)
                }
                if a % b == 0 {
                    add(b'/', a / b)
                }
            }
        }
        r
    }
    #[inline(always)]
    fn get(&self, g: &Graph, c: &Cut, z: V) -> Option<Step> {
        let mut i = self.buckets[slot(z, self.mask)];
        while i != 0 {
            let d = self.pairs[(i - 1) as usize];
            if d.z == z && !c.blocked[d.a as usize] && !c.blocked[d.b as usize] {
                return Some(Step::new(g.s[d.a as usize].z, d.op, g.s[d.b as usize].z, z));
            }
            i = d.next;
        }
        None
    }
    #[inline(always)]
    fn inverse(&self, g: &Graph, c: &Cut, t: V, a: V, l: V) -> Option<[Step; 2]> {
        let d = t.abs_diff(a);
        if d != 0
            && let Some(s) = self.get(g, c, d)
        {
            return Some([
                s,
                if a > t {
                    Step::new(a, b'-', d, t)
                } else {
                    Step::new(a, b'+', d, t)
                },
            ]);
        }
        if t + a <= l
            && let Some(s) = self.get(g, c, t + a)
        {
            return Some([s, Step::new(t + a, b'-', a, t)]);
        }
        if a > 1
            && t % a == 0
            && let Some(s) = self.get(g, c, t / a)
        {
            return Some([s, Step::new(t / a, b'*', a, t)]);
        }
        if a > t
            && a % t == 0
            && let Some(s) = self.get(g, c, a / t)
        {
            return Some([s, Step::new(a, b'/', a / t, t)]);
        }
        if let Some(z) = t.checked_mul(a).filter(|&v| v <= l)
            && a > 1
            && let Some(s) = self.get(g, c, z)
        {
            return Some([s, Step::new(z, b'/', a, t)]);
        }
        None
    }
    fn quick(&self, g: &Graph, c: &Cut, t: V, l: V, deep: bool) -> Option<Vec<Step>> {
        if let Some(s) = self.get(g, c, t) {
            return Some(vec![s]);
        }
        if c.saved <= 2 {
            return None;
        }
        let bank: Vec<_> =
            g.s.iter()
                .enumerate()
                .filter(|(i, _)| !c.blocked[*i])
                .map(|(_, s)| s.z)
                .collect();
        for &a in &bank {
            if let Some(v) = self.inverse(g, c, t, a, l) {
                return Some(v.to_vec());
            }
        }
        if !deep || c.saved <= 3 {
            return None;
        }
        // Balanced 3-op trees and the non-associative part of the unbalanced class.
        for pair in &self.pairs {
            let (a, b) = (pair.a as usize, pair.b as usize);
            if c.blocked[a] || c.blocked[b] || pair.z == t {
                continue;
            }
            if let Some([s, r]) = self.inverse(g, c, t, pair.z, l) {
                return Some(vec![Step::new(g.s[a].z, pair.op, g.s[b].z, pair.z), s, r]);
            }
        }
        for &a in &bank {
            for (z, op, rev) in [
                (t.abs_diff(a), if t < a { b'-' } else { b'+' }, t < a),
                (t + a, b'-', false),
                (if t % a == 0 { t / a } else { 0 }, b'*', false),
                (t.saturating_mul(a), b'/', false),
                (if a % t == 0 { a / t } else { 0 }, b'/', true),
            ] {
                if z == 0 || z > l || z == t {
                    continue;
                }
                for &b in &bank {
                    if op != b'*' && op != b'/' {
                        if b > 1
                            && z % b == 0
                            && let Some(s) = self.get(g, c, z / b)
                        {
                            return Some(vec![
                                s,
                                Step::new(z / b, b'*', b, z),
                                if rev {
                                    Step::new(a, op, z, t)
                                } else {
                                    Step::new(z, op, a, t)
                                },
                            ]);
                        }
                        if let Some(d) = z.checked_mul(b).filter(|&d| d <= l)
                            && let Some(s) = self.get(g, c, d)
                        {
                            return Some(vec![
                                s,
                                Step::new(d, b'/', b, z),
                                if rev {
                                    Step::new(a, op, z, t)
                                } else {
                                    Step::new(z, op, a, t)
                                },
                            ]);
                        }
                        if b > z
                            && b % z == 0
                            && let Some(s) = self.get(g, c, b / z)
                        {
                            return Some(vec![
                                s,
                                Step::new(b, b'/', b / z, z),
                                if rev {
                                    Step::new(a, op, z, t)
                                } else {
                                    Step::new(z, op, a, t)
                                },
                            ]);
                        }
                    } else if let Some([s, r]) = self.inverse(g, c, z, b, l) {
                        return Some(vec![
                            s,
                            r,
                            if rev {
                                Step::new(a, op, z, t)
                            } else {
                                Step::new(z, op, a, t)
                            },
                        ]);
                    }
                }
            }
        }
        None
    }
}
pub fn shorten(p: &Puzzle, orig: &Prog, rounds: usize, level: usize) -> Prog {
    let mut best = orig.clone();
    let mut g = Graph::compact(p, &decode(p, &best).unwrap());
    if let Some(v) = g.allocate(48, true, best.len()) {
        best = v
    }
    for r in 0..rounds {
        let idx = Index::new(&g, p.l);
        let mut proposals = vec![];
        for i in (g.n..g.s.len()).rev() {
            let c = g.cut(&[i]);
            if c.saved < 2 {
                continue;
            }
            let deep = (level > 1 || (level == 1 && g.goal[i])) && (r == 0 || r + 1 == rounds);
            if let Some(v) = idx.quick(&g, &c, g.s[i].z, p.l, deep) {
                proposals.push((c.saved - v.len(), g.s[i].z, v));
            }
        }
        proposals.sort_by_key(|x| std::cmp::Reverse(x.0));
        let old = best.len();
        for (_, t, v) in proposals {
            let Some(&i) = g.ids.get(&t) else { continue };
            let c = g.cut(&[i]);
            if c.saved <= v.len() {
                continue;
            }
            if let Some(h) = g.patch(p, &c, &v)
                && let Some(q) = h.allocate(48, true, best.len() - 1)
            {
                debug_assert!(decode(p, &q).is_some());
                best = q;
                g = h;
            }
        }
        if old == best.len() {
            break;
        }
    }
    best
}
#[path = "paid.rs"]
pub mod paid;
