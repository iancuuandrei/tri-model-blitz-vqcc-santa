//! Candidate edges and directed minimum arborescence on the finite target graph.
use crate::{dag::*, local::Atlas};
use referee::{Op::*, Puzzle};

pub fn gcd(mut x: u64, mut y: u64) -> u64 {
    while y != 0 {
        (x, y) = (y, x % y)
    }
    x
}

// Euclidean reduction of (1,t),(0,a). A row (d,r) represents d*t-q*a=r.
// The sign of d alternates. Keep both signs of the correction.
pub fn convergents(t: u64, a: u64, mut emit: impl FnMut(u64, u64, i128) -> bool) {
    let (mut x, mut y) = (t, a);
    let (mut dx, mut dy) = (1i128, 0i128);
    while y != 0 {
        let k = x / y;
        (x, y) = (y, x % y);
        (dx, dy) = (dy, dx - dy * k as i128);
        let d = dy.unsigned_abs() as u64;
        let r = (y as i128) * dy.signum();
        let q = ((d as i128 * t as i128 - r) / a as i128) as u64;
        if d != 0 && q != 0 && !emit(d, q, r) {
            return;
        }
    }
}

pub struct Helpers {
    pub g: Graph,
    pub atlas: Atlas,
    pub ban: Vec<bool>,
    pub limit: u64,
    pub costs: Vec<usize>,
}
impl Helpers {
    pub fn new(p: &Puzzle, d: &[E]) -> Self {
        let g = Graph::new(p, d);
        let mut ban = g.target.clone();
        ban[..g.base].fill(false);
        for k in g.base..g.val.len() {
            let [a, b] = g.inputs[k];
            ban[k] |= ban[a] || ban[b];
        }
        let costs = p
            .targets
            .iter()
            .map(|t| {
                let i = g.id[t];
                if i < g.base { 0 } else { g.cut(i).0 }
            })
            .collect();
        Self {
            atlas: Atlas::new(&g.val, p.value_limit),
            g,
            ban,
            limit: p.value_limit,
            costs,
        }
    }
    pub fn build(&self, x: u64, ops: usize) -> Option<Plan> {
        if x == 0 || x > self.limit {
            return None;
        }
        if self.g.id.get(&x).is_some_and(|&i| !self.ban[i]) {
            return Some(vec![]);
        }
        if ops == 0 {
            return None;
        }
        if let Some(e) = self.atlas.one(x, &self.g.val, &self.ban) {
            return Some(vec![e]);
        }
        if ops > 1 {
            return self.atlas.two(x, &self.g.val, &self.ban, self.limit);
        }
        None
    }
    pub fn mul(&self, q: &mut Plan, x: u64, k: u64) -> Option<u64> {
        if k == 1 {
            return Some(x);
        }
        if k == 0 || x > self.limit / k {
            return None;
        }
        q.extend(self.build(k, 2)?);
        q.push(E::new(x, Mul, k));
        Some(x * k)
    }
    pub fn adjust(&self, q: &mut Plan, x: u64, to: u64) -> Option<()> {
        if to == 0 || to > self.limit {
            return None;
        }
        if x != to {
            q.extend(self.build(x.abs_diff(to), 2)?);
            q.push(E::adjust(x, to));
        }
        Some(())
    }
    pub fn divide(&self, q: &mut Plan, x: u64, k: u64) -> Option<()> {
        if k > 1 {
            if x % k != 0 {
                return None;
            }
            q.extend(self.build(k, 2)?);
            q.push(E::new(x, Div, k));
        }
        Some(())
    }
    pub fn conversion(&self, x: u64, y: u64, u: u64, v: u64, mode: u8, cap: usize) -> Option<Plan> {
        if u == 0 || v == 0 || y > self.limit / v {
            return None;
        }
        let mut q = Vec::new();
        let to = y * v;
        if mode == 1 {
            if to % u != 0 {
                return None;
            }
            self.adjust(&mut q, x, to / u)?;
            self.mul(&mut q, to / u, u)?;
        } else {
            let z = self.mul(&mut q, x, u)?;
            if q.len() >= cap {
                return None;
            }
            self.adjust(&mut q, z, to)?;
        }
        if q.len() >= cap {
            return None;
        }
        self.divide(&mut q, to, v)?;
        (q.len() < cap).then_some(q)
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    a: usize,
    b: usize,
    w: i64,
}
// Chu-Liu/Edmonds, one cycle per recursion. Return indices in the caller's
// edge list. Costs on contracted incoming edges pay for the arc they replace.
fn edmonds(n: usize, root: usize, edges: &[Edge]) -> Option<Vec<usize>> {
    let mut inc = vec![usize::MAX; n];
    for (i, &e) in edges.iter().enumerate() {
        if e.a != e.b && e.b != root && (inc[e.b] == usize::MAX || edges[inc[e.b]].w > e.w) {
            inc[e.b] = i
        }
    }
    if (0..n).any(|k| k != root && inc[k] == usize::MAX) {
        return None;
    }
    let mut mark = vec![n; n];
    for s in 0..n {
        let mut i = s;
        while i != root && mark[i] == n {
            mark[i] = s;
            i = edges[inc[i]].a;
        }
        if i == root || mark[i] != s {
            continue;
        }
        let mut group = vec![n; n];
        let first = i;
        loop {
            group[i] = 0;
            i = edges[inc[i]].a;
            if i == first {
                break;
            }
        }
        let mut m = 1;
        for g in &mut group {
            if *g == n {
                *g = m;
                m += 1;
            }
        }
        let mut co = vec![];
        let mut map = vec![];
        for (i, &e) in edges.iter().enumerate() {
            let (a, b) = (group[e.a], group[e.b]);
            if a == b {
                continue;
            }
            let w = if b == 0 { e.w - edges[inc[e.b]].w } else { e.w };
            co.push(Edge { a, b, w });
            map.push(i);
        }
        for j in edmonds(m, group[root], &co)? {
            let k = map[j];
            inc[edges[k].b] = k;
        }
        break;
    }
    inc.remove(root);
    Some(inc)
}

pub fn apply_best(p: &Puzzle, d: &mut Plan, mut fixes: Vec<(isize, Plan)>) {
    fixes.sort_by_key(|(gain, _)| std::cmp::Reverse(*gain));
    for (_, q) in fixes {
        if let Some(n) = patch(p, d, &q)
            && n.len() < d.len()
        {
            *d = n;
        }
    }
}

pub fn tree(p: &Puzzle, warm: &Plan, h: &Helpers) -> (Plan, usize) {
    let n = p.targets.len();
    let lim = p.value_limit;
    let mut edges = Vec::new();
    let mut plans = Vec::new();
    let mut single = Vec::new();
    for (i, &y) in p.targets.iter().enumerate() {
        edges.push(Edge {
            a: n,
            b: i,
            w: h.costs[i] as i64,
        });
        plans.push(vec![]);
        for (j, &x) in p.targets.iter().enumerate() {
            if i == j {
                continue;
            }
            let mut candidates = vec![(1, 1)];
            convergents(x, y, |u, v, _| {
                if v > lim / y || u > lim / x + 1 {
                    return false;
                }
                candidates.push((u, v));
                true
            });
            for v in 1..=(lim / y).min(8) {
                let k = (y * v) / x;
                if k != 0 {
                    candidates.push((k, v))
                }
                candidates.push((k + 1, v));
            }
            candidates.sort_unstable();
            candidates.dedup();
            let mut best = h.costs[i].min(10) + 1;
            let mut recipe = vec![];
            for (u, v) in candidates {
                if best <= 1 {
                    break;
                }
                for mode in 0..=u8::from(u > 1 && y * v % u == 0) {
                    if let Some(q) = h.conversion(x, y, u, v, mode, best) {
                        recipe = q;
                        best = recipe.len();
                    }
                }
            }
            if !recipe.is_empty() {
                edges.push(Edge {
                    a: j,
                    b: i,
                    w: best as i64,
                });
                single.push((h.costs[i] as isize - best as isize, recipe.clone()));
                plans.push(recipe);
            }
        }
    }
    let mut d = warm.clone();
    if let Some(chosen) = edmonds(n + 1, n, &edges) {
        let q: Plan = chosen
            .iter()
            .flat_map(|&i| plans[i].iter().copied())
            .collect();
        if let Some(a) = patch(p, warm, &q)
            && a.len() < d.len()
        {
            d = a;
        }
    }
    apply_best(p, &mut d, single);
    (d, edges.len() - n)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_cycles() {
        for n in 2..=6 {
            for s in 0u64..10 {
                let mut e = vec![];
                for b in 1..n {
                    for a in 0..n {
                        if a != b {
                            e.push(Edge {
                                a,
                                b,
                                w: (hash((a + b * n) as u64 + s * 89) % 21) as i64,
                            });
                        }
                    }
                }
                let selected = edmonds(n, 0, &e).unwrap();
                let mut dp = vec![i64::MAX; 1 << n];
                dp[1] = 0;
                for u in 1usize..(1 << n) {
                    if dp[u] == i64::MAX {
                        continue;
                    }
                    for x in &e {
                        if u >> x.a & 1 == 1 && u >> x.b & 1 == 0 {
                            let m = u | (1 << x.b);
                            dp[m] = dp[m].min(dp[u] + x.w)
                        }
                    }
                }
                assert_eq!(
                    selected.iter().map(|&j| e[j].w).sum::<i64>(),
                    *dp.last().unwrap()
                );
            }
        }
    }
    #[test]
    fn integer_relation() {
        let mut last = 0;
        convergents(13457, 4955, |d, q, r| {
            assert_eq!(d as i128 * 13457 - q as i128 * 4955, r);
            last = r;
            true
        });
        assert_eq!(last, 0);
    }
}
