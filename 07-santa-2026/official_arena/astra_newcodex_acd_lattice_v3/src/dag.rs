//! Value-numbered straight line programs, slicing and 48-register scheduling.
use Op::*;
use referee::{Coverage, Inst, Op, Program, Puzzle, evaluate, verify};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub struct IdHash(u64);
impl Hasher for IdHash {
    fn write_u64(&mut self, n: u64) {
        self.0 = hash(n);
    }
    fn write(&mut self, bytes: &[u8]) {
        for &x in bytes {
            self.0 = hash(self.0 ^ (x as u64));
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}
#[inline(always)]
pub fn hash(n: u64) -> u64 {
    (n ^ (n >> 31))
        .wrapping_mul(0x9e3779b97f4a7c15)
        .rotate_left(21)
}
pub type Map<T> = HashMap<u64, T, BuildHasherDefault<IdHash>>;
pub type Set = HashSet<u64, BuildHasherDefault<IdHash>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct E {
    pub v: u64,
    pub a: u64,
    pub b: u64,
    pub op: Op,
}
pub type Plan = Vec<E>;
impl E {
    pub fn new(a: u64, op: Op, b: u64) -> Self {
        Self {
            a,
            b,
            op,
            v: match op {
                Add => a + b,
                Sub => a - b,
                Mul => a * b,
                Div => a / b,
            },
        }
    }
    pub fn adjust(a: u64, to: u64) -> Self {
        if a > to {
            E::new(a, Sub, a - to)
        } else {
            E::new(a, Add, to - a)
        }
    }
}

pub fn lift(p: &Puzzle, pr: &Program) -> Plan {
    let mut regs = [0; 48];
    regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
    let mut seen: Set = p.starting_values.iter().copied().collect();
    let mut d = Plan::new();
    for &Inst(op, i, j, k) in pr {
        let e = E::new(regs[i as usize], op, regs[j as usize]);
        regs[k as usize] = e.v;
        if seen.insert(e.v) {
            d.push(e);
        }
    }
    trim(p, &d).unwrap()
}

// Last recipe wins. Require a construction for every reachable value, including
// outputs that occurred earlier than their last user. Reject cyclic substitutions.
pub fn trim(p: &Puzzle, d: &[E]) -> Option<Plan> {
    let mut pos: Map<usize> = d.iter().enumerate().map(|(i, e)| (e.v, i)).collect();
    for &s in &p.starting_values {
        pos.insert(s, d.len());
    }
    let mut state = vec![0; d.len() + 1];
    state[d.len()] = 2;
    let mut order = Vec::with_capacity(d.len());
    fn visit(
        i: usize,
        d: &[E],
        pos: &Map<usize>,
        state: &mut [u8],
        order: &mut Plan,
    ) -> Option<()> {
        if state[i] == 2 {
            return Some(());
        }
        if state[i] == 1 {
            return None;
        }
        state[i] = 1;
        let e = d[i];
        for v in [e.a, e.b] {
            visit(*pos.get(&v)?, d, pos, state, order)?;
        }
        state[i] = 2;
        order.push(e);
        Some(())
    }
    for t in &p.targets {
        visit(*pos.get(t)?, d, &pos, &mut state, &mut order)?;
    }
    // Retain original instruction order as far as the patches permit.
    let mut out = Vec::with_capacity(order.len());
    for x in &mut state[..d.len()] {
        if *x == 2 { *x = 0 } else { *x = 2 }
    }
    for e in d {
        let i = pos[&e.v];
        if state[i] == 0 {
            visit(i, d, &pos, &mut state, &mut out)?;
        }
    }
    Some(out)
}
pub fn patch(p: &Puzzle, d: &[E], changes: &[E]) -> Option<Plan> {
    let mut new = d.to_vec();
    new.extend_from_slice(changes);
    trim(p, &new)
}

pub struct Graph {
    pub base: usize,
    pub val: Vec<u64>,
    pub id: Map<usize>,
    pub inputs: Vec<[usize; 2]>,
    pub uses: Vec<usize>,
    pub target: Vec<bool>,
}
impl Graph {
    pub fn new(p: &Puzzle, d: &[E]) -> Self {
        let base = p.starting_values.len();
        let val: Vec<_> = p
            .starting_values
            .iter()
            .copied()
            .chain(d.iter().map(|e| e.v))
            .collect();
        let id: Map<_> = val.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut inputs = vec![[0, 0]; base];
        let mut uses = vec![0; val.len()];
        let mut target = vec![false; val.len()];
        for &v in &p.targets {
            let i = id[&v];
            target[i] = true;
            uses[i] += 1
        }
        for e in d {
            let (a, b) = (id[&e.a], id[&e.b]);
            debug_assert!(a < inputs.len() && b < inputs.len());
            inputs.push([a, b]);
            uses[a] += 1;
            uses[b] += 1;
        }
        Self {
            base,
            val,
            id,
            inputs,
            uses,
            target,
        }
    }
    // Count exact dead subgraph on detaching node i. Mark all descendants
    // unavailable to avoid synthetic circular dependencies in the replacement.
    pub fn cut(&self, i: usize) -> (usize, Vec<bool>) {
        let mut unavailable = vec![false; self.val.len()];
        unavailable[i] = true;
        let mut stack = vec![i];
        let mut u = self.uses.clone();
        let mut removed = 0;
        while let Some(k) = stack.pop() {
            removed += 1;
            for &j in &self.inputs[k] {
                if j >= self.base {
                    u[j] -= 1;
                    if u[j] == 0 {
                        unavailable[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        for k in i + 1..self.val.len() {
            let [a, b] = self.inputs[k];
            unavailable[k] = unavailable[a] || unavailable[b];
        }
        (removed, unavailable)
    }
    pub fn order(&self, style: usize) -> Vec<usize> {
        let n = self.val.len();
        if style == 0 {
            return (self.base..n).collect();
        }
        let mut done = vec![false; n];
        done[..self.base].fill(true);
        let mut out = Vec::with_capacity(n - self.base);
        let mut deg = vec![1usize; n];
        for k in self.base..n {
            let [a, b] = self.inputs[k];
            deg[k] = deg[a].max(deg[b]) + usize::from(deg[a] == deg[b]);
        }
        fn dfs(
            g: &Graph,
            i: usize,
            style: usize,
            deg: &[usize],
            done: &mut [bool],
            out: &mut Vec<usize>,
        ) {
            if done[i] {
                return;
            }
            done[i] = true;
            let [mut a, mut b] = g.inputs[i];
            if match style % 4 {
                0 => deg[a] < deg[b],
                1 => a > b,
                2 => a < b,
                _ => deg[a] > deg[b],
            } {
                std::mem::swap(&mut a, &mut b);
            }
            dfs(g, a, style, deg, done, out);
            dfs(g, b, style, deg, done, out);
            out.push(i);
        }
        let mut roots: Vec<usize> = (self.base..n).filter(|&i| self.target[i]).collect();
        match style / 4 {
            0 => (),
            1 => roots.reverse(),
            2 => roots.sort_unstable_by_key(|&i| std::cmp::Reverse(deg[i])),
            3 => roots.sort_unstable_by_key(|&i| self.val[i]),
            _ => roots.sort_by_key(|&i| hash((i as u64).wrapping_mul(style as u64))),
        }
        for i in roots {
            dfs(self, i, style, &deg, &mut done, &mut out);
        }
        out
    }
}

const EMPTY: usize = usize::MAX;
struct Alloc<'a> {
    g: &'a Graph,
    d: &'a [E],
    whereis: Vec<usize>,
    reg: [usize; 48],
    need: Vec<Vec<usize>>,
    out: Program,
    cap: usize,
}
impl Alloc<'_> {
    fn emit(&mut self, i: usize, pin: u64, top: bool) -> Option<usize> {
        if self.whereis[i] != EMPTY {
            return Some(self.whereis[i]);
        }
        if i < self.g.base || self.out.len() >= self.cap {
            return None;
        }
        let [a, b] = self.g.inputs[i];
        let x = self.emit(a, pin, false)?;
        let y = self.emit(b, pin | (1u64 << x), false)?;
        if top {
            self.need[a].pop();
            self.need[b].pop();
        }
        // Farthest next use for the specified trace. Initial values with future
        // readers cannot be recomputed and therefore remain pinned.
        let mut best = None;
        let mut far = 0;
        for (r, &k) in self.reg.iter().enumerate() {
            if pin >> r & 1 != 0 {
                continue;
            }
            if k == EMPTY || self.need[k].is_empty() {
                best = Some(r);
                break;
            }
            if k < self.g.base {
                continue;
            }
            let next = *self.need[k].last().unwrap();
            if next >= far {
                far = next;
                best = Some(r);
            }
        }
        let z = best?;
        if self.reg[z] != EMPTY {
            self.whereis[self.reg[z]] = EMPTY;
        }
        self.whereis[i] = z;
        self.reg[z] = i;
        self.out
            .push(Inst(self.d[i - self.g.base].op, x as u8, y as u8, z as u8));
        Some(z)
    }
}
pub fn compile(p: &Puzzle, d: &[E], cap: usize) -> Option<Program> {
    if d.len() >= cap {
        return None;
    }
    for e in d {
        if evaluate(e.op, e.a, e.b, p.value_limit) != Some(e.v) {
            return None;
        }
    }
    let g = Graph::new(p, d);
    let mut best = None;
    let mut stop = cap;
    let mut prev = Vec::new();
    for style in 0..58 {
        let order = match style {
            0 => g.order(0),
            1 => g.adjust_pressure(g.order(0)),
            2..=28 => g.adjust_pressure(g.compact(style - 2)),
            _ => g.order(style - 28),
        };
        if style != 0 && order == prev {
            continue;
        }
        let mut a = Alloc {
            g: &g,
            d,
            whereis: vec![EMPTY; g.val.len()],
            reg: [EMPTY; 48],
            need: vec![Vec::new(); g.val.len()],
            out: Vec::with_capacity(cap.min(4096)),
            cap: stop,
        };
        for r in 0..g.base {
            a.whereis[r] = r;
            a.reg[r] = r;
        }
        for (step, &i) in order.iter().enumerate().rev() {
            for j in g.inputs[i] {
                a.need[j].push(step);
            }
        }
        let mut ok = true;
        for &i in &order {
            if a.emit(i, 0, true).is_none() || a.out.len() >= stop {
                ok = false;
                break;
            }
        }
        prev = order;
        if ok && verify(p, &a.out, Coverage::default()).is_ok() {
            stop = a.out.len();
            best = Some(a.out);
            if stop == d.len() {
                break;
            }
        }
    }
    best
}

// Topological list scheduling. Delay producers with distant uses, advance
// instructions whose inputs can die together, and preserve the incumbent's
// relative order whenever the projected pressure is equal.
impl Graph {
    fn compact(&self, style: usize) -> Vec<usize> {
        let n = self.val.len();
        let mut refs = self.uses.clone();
        let mut ready = Vec::new();
        let mut users = vec![Vec::<usize>::new(); n];
        let mut pending = vec![0u8; n];
        for i in self.base..n {
            refs[i] -= usize::from(self.target[i]);
            for j in self.inputs[i] {
                if j >= self.base {
                    pending[i] += 1;
                    users[j].push(i)
                }
            }
            if pending[i] == 0 {
                ready.push(i)
            }
        }
        let mut order = Vec::with_capacity(n - self.base);
        let weight = [3, 8, 16, 24, 40, 64, 100, 200, 500][style % 9];
        while !ready.is_empty() {
            let mut best = (usize::MAX, 0);
            for (j, &i) in ready.iter().enumerate() {
                let [a, b] = self.inputs[i];
                let deaths = if a == b {
                    usize::from(refs[a] == 2)
                } else {
                    usize::from(refs[a] == 1) + usize::from(refs[b] == 1)
                };
                let pressure = 2 - deaths + usize::from(refs[i] > 0);
                let mut score = i + weight * pressure;
                if style >= 9 {
                    score += users[i].first().copied().unwrap_or(i).saturating_sub(i) / 2;
                }
                if style >= 18 {
                    score += hash((i as u64 + 1) * style as u64) as usize % 31
                }
                best = best.min((score, j));
            }
            let i = ready.swap_remove(best.1);
            order.push(i);
            for j in self.inputs[i] {
                refs[j] -= 1;
            }
            for &j in &users[i] {
                pending[j] -= 1;
                if pending[j] == 0 {
                    ready.push(j)
                }
            }
        }
        debug_assert_eq!(order.len(), n - self.base);
        order
    }
    // Move one definition across its high-pressure interval. The inputs'
    // last uses have to be recomputed, because moving a definition can extend
    // either operand as well as shorten its output.
    fn adjust_pressure(&self, mut order: Vec<usize>) -> Vec<usize> {
        let n = self.val.len();
        let mut pos = vec![0; n];
        let mut first = vec![n; n];
        let mut last = vec![0; n];
        let mut height = vec![0isize; n + 1];
        for _ in 0..14 {
            first.fill(n);
            last.fill(0);
            height.fill(0);
            for (j, &i) in order.iter().enumerate() {
                let t = j + self.base;
                pos[i] = t;
                for u in self.inputs[i] {
                    first[u] = first[u].min(t);
                    last[u] = t;
                }
            }
            for i in 0..n {
                height[pos[i]] += 1;
                height[last[i].max(pos[i]) + 1] -= 1;
                // A last-use register can be overwritten after both reads.
                if last[i] > pos[i] {
                    height[last[i]] -= 1;
                    height[last[i] + 1] += 1;
                }
            }
            for i in 1..n {
                height[i] += height[i - 1]
            }
            let Some(peak) = (self.base..n).max_by_key(|&j| height[j]) else {
                break;
            };
            if height[peak] <= 48 {
                break;
            }
            let mut best = (0isize, 0usize, 0usize);
            for i in self.base..n {
                let [a, b] = self.inputs[i];
                let old = pos[i];
                if old <= peak && first[i] > peak && first[i] < n {
                    let mut gain = 0;
                    for k in old..first[i] - 1 {
                        let cost = isize::from(last[a] <= k) + isize::from(a != b && last[b] <= k);
                        gain += (1 - cost) * (1 + (height[k] - 44).max(0).pow(3));
                        if k >= peak && gain > best.0 {
                            best = (gain, old, k + 1)
                        }
                    }
                }
                if old > peak {
                    let start = pos[a].max(pos[b]).max(self.base - 1) + 1;
                    if start > peak {
                        continue;
                    }
                    let mut gain = 0;
                    for k in (start..old).rev() {
                        let drop = isize::from(last[a] == old && first[a] == old)
                            + isize::from(a != b && last[b] == old && first[b] == old);
                        gain += (drop - isize::from(last[i] > 0))
                            * (1 + (height[k] - 44).max(0).pow(3));
                        if k <= peak && gain > best.0 {
                            best = (gain, old, k)
                        }
                    }
                }
            }
            if best.0 <= 0 {
                break;
            }
            let i = order.remove(best.1 - self.base);
            order.insert(best.2 - self.base, i);
        }
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn case(start: Vec<u64>, targets: Vec<u64>) -> Puzzle {
        Puzzle {
            id: "unit".into(),
            starting_values: start,
            targets,
            value_limit: 1_000_000,
            family: None,
        }
    }
    #[test]
    fn slice_and_reject_cycles() {
        let p = case(vec![2, 3], vec![6, 9]);
        let d = vec![E::new(2, Mul, 3), E::new(2, Add, 2), E::new(6, Add, 3)];
        assert_eq!(trim(&p, &d).unwrap().len(), 2);
        assert!(patch(&p, &d, &[E::new(9, Sub, 3)]).is_none());
    }
    #[test]
    fn pressure_scheduler_avoids_spill() {
        let p = case(vec![1, 1000], (2000..2054).collect());
        let mut d = vec![];
        for i in 1001..1054 {
            d.push(E::new(i - 1, Add, 1));
        }
        for i in 1000..1054 {
            d.push(E::new(i, Add, 1000));
        }
        let result = compile(&p, &d, 500).unwrap();
        assert_eq!(result.len(), d.len());
        verify(&p, &result, Coverage::default()).unwrap();
    }
    #[test]
    fn exact_cap() {
        let p = case(vec![2], vec![4]);
        let q = vec![E::new(2, Mul, 2)];
        assert!(compile(&p, &q, 1).is_none());
        assert_eq!(compile(&p, &q, 2).unwrap().len(), 1);
    }
}
