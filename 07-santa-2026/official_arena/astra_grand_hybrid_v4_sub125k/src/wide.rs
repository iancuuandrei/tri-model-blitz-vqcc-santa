//! Search a larger supply of paid operands, retaining only witnesses
//! that can be compiled and issued on the actual 48-register VM.
use super::*;
use crate::{factor, pivot};

struct Two {
    d: Dict,
    table: Vec<u64>,
    mask: usize,
}
impl Two {
    fn new(g: &Graph, limit: V, seed: V, width: usize) -> Self {
        let mut order: Vec<usize> = (0..g.s.len()).collect();
        order.sort_by_cached_key(|&i| {
            let x = g.s[i].z;
            Reverse((
                g.uses[i].min(4) as i32 * 12 + (mix(x ^ seed) % 42) as i32
                    - (bits(x).abs_diff(17) as i32 * 3),
                x,
            ))
        });
        let bank: Vec<_> = order.iter().map(|&i| g.s[i].z).collect();
        let d = Dict::new(&bank, limit, 1);
        assert!(d.n < 512 && d.end1 < 1 << 19);
        let take = (62 + width * 5).min(d.n).min(127);
        let size = if take >= 92 {
            1 << 22
        } else if take >= 63 {
            1 << 21
        } else {
            1 << 19
        };
        let mask = size - 1;
        let mut table = vec![0u64; size];
        // Direct mapped, with a second lane. Missing entries discard
        // opportunities only. All candidate arithmetic is checked on lookup.
        for (i, p) in d.values[d.n..].iter().enumerate() {
            if p.prev as usize >= take || p.b as usize >= take {
                continue;
            }
            let x = p.z;
            for (j, &y) in bank[..take].iter().enumerate() {
                let mut add = |z: V, op: V| {
                    if z < 2048 || z > limit {
                        return;
                    }
                    let hash = mix(z);
                    let h = (hash as usize) & mask;
                    let code = (hash & 0xffff_ffff_0000_0000)
                        | ((i + d.n) as V) << 12
                        | (j as V) << 3
                        | op;
                    if table[h] == 0 || table[h] >> 32 == hash >> 32 {
                        table[h] = code
                    } else {
                        table[h ^ 1] = code
                    }
                };
                add(x + y, 1);
                add(x.abs_diff(y), if x > y { 2 } else { 3 });
                if let Some(z) = x.checked_mul(y) {
                    add(z, 4)
                }
                if x % y == 0 {
                    add(x / y, 5)
                }
            }
        }
        Self { d, table, mask }
    }
    #[inline]
    fn pair(&self, x: V) -> Option<(usize, Step)> {
        if x < 2048 {
            return None;
        }
        let hash = mix(x);
        let h = (hash as usize) & self.mask;
        for pos in [h, h ^ 1] {
            let z = self.table[pos];
            if z == 0 || z >> 32 != hash >> 32 {
                continue;
            }
            let a = (z as u32 >> 12) as usize;
            let b = ((z >> 3) & 511) as usize;
            let (u, v) = (self.d.values[a].z, self.d.values[b].z);
            let e = match z & 7 {
                1 => plus(u, v),
                2 => minus(u, v),
                3 => minus(v, u),
                4 => mul(u, v),
                5 => div(u, v),
                _ => unreachable!(),
            };
            if e.z == x {
                return Some((a, e));
            }
        }
        None
    }
    #[inline]
    fn depth(&self, x: V) -> usize {
        if let Some(a) = self.d.get(x) {
            self.d.values[a].depth as usize
        } else if self.pair(x).is_some() {
            2
        } else {
            99
        }
    }
    fn emit(&self, x: V, seq: &mut Vec<Step>) -> bool {
        if let Some(a) = self.d.get(x) {
            self.d.emit(a, seq);
            true
        } else if let Some((a, e)) = self.pair(x) {
            self.d.emit(a, seq);
            seq.push(e);
            true
        } else {
            false
        }
    }
}
#[derive(Clone)]
struct State {
    idx: usize,
    t: V,
    tail: Vec<Step>,
    cost: usize,
}
struct Hunt<'a> {
    g: &'a Graph,
    two: &'a Two,
    jobs: &'a [Job],
    out: Vec<Proposal>,
    queue: Vec<State>,
    seen: Vec<Map<usize>>,
    width: usize,
}
impl Hunt<'_> {
    fn offer(
        &mut self,
        st: &State,
        x: V,
        extra: usize,
        expand: bool,
        make: impl FnOnce(&mut Vec<Step>),
    ) {
        let job = &self.jobs[st.idx];
        if x == 0 || x > self.two.d.limit || extra > st.cost {
            return;
        }
        let left = st.cost - extra;
        let grow = expand
            && left >= 3
            && x > 1000
            && bits(x) + 5 * extra as u32 <= bits(st.t) + 1
            && self.seen[st.idx].get(&x).is_none_or(|&r| r < left);
        let hit = self.two.depth(x) <= left;
        if !hit && !grow {
            return;
        }
        let mut seq = Vec::with_capacity(12);
        if hit {
            self.two.emit(x, &mut seq);
        }
        let n = seq.len();
        make(&mut seq);
        seq.extend_from_slice(&st.tail);
        if hit {
            save(self.g, job, &seq, &mut self.out)
        }
        if grow && !hit {
            // A backward state is viable only if its suffix consumes no
            // unavailable value except the quotient yet to be constructed.
            if seq[n..].iter().any(|e| {
                [e.a, e.b].iter().any(|&v| {
                    v != x
                        && self.g.ids.get(&v).is_some_and(|&a| job.cut.blocked[a])
                        && !seq[n..].iter().any(|a| a.z == v)
                })
            }) {
                return;
            }
            self.seen[st.idx].insert(x, left);
            self.queue.push(State {
                idx: st.idx,
                t: x,
                tail: seq[n..].to_vec(),
                cost: left,
            })
        }
    }
    /// Shift the requested value by real operands, then try the standard
    /// small-integer divisor library. Unlike the independent forward build
    /// the expansion here can consume a value from a later target's cone.
    fn factors(&mut self, st: &State, s: &mut Counts) {
        let t = st.t;
        let d = &self.two.d;
        let job = &self.jobs[st.idx];
        if st.cost < 4 {
            return;
        }
        let k = if st.tail.is_empty() && st.cost >= 6 {
            d.n
        } else {
            SIZE.min(d.n)
        };
        for j in 0..=k {
            let b = if j == k { 0 } else { d.values[j].z };
            if b != 0 && job.cut.blocked[self.g.ids[&b]] {
                continue;
            }
            for z in [t.abs_diff(b), if b > 0 { t + b } else { 0 }] {
                if z < 4 || z > d.limit {
                    continue;
                }
                s.shifts += 1;
                let bcost = usize::from(b != 0);
                let adj = if b == 0 {
                    None
                } else if z == t + b {
                    Some(minus(z, b))
                } else if b > t {
                    Some(minus(b, z))
                } else {
                    Some(plus(z, b))
                };
                for a in factor::divisors(z, z.isqrt()) {
                    if a < 2 || a == z {
                        continue;
                    }
                    let q = z / a;
                    for (m, x) in [(a, q), (q, a)] {
                        if m < 16 || x <= 1 {
                            continue;
                        }
                        let cost = self.two.depth(m) + 1 + bcost;
                        if cost > st.cost {
                            continue;
                        }
                        s.hits += 1;
                        self.offer(st, x, cost, true, |seq| {
                            self.two.emit(m, seq);
                            seq.push(mul(m, x));
                            seq.extend(adj)
                        });
                    }
                }
            }
        }
    }
    fn near(&mut self, st: &State, expand: bool) {
        let d = &self.two.d;
        if st.cost < 3 {
            return;
        }
        let cap = if st.tail.is_empty() {
            d.end1
        } else {
            (d.n + 1600).min(d.end1)
        };
        for (i, m) in d.values[..cap].iter().enumerate() {
            if m.z < 32 || m.z >= st.t {
                continue;
            }
            for q in [st.t / m.z, st.t / m.z + 1] {
                let z = q * m.z;
                if z > d.limit || q < 2 {
                    continue;
                }
                let r = z.abs_diff(st.t);
                let cost = m.depth as usize + 1 + if r == 0 { 0 } else { 1 + self.two.depth(r) };
                if cost > st.cost {
                    continue;
                }
                self.offer(st, q, cost, expand, |seq| {
                    d.emit(i, seq);
                    seq.push(mul(m.z, q));
                    if r != 0 {
                        self.two.emit(r, seq);
                        seq.push(shift(z, st.t as i64 - z as i64))
                    }
                });
            }
        }
    }
    fn congruences(&mut self, states: &[State], expand: bool, full: bool) {
        let d = &self.two.d;
        let mut bucket = vec![u32::MAX; 32768];
        let mut chain = vec![0; d.end1];
        let mut residues = vec![0; d.end1];
        for m in &d.values[..d.n] {
            let m = m.z;
            if m < 48 {
                continue;
            }
            let a = self.g.ids[&m];
            let n = if full && m >= 400 && m <= 1 << 27 {
                d.end1
            } else {
                d.n
            };
            let mask = (m as usize).min(bucket.len()).next_power_of_two() - 1;
            bucket[..=mask].fill(u32::MAX);
            for (i, e) in d.values[..n].iter().enumerate().rev() {
                let r = e.z % m;
                let h = r as usize & mask;
                chain[i] = bucket[h];
                residues[i] = r;
                bucket[h] = i as u32;
            }
            for st in states {
                let job = &self.jobs[st.idx];
                if st.cost < 2 || job.cut.blocked[a] {
                    continue;
                }
                let t = st.t;
                let rem = t % m;
                if rem == 0 {
                    self.offer(st, t / m, 1, expand, |seq| seq.push(mul(t / m, m)))
                }
                for (r, add) in [(rem, false), (if rem == 0 { 0 } else { m - rem }, true)] {
                    let mut cur = bucket[r as usize & mask];
                    while cur != u32::MAX {
                        let j = cur as usize;
                        cur = chain[j];
                        let b = d.values[j];
                        let cost = b.depth as usize + 2;
                        if cost > st.cost {
                            break;
                        }
                        if residues[j] != r {
                            continue;
                        }
                        let z = if add { t + b.z } else { t.abs_diff(b.z) };
                        if z == 0 || z > d.limit {
                            continue;
                        }
                        self.offer(st, z / m, cost, expand && m >= 192, |seq| {
                            d.emit(j, seq);
                            seq.push(mul(z / m, m));
                            seq.push(if add {
                                minus(z, b.z)
                            } else if t > b.z {
                                plus(z, b.z)
                            } else {
                                minus(b.z, z)
                            })
                        });
                    }
                }
            }
        }
    }
    fn shrink(&mut self, limit: usize) -> Vec<State> {
        self.queue
            .sort_unstable_by_key(|e| (e.idx, bits(e.t) as i32 - 7 * e.cost as i32, e.t));
        let mut kept = vec![0usize; self.jobs.len()];
        self.queue.retain(|e| {
            kept[e.idx] += 1;
            kept[e.idx] <= limit
        });
        std::mem::take(&mut self.queue)
    }
}
pub fn run(p: &Puzzle, start: &Prog, s: &mut Counts, seed: V, width: usize, rounds: usize) -> Prog {
    if p.family == "tiny" {
        return start.clone();
    }
    let g = Graph::compact(p, &decode(p, start).unwrap());
    let mut jobs = vec![];
    for i in g.n..g.s.len() {
        let cut = g.cut(&[i]);
        if cut.saved >= 4 || cut.saved >= 3 && (g.goal[i] || g.uses[i] > 1) {
            jobs.push(Job { i, cut })
        }
    }
    if jobs.is_empty() {
        return start.clone();
    }
    let two = Two::new(&g, p.l, seed, width);
    let mut h = Hunt {
        g: &g,
        two: &two,
        jobs: &jobs,
        out: vec![],
        queue: vec![],
        seen: vec![Map::default(); jobs.len()],
        width,
    };
    let mut all = vec![];
    for (i, j) in jobs.iter().enumerate() {
        let t = g.s[j.i].z;
        let st = State {
            idx: i,
            t,
            tail: vec![],
            cost: j.cut.saved,
        };
        h.factors(&st, s);
        h.near(&st, true);
        all.push(st);
        if j.cut.saved >= 5 {
            let mut offsets: Vec<_> =
                g.s.iter()
                    .enumerate()
                    .filter(|(k, e)| !j.cut.blocked[*k] && e.z >= t / 8 && e.z < 2 * t)
                    .map(|(_, e)| e.z)
                    .collect();
            offsets.sort_unstable_by_key(|&v| v.abs_diff(t));
            for (n, v) in offsets.into_iter().take(h.width).enumerate() {
                let x = t.abs_diff(v);
                let extra = State {
                    idx: i,
                    t: x,
                    cost: j.cut.saved - 1,
                    tail: vec![if t > v { plus(x, v) } else { minus(v, x) }],
                };
                if n == 0 && j.cut.saved >= 6 {
                    h.factors(&extra, s)
                }
                all.push(extra)
            }
        }
    }
    h.congruences(&all, true, true);
    let shifted = h.shrink(width * 2);
    for a in &shifted {
        h.near(a, false)
    }
    h.congruences(&shifted, true, true);
    let deep = h.shrink(width);
    h.congruences(&deep, false, false);
    let donors: Vec<_> = h.out.iter().take(350).map(|e| e.seq.clone()).collect();
    let mut best = apply(p, start, &g, h.out, s);
    if !donors.is_empty() && rounds > 0 {
        best = pivot::improve(p, &best, &donors, s, seed, width, rounds);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wide_checked_witnesses() {
        let start = vec![43, 101, 303, 611, 853, 957, 1723];
        let p = Puzzle {
            start: start.clone(),
            t: vec![],
            l: 10u64.pow(12),
            idx: 0,
            family: "test".into(),
            id: "test".into(),
        };
        let g = Graph::from(&p, &[]);
        let two = Two::new(&g, p.l, 7723, 2);
        let mut hits = 0;
        for &a in &start {
            for &b in &start {
                for &c in &start {
                    let z = a * b + c;
                    let mut steps = vec![];
                    if two.emit(z, &mut steps) {
                        let mut live: Set = start.iter().copied().collect();
                        for e in steps {
                            assert!(live.contains(&e.a) && live.contains(&e.b));
                            assert_eq!(arith(e.a, e.op, e.b, p.l), Some(e.z));
                            live.insert(e.z);
                        }
                        assert!(live.contains(&z));
                        hits += 1
                    }
                }
            }
        }
        assert!(hits > 200)
    }
}
