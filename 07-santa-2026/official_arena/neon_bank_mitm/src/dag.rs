//! Upgraded SSA DAG, value-numbering, dead-code elimination, register-pressure-aware scheduler,
//! plus ultra-fast open-addressing hash map, Bloom filter, and exact Barrett fast divider.

use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate};
use std::collections::HashMap;

#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Compact open-addressing u64 -> V map (key 0 is reserved as empty slot,
/// safe since all Elf Calculator values are strictly positive >= 1).
#[derive(Clone)]
pub struct FastU64Map<V: Copy + Default> {
    keys: Vec<u64>,
    vals: Vec<V>,
    mask: usize,
    len: usize,
}

impl<V: Copy + Default> FastU64Map<V> {
    pub fn with_capacity(cap: usize) -> Self {
        let size = (cap.max(16) * 2).next_power_of_two();
        Self {
            keys: vec![0; size],
            vals: vec![V::default(); size],
            mask: size - 1,
            len: 0,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn contains(&self, key: u64) -> bool {
        if key == 0 {
            return false;
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let k = unsafe { *self.keys.get_unchecked(idx) };
            if k == key {
                return true;
            }
            if k == 0 {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub fn get(&self, key: u64) -> Option<V> {
        if key == 0 {
            return None;
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let k = unsafe { *self.keys.get_unchecked(idx) };
            if k == key {
                return Some(unsafe { *self.vals.get_unchecked(idx) });
            }
            if k == 0 {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn insert_if_absent(&mut self, key: u64, val: V) -> bool {
        debug_assert!(key != 0);
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return false;
            }
            if k == 0 {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn insert(&mut self, key: u64, val: V) {
        debug_assert!(key != 0);
        if (self.len + 1) * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (mix64(key) as usize) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                self.vals[idx] = val;
                return;
            }
            if k == 0 {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    fn grow(&mut self) {
        let new_size = self.keys.len() * 2;
        let new_mask = new_size - 1;
        let mut new_keys = vec![0u64; new_size];
        let mut new_vals = vec![V::default(); new_size];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != 0 {
                let mut idx = (mix64(k) as usize) & new_mask;
                while new_keys[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, V)> + '_ {
        self.keys
            .iter()
            .zip(self.vals.iter())
            .filter_map(|(&k, &v)| (k != 0).then_some((k, v)))
    }
}

/// Exact fast divider for all u64 dividends n and divisors d >= 2.
#[derive(Clone, Copy, Debug)]
pub struct FastDiv {
    pub d: u64,
    inv: u64, // floor(2^64 / d)
}

impl FastDiv {
    #[inline(always)]
    pub fn new(d: u64) -> Self {
        debug_assert!(d >= 2);
        let inv = ((1u128 << 64) / d as u128) as u64;
        Self { d, inv }
    }

    #[inline(always)]
    pub fn div_rem(self, n: u64) -> (u64, u64) {
        let mut q = ((n as u128 * self.inv as u128) >> 64) as u64;
        let mut r = n - q * self.d;
        if r >= self.d {
            r -= self.d;
            q += 1;
        }
        (q, r)
    }

    #[inline(always)]
    pub fn rem(self, n: u64) -> u64 {
        let q = ((n as u128 * self.inv as u128) >> 64) as u64;
        let r = n - q * self.d;
        if r >= self.d { r - self.d } else { r }
    }
}

/// Fast 2-hash Bloom filter fitting in L1/L2 cache.
#[derive(Clone)]
pub struct FastBloom {
    bits: Vec<u64>,
    mask: usize,
}

impl FastBloom {
    pub fn new(expected_items: usize) -> Self {
        let nbits = (expected_items.max(64) * 16).next_power_of_two();
        Self {
            bits: vec![0u64; nbits / 64],
            mask: nbits - 1,
        }
    }

    #[inline(always)]
    pub fn insert(&mut self, key: u64) {
        let h = mix64(key);
        let b1 = (h as usize) & self.mask;
        let b2 = ((h >> 32) as usize) & self.mask;
        self.bits[b1 >> 6] |= 1u64 << (b1 & 63);
        self.bits[b2 >> 6] |= 1u64 << (b2 & 63);
    }

    #[inline(always)]
    pub fn might_contain(&self, key: u64) -> bool {
        if key == 0 {
            return false;
        }
        let h = mix64(key);
        let b1 = (h as usize) & self.mask;
        let w1 = unsafe { *self.bits.get_unchecked(b1 >> 6) };
        if (w1 & (1u64 << (b1 & 63))) == 0 {
            return false;
        }
        let b2 = ((h >> 32) as usize) & self.mask;
        let w2 = unsafe { *self.bits.get_unchecked(b2 >> 6) };
        (w2 & (1u64 << (b2 & 63))) != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Expr(pub Op, pub u64, pub u64);

impl Expr {
    #[inline(always)]
    pub fn value(self, limit: u64) -> Option<u64> {
        evaluate(self.0, self.1, self.2, limit)
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    val: u64,
    deps: Option<(Op, usize, usize)>,
}

#[derive(Clone)]
pub struct Dag<'a> {
    pub p: &'a Puzzle,
    nodes: Vec<Node>,
    ids: HashMap<u64, usize>,
}

impl<'a> Dag<'a> {
    pub fn new(p: &'a Puzzle) -> Self {
        let mut dag = Self {
            p,
            nodes: Vec::with_capacity(256),
            ids: HashMap::with_capacity(256),
        };
        for &val in &p.starting_values {
            dag.ids.entry(val).or_insert(dag.nodes.len());
            dag.nodes.push(Node { val, deps: None });
        }
        dag
    }

    #[inline]
    pub fn has(&self, val: u64) -> bool {
        self.ids.contains_key(&val)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.nodes.iter().map(|n| n.val)
    }

    pub fn push(&mut self, e: Expr) -> Option<u64> {
        let v = e.value(self.p.value_limit)?;
        if self.ids.contains_key(&v) {
            return Some(v);
        }
        let a = *self.ids.get(&e.1)?;
        let b = *self.ids.get(&e.2)?;
        let idx = self.nodes.len();
        self.nodes.push(Node {
            val: v,
            deps: Some((e.0, a, b)),
        });
        self.ids.insert(v, idx);
        Some(v)
    }

    pub fn one(&mut self) -> Option<u64> {
        if self.has(1) {
            Some(1)
        } else {
            let x = self.p.starting_values[0];
            self.push(Expr(Op::Div, x, x))
        }
    }

    pub fn expressions(&self) -> Vec<(u64, Expr)> {
        self.nodes
            .iter()
            .filter_map(|n| {
                let (op, a, b) = n.deps?;
                Some((n.val, Expr(op, self.nodes[a].val, self.nodes[b].val)))
            })
            .collect()
    }

    pub fn lift(p: &'a Puzzle, prog: &[Inst]) -> Option<Self> {
        let mut dag = Self::new(p);
        let mut regs = [0u64; REGISTERS];
        regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
        for &Inst(op, a, b, c) in prog {
            let av = *regs.get(a as usize)?;
            let bv = *regs.get(b as usize)?;
            let expr = Expr(op, av, bv);
            let v = dag.push(expr)?;
            *regs.get_mut(c as usize)? = v;
        }
        Some(dag)
    }

    /// Collect the exact reachable subgraph needed for all targets.
    fn reachable_nodes(&self) -> Option<Vec<bool>> {
        let mut vis = vec![false; self.nodes.len()];
        let mut stack = Vec::new();
        for &t in &self.p.targets {
            let &root = self.ids.get(&t)?;
            if !vis[root] {
                vis[root] = true;
                stack.push(root);
            }
        }
        while let Some(u) = stack.pop() {
            if let Some((_, a, b)) = self.nodes[u].deps {
                if !vis[a] {
                    vis[a] = true;
                    stack.push(a);
                }
                if !vis[b] {
                    vis[b] = true;
                    stack.push(b);
                }
            }
        }
        Some(vis)
    }

    /// DFS postorder with target ordering permutation.
    fn dfs_order(&self, target_order: &[u64]) -> Option<Vec<usize>> {
        let mut visited = vec![false; self.nodes.len()];
        let mut order = Vec::new();
        let mut stack = Vec::new();
        for &v in target_order {
            let &root = self.ids.get(&v)?;
            stack.push((root, false));
            while let Some((i, done)) = stack.pop() {
                if done {
                    order.push(i);
                    continue;
                }
                if visited[i] {
                    continue;
                }
                visited[i] = true;
                if let Some((_, a, b)) = self.nodes[i].deps {
                    stack.push((i, true));
                    stack.push((b, false));
                    stack.push((a, false));
                }
            }
        }
        Some(order)
    }

    /// Greedy register-pressure-minimizing topological scheduler with configurable tie-breaking mode:
    /// mode 0: standard min-delta, leaf-first, lowest rem_uses
    /// mode 1: min-delta, preserve original insertion order `i` (preserves incumbent schedules!)
    /// mode 2: min-delta, highest `i` first (LIFO / completes active target cone before opening new ones!)
    /// mode 3: strict leaf/cone completion (prefer lowest rem_uses first, then min-delta)
    pub fn min_pressure_order_mode(&self, mode: u8) -> Option<Vec<usize>> {
        let vis = self.reachable_nodes()?;
        let n = self.nodes.len();
        let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut in_deg = vec![0usize; n];
        let mut rem_uses = vec![0usize; n];
        let mut total_ops = 0usize;

        for i in 0..n {
            if !vis[i] {
                continue;
            }
            if let Some((_, a, b)) = self.nodes[i].deps {
                total_ops += 1;
                rem_uses[a] += 1;
                rem_uses[b] += 1;
                if self.nodes[a].deps.is_some() {
                    in_deg[i] += 1;
                    out_edges[a].push(i);
                }
                if b != a && self.nodes[b].deps.is_some() {
                    in_deg[i] += 1;
                    out_edges[b].push(i);
                }
            }
        }

        let mut ready: Vec<usize> = (0..n)
            .filter(|&i| vis[i] && self.nodes[i].deps.is_some() && in_deg[i] == 0)
            .collect();
        let mut order = Vec::with_capacity(total_ops);

        while !ready.is_empty() {
            let mut best_pos = 0;
            let mut best_key = (i32::MAX, usize::MAX, usize::MAX);
            for (pos, &i) in ready.iter().enumerate() {
                let (_, a, b) = self.nodes[i].deps.unwrap();
                let freed = if a == b {
                    i32::from(rem_uses[a] == 2)
                } else {
                    i32::from(rem_uses[a] == 1) + i32::from(rem_uses[b] == 1)
                };
                let keeps = i32::from(rem_uses[i] > 0);
                let delta = keeps - freed;
                let key = match mode {
                    0 => (delta, rem_uses[i], i),
                    1 => (delta, i, rem_uses[i]),
                    2 => (delta, rem_uses[i], usize::MAX - i),
                    _ => (if rem_uses[i] == 0 { -10 } else { delta }, rem_uses[i], usize::MAX - i),
                };
                if key < best_key {
                    best_key = key;
                    best_pos = pos;
                }
            }
            let u = ready.swap_remove(best_pos);
            order.push(u);
            let (_, a, b) = self.nodes[u].deps.unwrap();
            rem_uses[a] -= 1;
            rem_uses[b] -= 1;
            for &v in &out_edges[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.push(v);
                }
            }
        }
        if order.len() == total_ops {
            Some(order)
        } else {
            None
        }
    }

    pub fn node_val(&self, idx: usize) -> u64 {
        self.nodes[idx].val
    }

    fn allocate(&self, order: &[usize]) -> Option<Program> {
        if order.len() > MAX_OPS {
            return None;
        }
        let mut uses = vec![0usize; self.nodes.len()];
        for &i in order {
            let (_, a, b) = self.nodes[i].deps?;
            uses[a] += 1;
            uses[b] += 1;
        }
        let mut loc = vec![u8::MAX; self.nodes.len()];
        let mut free = (1u64 << REGISTERS) - 1;
        for i in 0..self.p.starting_values.len() {
            loc[i] = i as u8;
            if uses[i] > 0 {
                free &= !(1u64 << i);
            }
        }
        let mut prog = Vec::with_capacity(order.len());
        for &i in order {
            let (op, a, b) = self.nodes[i].deps?;
            let ra = loc[a];
            let rb = loc[b];
            if ra == u8::MAX || rb == u8::MAX {
                return None;
            }
            uses[a] -= 1;
            if uses[a] == 0 {
                free |= 1u64 << ra;
            }
            uses[b] -= 1;
            if uses[b] == 0 {
                free |= 1u64 << rb;
            }
            if free == 0 {
                return None;
            }
            let dst = free.trailing_zeros() as u8;
            loc[i] = dst;
            if uses[i] != 0 {
                free &= !(1u64 << dst);
            }
            prog.push(Inst(op, ra, rb, dst));
        }
        Some(prog)
    }

    pub fn schedule(&self) -> Option<Program> {
        // 1. Insertion order of reachable nodes (ultra-fast if incumbent order already fits!)
        let vis = self.reachable_nodes()?;
        let ins_order: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| vis[i] && self.nodes[i].deps.is_some())
            .collect();
        if let Some(prog) = self.allocate(&ins_order) {
            return Some(prog);
        }
        // 2. Four complementary min-pressure topological orders!
        for mode in 0..4u8 {
            if let Some(ord) = self.min_pressure_order_mode(mode)
                && let Some(prog) = self.allocate(&ord)
            {
                return Some(prog);
            }
        }
        // 3. Forward and reverse DFS orders
        if let Some(ord) = self.dfs_order(&self.p.targets)
            && let Some(prog) = self.allocate(&ord)
        {
            return Some(prog);
        }
        let mut rev = self.p.targets.clone();
        rev.reverse();
        if let Some(ord) = self.dfs_order(&rev)
            && let Some(prog) = self.allocate(&ord)
        {
            return Some(prog);
        }
        None
    }
}

/// Remove dead instructions & merge duplicate values from an arbitrary verified program.
pub fn compact_program(p: &Puzzle, prog: &[Inst]) -> Program {
    if let Some(dag) = Dag::lift(p, prog)
        && let Some(compacted) = dag.schedule()
        && compacted.len() < prog.len()
        && referee::verify(p, &compacted, Coverage::InitialAndWrites).is_ok()
    {
        return compacted;
    }
    prog.to_vec()
}

/// Quick helper: check if `val` can be obtained in 1 op from `avail`.
pub fn direct_from_map(val: u64, avail: &FastU64Map<u8>, vals: &[u64], limit: u64) -> Option<Expr> {
    if val == 1 && !vals.is_empty() {
        return Some(Expr(Op::Div, vals[0], vals[0]));
    }
    for &k in vals {
        if val > k && avail.contains(val - k) {
            return Some(Expr(Op::Add, val - k, k));
        }
        if val + k <= limit && avail.contains(val + k) {
            return Some(Expr(Op::Sub, val + k, k));
        }
        if k > val && avail.contains(k - val) {
            return Some(Expr(Op::Sub, k, k - val));
        }
        if k > 1 && val.is_multiple_of(k) && avail.contains(val / k) {
            return Some(Expr(Op::Mul, val / k, k));
        }
        if k > 1 && k <= limit / val && avail.contains(val * k) {
            return Some(Expr(Op::Div, val * k, k));
        }
    }
    None
}
