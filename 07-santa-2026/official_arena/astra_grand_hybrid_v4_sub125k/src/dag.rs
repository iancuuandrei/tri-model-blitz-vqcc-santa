//! Values are SSA names. The allocator may recreate a dropped value, never a start.
use crate::data::*;
const NONE: usize = usize::MAX;
#[derive(Clone, Debug)]
pub struct Graph {
    pub s: Vec<Step>,
    pub n: usize,
    pub ids: Map<usize>,
    pub input: Vec<[usize; 2]>,
    pub uses: Vec<usize>,
    pub goal: Vec<bool>,
    pub rank: Vec<usize>,
}
impl Graph {
    pub fn from(p: &Puzzle, steps: &[Step]) -> Self {
        let mut ids = Map::default();
        let mut s = vec![];
        for &v in &p.start {
            ids.insert(v, s.len());
            s.push(Step {
                z: v,
                ..Default::default()
            })
        }
        let n = s.len();
        let mut input = vec![[NONE; 2]; n];
        let mut rank = vec![1; n];
        for &st in steps {
            if ids.contains_key(&st.z) {
                continue;
            }
            let [a, b] = [ids[&st.a], ids[&st.b]];
            input.push([a, b]);
            let (x, y) = (rank[a], rank[b]);
            rank.push(if x == y && a != b { x + 1 } else { x.max(y) });
            ids.insert(st.z, s.len());
            s.push(st);
        }
        let mut uses = vec![0; s.len()];
        for &[a, b] in &input[n..] {
            uses[a] += 1;
            if a != b {
                uses[b] += 1
            }
        }
        let mut goal = vec![false; s.len()];
        for t in &p.t {
            goal[ids[t]] = true;
        }
        Self {
            s,
            n,
            ids,
            input,
            uses,
            goal,
            rank,
        }
    }
    pub fn len(&self) -> usize {
        self.s.len() - self.n
    }
    pub fn steps(&self) -> &[Step] {
        &self.s[self.n..]
    }
    pub fn targets(&self) -> Vec<usize> {
        (self.n..self.s.len()).filter(|&i| self.goal[i]).collect()
    }
    pub fn compact(p: &Puzzle, s: &[Step]) -> Self {
        let g = Self::from(p, s);
        let mut keep = g.goal.clone();
        for i in (g.n..g.s.len()).rev() {
            if keep[i] {
                for a in g.input[i] {
                    keep[a] = true;
                }
            }
        }
        let r: Vec<_> = (g.n..g.s.len())
            .filter(|&i| keep[i])
            .map(|i| g.s[i])
            .collect();
        Self::from(p, &r)
    }
    pub fn cut(&self, roots: &[usize]) -> Cut {
        let mut uses = self.uses.clone();
        let mut removed = vec![false; self.s.len()];
        let mut blocked = removed.clone();
        for &i in roots {
            removed[i] = true;
            blocked[i] = true;
        }
        for i in self.n..self.s.len() {
            let [a, b] = self.input[i];
            if blocked[a] || blocked[b] {
                blocked[i] = true
            }
        }
        let mut saved = 0;
        for i in (self.n..self.s.len()).rev() {
            if removed[i] || (!self.goal[i] && uses[i] == 0) {
                removed[i] = true;
                blocked[i] = true;
                saved += 1;
                let [a, b] = self.input[i];
                uses[a] -= 1;
                if a != b {
                    uses[b] -= 1
                }
            }
        }
        Cut {
            removed,
            blocked,
            saved,
        }
    }
    /// Walk old order for locality, pull forward any new dependencies and discard dead nodes.
    pub fn patch(&self, p: &Puzzle, c: &Cut, patch: &[Step]) -> Option<Self> {
        let mut defs: Map<Step> = self
            .steps()
            .iter()
            .enumerate()
            .filter(|(i, _)| !c.removed[self.n + i])
            .map(|(_, s)| (s.z, *s))
            .collect();
        for &s in patch {
            if !p.start.contains(&s.z) {
                defs.insert(s.z, s);
            }
        }
        fn visit(x: V, defs: &Map<Step>, mark: &mut Map<u8>, out: &mut Vec<Step>) -> Option<()> {
            match mark.get(&x) {
                Some(2) => return Some(()),
                Some(_) => return None,
                _ => {}
            }
            let &s = defs.get(&x)?;
            mark.insert(x, 1);
            visit(s.a, defs, mark, out)?;
            visit(s.b, defs, mark, out)?;
            out.push(s);
            mark.insert(x, 2);
            Some(())
        }
        let mut mark: Map<u8> = p.start.iter().map(|&v| (v, 2)).collect();
        let mut out = vec![];
        for i in self.n..self.s.len() {
            if self.goal[i] {
                visit(self.s[i].z, &defs, &mut mark, &mut out)?
            }
        }
        Some(Self::from(p, &out))
    }
    fn dfs(&self, i: usize, seen: &mut [bool], out: &mut Vec<usize>, flip: bool) {
        if i < self.n || seen[i] {
            return;
        }
        seen[i] = true;
        let [mut a, mut b] = self.input[i];
        if (self.rank[a], a) < (self.rank[b], b) {
            std::mem::swap(&mut a, &mut b);
        }
        if flip && self.rank[a] == self.rank[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.dfs(a, seen, out, flip);
        self.dfs(b, seen, out, flip);
        out.push(i);
    }
    fn ordering(&self, mode: usize) -> Vec<usize> {
        if mode == 0 {
            return (self.n..self.s.len()).collect();
        }
        let mut root = self.targets();
        match mode {
            2 => root.reverse(),
            3 => root.sort_by_key(|&i| std::cmp::Reverse(self.rank[i])),
            4 => root.sort_by_key(|&i| self.s[i].z),
            _ => {}
        }
        let mut out = Vec::with_capacity(self.len());
        let mut seen = vec![false; self.s.len()];
        for i in root {
            self.dfs(i, &mut seen, &mut out, mode % 2 == 0)
        }
        out
    }
    fn direct(&self, order: &[usize], regs: usize) -> Option<Prog> {
        let mut use_left = self.uses.clone();
        let mut at = vec![0u8; self.s.len()];
        let mut free = (1u64 << regs) - 1;
        let mut out = Vec::with_capacity(self.len());
        for i in 0..self.n {
            at[i] = i as u8;
            if use_left[i] > 0 {
                free &= !(1 << i)
            }
        }
        for &i in order {
            let [a, b] = self.input[i];
            use_left[a] -= 1;
            if use_left[a] == 0 {
                free |= 1 << at[a]
            }
            if a != b {
                use_left[b] -= 1;
                if use_left[b] == 0 {
                    free |= 1 << at[b]
                }
            }
            if free == 0 {
                return None;
            }
            let r = free.trailing_zeros() as u8;
            out.push(Inst(self.s[i].op, at[a], at[b], r));
            at[i] = r;
            if use_left[i] > 0 {
                free &= free - 1
            }
        }
        Some(out)
    }
    // Group an instruction with the first goal that needs it. A swap or a
    // relocation of a goal can shorten dozens of overlapping live intervals.
    // Preserve the internal topological order within each resulting group.
    fn pressure_order(&self, regs: usize) -> Option<Vec<usize>> {
        let goals = self.targets();
        let n = goals.len();
        if n < 2 || n > 63 {
            return None;
        }
        let size = self.s.len();
        let mut keys = vec![0usize; size];
        let mut used = vec![0usize; size];
        let mut buckets = vec![Vec::<usize>::new(); n];
        let mut order = Vec::with_capacity(self.len());
        let mut best = goals.clone();
        let mut score = usize::MAX;
        let mut seed = mix(self.s.last()?.z ^ self.len() as V);
        for it in 0..96 {
            let mut work = best.clone();
            if it > 0 {
                let i = (rnd(&mut seed) as usize) % n;
                let j = (rnd(&mut seed) as usize) % n;
                match it % 4 {
                    0 => work.swap(i, j),
                    1 if i != j => work[i.min(j)..=i.max(j)].reverse(),
                    _ => {
                        let v = work.remove(i);
                        work.insert(j, v)
                    }
                }
            }
            keys.fill(n);
            for (j, &i) in work.iter().enumerate() {
                keys[i] = j
            }
            for i in (self.n..size).rev() {
                let [a, b] = self.input[i];
                keys[a] = keys[a].min(keys[i]);
                keys[b] = keys[b].min(keys[i]);
                if keys[i] == n {
                    return None;
                }
                buckets[keys[i]].push(i)
            }
            order.clear();
            for q in &mut buckets {
                order.extend(q.drain(..).rev())
            }
            used.copy_from_slice(&self.uses);
            let mut live = used[..self.n].iter().filter(|&&c| c > 0).count();
            let mut area = 0;
            let mut over = 0;
            let mut peak = 0;
            for &i in &order {
                let [a, b] = self.input[i];
                used[a] -= 1;
                if used[a] == 0 {
                    live -= 1
                }
                if a != b {
                    used[b] -= 1;
                    if used[b] == 0 {
                        live -= 1
                    }
                }
                let z = live + 1;
                peak = peak.max(z);
                area += z;
                over += z.saturating_sub(regs).pow(2);
                if used[i] > 0 {
                    live = z
                }
            }
            if peak <= regs {
                return Some(order);
            }
            let key = (peak - regs) * 100000 + over * 256 + area;
            if key <= score {
                score = key;
                best = work
            }
        }
        None
    }
    pub fn allocate(&self, regs: usize, advanced: bool, max_len: usize) -> Option<Prog> {
        if self.len() > max_len || self.n > regs {
            return None;
        }
        let mut best: Option<Prog> = None;
        let mut ords = vec![];
        for mode in 0..(if advanced { 5 } else { 1 }) {
            let ord = self.ordering(mode);
            if let Some(v) = self.direct(&ord, regs) {
                return Some(v);
            }
            ords.push(ord)
        }
        if advanced
            && let Some(ord) = self.pressure_order(regs)
            && let Some(v) = self.direct(&ord, regs)
        {
            return Some(v);
        }
        if advanced
            && crate::order::ENABLED.load(std::sync::atomic::Ordering::Relaxed)
            && let Some(ord) = crate::order::order(self, regs)
            && let Some(v) = self.direct(&ord, regs)
        {
            return Some(v);
        }
        if !advanced || self.len() >= max_len {
            return None;
        }
        for weighted in [false, true] {
            for ord in &ords {
                let cap = best.as_ref().map_or(max_len, |b| b.len() - 1);
                if let Some(v) = Machine::execute(self, ord, regs, weighted, cap) {
                    best = Some(v);
                }
            }
        }
        best
    }
}
pub struct Cut {
    pub removed: Vec<bool>,
    pub blocked: Vec<bool>,
    pub saved: usize,
}
#[cfg(test)]
pub(crate) fn forced_spill(g: &Graph, regs: usize, weighted: bool, cap: usize) -> Option<Prog> {
    Machine::execute(g, &g.ordering(0), regs, weighted, cap)
}
struct Machine<'a> {
    g: &'a Graph,
    at: Vec<usize>,
    slots: Vec<usize>,
    future: Vec<Vec<usize>>,
    out: Prog,
    now: usize,
    locked: Vec<usize>,
    weighted: bool,
    cap: usize,
    epoch: u32,
    seen: Vec<u32>,
}
impl<'a> Machine<'a> {
    fn execute(
        g: &'a Graph,
        ord: &[usize],
        regs: usize,
        weighted: bool,
        cap: usize,
    ) -> Option<Prog> {
        let m = g.s.len();
        let mut a = Self {
            g,
            at: vec![NONE; m],
            slots: vec![NONE; regs],
            future: vec![vec![]; m],
            out: vec![],
            now: 0,
            locked: vec![0; m],
            weighted,
            cap,
            epoch: 0,
            seen: vec![0; m],
        };
        for i in 0..g.n {
            if g.uses[i] > 0 {
                a.at[i] = i;
                a.slots[i] = i
            }
        }
        for (pc, &i) in ord.iter().enumerate().rev() {
            let [x, y] = g.input[i];
            a.future[x].push(pc);
            if x != y {
                a.future[y].push(pc)
            }
        }
        for (pc, &i) in ord.iter().enumerate() {
            a.now = pc;
            let [x, y] = g.input[i];
            a.future[x].pop();
            if x != y {
                a.future[y].pop();
            }
            a.ensure(i)?;
            if a.out.len() + ord.len() - pc - 1 > cap {
                return None;
            }
        }
        Some(a.out)
    }
    // Count distinct instructions missing from the current register set after one eviction.
    fn cost(&mut self, i: usize, victim: usize) -> usize {
        if self.seen[i] == self.epoch || (i != victim && self.at[i] != NONE) {
            return 0;
        }
        if i < self.g.n {
            return 100000;
        }
        self.seen[i] = self.epoch;
        let [a, b] = self.g.input[i];
        1 + self.cost(a, victim) + self.cost(b, victim)
    }
    fn ensure(&mut self, i: usize) -> Option<usize> {
        if self.at[i] != NONE {
            return Some(self.at[i]);
        }
        if i < self.g.n || self.out.len() >= self.cap {
            return None;
        }
        let [mut x, mut y] = self.g.input[i];
        let flip = self.g.rank[x] < self.g.rank[y];
        if flip {
            std::mem::swap(&mut x, &mut y)
        }
        let mut a = self.ensure(x)?;
        self.locked[x] += 1;
        let mut b = self.ensure(y)?;
        self.locked[x] -= 1;
        if flip {
            std::mem::swap(&mut a, &mut b)
        }
        let mut win = None;
        let mut best = 0;
        for j in 0..self.slots.len() {
            let v = self.slots[j];
            if v == NONE {
                win = Some(j);
                break;
            }
            // A start may have to be read again inside a later rematerialization.
            if v < self.g.n || self.locked[v] != 0 {
                continue;
            }
            let Some(&next) = self.future[v].last() else {
                win = Some(j);
                break;
            };
            let cost = if self.weighted {
                self.epoch += 1;
                self.cost(v, v)
            } else {
                1
            };
            let score = ((next + 1 - self.now) as u64 * 1000000) / (cost as u64);
            if win.is_none() || score > best {
                best = score;
                win = Some(j)
            }
        }
        let r = win?;
        let old = self.slots[r];
        if old != NONE {
            self.at[old] = NONE
        }
        self.out
            .push(Inst(self.g.s[i].op, a as u8, b as u8, r as u8));
        self.at[i] = r;
        self.slots[r] = i;
        Some(r)
    }
}
