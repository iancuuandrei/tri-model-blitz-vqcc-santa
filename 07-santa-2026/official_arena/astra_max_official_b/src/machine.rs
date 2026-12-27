use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    fs,
};
pub type V = u64;
#[derive(Clone, Debug)]
pub struct Puzzle {
    pub id: String,
    pub init: Vec<V>,
    pub goals: Vec<V>,
    pub limit: V,
    pub regs: usize,
    pub family: String,
}
impl Puzzle {
    pub fn lb(&self) -> usize {
        self.goals.iter().filter(|v| !self.init.contains(v)).count()
    }
}
pub fn load(path: &str) -> Vec<Puzzle> {
    let parse = |s: &str| {
        s.split(',')
            .filter_map(|x| x.trim().parse::<V>().ok())
            .collect::<Vec<_>>()
    };
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .skip(1)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let id = l.split_once(',').unwrap().0.to_string();
            let (_, rest) = l.split_once('[').unwrap();
            let (s, rest) = rest.split_once(']').unwrap();
            let (t, rest) = rest.split_once('[').unwrap().1.split_once(']').unwrap();
            let cols = rest.split(',').collect::<Vec<_>>();
            let mut goals = parse(t);
            goals.sort_unstable();
            goals.dedup();
            Puzzle {
                id,
                init: parse(s),
                goals,
                limit: cols[1].parse().unwrap(),
                regs: cols[2].parse().unwrap(),
                family: cols.get(3).unwrap_or(&"scored").to_string(),
            }
        })
        .collect()
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Step {
    pub z: V,
    pub a: V,
    pub b: V,
    pub op: u8,
}
pub type Prog = Vec<Step>;
pub fn add(a: V, b: V) -> Step {
    Step {
        z: a + b,
        a,
        b,
        op: b'+',
    }
}
pub fn sub(a: V, b: V) -> Step {
    Step {
        z: a - b,
        a,
        b,
        op: b'-',
    }
}
pub fn mul(a: V, b: V) -> Step {
    Step {
        z: a * b,
        a,
        b,
        op: b'*',
    }
}
pub fn div(a: V, b: V) -> Step {
    Step {
        z: a / b,
        a,
        b,
        op: b'/',
    }
}
pub fn eval(op: u8, a: V, b: V, limit: V) -> Option<V> {
    if a == 0 || b == 0 {
        return None;
    }
    let z = match op {
        b'+' => a.checked_add(b)?,
        b'-' => a.checked_sub(b)?,
        b'*' => a.checked_mul(b)?,
        b'/' if a % b == 0 => a / b,
        _ => return None,
    };
    (z > 0 && z <= limit).then_some(z)
}
pub fn read_programs(path: &str, puzzles: &[Puzzle]) -> HashMap<String, Prog> {
    let lookup = puzzles
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect::<HashMap<_, _>>();
    let mut res = HashMap::new();
    for line in fs::read_to_string(path).unwrap().lines().skip(1) {
        let Some((id, data)) = line.split_once(',') else {
            continue;
        };
        let Some(p) = lookup.get(id) else { continue };
        let mut r = vec![0; p.regs];
        r[..p.init.len()].copy_from_slice(&p.init);
        let mut g = vec![];
        for item in data.split('[').skip(2) {
            let item = item.split_once(']').unwrap().0;
            let mut fields = item.split(',');
            let op = fields
                .next()
                .unwrap()
                .bytes()
                .find(|x| b"+-*/".contains(x))
                .unwrap();
            let mut next = || fields.next().unwrap().trim().parse::<usize>().unwrap();
            let (a, b, d) = (r[next()], r[next()], next());
            let z = eval(op, a, b, p.limit).unwrap();
            g.push(Step { z, a, b, op });
            r[d] = z;
        }
        let g = prune(p, &g);
        assert!(
            p.goals
                .iter()
                .all(|z| p.init.contains(z) || g.iter().any(|e| e.z == *z))
        );
        res.insert(id.to_string(), g);
    }
    res
}
// Values are SSA names. Repeated writes to the same value are merged at first definition.
pub fn prune(p: &Puzzle, g: &[Step]) -> Prog {
    let mut got: HashSet<V> = HashSet::with_capacity(g.len() + p.init.len());
    got.extend(&p.init);
    let mut h = Vec::with_capacity(g.len());
    for e in g {
        if got.contains(&e.a) && got.contains(&e.b) && got.insert(e.z) {
            h.push(*e)
        }
    }
    let mut need: HashSet<V> = HashSet::with_capacity(g.len());
    need.extend(&p.goals);
    h.reverse();
    h.retain(|e| {
        if need.remove(&e.z) {
            need.insert(e.a);
            need.insert(e.b);
            true
        } else {
            false
        }
    });
    h.reverse();
    h
}
pub fn full(p: &Puzzle, g: &[Step]) -> bool {
    let mut got: HashSet<V> = HashSet::with_capacity(g.len() + p.init.len());
    got.extend(&p.init);
    for e in g {
        if eval(e.op, e.a, e.b, p.limit) != Some(e.z) || !got.contains(&e.a) || !got.contains(&e.b)
        {
            return false;
        }
        got.insert(e.z);
    }
    p.goals.iter().all(|z| got.contains(z))
}
#[derive(Clone)]
pub struct Compiled {
    pub prog: Prog,
    pub peak: usize,
    pub text: String,
}
fn alloc(p: &Puzzle, g: &[Step], print: bool) -> Option<(usize, String)> {
    let mut last = HashMap::with_capacity(g.len() + p.init.len());
    for (i, e) in g.iter().enumerate() {
        last.insert(e.a, i);
        last.insert(e.b, i);
    }
    let mut pos = HashMap::with_capacity(p.regs + 2);
    let mut free = (1u64 << p.regs) - 1;
    for (i, v) in p.init.iter().enumerate() {
        if last.contains_key(v) {
            pos.insert(*v, i);
            free &= !(1u64 << i)
        }
    }
    let mut peak = pos.len();
    let mut out = String::new();
    if print {
        out.push('[')
    }
    for (i, e) in g.iter().enumerate() {
        let a = *pos.get(&e.a)?;
        let b = *pos.get(&e.b)?;
        if last[&e.a] == i {
            free |= 1u64 << a;
            pos.remove(&e.a);
        }
        if last[&e.b] == i {
            free |= 1u64 << b;
            pos.remove(&e.b);
        }
        if free == 0 {
            return None;
        }
        let d = free.trailing_zeros() as usize;
        peak = peak.max(pos.len() + 1);
        if last.contains_key(&e.z) {
            pos.insert(e.z, d);
            free &= !(1u64 << d);
        }
        if print {
            if i > 0 {
                out.push(',')
            }
            write!(out, "[\"\"{}\"\"{},{},{},{}]", e.op as char, "", a, b, d).unwrap();
        }
    }
    if print {
        out.push(']')
    }
    Some((peak, out))
}
// A reverse topological scheduler tries to close as many open lifetimes as possible.
// Linear scan is optimal for the resulting fixed interval order.
fn reorder(p: &Puzzle, g: &[Step], mode: usize) -> Prog {
    let mut uses = HashMap::new();
    let mut depth = HashMap::new();
    for &v in &p.init {
        depth.insert(v, 0usize);
    }
    for e in g {
        *uses.entry(e.a).or_insert(0usize) += 1;
        *uses.entry(e.b).or_insert(0usize) += 1;
        depth.insert(e.z, 1 + depth[&e.a].max(depth[&e.b]));
    }
    let mut left = g.iter().enumerate().collect::<Vec<_>>();
    let mut front = HashSet::new();
    let mut h = vec![];
    while !left.is_empty() {
        let mut best = None;
        for (j, &(i, e)) in left.iter().enumerate() {
            if uses.get(&e.z).copied().unwrap_or(0) != 0 {
                continue;
            }
            let delta = front.contains(&e.z) as i32
                + front.contains(&e.a) as i32
                + (e.b == e.a || front.contains(&e.b)) as i32;
            let key = match mode {
                0 => (delta, i),
                1 => (delta, depth[&e.z] * 1000 + i),
                _ => (depth[&e.z] as i32 / 4 * 3 + delta, i),
            };
            if best.is_none_or(|(old, _)| key > old) {
                best = Some((key, j))
            }
        }
        let e = left.swap_remove(best.unwrap().1).1;
        front.remove(&e.z);
        front.insert(e.a);
        front.insert(e.b);
        *uses.get_mut(&e.a).unwrap() -= 1;
        *uses.get_mut(&e.b).unwrap() -= 1;
        h.push(*e);
    }
    h.reverse();
    h
}
pub fn compile(p: &Puzzle, mut g: Prog) -> Option<Compiled> {
    if !full(p, &g) {
        return None;
    }
    for mode in 0..4 {
        if let Some((peak, text)) = alloc(p, &g, true) {
            return Some(Compiled {
                prog: g,
                peak,
                text,
            });
        }
        if mode < 3 {
            g = reorder(p, &g, mode)
        }
    }
    None
}
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn pick(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
    pub fn shuffle<T>(&mut self, s: &mut [T]) {
        for i in (1..s.len()).rev() {
            s.swap(i, self.pick(i + 1))
        }
    }
}
pub fn binary(p: &Puzzle) -> Prog {
    let mut g = vec![];
    let a = p.init[0];
    if !p.init.contains(&1) {
        g.push(div(a, a))
    }
    for &t in &p.goals {
        let mut x = 1;
        for j in (0..t.ilog2()).rev() {
            g.push(add(x, x));
            x *= 2;
            if t >> j & 1 > 0 {
                g.push(add(x, 1));
                x += 1;
            }
        }
    }
    prune(p, &g)
}
