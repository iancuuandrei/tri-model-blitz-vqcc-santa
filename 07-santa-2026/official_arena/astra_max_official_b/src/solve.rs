use crate::{bank::*, exact, machine::*, search::synth};
// Candidates that have actually been useful for multiple subexpressions
// receive priority. Relevance to the next output breaks ties.
pub fn values(p: &Puzzle, g: &[Step], t: V, cap: usize) -> Vec<V> {
    let mut all = p.init.clone();
    all.extend(g.iter().map(|e| e.z));
    if all.len() <= cap {
        return all;
    }
    let mut score = Vec::with_capacity(all.len());
    for (i, &v) in all.iter().enumerate() {
        let mut last = i;
        let mut nuse = 0;
        for (j, e) in g.iter().enumerate().skip(i.saturating_sub(p.init.len())) {
            if e.a == v || e.b == v {
                nuse += 1;
                last = j + p.init.len()
            }
        }
        let mut w = if v <= 2 { 20000 } else { 0 };
        let bits = v.ilog2();
        w += match bits {
            0..=4 => 160,
            5..=14 => 290,
            15..=22 => 180,
            23..=30 => 70,
            _ => 0,
        };
        w += ((nuse * 90).min(450) + last * 140 / all.len()) as i32;
        if all.len() - i <= 7 {
            w += 320
        }
        if t == v {
            w += 30000
        } else {
            let r = if t > v {
                let x = t % v;
                x.min(v - x)
            } else {
                v - t
            };
            let gain = t
                .ilog2()
                .saturating_sub(r.max(1).ilog2() + ((t / v).max(1)).ilog2());
            w += gain.min(40) as i32 * 24;
        }
        score.push((w, i));
    }
    score.sort_unstable_by(|a, b| b.cmp(a));
    score.truncate(cap);
    score.iter().map(|&(_, i)| all[i]).collect()
}
fn seed(p: &Puzzle, r: &mut Rng, kind: usize) -> Prog {
    let mut g = vec![];
    let mut v = p.init.clone();
    let mut push = |e: Step, v: &mut Vec<V>| {
        if e.z <= p.limit && !v.contains(&e.z) {
            g.push(e);
            v.push(e.z);
        }
    };
    push(div(v[0], v[0]), &mut v);
    push(add(1, 1), &mut v);
    push(add(1, 2), &mut v);
    if kind % 4 == 0 {
        return g;
    }
    let n = if kind % 4 == 1 { 5 } else { 3 + r.pick(5) };
    for x in 4..=n as V {
        push(add(x - 1, 1), &mut v)
    }
    let wanted = if kind % 4 == 1 { 4 } else { 3 + r.pick(10) };
    for _ in 0..wanted {
        let a = v[r.pick(v.len())];
        let b = v[r.pick(v.len())];
        let e = if a * b < 30000 && r.pick(5) != 0 {
            mul(a, b)
        } else if a > b && r.pick(2) == 0 {
            sub(a, b)
        } else {
            add(a, b)
        };
        if e.z < 100000 {
            push(e, &mut v)
        }
    }
    g
}
pub fn construct(
    p: &Puzzle,
    b: &mut Bank,
    r: &mut Rng,
    kind: usize,
    width: usize,
    cap: usize,
) -> Option<Compiled> {
    let factors = kind == 7 || kind == 8;
    let plan = if factors {
        crate::factors::plan(p, b, kind)
    } else if kind % 6 == 5 {
        Some(crate::radix::plan(p, r, b, kind))
    } else {
        None
    };
    let mut g = plan
        .as_ref()
        .map(|plan| plan.g.clone())
        .unwrap_or_else(|| seed(p, r, if (7..=10).contains(&kind) { 0 } else { kind }));
    let mut order = p.goals.clone();
    let mut built = p.init.clone();
    built.extend(g.iter().map(|e| e.z));
    match if (7..=10).contains(&kind) {
        0
    } else {
        kind % 6
    } {
        0 => {}
        1 => {
            for chunk in order.chunks_mut(5) {
                r.shuffle(chunk)
            }
        }
        2 | 3 => r.shuffle(&mut order),
        4 => order.reverse(),
        _ => order = plan.as_ref().unwrap().order.clone(),
    }
    for t in order {
        if built.contains(&t) {
            continue;
        }
        let vs = values(p, &g, t, cap);
        if (7..=10).contains(&kind) {
            let from = built
                .len()
                .saturating_sub(if kind % 2 == 1 { 85 } else { 43 });
            b.build_context(&vs, &built[from..], p.limit, 1 << 36);
        } else {
            b.build(&vs, p.limit, 1 << 36);
        }
        let trial = plan
            .as_ref()
            .and_then(|plan| crate::radix::prefix(b, t, plan.radix, 140));
        let path = synth(
            b,
            t,
            width,
            trial.as_ref().map_or(140, |g| g.len()),
            kind % 3 == 2,
        )
        .or(trial)?;
        for e in path {
            if !built.contains(&e.z) {
                built.push(e.z);
                g.push(e);
            }
        }
    }
    compile(p, prune(p, &g))
}
pub struct Answer {
    pub code: Compiled,
    pub tag: String,
    pub exact: bool,
    pub tried: usize,
}
impl Answer {
    pub fn update(&mut self, c: Compiled, tag: &str) {
        self.tried += 1;
        if c.prog.len() < self.code.prog.len()
            || (c.prog.len() == self.code.prog.len() && c.peak < self.code.peak)
        {
            self.code = c;
            self.tag = tag.into()
        }
    }
}
pub fn solve(
    p: &Puzzle,
    b: &mut Bank,
    seed: Option<&Prog>,
    rounds: usize,
    width: usize,
    base: u64,
    cap: usize,
    first: usize,
) -> Answer {
    let mut r = Rng(base
        ^ p.id.bytes().fold(29355u64, |acc, x| {
            acc.wrapping_mul(65599).wrapping_add(x as u64)
        }));
    let mut ans = if let Some(c) = seed.and_then(|g| compile(p, g.clone())) {
        Answer {
            code: c,
            tag: "seed".into(),
            exact: false,
            tried: 0,
        }
    } else {
        Answer {
            code: compile(p, binary(p)).expect("binary allocation"),
            tag: "binary".into(),
            exact: false,
            tried: 0,
        }
    };
    if p.limit <= 16 {
        let g = exact::tiny(p);
        let h = exact::ida(p, g.len() - p.lb()).expect("IDA mismatch");
        assert_eq!(g.len(), h.len());
        ans = Answer {
            code: compile(p, g).unwrap(),
            tag: "exact".into(),
            exact: true,
            tried: 1,
        };
    } else if p.goals.len() <= 18
        && let Some(g) = exact::ida(p, 1)
    {
        ans = Answer {
            code: compile(p, g).unwrap(),
            tag: "ida".into(),
            exact: true,
            tried: 1,
        };
    } else {
        for k in first..first + rounds {
            if let Some(c) = construct(p, b, &mut r, k, width, cap) {
                ans.update(c, &format!("beam{k}"))
            }
        }
    }
    ans
}
