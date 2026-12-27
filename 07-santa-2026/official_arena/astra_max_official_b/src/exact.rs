use crate::machine::*;
use std::collections::{HashSet, VecDeque};
fn moves(v: &[V], limit: V, mut emit: impl FnMut(Step)) {
    for (i, &x) in v.iter().enumerate() {
        for &y in &v[..=i] {
            let (a, b) = (x.max(y), x.min(y));
            if a + b <= limit {
                emit(add(a, b))
            }
            if a > b {
                emit(sub(a, b))
            }
            if a <= limit / b {
                emit(mul(a, b))
            }
            if a % b == 0 {
                emit(div(a, b))
            }
        }
    }
}
fn mask(v: &[V]) -> usize {
    v.iter().fold(0, |m, &x| m | 1 << (x - 1))
}
// Bidirectional BFS on canonical sets. There is no reason to erase values
// when the entire legal value universe fits in the register file.
pub fn tiny(p: &Puzzle) -> Prog {
    let n = 1 << p.limit;
    let src = mask(&p.init);
    let goal = mask(&p.goals) | src;
    if src == goal {
        return vec![];
    }
    let mut preds = vec![vec![]; p.limit as usize];
    let vals = (1..=p.limit).collect::<Vec<_>>();
    moves(&vals, p.limit, |e| {
        if e.z != e.a && e.z != e.b {
            preds[e.z as usize - 1].push((mask(&[e.a, e.b]), e))
        }
    });
    let mut prev = vec![0usize; n];
    let mut next = vec![0usize; n];
    let mut qa = VecDeque::from([src]);
    prev[src] = src;
    let mut qb = VecDeque::new();
    for m in goal..n {
        if m & goal == goal {
            qb.push_back(m);
            next[m] = m
        }
    }
    let mut turn = false;
    let meet = 'both: loop {
        turn = !turn;
        let q = if turn { &mut qa } else { &mut qb };
        assert!(!q.is_empty());
        for _ in 0..q.len() {
            let m = q.pop_front().unwrap();
            let mut candidates = if turn { (n - 1) ^ m } else { m & !src };
            while candidates != 0 {
                let i = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                let k = m ^ (1 << i);
                let (seen, other) = if turn {
                    (&mut prev, &next)
                } else {
                    (&mut next, &prev)
                };
                if seen[k] != 0 || !preds[i].iter().any(|&(s, _)| m & s == s) {
                    continue;
                }
                seen[k] = m;
                if other[k] != 0 {
                    break 'both k;
                }
                q.push_back(k)
            }
        }
        // When many final supersets exist, do more of the work forward.
        if turn && qb.len() > qa.len() * 12 {
            turn = false
        }
    };
    let mut path = vec![meet];
    let mut m = meet;
    while m != src {
        m = prev[m];
        path.push(m)
    }
    path.reverse();
    m = meet;
    while next[m] != m {
        m = next[m];
        path.push(m)
    }
    path.windows(2)
        .map(|w| {
            let i = (w[1] ^ w[0]).trailing_zeros() as usize;
            preds[i].iter().find(|&&(s, _)| s & w[0] == s).unwrap().1
        })
        .collect()
}
// IDA* charges one per non-goal. The heuristic is the missing goal count.
// Every immediately reachable goal may be collected eagerly in a monotone state.
fn visit(
    p: &Puzzle,
    vals: &mut Vec<V>,
    g: &mut Prog,
    budget: usize,
    seen: &mut HashSet<Vec<V>>,
) -> bool {
    loop {
        let mut hit = None;
        moves(vals, p.limit, |e| {
            if hit.is_none() && p.goals.contains(&e.z) && !vals.contains(&e.z) {
                hit = Some(e)
            }
        });
        if let Some(e) = hit {
            vals.push(e.z);
            g.push(e)
        } else {
            break;
        }
    }
    if p.goals.iter().all(|x| vals.contains(x)) {
        return true;
    }
    if budget == 0 {
        return false;
    }
    let mut state = vals.clone();
    state.sort_unstable();
    if !seen.insert(state) {
        return false;
    }
    let mut cand = vec![];
    moves(vals, p.limit, |e| {
        if !vals.contains(&e.z) {
            cand.push(e)
        }
    });
    cand.sort_unstable_by_key(|e| e.z);
    cand.dedup_by_key(|e| e.z);
    let (a, b) = (vals.len(), g.len());
    for e in cand {
        vals.push(e.z);
        g.push(e);
        if visit(p, vals, g, budget - 1, seen) {
            return true;
        }
        vals.truncate(a);
        g.truncate(b);
    }
    false
}
pub fn ida(p: &Puzzle, gap: usize) -> Option<Prog> {
    if p.lb() + p.init.len() + gap > p.regs {
        return None;
    }
    for slack in 0..=gap {
        let mut g = vec![];
        if visit(p, &mut p.init.clone(), &mut g, slack, &mut HashSet::new()) {
            return Some(g);
        }
    }
    None
}
