//! Destroy a contiguous SSA region and reconstruct only values escaping it.
//! Sampling an earlier cut also permits algebraic rewrites across long chains.
use crate::{
    Random,
    beam::{meet, select_keys},
    chain::direct,
    dag::{Dag, Expr},
};
use referee::{Coverage, Inst, Program, Puzzle, verify};
use std::collections::HashSet;

fn repair(
    p: &Puzzle,
    mode: Coverage,
    code: &[(u64, Expr)],
    rng: &mut Random,
    attempt: usize,
) -> Option<Program> {
    let end = if attempt.is_multiple_of(5) {
        code.len()
    } else {
        1 + rng.index(code.len())
    };
    let size = match attempt % 4 {
        0 => 1,
        1 => 2 + rng.index(4),
        2 => 3 + rng.index(9),
        _ => 1 + rng.index(22),
    };
    let start = end.saturating_sub(size);
    let mut needed: HashSet<_> = p.targets.iter().copied().collect();
    for &(_, Expr(_, a, b)) in &code[end..] {
        needed.insert(a);
        needed.insert(b);
    }
    let mut d = Dag::new(p, mode);
    for &(_, e) in &code[..start] {
        d.push(e)?;
    }
    for &(t, _) in &code[start..end] {
        if !needed.contains(&t) || d.has(t) {
            continue;
        }
        if let Some(e) = direct(&d, t) {
            d.push(e)?;
            continue;
        }
        let seed = rng.draw();
        let mut keys = select_keys(&d, t, seed, 18);
        // Keep the original boundary operands in the search as well.
        for &(_, Expr(_, a, b)) in &code[start..end] {
            for v in [a, b] {
                if d.has(v) && !keys.contains(&v) && keys.len() < 24 {
                    keys.push(v)
                }
            }
        }
        let route = meet(&keys, t, p.value_limit, size.clamp(2, 5), 18, seed)?;
        for e in route {
            d.push(e)?;
        }
    }
    for &(_, e) in &code[end..] {
        d.push(e)?;
    }
    d.complete_writes()?;
    d.schedule()
}

/// The private annealing walk can cross a plateau or temporarily grow. Only
/// verified programs no longer than the original are returned to the registry.
pub fn lns_peephole(
    p: &Puzzle,
    mode: Coverage,
    incumbent: &[Inst],
    seed: u64,
    iterations: usize,
) -> Option<Program> {
    verify(p, incumbent, mode).ok()?;
    let dag = Dag::lift(p, mode, incumbent)?;
    let mut best = incumbent.to_vec();
    if let Some(packed) = dag.schedule()
        && packed.len() < best.len()
        && verify(p, &packed, mode).is_ok()
    {
        best = packed
    }
    let mut current = best.clone();
    let mut rng = Random(seed);
    let mut code = Dag::lift(p, mode, &current)?.expressions();
    let floor = p.lower_bound(mode);
    for i in 0..iterations {
        if code.is_empty() || best.len() == floor {
            break;
        }
        let Some(next) = repair(p, mode, &code, &mut rng, i) else {
            continue;
        };
        if verify(p, &next, mode).is_err() {
            continue;
        }
        let delta = next.len() as f64 - current.len() as f64;
        let temp = 0.1 + 1.6 * (1. - i as f64 / iterations as f64);
        if delta > 0. && (rng.draw() as f64 / u64::MAX as f64) > (-delta / temp).exp() {
            continue;
        }
        if next.len() < best.len() {
            best = next.clone()
        }
        current = next;
        code = Dag::lift(p, mode, &current)?.expressions();
    }
    Some(best)
}
