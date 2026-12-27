use super::*;
use beam::{Rule, Table};
use neon_gen2_evolve::solvers::{factor_lattice, shared_seq};

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum Family {
    Tiny,
    Independent,
    Mixed,
    Multiplicative,
    Shared,
}
pub fn family(p: &Puzzle) -> Family {
    use Family::*;
    match p.family.as_str() {
        "tiny" => return Tiny,
        "independent" => return Independent,
        "mixed" => return Mixed,
        "multiplicative" => return Multiplicative,
        "shared" => return Shared,
        _ => {}
    }
    if p.value_limit <= 20 {
        return Tiny;
    }
    let n = p.targets.len();
    let hard = n >= 28;
    let band = (if hard { [12, 15, 18] } else { [6, 9, 12] })
        .iter()
        .map(|&d| p.targets.iter().filter(|x| x.ilog10() + 1 == d).count())
        .max()
        .unwrap_or(0);
    if p.starting_values
        .iter()
        .any(|&v| v > if hard { 34 } else { 17 })
        || band == n
    {
        return Independent;
    }
    if band >= n / 2 {
        return Mixed;
    }
    if p.targets[n / 2] < if hard { 1 << 27 } else { 1 << 16 } {
        Multiplicative
    } else {
        Shared
    }
}
fn consider(best: &mut Option<Vec<Rule>>, v: Vec<Rule>, max: usize) {
    if v.len() <= max && best.as_ref().is_none_or(|b| v.len() < b.len()) {
        *best = Some(v);
    }
}
// Build a finite-difference or recurrence step, or a perturbed multiple of
// an already available anchor. The adjusted product must also fit the limit.
pub fn bridge(tab: &Table, anchors: &[u64], t: u64, lim: u64, max: usize) -> Option<Vec<Rule>> {
    if max == 0 {
        return None;
    }
    let mut best = None;
    let mut score = max;
    for (i, &a) in anchors.iter().enumerate() {
        if a == t {
            continue;
        }
        // Polynomial progressions and second-order scalar recurrences.
        for &b in &anchors[..i] {
            let (x, y) = (a.max(b), a.min(b));
            if x + y == t {
                return Some(vec![Rule(Add, x, y)]);
            }
            if x - y == t {
                return Some(vec![Rule(Sub, x, y)]);
            }
            if x - y == t.abs_diff(x) && x < t && score >= 2 {
                consider(&mut best, vec![Rule(Sub, x, y), Rule(Add, x, x - y)], score);
            }
            if x > y && (t > y && (t - y) % x == 0 || (t + y) % x == 0) {
                let plus = t > y && (t - y) % x == 0;
                let b = if plus { t - y } else { t + y };
                if b <= lim
                    && score >= 2
                    && let Some(mut out) = tab.finish(b / x, score - 2, false)
                {
                    out.extend([
                        Rule(Mul, x, b / x),
                        Rule(if plus { Add } else { Sub }, b, y),
                    ]);
                    consider(&mut best, out, score);
                }
            }
        }
        // Try the same anchor, and the two closest integer multiples.
        // For each multiplier also try adjusting the anchor before multiplying.
        let m = (t + a / 2) / a;
        if m > 1 << 31 {
            continue;
        }
        for k in [m, m + 1, m.saturating_sub(1)] {
            if k == 0 || k > lim / a {
                continue;
            }
            let prod = a * k;
            let delta = prod.abs_diff(t);
            if delta > 10_000_000 && delta > t / 65536 && k != m {
                continue;
            }
            let Some(mut mult) = (if k == 1 {
                Some(vec![])
            } else {
                tab.finish(k, score.saturating_sub(1), false)
            }) else {
                continue;
            };
            if k > 1 {
                mult.push(Rule(Mul, a, k));
            }
            if mult.len() <= score && (delta == 0 || delta < 50_000_000 || delta < t / 4096) {
                if delta == 0 {
                    consider(&mut best, mult.clone(), score);
                } else if mult.len() < score
                    && let Some(mut tail) = tab.finish(delta, score - mult.len() - 1, false)
                {
                    tail.extend_from_slice(&mult);
                    tail.push(Rule(if t > prod { Add } else { Sub }, prod, delta));
                    consider(&mut best, tail, score);
                }
            }
            if k > 1 && k == m && delta >= k && delta / k <= 16384 && score >= 3 {
                for h in [t / k, (t / k) + 1] {
                    if h == 0 || h == a || h > lim / k {
                        continue;
                    }
                    let r = t.abs_diff(h * k);
                    let Some(mut v) = tab.finish(h.abs_diff(a), 2, false) else {
                        continue;
                    };
                    v.push(Rule(if h > a { Add } else { Sub }, a, h.abs_diff(a)));
                    v.extend_from_slice(&mult[..mult.len() - 1]);
                    v.push(Rule(Mul, h, k));
                    if r != 0 {
                        let Some(rules) = tab.finish(r, 2, false) else {
                            continue;
                        };
                        v.extend(rules);
                        v.push(Rule(if t > h * k { Add } else { Sub }, h * k, r));
                    }
                    consider(&mut best, v, score);
                }
            }
        }
        if score >= 3 && t > 1 << 25 && a > 1 << 21 {
            // Look for siblings of a shared, unobserved h, with a = d*h+e
            // and t = k*h+r. Test actual integer centers on both branches.
            for d in (2..=64u64).chain([
                97, 101, 113, 125, 126, 127, 128, 251, 254, 255, 256, 509, 511, 512, 1019, 1023,
                1024,
            ]) {
                let k = ((t as u128 * d as u128 + a as u128 / 2) / a as u128) as u64;
                if k == 0 || k > 1 << 24 || k == d {
                    continue;
                }
                let h1 = (a + d / 2) / d;
                let h2 = (t + k / 2) / k;
                if h1.abs_diff(h2) > 65536 {
                    continue;
                }
                if h1.abs_diff(h2) > h1 / 8192 && h1.abs_diff(h2) > 64 {
                    continue;
                }
                for h in [h1, h2] {
                    if h == 0 || h > lim / d || h > lim / k {
                        continue;
                    }
                    let e = a.abs_diff(h * d);
                    let r = t.abs_diff(h * k);
                    if e > 500_000 || r > 500_000 {
                        continue;
                    }
                    if 1 + (k > 1) as usize + (e != 0) as usize + (r != 0) as usize > score {
                        continue;
                    }
                    let Some(mut out) = tab.finish(d, 1, false) else {
                        continue;
                    };
                    if e != 0 {
                        let Some(f) = tab.finish(e, 2, false) else {
                            continue;
                        };
                        out.extend(f);
                        out.push(Rule(if a > h * d { Sub } else { Add }, a, e));
                    }
                    out.push(Rule(Div, h * d, d));
                    if k > 1 {
                        let Some(f) = tab.finish(k, 2, false) else {
                            continue;
                        };
                        out.extend(f);
                        out.push(Rule(Mul, h, k));
                    }
                    if r != 0 {
                        let Some(f) = tab.finish(r, 2, false) else {
                            continue;
                        };
                        out.extend(f);
                        out.push(Rule(if t > h * k { Add } else { Sub }, h * k, r));
                    }
                    consider(&mut best, out, score);
                }
            }
        }
        if let Some(ref v) = best {
            score = v.len().saturating_sub(1);
            if score == 0 {
                break;
            }
        }
    }
    best
}
pub fn portfolio(
    p: &Puzzle,
    inc: &Program,
    width: usize,
    round: usize,
    rng: &mut Rng,
) -> Vec<Program> {
    let f = family(p);
    let mut out = vec![];
    if f == Family::Tiny {
        return out;
    }
    let budget = || Instant::now() + Duration::from_millis(60);
    if f != Family::Independent {
        out.extend(shared_seq::solve_shared_affine(p, budget()));
        let mut d: Vec<_> = p.targets.windows(2).map(|w| w[1] - w[0]).collect();
        d.sort_unstable();
        d.dedup();
        if d.len() * 3 <= p.targets.len() * 2 {
            out.extend(shared_seq::solve_sequence_all_anchor(p, budget()));
        }
        let smooth = p
            .targets
            .iter()
            .filter(|&&a| {
                let mut x = a;
                for m in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29] {
                    while x % m == 0 {
                        x /= m;
                    }
                }
                x == 1
            })
            .count();
        if smooth >= 2 {
            out.extend(shared_seq::solve_powers_exact(p, budget()));
            out.extend(factor_lattice::solve_factor_lattice(p, budget()));
        }
    }
    let mut g = beam::seed(p, round, rng);
    let mut targets = p.uncovered_targets();
    if f == Family::Mixed {
        // Synthesize the less concentrated subset first to grow the free pool.
        let mut freq = [0; 20];
        for &x in &targets {
            freq[x.ilog10() as usize] += 1;
        }
        let half = targets.len() / 2;
        targets.sort_by_key(|x| (freq[x.ilog10() as usize] >= half, *x));
    }
    if f == Family::Independent && round % 2 == 1 {
        rng.shuffle(&mut targets);
    }
    let mut anchors = vec![];
    for t in targets {
        if !g.contains(t) {
            let mut s = beam::basis(&g, t, if round % 2 == 0 { 68 } else { 55 });
            if f == Family::Multiplicative {
                // Prefer nearby smooth operands as well as tiny constants.
                for &v in &anchors {
                    if t % v == 0 && !s.contains(&v) {
                        s.push(v)
                    }
                }
            }
            let tab = Table::new(s, p.value_limit);
            let direct = if f == Family::Independent {
                None
            } else {
                bridge(&tab, &anchors, t, p.value_limit, 11)
            };
            let limit = direct.as_ref().map_or(20, |v| v.len().saturating_sub(1));
            if let Some(v) = tab.solve(t, width, limit).or(direct) {
                if beam::apply(&mut g, &v).is_none() || !g.contains(t) {
                    return out;
                }
            } else if beam::binary(&mut g, t).is_none() {
                return out;
            }
        }
        if g.op_count() > inc.len() + 25 {
            return out;
        }
        anchors.push(t);
    }
    if let Some(q) = g.compile(p) {
        out.push(q)
    }
    out
}
