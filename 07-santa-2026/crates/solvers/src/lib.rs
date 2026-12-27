//! Search engines return *proposals*. Callers must independently check them.
use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle};
mod beam;
mod chain;
mod dag;
mod lns;
pub use beam::bidir_beam;
pub use chain::multi_target_chain;
pub use lns::lns_peephole;

#[derive(Clone)]
pub struct Random(pub u64);
impl Random {
    pub fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        v ^ (v >> 31)
    }
    pub fn index(&mut self, n: usize) -> usize {
        (self.draw() as usize) % n
    }
    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.index(i + 1))
        }
    }
}

/// First try the two-register binary addition chain, even with 48 initial
/// inputs. Retry in five-bit windows if the instruction limit is reached.
pub fn constructive_binary(p: &Puzzle, mode: Coverage) -> Option<Program> {
    p.check().ok()?;
    if p.lower_bound(mode) > MAX_OPS {
        return None;
    }
    let mut out = vec![];
    let mut seen = std::collections::HashSet::new();
    if mode == Coverage::InitialAndWrites {
        seen.extend(p.starting_values.iter().copied())
    }
    let mut one = p
        .starting_values
        .iter()
        .position(|&x| x == 1)
        .map(|i| i as u8);
    if p.targets.iter().all(|t| seen.contains(t)) {
        return Some(out);
    }
    if one.is_none() || (mode == Coverage::WritesOnly && p.targets.contains(&1)) {
        let dst = one.unwrap_or(0);
        out.push(Inst(Op::Div, 0, 0, dst));
        one = Some(dst);
        seen.insert(1);
    }
    let one = one?;
    let acc = if one == 0 { 1 } else { 0 };
    for &t in &p.targets {
        if seen.contains(&t) {
            continue;
        }
        let mut src = one;
        let mut v = 1;
        for shift in (0..t.ilog2()).rev() {
            out.push(Inst(Op::Add, src, src, acc));
            src = acc;
            v *= 2;
            seen.insert(v);
            if t >> shift & 1 != 0 {
                out.push(Inst(Op::Add, acc, one, acc));
                v += 1;
                seen.insert(v);
            }
        }
        if out.len() > MAX_OPS {
            return windowed_binary(p, mode);
        }
    }
    Some(out)
}

// A 32-entry table plus one accumulator. At most 32 setup instructions
// and 22 per 60-bit target, including when every non-leading window is nonzero.
fn windowed_binary(p: &Puzzle, mode: Coverage) -> Option<Program> {
    let mut out = vec![];
    let mut seen = std::collections::HashSet::new();
    if mode == Coverage::InitialAndWrites {
        seen.extend(p.starting_values.iter().copied());
    }
    if p.starting_values[0] != 1 || mode == Coverage::WritesOnly {
        out.push(Inst(Op::Div, 0, 0, 0));
    }
    seen.insert(1);
    for v in 2..=32u8 {
        if u64::from(v) > p.value_limit {
            break;
        }
        out.push(Inst(Op::Add, v - 2, 0, v - 1));
        seen.insert(u64::from(v));
    }
    let mut previous = 32;
    let mut acc = 31;
    for &t in &p.targets {
        if seen.contains(&t) {
            continue;
        }
        if t - previous <= 32 {
            out.push(Inst(Op::Add, acc, (t - previous - 1) as u8, 32));
        } else {
            let top = t.ilog2() / 5;
            let mut prefix = t >> (5 * top);
            let mut src = prefix as u8 - 1;
            for k in (0..top).rev() {
                out.push(Inst(Op::Mul, src, 31, 32));
                src = 32;
                prefix *= 32;
                seen.insert(prefix);
                let digit = (t >> (5 * k)) & 31;
                if digit != 0 {
                    out.push(Inst(Op::Add, 32, digit as u8 - 1, 32));
                    prefix += digit;
                    seen.insert(prefix);
                }
            }
        }
        if out.len() > MAX_OPS {
            return None;
        }
        previous = t;
        acc = 32;
    }
    Some(out)
}

#[cfg(test)]
mod tests;
