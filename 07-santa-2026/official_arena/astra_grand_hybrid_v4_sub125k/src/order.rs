//! Optimize the order in which target cones are visited. With up to
//! eleven goals this is exhaustive over all target permutations (for
//! the graph's fixed within-cone order). A larger instance keeps a
//! deterministic frontier of subsets, bounded to respect the CPU budget.
use crate::dag::Graph;
use crate::data::Map;
use std::sync::atomic::AtomicBool;
pub static ENABLED: AtomicBool = AtomicBool::new(false);
#[derive(Clone, Copy, Debug, Default)]
struct Label {
    done: u64,
    sequence: [u8; 32],
    peak: usize,
    end: usize,
    area: usize,
}
/// After visiting a subset of goals the set of executed instructions is
/// independent of the order. Future pressure therefore depends only on
/// the subset, so retain a single minimum-peak prefix for each subset.
pub fn order(g: &Graph, regs: usize) -> Option<Vec<usize>> {
    let goals = g.targets();
    let n = goals.len();
    let size = g.s.len();
    if n == 0 || n > 32 {
        return None;
    }
    let mut tag = vec![0u64; size];
    for (j, &i) in goals.iter().enumerate() {
        tag[i] |= 1u64 << j
    }
    for i in (g.n..size).rev() {
        let [a, b] = g.input[i];
        tag[a] |= tag[i];
        tag[b] |= tag[i];
        if tag[i] == 0 {
            return None;
        }
    }
    let mut groups = vec![Vec::<usize>::new(); n];
    for i in g.n..size {
        let mut m = tag[i];
        while m != 0 {
            groups[m.trailing_zeros() as usize].push(i);
            m &= m - 1;
        }
    }
    let active = g.uses[..g.n].iter().filter(|&&c| c > 0).count();
    let mut frontier = vec![Label {
        peak: active,
        end: active,
        ..Default::default()
    }];
    let mut refs = g.uses.clone();
    let mut moved = Vec::with_capacity(size);
    for depth in 0..n {
        let mut best: Map<Label> = Map::default();
        for st in frontier {
            refs.copy_from_slice(&g.uses);
            for i in g.n..size {
                if st.done & tag[i] != 0 {
                    let [a, b] = g.input[i];
                    refs[a] -= 1;
                    if a != b {
                        refs[b] -= 1
                    }
                }
            }
            for (j, group) in groups.iter().enumerate() {
                if st.done >> j & 1 != 0 {
                    continue;
                }
                let mut next = st;
                next.done |= 1u64 << j;
                next.sequence[depth] = j as u8;
                moved.clear();
                for &i in group {
                    if st.done & tag[i] != 0 {
                        continue;
                    }
                    let [a, b] = g.input[i];
                    moved.push(i);
                    refs[a] -= 1;
                    next.end -= usize::from(refs[a] == 0);
                    if a != b {
                        refs[b] -= 1;
                        next.end -= usize::from(refs[b] == 0)
                    }
                    next.peak = next.peak.max(next.end + 1);
                    next.area += next.end + 1;
                    if refs[i] > 0 {
                        next.end += 1
                    }
                    if next.peak > regs {
                        break;
                    }
                }
                for &i in &moved {
                    let [a, b] = g.input[i];
                    refs[a] += 1;
                    if a != b {
                        refs[b] += 1
                    }
                }
                if next.peak > regs {
                    continue;
                }
                let kv = best.entry(next.done).or_insert(next);
                if (next.peak, next.area) < (kv.peak, kv.area) {
                    *kv = next
                }
            }
        }
        if best.is_empty() {
            return None;
        }
        frontier = best.into_values().collect();
        if n > 11 && frontier.len() > 24 {
            frontier.sort_unstable_by_key(|s| (s.end * 3 + s.peak, s.area, s.done));
            frontier.truncate(24);
        }
    }
    let mut output = vec![];
    let mut done = 0u64;
    for &j in &frontier[0].sequence[..n] {
        output.extend(
            groups[j as usize]
                .iter()
                .filter(|&&i| tag[i] & done == 0)
                .copied(),
        );
        done |= 1u64 << j;
    }
    (output.len() == g.len()).then_some(output)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{data::*, pool::*};
    #[test]
    fn pressure_overlapping_cones() {
        let p = Puzzle {
            start: vec![2, 3],
            t: vec![10, 11, 14, 18],
            l: 99,
            id: "test".into(),
            idx: 0,
            family: "test".into(),
        };
        let g = Graph::compact(
            &p,
            &[
                plus(2, 3),
                mul(3, 3),
                plus(5, 2),
                mul(5, 2),
                plus(9, 2),
                plus(7, 7),
                mul(9, 2),
            ],
        );
        // Every first target in this example needs all three old
        // values again, so even the best order requires a fourth slot.
        assert!(order(&g, 3).is_none());
        assert!(order(&g, 4).is_some());
        // Now computing 9 consumes the last use of 3. Visiting that
        // branch first frees enough space, unlike the stored order.
        let p = Puzzle {
            t: vec![8, 11, 12, 18],
            ..p
        };
        let g = Graph::compact(
            &p,
            &[
                plus(2, 2),
                mul(3, 3),
                plus(4, 2),
                mul(4, 2),
                plus(9, 2),
                plus(6, 6),
                mul(9, 2),
            ],
        );
        assert!(g.allocate(3, false, g.len()).is_none());
        assert!(order(&g, 2).is_none());
        let seq = order(&g, 3).unwrap();
        let k = Graph::from(&p, &seq.iter().map(|&i| g.s[i]).collect::<Vec<_>>());
        let prog = k.allocate(3, false, g.len()).unwrap();
        assert_eq!(decode(&p, &prog).unwrap().len(), g.len());
    }
}
