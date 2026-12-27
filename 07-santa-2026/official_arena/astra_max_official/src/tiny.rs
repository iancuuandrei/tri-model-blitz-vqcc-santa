use super::*;
// Tiny instances never need a spill. A state is exactly the set of numbers
// available so far, so breadth-first search proves the first goal optimal.
pub fn exact(p: &Puzzle) -> Option<Program> {
    if p.value_limit > 20 {
        return None;
    }
    let mask = |v: &Vec<u64>| v.iter().fold(0usize, |m, &x| m | (1 << (x - 1)));
    let (root, end) = (mask(&p.starting_values), mask(&p.targets));
    let mut back = vec![None; 1 << p.value_limit];
    let mut queue = std::collections::VecDeque::from([root]);
    while let Some(m) = queue.pop_front() {
        if m & end == end {
            let mut path = vec![];
            let mut cur = m;
            while cur != root {
                let (before, op, a, b) = back[cur]?;
                path.push((op, a, b));
                cur = before;
            }
            let mut g = Dag::new(&p.starting_values, p.value_limit);
            for (op, a, b) in path.into_iter().rev() {
                g.add_op_vals(op, a, b)?;
            }
            return g.compile(p);
        }
        let vals: Vec<u64> = (1..=p.value_limit)
            .filter(|v| m & (1 << (v - 1)) != 0)
            .collect();
        for (i, &a) in vals.iter().enumerate() {
            for &b in &vals[..=i] {
                for op in [Add, Sub, Mul, Div] {
                    if let Some(x) = op.eval(a, b, p.value_limit) {
                        let n = m | (1 << (x - 1));
                        if m != n && back[n].is_none() {
                            back[n] = Some((m, op, a, b));
                            queue.push_back(n);
                        }
                    }
                }
            }
        }
    }
    None
}
