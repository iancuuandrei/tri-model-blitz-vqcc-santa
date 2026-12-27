#![allow(dead_code)]
#[path = "../src/exact.rs"]
mod exact;
#[path = "../src/machine.rs"]
mod machine;
use machine::*;

// Independent forward enumeration in a finite universe. No goal closure
// or reverse transitions are used in this reference implementation.
fn distance(p: &Puzzle) -> usize {
    let mask = |s: &[u64]| s.iter().fold(0usize, |m, x| m | 1 << (x - 1));
    let n = 1 << p.limit;
    let goal = mask(&p.goals);
    let initial = mask(&p.init);
    let mut dist = vec![usize::MAX; n];
    dist[initial] = 0;
    for m in initial..n {
        if dist[m] == usize::MAX {
            continue;
        }
        for a in 1..=p.limit {
            if m & (1 << (a - 1)) == 0 {
                continue;
            }
            for b in 1..=p.limit {
                if m & (1 << (b - 1)) == 0 {
                    continue;
                }
                for &op in b"+-*/" {
                    if let Some(z) = eval(op, a, b, p.limit) {
                        let j = m | (1 << (z - 1));
                        dist[j] = dist[j].min(dist[m] + 1);
                    }
                }
            }
        }
    }
    (0..n)
        .filter(|m| m & goal == goal)
        .map(|m| dist[m])
        .min()
        .unwrap()
}

#[test]
fn tiny_optima_agree_with_forward_enumeration() {
    for l in 3..=9 {
        for a in 1..=l {
            for b in 1..=l {
                let mut p = Puzzle {
                    id: String::new(),
                    family: String::new(),
                    init: vec![a],
                    goals: vec![b, l],
                    limit: l,
                    regs: 48,
                };
                p.goals.dedup();
                let g = exact::tiny(&p);
                assert!(full(&p, &g));
                assert_eq!(g.len(), distance(&p));
                let alt = exact::ida(&p, g.len() - p.lb()).unwrap();
                assert!(full(&p, &alt));
                assert_eq!(g.len(), alt.len());
            }
        }
    }
}

#[test]
fn exact_rules_and_last_use_reuse() {
    assert_eq!(eval(b'/', 5, 2, 100), None);
    assert_eq!(eval(b'/', 6, 2, 100), Some(3));
    assert_eq!(eval(b'-', 6, 6, 100), None);
    assert_eq!(eval(b'*', u64::MAX, 2, u64::MAX), None);
    let p = Puzzle {
        id: String::new(),
        family: String::new(),
        init: vec![2, 3],
        goals: vec![2, 5, 15],
        limit: 15,
        regs: 2,
    };
    let c = compile(&p, vec![add(2, 3), mul(5, 3)]).unwrap();
    assert_eq!(c.peak, 2);
    assert!(full(&p, &c.prog));
}
