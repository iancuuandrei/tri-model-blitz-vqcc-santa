use super::*;
use crate::{beam::*, dag::*, dict::*};
fn case(start: &[V], t: &[V]) -> Puzzle {
    Puzzle {
        id: "case".into(),
        start: start.to_vec(),
        t: t.to_vec(),
        l: 1_000_000,
        family: String::new(),
        idx: 0,
    }
}
#[test]
fn lattice_respects_headroom_and_recovers_small_residue() {
    // 67*3 = 20*10 + 1
    let mut ds = vec![];
    reduced_denominators(67, 20, 280, |d| ds.push(d));
    assert!(ds.contains(&3));
    assert!(ds.iter().all(|&d| d <= 4));
    let lim = 1_000_000_000_000_000_000;
    for i in 1..=10000 {
        let t = 1 + mix(i) % (lim / 2);
        let a = 3 + mix(!i) % (lim - 3);
        reduced_denominators(t, a, lim, |d| assert!(d >= 2 && d * t <= lim))
    }
}
#[test]
fn masked_donor_costs_and_shorter_competing_proof() {
    let full: Map<V> = [(3, 0), (7, 1), (10, 2)].into_iter().collect();
    let mut d = Dict::build(vec![3, 7, 10], 10000, &full);
    let s1 = vec![
        Step::new(7, b'-', 3, 4),
        Step::new(4, b'+', 3, 7),
        Step::new(4, b'*', 7, 28),
    ];
    let s2 = vec![
        Step::new(7, b'+', 7, 14),
        Step::new(14, b'+', 14, 28),
        Step::new(28, b'+', 10, 38),
    ];
    let s3 = vec![
        Step::new(10, b'*', 3, 30),
        Step::new(10, b'-', 7, 3),
        Step::new(30, b'+', 10, 40),
    ];
    d.inject(&[s1, s2, s3], &full);
    assert_eq!(d.anchors[&28].cost(), 2);
    assert!(d.valid(d.anchors[&28], 2));
    assert!(!d.valid(d.anchors[&38], 2));
    for &a in d.anchors.values() {
        let mut path = vec![];
        d.emit(a, &mut path);
        assert_eq!(a.cost(), path.len());
        let mut have = full.keys().copied().collect::<Set>();
        for s in path {
            assert!(have.contains(&s.a) && have.contains(&s.b));
            assert_eq!(arith(s.a, s.op, s.b, d.l), Some(s.z));
            have.insert(s.z);
        }
        assert!(have.contains(&a.v))
    }
}
#[test]
fn fixed_point_cannot_rely_on_a_cycle() {
    let p = case(&[2, 3], &[35]);
    let prog = vec![
        Inst(b'+', 0, 1, 2),
        Inst(b'+', 0, 2, 3),
        Inst(b'*', 2, 3, 4),
    ];
    assert_eq!(egraph::compress(&p, &prog, 2).len(), 3);
    let p = case(&[2, 3, 7], &[14]);
    let prog = vec![
        Inst(b'+', 0, 1, 3),
        Inst(b'+', 3, 0, 4),
        Inst(b'+', 4, 2, 5),
    ];
    let short = egraph::compress(&p, &prog, 2);
    assert_eq!(short.len(), 1);
    assert!(decode(&p, &short).is_some());
}
#[test]
fn factor_out_common_multiplier() {
    let p = case(&[11, 17, 31], &[868]);
    let prog = vec![
        Inst(b'*', 0, 2, 3),
        Inst(b'*', 1, 2, 4),
        Inst(b'+', 3, 4, 5),
    ];
    let (short, _) = egraph::run(&p, &prog, &[], 2, 5);
    assert_eq!(short.len(), 2);
    assert!(decode(&p, &short).is_some())
}
#[test]
fn exact_division_rewrite() {
    let p = case(&[221, 13, 39], &[20]);
    let prog = vec![
        Inst(b'/', 0, 1, 3),
        Inst(b'/', 2, 1, 4),
        Inst(b'+', 3, 4, 5),
    ];
    let (short, _) = egraph::run(&p, &prog, &[], 1, 5);
    assert_eq!(short.len(), 2);
    assert!(decode(&p, &short).is_some())
}
#[test]
fn reverse_radix_replays_and_keeps_all_goals() {
    let p = case(&[2, 3, 11], &[7, 77, 847, 1694, 1697]);
    let prog = vec![
        Inst(b'+', 0, 1, 3),
        Inst(b'+', 3, 0, 4),
        Inst(b'*', 4, 2, 5),
        Inst(b'*', 5, 2, 6),
        Inst(b'*', 0, 6, 7),
        Inst(b'+', 7, 1, 8),
    ];
    let g = Graph::compact(&p, &decode(&p, &prog).unwrap());
    assert_eq!(g.targets().len(), 5);
    let (v, _) = radix::run(&p, &prog, 6, 1);
    assert!(decode(&p, &v).is_some());
    assert!(v.len() <= prog.len())
}
#[test]
fn replay_sampled_official_winners_after_crossover() {
    let ps = puzzles(INPUT);
    let orig = read_prog(WARM, &ps);
    let x = read_prog("donors/astra_a.csv", &ps);
    for i in [0, 2, 4, 7, 17, 118, 276, 371, 592, 783, 983] {
        let p = &ps[i];
        let donor = decode(p, &x[i]).unwrap();
        let (u, _) = egraph::run(p, &orig[i], &[donor], 1, 101);
        let (v, _) = egraph::bridge::improve(p, &u, 1, 4, 15);
        assert!(v.len() <= u.len() && u.len() <= orig[i].len());
        assert!(decode(p, &v).is_some());
        let (walked, _) = repair::walk::run(p, &v, 5, 4, 91);
        assert!(walked.len() <= v.len() && decode(p, &walked).is_some());
        let (tri, _) = repair::walk::explore(p, &walked, 3, 4, 43, true);
        assert!(tri.len() <= walked.len() && decode(p, &tri).is_some())
    }
}
