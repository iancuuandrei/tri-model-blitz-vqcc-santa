use super::*;
use crate::{beam::*, dag::*, dict::*, hyper::*, learn::*};
fn puzzle(start: &[V], t: &[V], l: V) -> Puzzle {
    Puzzle {
        id: "test".into(),
        start: start.to_vec(),
        t: t.to_vec(),
        l,
        family: "".into(),
        idx: 0,
    }
}
#[test]
fn arithmetic_and_initial() {
    let p = puzzle(&[2, 5], &[2, 3, 6], 10);
    assert!(decode(&p, &[Inst(b'-', 1, 0, 1), Inst(b'*', 1, 0, 1)]).is_some());
    for op in [
        Inst(b'/', 1, 0, 1),
        Inst(b'*', 1, 1, 1),
        Inst(b'-', 0, 1, 1),
        Inst(b'+', 0, 2, 2),
    ] {
        assert!(decode(&p, &[op]).is_none());
    }
    assert!(
        arith(
            1_000_000_000_000_000_000,
            b'*',
            1_000_000_000_000_000_000,
            V::MAX
        )
        .is_none()
    );
}
#[test]
fn all_dictionary_witnesses_and_distances() {
    let d = Dict::build(vec![1, 3, 7, 9, 23, 41, 97], 100000, &Map::default());
    let mut one: Set = d.b.iter().copied().collect();
    for &a in &d.b {
        for &b in &d.b {
            for &op in b"+-*/" {
                if let Some(v) = arith(a, op, b, d.l) {
                    one.insert(v);
                }
            }
        }
    }
    let mut two = one.clone();
    for &a in &one {
        for &b in d.b.iter().chain([a].iter()) {
            for &op in b"+-*/" {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(v) = arith(x, op, y, d.l) {
                        two.insert(v);
                    }
                }
            }
        }
    }
    assert_eq!(one.len(), d.one.e.len());
    assert_eq!(two.len(), d.two.e.len());
    for &x in &two {
        let at = d.two.find(x).unwrap();
        let mut path = vec![];
        d.emit(at, &mut path);
        let mut available = d.b.clone();
        assert_eq!(at.cost(), path.len());
        for v in path {
            assert!(available.contains(&v.a) && available.contains(&v.b));
            assert_eq!(arith(v.a, v.op, v.b, d.l), Some(v.z));
            available.push(v.z);
        }
        assert!(available.contains(&x));
    }
    for i in 1..=1000 {
        let x = 1 + mix(i) % 100000;
        assert_eq!(
            d.two.dist(x),
            two.iter().map(|&v| x.abs_diff(v)).min().unwrap()
        );
        assert_eq!(
            d.modular(x),
            d.b.iter()
                .filter(|&&a| a > 1)
                .map(|&a| (x % a).min(a - x % a))
                .min()
                .unwrap()
        );
    }
}
#[test]
fn pressured_replay() {
    // 4 helpers are all needed later, 2 immutable inputs, only 5 registers.
    let p = puzzle(&[2, 3], &[17, 23, 31, 43], 100);
    let s = [
        Step::new(2, b'+', 3, 5),
        Step::new(3, b'*', 3, 9),
        Step::new(5, b'+', 2, 7),
        Step::new(9, b'+', 2, 11),
        Step::new(5, b'+', 9, 14),
        Step::new(14, b'+', 3, 17),
        Step::new(5, b'*', 7, 35),
        Step::new(35, b'-', 11, 24),
        Step::new(24, b'+', 7, 31),
        Step::new(9, b'+', 7, 16),
        Step::new(16, b'+', 7, 23),
        Step::new(11, b'+', 9, 20),
        Step::new(20, b'+', 23, 43),
    ];
    let g = Graph::compact(&p, &s);
    assert!(g.allocate(5, false, 500).is_none());
    for weighted in [false, true] {
        let spill = forced_spill(&g, 5, weighted, 500).unwrap();
        assert!(spill.len() > g.len());
        assert!(spill.iter().all(|i| i.3 < 5));
        assert!(decode(&p, &spill).is_some());
        assert!(forced_spill(&g, 5, weighted, g.len()).is_none());
    }
    let prog = g.allocate(5, true, 500).unwrap();
    assert!(decode(&p, &prog).is_some());
    assert!(prog.iter().all(|i| i.3 < 5));
    let cut = g.cut(&[g.ids[&7]]);
    assert!(cut.blocked[g.ids[&23]]);
    assert!(g.patch(&p, &cut, &[Step::new(23, b'-', 16, 7)]).is_none());
}
#[test]
fn beam_and_collision() {
    let b = vec![2, 3, 7, 13, 121];
    let d = Dict::build(b.clone(), 1000000, &Map::default());
    let f: Map<V> = b.iter().map(|&v| (v, 0)).collect();
    let t = [121 * 181 + 3, 121 * 181 + 7, 121 * 181 + 13];
    let fr = Frontier::build(&t, &d, &[6; 3], &f);
    assert_eq!(fr.gravity[&(121 * 181)].count_ones(), 3);
    let freq = Map::default();
    let c = Ctx {
        lookahead: true,
        cache: &FeatureCache::new(),
        d: &d,
        full: &f,
        gravity: &fr.gravity,
        model: None,
        freq: &freq,
        jumping: false,
        width: 6,
        mask: 1,
        alpha: 0.15,
        scan: 1,
    };
    let p = puzzle(&b, &[t[0]], d.l);
    let path = solve(&c, t[0], 10).unwrap();
    let g = Graph::compact(&p, &path);
    assert!(decode(&p, &g.allocate(48, true, 10).unwrap()).is_some());
}
#[test]
fn features_finite() {
    let d = Dict::build(
        vec![3, 4, 10, 12, 23, 101],
        1_000_000_000_000_000_000,
        &Map::default(),
    );
    let cache = FeatureCache::new();
    for x in [1, 11, 1000000000000000000, 1 << 59] {
        let f = features(x, &d, 2);
        assert_eq!(f, cache.get(x, &d, 2));
        assert_eq!(features(x, &d, 5), cache.get(x, &d, 5));
        assert!(f.iter().all(|v| v.is_finite()));
        if x == 1 << 59 {
            assert_eq!(f[6], 1.);
            assert_eq!(f[7], 59.)
        }
    }
}
#[test]
fn wide_uses_high_indices_and_masks() {
    let p = puzzle(&[1, 2], &[330], 200000);
    let steps: Vec<_> = (3..=330).map(|i| Step::new(i - 1, b'+', 1, i)).collect();
    let g = Graph::compact(&p, &steps);
    let full: Map<V> =
        g.s.iter()
            .map(|s| (s.z, if s.z == 329 { 1 } else { 0 }))
            .collect();
    let mut d = Dict::build(p.start.clone(), p.l, &full);
    d.widen(&g, &full);
    let x = d.wide_find(330 * 329, 0).unwrap();
    assert!(d.wide_find(x.v, 1).is_none());
    let mut trace = vec![];
    d.emit(x, &mut trace);
    assert_eq!(trace.len(), 1);
    assert_eq!(trace[0].a * trace[0].b, x.v)
}
#[test]
fn exact_division_limits() {
    let d = Dict::build(vec![2, 5, 11], 100, &Map::default());
    let valid = Edge::new(27, lit(5), lit(11), lit(1), lit(2));
    let mut out = vec![];
    assert!(valid.emit(&d, &mut out));
    assert_eq!(out.last(), Some(&Step::new(54, b'/', 2, 27)));
    assert!(!Edge::new(27, lit(5), lit(11), lit(2), lit(2)).emit(&d, &mut vec![]));
    assert!(!Edge::new(51, lit(9), lit(11), lit(3), lit(2)).emit(&d, &mut vec![]));
}
