use super::*;
use crate::{
    dag::{Graph, forced_spill},
    pool::*,
};
fn puzzle(start: &[V], goals: &[V], limit: V) -> Puzzle {
    Puzzle {
        start: start.to_vec(),
        t: goals.to_vec(),
        l: limit,
        id: "test".into(),
        family: "test".into(),
        idx: 0,
    }
}
#[test]
fn chain_matching_current_limit() {
    let p = puzzle(&[3, 5], &[3, 8, 40], 40);
    let ok = [Inst(b'+', 0, 1, 0), Inst(b'*', 0, 1, 1)];
    assert!(decode(&p, &ok).is_some());
    for last in [
        Inst(b'-', 0, 0, 1),
        Inst(b'/', 0, 1, 2),
        Inst(b'*', 0, 0, 1),
        Inst(b'+', 0, 48, 1),
        Inst(b'+', 0, 9, 1),
        Inst(b'+', 0, 1, 48),
    ] {
        assert!(decode(&p, &[ok[0], last]).is_none())
    }
    assert!(decode(&p, &[ok[0]; 4097]).is_none())
}
#[test]
fn divisor_witnesses() {
    assert_eq!(factor::sqroot(12 * 12 * 5), 12);
    for v in [
        1,
        2,
        72,
        52420,
        131 * 163 * 2621,
        4_675_865_791,
        510079813411102740,
        999999999999999999,
    ] {
        let factors = factor::factors(v);
        assert_eq!(factors.iter().product::<V>(), v);
        let mut d = factor::divisors(v, 1 << 22);
        let before = d.len();
        d.sort_unstable();
        d.dedup();
        assert_eq!(before, d.len());
        assert!(d.iter().all(|&x| x <= 1 << 22 && v % x == 0))
    }
}
#[test]
fn reversed_subtraction_and_witness_replay() {
    for pool in [
        vec![2, 3, 7, 23, 111],
        vec![8, 30, 31, 53, 149, 289],
        vec![43, 101, 303, 611, 853],
    ] {
        let b = Pool::from(&pool, 2048);
        for z in 1..=2048 {
            if let Some(q) = b.four(z) {
                let mut vs = b.set.clone();
                assert!(q.len() <= 4);
                for e in q {
                    assert!(vs.contains(&e.a) && vs.contains(&e.b));
                    assert_eq!(arith(e.a, e.op, e.b, b.limit), Some(e.z), "z={z} {e:?}");
                    vs.insert(e.z);
                }
                assert!(vs.contains(&z))
            }
        }
    }
}
#[test]
fn full_bank_and_active_gap() {
    let live: Vec<V> = (101..=144).collect();
    let b = Pool::from(&live, 1_000_000_000_000);
    let mut stats = lns::Counts::default();
    let t = 143 * 142 * 107 + 141 + 144;
    let q = beam::solve(&b, t, Some(144), 5, 8, true, &mut stats).unwrap();
    let mut produced = b.set.clone();
    for x in q {
        assert!(produced.contains(&x.a) && produced.contains(&x.b));
        assert_eq!(Some(x.z), arith(x.a, x.op, x.b, b.limit));
        produced.insert(x.z);
    }
    assert!(produced.contains(&t));
    assert_eq!(stats.shifts, 2 * (2 * 44 + 1));
    assert!(stats.hits > 0)
}
#[test]
fn signed_live_rounding_and_followup() {
    let mut b = Builder::new(&puzzle(&[15, 58, 99, 10001], &[], 200000));
    let t = 15 * (10001 - 99) - 58;
    let mut plan = None;
    build::test_chain(&mut b, t, 10001, 15, &mut plan);
    assert_eq!(plan, Some(3));
    assert!(b.have.contains(&t));
    assert_eq!(b.ops.len(), 3);
}
#[test]
fn two_stage_perturbation() {
    let mut b = Builder::new(&puzzle(
        &[9, 20, 261, 2621, 567890123],
        &[],
        100_000_000_000_000,
    ));
    let t = 2621 * (20 * (567890123 - 261) + 9);
    let mut length = None;
    build::test_chain(&mut b, t, 567890123, 52420, &mut length);
    assert!(b.have.contains(&t));
    assert!(length.unwrap() <= 4)
}
#[test]
fn shared_helper_pair_and_cycle() {
    let p = puzzle(&[2, 3], &[16, 21], 1000);
    let g = Graph::compact(
        &p,
        &[
            plus(2, 3),
            mul(5, 3),
            div(2, 2),
            plus(15, 1),
            mul(3, 2),
            plus(15, 6),
        ],
    );
    let cut = g.cut(&[g.ids[&16], g.ids[&21]]);
    assert_eq!(cut.saved, 6);
    assert!(
        g.patch(&p, &cut, &[minus(21, 5), plus(16, 5), plus(2, 3)])
            .is_none()
    );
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
fn shared_graft_and_all_modes_preserve_replay() {
    let p = puzzle(&[2, 3, 7], &[17, 20, 34, 41], 400);
    let raw = vec![
        plus(2, 3),
        mul(5, 3),
        plus(15, 2),
        plus(15, 5),
        plus(17, 17),
        plus(34, 7),
    ];
    let g = Graph::compact(&p, &raw);
    let initial = g.allocate(48, true, 30).unwrap();
    let alt = vec![
        mul(7, 2),
        plus(14, 3),
        plus(17, 3),
        plus(17, 17),
        plus(34, 7),
    ];
    let mut c = lns::Counts::default();
    let a = pivot::explore(&p, &initial, &[alt.clone()], &mut c, 455, 4, 8);
    let b = bank::deep::run(&p, &a, &[alt], &mut c, 677, 4, 3);
    let d = bank::wide::run(&p, &b, &mut c, 22, 4, 2);
    assert!(a.len() <= initial.len() && b.len() <= a.len() && d.len() <= b.len());
    for r in [a, b, d] {
        assert!(decode(&p, &r).is_some())
    }
}
#[test]
fn carried_denominator_divides_first() {
    let p = puzzle(&[42, 7, 13], &[78], 80);
    let code = [Inst(b'/', 0, 1, 1), Inst(b'*', 1, 2, 2)];
    assert!(decode(&p, &code).is_some());
    assert!(arith(42, b'*', 13, 80).is_none());
}
