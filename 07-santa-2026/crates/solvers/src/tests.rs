use super::*;
use referee::{MAX_VALUE, Op::*, verify};
fn puzzle(start: &[u64], targets: &[u64], limit: u64) -> Puzzle {
    Puzzle {
        id: "p".into(),
        starting_values: start.into(),
        targets: targets.into(),
        value_limit: limit,
        family: None,
    }
}
#[test]
fn binary_maximum_and_all_registers() {
    for mode in [Coverage::InitialAndWrites, Coverage::WritesOnly] {
        let p = puzzle(&[9; 48], &[1, 2, 9, MAX_VALUE - 1, MAX_VALUE], MAX_VALUE);
        let b = constructive_binary(&p, mode).unwrap();
        assert!(verify(&p, &b, mode).unwrap() < 250);
        let p = puzzle(&[1], &[1], 1);
        assert_eq!(
            constructive_binary(&p, mode).unwrap().len(),
            p.lower_bound(mode)
        );
    }
}
#[test]
fn windowed_fallback_covers_dense_and_wide_sets() {
    let mut rng = Random(830);
    let mut targets = (0..180)
        .map(|_| 1 + rng.draw() % MAX_VALUE)
        .collect::<Vec<_>>();
    targets.sort_unstable();
    targets.dedup();
    for p in [
        puzzle(&[99], &targets, MAX_VALUE),
        puzzle(&[1], &(2..=4097).collect::<Vec<_>>(), 4097),
    ] {
        let mode = Coverage::default();
        let prog = constructive_binary(&p, mode).unwrap();
        assert!(verify(&p, &prog, mode).is_ok());
    }
}
#[test]
fn no_impossible_guarantee() {
    let p = puzzle(&[1], &(2..=4098).collect::<Vec<_>>(), 4098);
    assert!(constructive_binary(&p, Coverage::default()).is_none());
}
#[test]
fn beam_and_shortcuts() {
    let p = puzzle(&[3], &[1, 2, 5, 8], 9);
    let mode = Coverage::default();
    let program = bidir_beam(&p, mode, 0).unwrap();
    assert_eq!(verify(&p, &program, mode).unwrap(), 4);
    let route = beam::meet(&[2, 3], 79, 100, 5, 128, 0).unwrap();
    let sample = puzzle_for_beam();
    let mut d = dag::Dag::new(&sample, mode);
    for x in route {
        d.push(x).unwrap();
    }
    assert!(d.schedule().unwrap().len() <= 3);
}
fn puzzle_for_beam() -> Puzzle {
    puzzle(&[2, 3], &[79], 100)
}
#[test]
fn dag_cse_dead_and_overwrite() {
    let p = puzzle(&[2], &[8], 100);
    let prog = [
        Inst(Add, 0, 0, 1),
        Inst(Mul, 0, 0, 2),
        Inst(Add, 1, 2, 1),
        Inst(Div, 1, 1, 1),
    ];
    let opt = lns_peephole(&p, Coverage::default(), &prog, 1, 5).unwrap();
    assert_eq!(verify(&p, &opt, Coverage::default()).unwrap(), 2);
}
#[test]
fn dag_linear_scan_long_chain() {
    let p = puzzle(&[1], &(2..=200).collect::<Vec<_>>(), 200);
    let mut d = dag::Dag::new(&p, Coverage::default());
    for x in 1..200 {
        d.push(dag::Expr(Add, 1, x)).unwrap();
    }
    let prog = d.schedule().unwrap();
    assert_eq!(verify(&p, &prog, Coverage::default()).unwrap(), 199);
    assert!(prog.iter().all(|i| i.3 <= 1));
}
#[test]
fn lns_replaces_nontrivial_chain() {
    let p = puzzle(&[2, 3], &[27], 30);
    let mode = Coverage::default();
    let old = constructive_binary(&p, mode).unwrap();
    let new = lns_peephole(&p, mode, &old, 9, 80).unwrap();
    assert!(verify(&p, &new, mode).unwrap() < old.len());
}
#[test]
fn portfolio_boundary_and_seed_variants() {
    let mut rng = Random(311);
    for i in 0..22 {
        let lim = [1, 2, 9, 47, 999, MAX_VALUE][i % 6];
        let starts = [1 + rng.draw() % lim, 1 + rng.draw() % lim];
        let mut targets = vec![
            starts[0],
            lim,
            1,
            1 + rng.draw() % lim,
            1 + rng.draw() % lim,
        ];
        targets.sort_unstable();
        targets.dedup();
        let p = puzzle(&starts, &targets, lim);
        for mode in [Coverage::InitialAndWrites, Coverage::WritesOnly] {
            let seed = i as u64;
            for prog in [
                constructive_binary(&p, mode),
                multi_target_chain(&p, mode, seed),
                bidir_beam(&p, mode, seed),
            ] {
                let prog = prog.unwrap();
                verify(&p, &prog, mode).unwrap();
            }
        }
    }
}
