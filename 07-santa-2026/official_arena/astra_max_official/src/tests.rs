use super::*;
fn puzzles(practice: bool) -> Vec<referee::Puzzle> {
    let file = if practice {
        "../../data/official/practice_puzzles.csv"
    } else {
        "../../data/official/puzzles.csv"
    };
    referee::read_puzzles(&fs::read(file).unwrap()).unwrap()
}
#[test]
fn official_contract() {
    let ps = puzzles(false);
    assert_eq!(ps.len(), 1000);
    assert_eq!(ps.iter().map(|p| p.targets.len()).sum::<usize>(), 26902);
    assert_eq!(
        ps.iter()
            .map(|p| p.lower_bound(referee::Coverage::default()))
            .sum::<usize>(),
        26898
    );
    assert_eq!(puzzles(true).len(), 200);
}
#[test]
fn official_tiny_exact() {
    for practice in [true, false] {
        let mut count = 0;
        for r in puzzles(practice).iter().filter(|r| r.value_limit <= 20) {
            let p = convert(r);
            let v = tiny::exact(&p).unwrap();
            count += 1;
            assert!(verify_program_fast(&p, &v));
            assert_eq!(
                referee::verify(r, &to_ref(&v), referee::Coverage::default()).unwrap(),
                v.len()
            );
        }
        assert_eq!(count, 16);
    }
}
#[test]
fn replay_sample_and_reject_invalid_mutations() {
    let ps = puzzles(false);
    let mut reader = csv::Reader::from_path("../../data/official/sample_submission.csv").unwrap();
    let row = reader.records().next().unwrap().unwrap();
    let r = ps.iter().find(|p| p.id == row[0]).unwrap();
    let p = convert(r);
    let v = referee::parse_cell(&row[1]).unwrap();
    assert!(verify_program_fast(&p, &from_ref(&v)));
    assert_eq!(to_ref(&from_ref(&v)), v);
    let mut bad = v.clone();
    bad[0].3 = 48;
    assert!(!verify_program_fast(&p, &from_ref(&bad)));
    bad[0] = referee::Inst(referee::Op::Sub, 0, 0, 0);
    assert!(!verify_program_fast(&p, &from_ref(&bad)));
    bad[0] = referee::Inst(referee::Op::Div, 0, 1, 0);
    assert!(!verify_program_fast(&p, &from_ref(&bad)));
    let mut overflow = v;
    let last = overflow.last().unwrap().3;
    overflow.push(referee::Inst(referee::Op::Mul, last, last, last));
    assert!(!verify_program_fast(&p, &from_ref(&overflow)));
}
#[test]
fn real_rows_beam_and_repair() {
    for r in puzzles(true).iter().take(7) {
        let p = convert(r);
        let mut rng = Rng::from_str_seed(&p.id);
        let v = beam::build(&p, 0, 6, &mut rng).unwrap();
        assert!(verify_program_fast(&p, &v));
        let q = lns::improve(&p, &v, 1, 12, 60, &mut rng);
        let z = exchange::improve(&p, &q, 1);
        assert!(z.len() <= q.len() && q.len() <= v.len());
        assert_eq!(
            referee::verify(r, &to_ref(&z), referee::Coverage::default()).unwrap(),
            z.len()
        );
    }
}
#[test]
fn depth_three_covers_observed_prefixes() {
    let ps = puzzles(true);
    for r in ps.iter().take(12) {
        let p = convert(r);
        let mut rng = Rng::from_str_seed(&p.id);
        let g = beam::seed(&p, 0, &mut rng);
        for i in p.starting_values.len()..g.nodes.len() {
            let lo = i.saturating_sub(2).max(p.starting_values.len());
            let s: Vec<_> = g.nodes[..lo].iter().map(|n| n.val).collect();
            let tab = beam::Table::new(s.clone(), p.value_limit);
            let v = tab.mitm3(g.nodes[i].val).unwrap();
            assert!(v.len() <= i - lo + 1);
            let mut h = Dag::new(&s, p.value_limit);
            beam::apply(&mut h, &v).unwrap();
            assert!(h.contains(g.nodes[i].val));
        }
    }
}
