use super::*;
use referee::{Inst, Op};

fn tiny() -> Puzzle {
    Puzzle {
        id: "toy".into(),
        starting_values: vec![2, 3],
        targets: vec![6],
        value_limit: 7,
        family: None,
    }
}
fn temp_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("{name}-{}.json", std::process::id()))
}
#[test]
fn rejected_and_equal_proposals_do_not_mutate() {
    let p = tiny();
    let mode = Coverage::default();
    let mut entry = None;
    let binary = constructive_binary(&p, mode).unwrap();
    assert!(admit(&p, mode, &mut entry, "binary", binary, 0).unwrap());
    assert!(admit(&p, mode, &mut entry, "bad", vec![Inst(Op::Sub, 0, 1, 1)], 1).is_err());
    let shortest = vec![Inst(Op::Mul, 0, 1, 0)];
    assert!(admit(&p, mode, &mut entry, "best", shortest.clone(), 1).unwrap());
    assert!(!admit(&p, mode, &mut entry, "tie", shortest, 2).unwrap());
    let winner = entry.unwrap();
    assert_eq!(winner.history.len(), 2);
    assert_eq!(winner.solver, "best");
}
#[test]
fn disk_resume_rejects_stale_and_corrupt_state() {
    let ps = [tiny()];
    let path = temp_file("resume");
    let mode = Coverage::default();
    let mut reg = Registry::new("hash".into(), mode);
    seed_portfolio(&ps, &mut reg, &[]).unwrap();
    save(&path, &reg).unwrap();
    assert_eq!(
        Registry::load(&path, &ps, "hash", mode).unwrap().score(),
        reg.score()
    );
    assert!(Registry::load(&path, &ps, "other", mode).is_err());
    assert!(Registry::load(&path, &ps, "hash", Coverage::WritesOnly).is_err());
    reg.entries.get_mut("toy").unwrap().program.clear();
    save(&path, &reg).unwrap();
    assert!(Registry::load(&path, &ps, "hash", mode).is_err());
    fs::remove_file(path).unwrap();
}
#[test]
fn import_is_all_or_nothing_and_strictly_improves() {
    let ps = [tiny()];
    let path = temp_file("import");
    let mode = Coverage::default();
    let mut db = Registry::new("hash".into(), mode);
    let mut bytes = Vec::new();
    let programs = Submission::from([("toy".to_owned(), vec![Inst(Op::Mul, 0, 1, 0)])]);
    write_submission(&mut bytes, &ps, &programs, mode).unwrap();
    atomic(&path, &bytes).unwrap();
    seed_portfolio(&ps, &mut db, &[("wave2", &path)]).unwrap();
    assert_eq!(db.score(), 1);
    assert_eq!(db.entries["toy"].solver, "import_wave2");
    atomic(&path, b"id,program\ntoy,[]\n").unwrap();
    assert!(seed_portfolio(&ps, &mut db, &[("bad", &path)]).is_err());
    assert_eq!(db.programs(), programs);
    fs::remove_file(path).unwrap();
}
#[test]
fn lock_and_file_collisions() {
    let path = temp_file("lock");
    fs::create_dir_all(parent(&path)).unwrap();
    let guard = lock(&path).unwrap();
    assert!(lock(&path).is_err());
    assert!(distinct(&[&path, &path]).is_err());
    drop(guard);
    fs::remove_file(path).unwrap();
}
#[test]
fn benchmark_has_200_solvable_puzzles() {
    let bytes = bench::generate().unwrap();
    let puzzles = read_puzzles(&bytes).unwrap();
    assert_eq!(puzzles.len(), 200);
    assert_eq!(bytes, bench::generate().unwrap());
    for p in puzzles {
        let b = constructive_binary(&p, Coverage::default()).unwrap();
        referee::verify(&p, &b, Coverage::default()).unwrap();
    }
}
