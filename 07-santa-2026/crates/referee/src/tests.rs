use super::*;
use Op::*;
const NORMAL: Coverage = Coverage::InitialAndWrites;
fn toy() -> Puzzle {
    Puzzle {
        id: "x".into(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 9,
        family: None,
    }
}
fn example() -> Program {
    vec![
        Inst(Div, 0, 0, 1),
        Inst(Sub, 0, 1, 2),
        Inst(Add, 0, 2, 3),
        Inst(Add, 0, 3, 4),
    ]
}
fn loose() -> Puzzle {
    Puzzle {
        starting_values: vec![3, 2],
        targets: vec![],
        ..toy()
    }
}
#[test]
fn official_example_and_score() {
    assert_eq!(verify(&toy(), &example(), NORMAL).unwrap(), 4);
    let mut ops = example();
    ops.push(Inst(Div, 4, 4, 0));
    assert_eq!(verify(&toy(), &ops, NORMAL).unwrap(), 5);
    ops.push(Inst(Add, 4, 4, 0));
    assert!(verify(&toy(), &ops, NORMAL).is_err());
}
#[test]
fn initial_overwritten_and_writes_only() {
    let p = Puzzle {
        targets: vec![1, 3, 6],
        ..toy()
    };
    let mut prog = vec![Inst(Add, 0, 0, 0), Inst(Div, 0, 0, 0)];
    assert!(verify(&p, &prog, NORMAL).is_ok());
    assert!(verify(&p, &prog, Coverage::WritesOnly).is_err());
    prog.insert(0, Inst(Div, 0, 0, 47));
    prog.insert(1, Inst(Mul, 47, 0, 0));
    assert!(verify(&p, &prog, Coverage::WritesOnly).is_ok());
}
#[test]
fn register_extremes() {
    assert!(
        verify(
            &loose(),
            &[Inst(Add, 0, 1, 47), Inst(Sub, 47, 1, 47)],
            NORMAL
        )
        .is_ok()
    );
    for inst in [
        Inst(Add, 48, 1, 2),
        Inst(Add, 0, 48, 2),
        Inst(Add, 0, 1, 48),
        Inst(Div, 255, 255, 255),
    ] {
        assert!(verify(&loose(), &[inst], NORMAL).is_err());
    }
}
#[test]
fn undefined_read_including_destination() {
    for inst in [Inst(Add, 47, 1, 47), Inst(Sub, 0, 2, 1), Inst(Div, 3, 3, 3)] {
        assert!(verify(&loose(), &[inst], NORMAL).is_err());
    }
}
#[test]
fn arithmetic_boundaries() {
    for inst in [
        Inst(Sub, 0, 0, 0),
        Inst(Sub, 1, 0, 1),
        Inst(Div, 0, 1, 1),
        Inst(Div, 1, 0, 1),
    ] {
        assert!(verify(&loose(), &[inst], NORMAL).is_err());
    }
    assert_eq!(
        evaluate(Div, MAX_VALUE, 10, MAX_VALUE),
        Some(MAX_VALUE / 10)
    );
    assert_eq!(evaluate(Div, 10, 0, MAX_VALUE), None);
    assert_eq!(evaluate(Add, MAX_VALUE - 1, 1, MAX_VALUE), Some(MAX_VALUE));
    assert_eq!(evaluate(Add, MAX_VALUE, 1, MAX_VALUE), None);
    assert_eq!(
        evaluate(Mul, 1_000_000_000, 1_000_000_000, MAX_VALUE),
        Some(MAX_VALUE)
    );
    assert_eq!(evaluate(Mul, 1_000_000_001, 1_000_000_000, MAX_VALUE), None);
    assert_eq!(evaluate(Mul, MAX_VALUE, MAX_VALUE, MAX_VALUE), None);
    assert_eq!(evaluate(Mul, 1 << 40, (1 << 40) + 1, MAX_VALUE), None);
    assert_eq!(evaluate(Mul, u64::MAX, u64::MAX, u64::MAX), None);
}
#[test]
fn intermediate_limit() {
    let p = Puzzle {
        targets: vec![3],
        ..toy()
    };
    assert!(
        verify(
            &p,
            &[Inst(Mul, 0, 0, 1), Inst(Add, 1, 0, 1), Inst(Sub, 1, 0, 1)],
            NORMAL
        )
        .is_err()
    );
}
#[test]
fn instruction_boundary() {
    let mut ops = vec![Inst(Div, 0, 0, 0); MAX_OPS];
    assert_eq!(verify(&loose(), &ops, NORMAL).unwrap(), MAX_OPS);
    ops.push(ops[0]);
    assert!(verify(&loose(), &ops, NORMAL).is_err());
    assert!(parse_cell(&serde_json::to_string(&ops).unwrap()).is_err());
}
#[test]
fn unescaped_cell_bytes() {
    let cell = "[]".to_string() + &" ".repeat(CELL_BYTES - 2);
    assert_eq!(parse_cell(&cell).unwrap(), vec![]);
    assert!(parse_cell(&(cell.clone() + " ")).is_err());
    for (tail, ok) in [("", true), (" ", false)] {
        let csv = format!("id,program\r\nx,\"{cell}{tail}\"\r\n");
        assert_eq!(
            read_submission(csv.as_bytes(), &[loose()], NORMAL).is_ok(),
            ok
        );
    }
}
#[test]
fn json_grammar() {
    for bad in [
        "null",
        "{}",
        "[{}]",
        r#"[[{"+":null},0,0,0]]"#,
        r#"[["+",0,0]]"#,
        r#"[["+",0,0,0,0]]"#,
        r#"[["*",0,-1,0]]"#,
        r#"[["%",0,0,0]]"#,
        r#"[["+",false,0,0]]"#,
        r#"[["+",0.0,0,0]]"#,
        r#"[["/",256,0,0]]"#,
        "[] x",
    ] {
        assert!(parse_cell(bad).is_err(), "{bad}");
    }
}
#[test]
fn csv_roundtrip_order_and_escaping() {
    let a = toy();
    let b = Puzzle {
        id: "b,\"two".into(),
        ..loose()
    };
    let programs = Submission::from([(a.id.clone(), example()), (b.id.clone(), vec![])]);
    let mut buf = vec![];
    write_submission(&mut buf, &[a.clone(), b.clone()], &programs, NORMAL).unwrap();
    assert_eq!(
        read_submission(&buf, &[b, a], NORMAL).unwrap(),
        (programs, 4)
    );
    assert!(read_submission(b"id,program\nx,\"[\n]\"\n", &[loose()], NORMAL).is_ok());
}
#[test]
fn strict_submission() {
    for bad in [
        "id,program\n",
        "id,program\ny,[]",
        "id,program\nx,[]\nx,[]",
        "id,program\nx,[]\ny,[]",
        "program,id\n[],x",
        "id,program,z\nx,[],0",
        "id,program\nx,\"[]",
        "id,program\nx,\"[]\" ",
        "id,program\nx,[]\n\n",
        "id,program\nx,[],",
    ] {
        assert!(
            read_submission(bad.as_bytes(), &[loose()], NORMAL).is_err(),
            "{bad}"
        );
    }
    assert!(read_submission(b"id,program\nx,\xff", &[loose()], NORMAL).is_err());
    let mut dst = vec![];
    assert!(
        write_submission(
            &mut dst,
            &[toy()],
            &Submission::from([("x".into(), vec![])]),
            NORMAL
        )
        .is_err()
    );
    assert!(dst.is_empty());
}
#[test]
fn puzzle_schema_and_bounds() {
    let head = "id,starting_values,targets,value_limit,registers";
    for row in [
        "x,[0],[2],3,48",
        "x,[],[1],1,48",
        "x,[1],[1],1,47",
        "x,[3],[1],1,48",
        "x,[1],[2],1,48",
        "x,[1],[1],1000000000000000001,48",
        "x,[1],\"[2,1]\",2,48",
        "x,[1],[1],1,48\nx,[1],[1],1,48",
    ] {
        assert!(
            read_puzzles(format!("{head}\n{row}").as_bytes()).is_err(),
            "{row}"
        );
    }
    assert!(
        Puzzle {
            starting_values: vec![1; 49],
            ..loose()
        }
        .check()
        .is_err()
    );
    let data = format!("{head},family,design_tier,lower_bound\nx,[3],\"[1,3]\",3,48,tiny,easy,1\n");
    let puzzles = read_puzzles(data.as_bytes()).unwrap();
    assert_eq!(puzzles[0].family.as_deref(), Some("tiny"));
}
#[test]
fn checksum_test_vector() {
    assert_eq!(
        sha256(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}
