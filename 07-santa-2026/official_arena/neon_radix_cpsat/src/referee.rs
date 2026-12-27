//! Exact Santa 2026 reference interpreter, CSV reader/writer, and verifier.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;

pub const MAX_VALUE: u64 = 1_000_000_000_000_000_000;
pub const REGISTERS: usize = 48;
pub const MAX_OPS: usize = 4096;
pub const CELL_BYTES: usize = 131_072;
pub const INPUT_HEADER: [&str; 5] = [
    "id",
    "starting_values",
    "targets",
    "value_limit",
    "registers",
];
pub const PRACTICE_EXTRA: [&str; 3] = ["family", "design_tier", "lower_bound"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub enum Op {
    #[serde(rename = "+")]
    Add,
    #[serde(rename = "-")]
    Sub,
    #[serde(rename = "*")]
    Mul,
    #[serde(rename = "/")]
    Div,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Inst(pub Op, pub u8, pub u8, pub u8);

impl TryFrom<String> for Op {
    type Error = &'static str;
    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        match value.as_str() {
            "+" => Ok(Self::Add),
            "-" => Ok(Self::Sub),
            "*" => Ok(Self::Mul),
            "/" => Ok(Self::Div),
            _ => Err("expected +, -, * or /"),
        }
    }
}

pub type Program = Vec<Inst>;
pub type Submission = BTreeMap<String, Program>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Puzzle {
    pub id: String,
    pub starting_values: Vec<u64>,
    pub targets: Vec<u64>,
    pub value_limit: u64,
    pub family: Option<String>,
}

impl Puzzle {
    pub fn check(&self) -> Result<()> {
        ensure!(
            !self.id.is_empty() && self.id.trim() == self.id && !self.id.contains(char::is_control),
            "invalid id"
        );
        ensure!(
            (1..=REGISTERS).contains(&self.starting_values.len()),
            "need 1..=48 initial registers"
        );
        ensure!(
            (1..=MAX_VALUE).contains(&self.value_limit),
            "illegal value_limit"
        );
        ensure!(
            self.targets.windows(2).all(|w| w[0] < w[1]),
            "targets must be strictly increasing"
        );
        ensure!(
            self.starting_values
                .iter()
                .chain(&self.targets)
                .all(|v| (1..=self.value_limit).contains(v)),
            "initial value or target out of bounds"
        );
        Ok(())
    }

    pub fn lower_bound(&self) -> usize {
        self.targets
            .iter()
            .filter(|v| !self.starting_values.contains(v))
            .count()
    }

    pub fn max_bits(&self) -> u32 {
        self.targets
            .iter()
            .copied()
            .max()
            .map_or(0, |v| 64 - v.leading_zeros())
    }
}

#[inline(always)]
pub fn evaluate(op: Op, a: u64, b: u64, limit: u64) -> Option<u64> {
    if a == 0 || b == 0 || a > limit || b > limit {
        return None;
    }
    let result = match op {
        Op::Add => a as u128 + b as u128,
        Op::Sub if a > b => (a - b) as u128,
        Op::Mul => a as u128 * b as u128,
        Op::Div if a % b == 0 => (a / b) as u128,
        _ => return None,
    };
    (result <= limit as u128).then_some(result as u64)
}

pub fn verify(p: &Puzzle, program: &[Inst]) -> Result<usize> {
    ensure!(
        program.len() <= MAX_OPS,
        "{} instructions exceeds {MAX_OPS}",
        program.len()
    );
    let mut reg = [0u64; REGISTERS];
    reg[..p.starting_values.len()].copy_from_slice(&p.starting_values);
    let mut remaining: HashSet<u64> = p.targets.iter().copied().collect();
    for v in &p.starting_values {
        remaining.remove(v);
    }
    for (pc, &Inst(op, i, j, k)) in program.iter().enumerate() {
        let (i, j, k) = (i as usize, j as usize, k as usize);
        ensure!(
            i.max(j).max(k) < REGISTERS,
            "pc {pc}: register outside 0..47"
        );
        let (a, b) = (reg[i], reg[j]);
        ensure!(
            a != 0 && b != 0,
            "pc {pc}: undefined operand r{i}={a}, r{j}={b}"
        );
        let v = evaluate(op, a, b, p.value_limit).with_context(|| {
            format!("pc {pc}: illegal {a} {op:?} {b} (limit {})", p.value_limit)
        })?;
        reg[k] = v;
        remaining.remove(&v);
    }
    if let Some(v) = remaining.iter().min() {
        bail!("{} missing target(s), first {v}", remaining.len());
    }
    Ok(program.len())
}

pub fn parse_cell(cell: &str) -> Result<Program> {
    ensure!(
        cell.len() <= CELL_BYTES,
        "program cell exceeds {CELL_BYTES} UTF-8 bytes"
    );
    let program: Program =
        serde_json::from_str(cell).context("invalid program JSON or instruction shape")?;
    ensure!(program.len() <= MAX_OPS, "too many instructions");
    Ok(program)
}

pub fn read_puzzles(path: &Path) -> Result<Vec<Puzzle>> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let data = data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&data);
    let mut reader = csv::Reader::from_reader(data);
    let hdr = reader.headers()?;
    let practice = hdr
        .iter()
        .eq(INPUT_HEADER.into_iter().chain(PRACTICE_EXTRA));
    ensure!(
        practice || hdr.iter().eq(INPUT_HEADER),
        "unexpected puzzle header: {hdr:?}"
    );
    let mut ids = HashSet::new();
    let mut puzzles = vec![];
    for row in reader.records() {
        let r = row?;
        ensure!(ids.insert(r[0].to_owned()), "duplicate puzzle {}", &r[0]);
        ensure!(r[4].parse::<usize>()? == REGISTERS, "expected 48 registers");
        let puzzle = Puzzle {
            id: r[0].to_owned(),
            starting_values: serde_json::from_str(&r[1])?,
            targets: serde_json::from_str(&r[2])?,
            value_limit: r[3].parse()?,
            family: r.get(5).map(str::to_owned),
        };
        puzzle.check().with_context(|| puzzle.id.clone())?;
        puzzles.push(puzzle);
    }
    Ok(puzzles)
}

pub fn read_submission(path: &Path, puzzles: &[Puzzle]) -> Result<(Submission, usize)> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let data = data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&data);
    let mut reader = csv::Reader::from_reader(data);
    ensure!(
        reader.headers()?.iter().eq(["id", "program"]),
        "expected id,program header"
    );
    let mut out = Submission::new();
    for row in reader.records() {
        let r = row?;
        let prog = parse_cell(&r[1]).with_context(|| r[0].to_owned())?;
        ensure!(
            out.insert(r[0].to_owned(), prog).is_none(),
            "duplicate id {}",
            &r[0]
        );
    }
    let mut score = 0usize;
    for p in puzzles {
        let prog = out
            .get(&p.id)
            .with_context(|| format!("missing id {}", p.id))?;
        score += verify(p, prog).with_context(|| p.id.clone())?;
    }
    Ok((out, score))
}

pub fn write_submission(path: &Path, puzzles: &[Puzzle], programs: &Submission) -> Result<usize> {
    let mut score = 0usize;
    for p in puzzles {
        let prog = programs
            .get(&p.id)
            .with_context(|| format!("missing id {}", p.id))?;
        score += verify(p, prog).with_context(|| p.id.clone())?;
    }
    let tmp_path = path.with_extension("csv.tmp");
    {
        let file = std::fs::File::create(&tmp_path)?;
        let buf = std::io::BufWriter::new(file);
        let mut writer = csv::Writer::from_writer(buf);
        writer.write_record(["id", "program"])?;
        for p in puzzles {
            let json = serde_json::to_string(&programs[&p.id])?;
            ensure!(
                json.len() <= CELL_BYTES,
                "{} serialized cell too large",
                p.id
            );
            writer.write_record([p.id.as_str(), &json])?;
        }
        writer.flush()?;
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(score)
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut file = std::fs::File::open(path)?;
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
