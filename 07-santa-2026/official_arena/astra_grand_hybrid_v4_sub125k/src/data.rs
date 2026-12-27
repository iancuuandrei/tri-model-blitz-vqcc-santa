use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    fs,
    hash::{BuildHasherDefault, Hasher},
};
pub type V = u64;
#[derive(Default)]
pub struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = mix(self.0 ^ n);
    }
    fn write(&mut self, b: &[u8]) {
        for &v in b {
            self.write_u64(v as u64)
        }
    }
}
pub type Map<T> = HashMap<V, T, BuildHasherDefault<Fx>>;
pub type Set = HashSet<V, BuildHasherDefault<Fx>>;
#[inline(always)]
pub fn mix(mut x: V) -> V {
    x = x.wrapping_mul(0x9e3779b97f4a7c15);
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8feb86659fd93);
    x ^ (x >> 29)
}
pub fn rnd(r: &mut V) -> V {
    *r = mix(r.wrapping_add(0xe7037ed1a0b428db));
    *r
}
#[derive(Clone, Debug)]
pub struct Puzzle {
    pub id: String,
    pub start: Vec<V>,
    pub t: Vec<V>,
    pub l: V,
    pub family: String,
    pub idx: usize,
}
#[inline(always)]
pub fn bits(x: V) -> u32 {
    64 - x.leading_zeros()
}
impl Puzzle {
    pub fn required(&self) -> usize {
        self.t.iter().filter(|x| !self.start.contains(x)).count()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inst(pub u8, pub u8, pub u8, pub u8);
pub type Prog = Vec<Inst>;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub a: V,
    pub b: V,
    pub z: V,
    pub op: u8,
}
impl Step {
    #[inline]
    pub fn new(a: V, op: u8, b: V, z: V) -> Self {
        Self { a, b, z, op }
    }
}
#[inline]
pub fn arith(a: V, op: u8, b: V, l: V) -> Option<V> {
    if a == 0 || b == 0 {
        return None;
    }
    let z = match op {
        b'+' => a.checked_add(b)?,
        b'-' => a.checked_sub(b)?,
        b'*' => a.checked_mul(b)?,
        b'/' if a % b == 0 => a / b,
        _ => 0,
    };
    (z > 0 && z <= l).then_some(z)
}
pub fn decode(p: &Puzzle, prog: &[Inst]) -> Option<Vec<Step>> {
    if prog.len() > 4096 {
        return None;
    }
    let mut reg = [0u64; 48];
    reg[..p.start.len()].copy_from_slice(&p.start);
    let mut s = Vec::with_capacity(prog.len());
    let mut seen: Set = p.start.iter().copied().collect();
    for &Inst(op, i, j, k) in prog {
        if i.max(j).max(k) >= 48 {
            return None;
        }
        let (a, b) = (reg[i as usize], reg[j as usize]);
        let z = arith(a, op, b, p.l)?;
        reg[k as usize] = z;
        seen.insert(z);
        s.push(Step::new(a, op, b, z));
    }
    p.t.iter().all(|v| seen.contains(v)).then_some(s)
}
pub fn family(s: &[V], t: &[V]) -> &'static str {
    let max = *t.last().unwrap();
    if t.len() <= 5 && bits(max) <= 10 {
        return "tiny";
    }
    if *s.iter().max().unwrap() > 40 && t[0] * 10 >= max {
        return "indep";
    }
    let mut m = [0; 20];
    for x in t {
        m[x.ilog10() as usize] += 1;
    }
    let dec = (0..20).max_by_key(|&i| (m[i], 20 - i)).unwrap();
    if t.len() >= 20 && dec >= 10 && m[dec] >= 12 {
        "mixed"
    } else if bits(max) >= 45 {
        "dag_big"
    } else {
        "dag_med"
    }
}
pub fn puzzles(file: &str) -> Vec<Puzzle> {
    let mut reader = csv::Reader::from_path(file).unwrap();
    assert!(reader.headers().unwrap().iter().eq([
        "id",
        "starting_values",
        "targets",
        "value_limit",
        "registers"
    ]));
    let mut ids = std::collections::BTreeSet::new();
    reader
        .records()
        .enumerate()
        .map(|(idx, r)| {
            let r = r.unwrap();
            let start: Vec<V> = serde_json::from_str(&r[1]).unwrap();
            let t: Vec<V> = serde_json::from_str(&r[2]).unwrap();
            let l: V = r[3].parse().unwrap();
            assert_eq!(&r[4], "48");
            assert!(
                l <= 1_000_000_000_000_000_000
                    && !t.is_empty()
                    && !start.is_empty()
                    && start.len() <= 48
            );
            assert!(
                t.windows(2).all(|a| a[0] < a[1])
                    && t.iter().chain(&start).all(|&x| x >= 1 && x <= l)
            );
            let family = family(&start, &t).to_string();
            let id = r[0].to_owned();
            assert!(ids.insert(id.clone()));
            Puzzle {
                id,
                start,
                t,
                l,
                family,
                idx,
            }
        })
        .collect()
}
pub fn read_prog(file: &str, ps: &[Puzzle]) -> Vec<Prog> {
    let mut reader = csv::Reader::from_path(file).unwrap();
    assert!(reader.headers().unwrap().iter().eq(["id", "program"]));
    let mut by_id = std::collections::BTreeMap::new();
    for row in reader.records() {
        let row = row.unwrap();
        assert!(row[1].len() <= 131072);
        let steps: Vec<(char, u8, u8, u8)> = serde_json::from_str(&row[1]).unwrap();
        let prog: Prog = steps
            .into_iter()
            .map(|(op, i, j, k)| {
                assert!("+-*/".contains(op));
                Inst(op as u8, i, j, k)
            })
            .collect();
        assert!(by_id.insert(row[0].to_owned(), prog).is_none());
    }
    assert_eq!(ps.len(), by_id.len());
    ps.iter()
        .map(|p| {
            let prog = by_id.remove(&p.id).unwrap();
            assert!(decode(p, &prog).is_some(), "invalid program for {}", p.id);
            prog
        })
        .collect()
}
pub fn output(file: &str, ps: &[Puzzle], programs: &[Prog]) {
    let mut buf = String::from("id,program\n");
    assert_eq!(ps.len(), programs.len());
    for (p, prog) in ps.iter().zip(programs) {
        assert!(decode(p, prog).is_some(), "Invalid final {}", p.id);
        write!(buf, "{},\"[", p.id).unwrap();
        for (i, &Inst(op, a, b, c)) in prog.iter().enumerate() {
            if i > 0 {
                buf.push(',')
            }
            write!(buf, "[\"\"{}\"\",{a},{b},{c}]", op as char).unwrap();
        }
        buf.push_str("]\"\n");
    }
    let tmp = format!("{file}.new");
    fs::write(&tmp, buf).unwrap();
    fs::rename(tmp, file).unwrap();
}
