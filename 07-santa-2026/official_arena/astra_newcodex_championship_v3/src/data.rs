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
fn nums(s: &str) -> Vec<V> {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|x| !x.is_empty())
        .map(|x| x.parse().unwrap())
        .collect()
}
pub fn puzzles(file: &str) -> Vec<Puzzle> {
    fs::read_to_string(file)
        .unwrap()
        .lines()
        .skip(1)
        .enumerate()
        .map(|(idx, line)| {
            let parts = line.split(']').collect::<Vec<_>>();
            let mut tail = parts[2].split(',').skip(1);
            let (id, starts) = parts[0].split_once(',').unwrap();
            let id = id.to_string();
            let start = nums(starts);
            let t = nums(parts[1]);
            let l = tail.next().unwrap().parse().unwrap();
            assert_eq!(tail.next(), Some("48"));
            let family = tail.next().unwrap_or("").to_string();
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
pub fn read_prog(file: &str, ps: &[Puzzle]) -> Vec<Prog> {
    let s = fs::read_to_string(file).unwrap();
    let mut rows = std::collections::BTreeMap::new();
    for line in s.lines().skip(1) {
        let (id, program) = line.split_once(',').unwrap();
        let v = nums(program);
        let ops = program.bytes().filter(|b| b"+-*/".contains(b));
        let code = ops
            .zip(v.chunks_exact(3))
            .map(|(op, r)| {
                Inst(
                    op,
                    r[0].try_into().unwrap(),
                    r[1].try_into().unwrap(),
                    r[2].try_into().unwrap(),
                )
            })
            .collect::<Prog>();
        assert_eq!(v.len(), code.len() * 3);
        assert!(rows.insert(id, code).is_none());
    }
    assert_eq!(rows.len(), ps.len());
    ps.iter()
        .map(|p| {
            let prog = rows.remove(p.id.as_str()).unwrap();
            assert!(decode(p, &prog).is_some(), "Invalid {}", p.id);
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
