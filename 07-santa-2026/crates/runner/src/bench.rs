use anyhow::Result;
use referee::{INPUT_HEADER, MAX_VALUE};
use solvers::Random;
use std::collections::BTreeSet;

pub const SEED: u64 = 20261225;
pub const FAMILIES: [&str; 6] = [
    "random", "sequence", "products", "powers", "tight", "shared",
];

/// Fixed seed, five-column CSV. Family prefixes are carried by synthetic IDs so
/// a bare submission can be analyzed without solver provenance or extra columns.
pub fn generate() -> Result<Vec<u8>> {
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record(INPUT_HEADER)?;
    let mut rng = Random(SEED);
    for i in 0..200 {
        let kind = i % 6;
        let mut start = Vec::new();
        let k = 1 + rng.index(6);
        while start.len() < k {
            let v = 1 + rng.draw() % 39;
            if !start.contains(&v) {
                start.push(v)
            }
        }
        let mut goals = BTreeSet::new();
        let mut limit = MAX_VALUE;
        match kind {
            0 => {
                let n = 3 + rng.index(15);
                while goals.len() < n {
                    goals.insert(100_000_000_000_000_000 + rng.draw() % 900_000_000_000_000_000);
                }
            }
            1 => {
                let first = 1000 + rng.draw() % 10_000_000_000_000;
                let step = 7 + rng.draw() % 3_000_000_000;
                for j in 0..(8 + rng.draw() % 22) {
                    goals.insert(first + j * step + (j % 3) * ((i / 6 % 3) as u64) * 17);
                }
            }
            2 => {
                let primes = [
                    101u64,
                    103,
                    127,
                    137,
                    251,
                    503,
                    997,
                    1009,
                    4001,
                    7919,
                    65537,
                    99991,
                    999983,
                    1_000_003,
                    15_485_863,
                    32_452_843,
                    998_244_353,
                ];
                let a = primes[5 + rng.index(primes.len() - 5)];
                for _ in 0..8 {
                    goals.insert(a * primes[rng.index(primes.len())]);
                }
                for _ in 0..7 {
                    let mut smooth = 1;
                    for _ in 0..(10 + rng.index(18)) {
                        let k = [2, 3, 5, 7, 11][rng.index(5)];
                        if smooth <= limit / k {
                            smooth *= k
                        }
                    }
                    goals.insert(smooth);
                }
            }
            3 => {
                let b = 2 + rng.draw() % 10;
                let mut v = if i % 4 == 1 { 1 } else { 1 + rng.draw() % 79 };
                while v <= limit / b && goals.len() < 31 {
                    v *= b;
                    if !rng.draw().is_multiple_of(4) {
                        goals.insert(v);
                    }
                }
                if i % 4 == 1 {
                    start[0] = b;
                }
                goals.insert(v);
            }
            4 => {
                limit = match (i / 6) % 3 {
                    0 => 41 + rng.draw() % 450,
                    1 => 100_000 + rng.draw() % 9_000_000,
                    _ => MAX_VALUE - rng.draw() % 1_000_000_000,
                };
                goals.extend([1, limit / 2 + 1, limit - 1, limit]);
                let n = 5 + rng.index(10);
                while goals.len() < n {
                    goals.insert(1 + rng.draw() % limit);
                }
            }
            _ => {
                let anchor = 1_000_000_000 + rng.draw() % 10_000_000_000_000;
                let stride = 3 + rng.draw() % 10_000_000;
                let offset = rng.draw() % 1000;
                for j in 1..=8 {
                    for m in [2, 3, 5, 11] {
                        goals.insert((anchor + j * stride) * m + offset);
                    }
                }
            }
        }
        let targets: Vec<_> = goals.into_iter().collect();
        w.write_record([
            format!("synthetic_{}_{:04}", FAMILIES[kind], i + 1),
            serde_json::to_string(&start)?,
            serde_json::to_string(&targets)?,
            limit.to_string(),
            "48".into(),
        ])?;
    }
    Ok(w.into_inner()?)
}
