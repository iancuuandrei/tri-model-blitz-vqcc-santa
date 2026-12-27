//! Factoring the fixed windows of calculator constants (1 .. 10^18).
use referee::Puzzle;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
const WIDTH: u64 = 200;
fn gcd(mut x: u64, mut y: u64) -> u64 {
    while y != 0 {
        (x, y) = (y, x % y)
    }
    x
}
#[inline]
fn mul(x: u64, y: u64, n: u64) -> u64 {
    (x as u128 * y as u128 % n as u128) as u64
}
fn prime(n: u64) -> bool {
    if n < 4 {
        return n >= 2;
    }
    if n % 2 == 0 {
        return false;
    }
    let s = (n - 1).trailing_zeros();
    let bases: &[u64] = if n < 4759123141 {
        &[2, 7, 61]
    } else {
        &[2, 325, 9375, 28178, 450775, 9780504, 1795265022]
    };
    'w: for &a in bases {
        let mut a = a % n;
        if a == 0 {
            continue;
        }
        let mut k = (n - 1) >> s;
        let mut v = 1;
        while k != 0 {
            if k & 1 != 0 {
                v = mul(a, v, n)
            }
            k >>= 1;
            a = mul(a, a, n);
        }
        if v == 1 || v == n - 1 {
            continue;
        }
        for _ in 1..s {
            v = mul(v, v, n);
            if v == n - 1 {
                continue 'w;
            }
        }
        return false;
    }
    true
}
// Brent's batched Pollard rho, only for the remaining composite part of a
// 60-bit public calculator constant after sieving.
fn rho(n: u64) -> u64 {
    let s = n.isqrt();
    if s * s == n {
        return s;
    }
    for c in 1..n {
        let f = |x| (mul(x, x, n) + c) % n;
        let mut y = 2;
        let mut r = 1;
        while r <= 131072 {
            let x = y;
            for _ in 0..r {
                y = f(y)
            }
            let mut k = 0;
            while k < r {
                let save = y;
                let mut prod = 1;
                for _ in 0..32.min(r - k) {
                    y = f(y);
                    prod = mul(prod, x.abs_diff(y), n)
                }
                let d = gcd(prod, n);
                if d > 1 {
                    if d < n {
                        return d;
                    }
                    let mut z = save;
                    for _ in 0..32.min(r - k) {
                        z = f(z);
                        let d = gcd(x.abs_diff(z), n);
                        if d > 1 && d < n {
                            return d;
                        }
                    }
                    break;
                }
                k += 32
            }
            if k < r {
                break;
            }
            r *= 2;
        }
    }
    unreachable!()
}
fn split(n: u64, out: &mut Vec<u64>) {
    if n <= 1 {
        return;
    }
    if n < 4096 * 4096 || prime(n) {
        out.push(n);
        return;
    }
    let x = rho(n);
    split(x, out);
    split(n / x, out);
}
fn primes() -> Vec<u64> {
    let mut v = vec![];
    for i in 2u64..=4096 {
        if v.iter().all(|&d| i % d != 0) {
            v.push(i)
        }
    }
    v
}
pub fn bounds(t: u64, lim: u64) -> (u64, u64) {
    (t.saturating_sub(WIDTH).max(1), (t + WIDTH).min(lim))
}
fn window(t: u64, lim: u64, primes: &[u64]) -> Vec<Vec<u64>> {
    let (a, b) = bounds(t, lim);
    let mut z: Vec<_> = (a..=b).collect();
    let mut out = vec![Vec::new(); z.len()];
    for &p in primes {
        let first = ((p - a % p) % p) as usize;
        for i in (first..z.len()).step_by(p as usize) {
            while z[i] % p == 0 {
                z[i] /= p;
                out[i].push(p)
            }
        }
    }
    for (q, n) in out.iter_mut().zip(z) {
        split(n, q);
        q.sort_unstable();
    }
    out
}
fn cache_path(p: &Puzzle) -> PathBuf {
    let mut path = PathBuf::from("target/constant-windows");
    path.push(format!("{}.bin", p.id));
    path
}
fn signature(p: &Puzzle) -> String {
    referee::sha256(format!("width={WIDTH} limit={} {:?}", p.value_limit, p.targets).as_bytes())
}
pub fn prepare(p: &Puzzle) {
    let file = cache_path(p);
    let sig = signature(p);
    if fs::read(&file).is_ok_and(|bytes| bytes.starts_with(sig.as_bytes())) {
        return;
    }
    fs::create_dir_all(file.parent().unwrap()).unwrap();
    let scratch = file.with_extension("tmp");
    let mut out = BufWriter::new(fs::File::create(&scratch).unwrap());
    out.write_all(sig.as_bytes()).unwrap();
    let ps = primes();
    for &x in &p.targets {
        let (a, b) = bounds(x, p.value_limit);
        for (v, q) in (a..=b).zip(window(x, p.value_limit, &ps)) {
            assert_eq!(v, q.iter().product::<u64>());
            out.write_all(&[q.len() as u8]).unwrap();
            for z in q {
                out.write_all(&z.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
    drop(out);
    fs::rename(scratch, file).unwrap();
}
pub fn visit(p: &Puzzle, mut action: impl FnMut(usize, u64, &[u64])) {
    let bytes = fs::read(cache_path(p)).unwrap();
    assert!(bytes.starts_with(signature(p).as_bytes()));
    let mut pos = 64;
    let mut q = Vec::new();
    for (i, &t) in p.targets.iter().enumerate() {
        let (a, b) = bounds(t, p.value_limit);
        for v in a..=b {
            let len = bytes[pos];
            pos += 1;
            q.clear();
            for _ in 0..len {
                q.push(u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
                pos += 8
            }
            assert_eq!(v as u128, q.iter().map(|&x| x as u128).product::<u128>());
            action(i, v, &q);
        }
    }
    assert_eq!(pos, bytes.len());
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows() {
        let ps = primes();
        for t in [
            10,
            16810000,
            1_000_000_007 * 970_000_019,
            999999999999999993,
        ] {
            let (lo, hi) = bounds(t, referee::MAX_VALUE);
            for (v, q) in (lo..=hi).zip(window(t, referee::MAX_VALUE, &ps)) {
                assert_eq!(q.iter().product::<u64>(), v);
                assert!(q.into_iter().all(prime));
            }
        }
    }
}

pub fn exists(p: &Puzzle) -> bool {
    cache_path(p).exists()
}
