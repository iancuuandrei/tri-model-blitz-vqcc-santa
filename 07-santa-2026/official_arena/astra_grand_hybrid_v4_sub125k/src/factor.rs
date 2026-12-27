//! Small calculator constants. Standard routines adapted from Astra ACD v3.
pub fn gcd(mut x: u64, mut y: u64) -> u64 {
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

pub fn factors(mut n: u64) -> Vec<u64> {
    assert!((1..=1_000_000_000_000_000_000u64).contains(&n));
    static DIVS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let mut out = Vec::new();
    for &p in DIVS.get_or_init(primes) {
        if p * p > n {
            break;
        }
        while n % p == 0 {
            out.push(p);
            n /= p;
        }
    }
    split(n, &mut out);
    out.sort_unstable();
    out
}
pub fn divisors(n: u64, max: u64) -> Vec<u64> {
    let fs = factors(n);
    let mut d = vec![1];
    let mut prev = 0;
    let mut pos = 0;
    for p in fs {
        if prev != p {
            pos = 0
        }
        let k = d.len();
        for j in pos..k {
            let v = d[j] * p;
            if v <= max {
                d.push(v);
            }
        }
        prev = p;
        pos = k;
    }
    d
}
pub fn sqroot(n: u64) -> u64 {
    let fs = factors(n);
    let mut s = 1;
    let mut i = 1;
    while i < fs.len() {
        if fs[i] == fs[i - 1] {
            s *= fs[i];
            i += 1;
        }
        i += 1;
    }
    s
}
