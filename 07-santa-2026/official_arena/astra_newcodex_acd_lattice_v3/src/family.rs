//! Descriptive estimates only. No scored family labels or warm lengths enter
//! training; classifications are never used as ground truth for verification.
use crate::{dag::hash, relations::gcd};
use referee::Puzzle;
use serde_json::{Value, json};

const LABELS: [&str; 5] = ["independent", "mixed", "multiplicative", "shared", "tiny"];
type F = Vec<f64>;
fn features(p: &Puzzle) -> F {
    let t = &p.targets;
    let n = t.len();
    let m = n as f64;
    let top = *t.last().unwrap();
    let log = |x: u64| (x.max(1) as f64).log10();
    let maxstart = *p.starting_values.iter().max().unwrap();
    let mut v = vec![
        m,
        p.starting_values.len() as f64,
        maxstart as f64,
        log(t[0]),
        log(top),
        log(top) - log(t[0]),
        log(p.value_limit),
        log(p.value_limit) - log(top),
    ];
    for j in [1, 2, 3, 4, 5, 6, 7] {
        let x = t[j * n / 8];
        v.extend([log(x), log(top) - log(x)]);
    }
    let mut dec = [0; 19];
    let mut ratio = vec![];
    let mut gap = vec![];
    let mut sm = vec![];
    let mut powers = vec![];
    let mut links = vec![];
    let mut near = vec![];
    for (i, &x) in t.iter().enumerate() {
        dec[x.ilog10() as usize] += 1;
        if i > 0 {
            gap.push(log(x) - log(t[i - 1]));
            ratio.push(log(x - t[i - 1]) - log(x));
        }
        let mut a = x;
        let mut k = 0;
        for d in 2..=64 {
            while a % d == 0 {
                k += 1;
                a /= d
            }
        }
        powers.push(k as f64);
        sm.push(log(a) / (log(x) + 0.01));
        let mut biggest = 1;
        let mut delta = x;
        for &y in &t[..i] {
            biggest = biggest.max(gcd(x, y));
            if x / y > 1 && x / y <= 10000 {
                delta = delta.min((x % y).min(y - x % y));
            }
        }
        links.push(log(biggest));
        near.push(log(delta) - log(x));
    }
    for k in [5, 8, 11, 14, 17] {
        v.push(dec[k] as f64 / m)
    }
    v.push(*dec.iter().max().unwrap() as f64 / m);
    v.push([5, 8, 11, 14, 17].iter().map(|&i| dec[i]).max().unwrap() as f64 / m);
    for mut a in [ratio, gap, sm, powers, links, near] {
        if a.is_empty() {
            a.push(0.)
        }
        a.sort_by(f64::total_cmp);
        v.extend([
            a[0],
            a[a.len() / 5],
            a[a.len() / 2],
            a[4 * a.len() / 5],
            a[a.len() - 1],
            a.iter().sum::<f64>() / a.len() as f64,
        ]);
    }
    v
}
enum Tree {
    Leaf(usize),
    Node(usize, f64, Box<Tree>, Box<Tree>),
}
fn argmax(count: &[usize; 5]) -> usize {
    (0..5).max_by_key(|&j| count[j]).unwrap()
}
fn grow(x: &[F], y: &[usize], mut train: Vec<usize>, seed: &mut u64, depth: usize) -> Tree {
    let mut count = [0; 5];
    for &i in &train {
        count[y[i]] += 1
    }
    let mode = argmax(&count);
    let n = train.len();
    if count[mode] == n || n < 4 || depth >= 10 {
        return Tree::Leaf(mode);
    }
    let mut best = (0., 0, 0.);
    for _ in 0..10 {
        *seed = hash(seed.wrapping_add(1));
        let j = *seed as usize % x[0].len();
        train.sort_unstable_by(|&a, &b| x[a][j].total_cmp(&x[b][j]));
        let mut l = [0; 5];
        let mut r = count;
        for k in 1..n {
            let i = train[k - 1];
            l[y[i]] += 1;
            r[y[i]] -= 1;
            let (a, b) = (x[i][j], x[train[k]][j]);
            if a == b {
                continue;
            }
            let purity = |c: &[usize; 5], s: usize| {
                c.iter().map(|&u| u * u).sum::<usize>() as f64 / s as f64
            };
            let val = purity(&l, k) + purity(&r, n - k);
            if val > best.0 {
                best = (val, j, (a + b) * 0.5);
            }
        }
    }
    if best.0 == 0. {
        return Tree::Leaf(mode);
    }
    let (_, j, b) = best;
    let (a, c): (Vec<_>, Vec<_>) = train.into_iter().partition(|&i| x[i][j] <= b);
    if a.is_empty() || c.is_empty() {
        return Tree::Leaf(mode);
    }
    Tree::Node(
        j,
        b,
        Box::new(grow(x, y, a, seed, depth + 1)),
        Box::new(grow(x, y, c, seed, depth + 1)),
    )
}
fn train(x: &[F], y: &[usize], indices: Vec<usize>) -> Vec<Tree> {
    let mut seed = 0x9bad210bu64;
    (0..96)
        .map(|_| {
            let boot = indices
                .iter()
                .map(|_| {
                    seed = hash(seed.wrapping_add(1));
                    indices[seed as usize % indices.len()]
                })
                .collect();
            grow(x, y, boot, &mut seed, 0)
        })
        .collect()
}
fn predict(trees: &[Tree], x: &F) -> (usize, usize) {
    let mut count = [0; 5];
    for mut cur in trees {
        loop {
            match cur {
                Tree::Leaf(i) => {
                    count[*i] += 1;
                    break;
                }
                Tree::Node(j, b, a, c) => cur = if x[*j] <= *b { a } else { c },
            }
        }
    }
    let k = argmax(&count);
    (k, count[k])
}
pub fn estimate(practice: &[Puzzle], scored: &[Puzzle]) -> (Vec<(&'static str, usize)>, Value) {
    let x: Vec<_> = practice.iter().map(features).collect();
    let y: Vec<_> = practice
        .iter()
        .map(|p| {
            LABELS
                .iter()
                .position(|&s| Some(s) == p.family.as_deref())
                .unwrap()
        })
        .collect();
    let mut confusion = [[0; 5]; 5];
    let mut correct = 0;
    for fold in 0..5 {
        let trees = train(&x, &y, (0..x.len()).filter(|i| i % 5 != fold).collect());
        for i in (fold..x.len()).step_by(5) {
            let j = predict(&trees, &x[i]).0;
            confusion[y[i]][j] += 1;
            correct += usize::from(j == y[i]);
        }
    }
    let trees = train(&x, &y, (0..x.len()).collect());
    let pred = scored
        .iter()
        .map(|p| {
            let (k, v) = predict(&trees, &features(p));
            (LABELS[k], v)
        })
        .collect();
    (
        pred,
        json!({"method":"96 deterministic bootstrap trees, practice only. Five-fold held-out predictions by row index modulo 5.","practice_n":x.len(),"practice_correct":correct,"practice_accuracy":correct as f64/x.len() as f64,"labels":LABELS,"confusion_rows_actual_cols_predicted":confusion,"scored_ground_truth_available":false}),
    )
}
