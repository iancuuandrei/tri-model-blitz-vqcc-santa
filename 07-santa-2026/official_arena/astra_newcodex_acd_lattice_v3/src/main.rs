mod bank;
mod cover;
mod dag;
mod factor;
mod family;
mod local;
mod relations;
mod rewrite;
mod shared;

use dag::*;
use rayon::prelude::*;
use referee::*;
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::time::Instant;

const INPUT: &str = "../../data/official/puzzles.csv";
const PRACTICE: &str = "../../data/official/practice_puzzles.csv";
const WARM: &str = "../../results/official/sub_official_superfusion_v2.csv";
const CHECK: &str = "../../target/release/elf-calc.exe";
const OUTPUT: &str = "submission_acd_lattice_v3.csv";
const REPORT: &str = "results_acd_lattice_v3.json";
const STAGES: [&str; 6] = [
    "W1_shared",
    "W2_bank",
    "W3_tree",
    "W4_cover",
    "W5_local",
    "integrated",
];

#[derive(Default, Serialize, Debug)]
struct Summary {
    puzzles: usize,
    warm: usize,
    score: usize,
    improved: usize,
    saved: usize,
}
impl Summary {
    fn add(&mut self, old: usize, new: usize) {
        assert!(new <= old);
        self.puzzles += 1;
        self.warm += old;
        self.score += new;
        self.improved += usize::from(new < old);
        self.saved += old - new;
    }
}
#[derive(Default, Serialize, Debug)]
struct SearchStats {
    lll_triples: usize,
    shared_product_hypotheses: usize,
    product_groups: usize,
    gauss_pairs: usize,
    bank_matching_visits: usize,
    target_edges: usize,
    factored_integers: usize,
    cover_helpers: usize,
    joint_bits: usize,
    joint_options: usize,
    joint_saved: usize,
}
#[derive(Serialize)]
struct Record {
    id: String,
    family_estimate: &'static str,
    trees_voting_for_family: usize,
    warm: usize,
    score: usize,
    saved: usize,
    winner: &'static str,
    scores: BTreeMap<&'static str, usize>,
    search: SearchStats,
}
fn integrate(p: &Puzzle, base: &Plan, plans: &[Plan]) -> Plan {
    let old: Map<E> = base.iter().map(|&e| (e.v, e)).collect();
    let mut ids: Vec<usize> = (0..plans.len()).collect();
    ids.sort_by_key(|&i| plans[i].len());
    let mut d = plans[ids[0]].clone();
    for &j in &ids[1..] {
        let z = &plans[j];
        if z.len() >= base.len() {
            continue;
        }
        let mut edits = vec![];
        for &e in z {
            if old.get(&e.v) != Some(&e) {
                edits.push(e)
            }
        }
        // Retain original definitions as fallbacks for nodes pruned by
        // earlier rewrites but required again by a different branch.
        let mut pool = base.clone();
        pool.extend_from_slice(&d);
        pool.extend(edits);
        if let Some(q) = trim(p, &pool)
            && q.len() < d.len()
        {
            d = q
        }
    }
    d
}
fn process(
    p: &Puzzle,
    old: &Program,
    label: (&'static str, usize),
    rounds: usize,
) -> (Program, Record) {
    let d = lift(p, old);
    let h = relations::Helpers::new(p, &d);
    let (a, lll_triples, shared_product_hypotheses) = shared::shared(p, &d, &h);
    let (a, product_groups) = shared::product_groups(p, &a, &h);
    let (b, gauss_pairs, bank_matching_visits) = bank::search(p, &d, &h);
    let (c, target_edges) = relations::tree(p, &d, &h);
    let (e, factored_integers, cover_helpers) = cover::search(p, &d, &h);
    let mut f = d.clone();
    local::lns(p, &mut f, rounds);
    let mut plans = vec![a, b, c, e, f];
    let mut z = integrate(p, &d, &plans);
    if z != plans[4] {
        local::lns(p, &mut z, rounds)
    }
    plans.push(z);
    let mut best = old.clone();
    let mut winner = "warm_start";
    let mut scores = BTreeMap::new();
    let mut compiled = Vec::<Option<Program>>::new();
    for (i, q) in plans.iter().enumerate() {
        let result = if q.len() >= old.len() {
            None
        } else if let Some(j) = plans[..i].iter().position(|v| v == q) {
            compiled[j].clone()
        } else {
            compile(p, q, old.len())
        };
        scores.insert(STAGES[i], result.as_ref().map_or(old.len(), Vec::len));
        if let Some(ref pr) = result
            && pr.len() < best.len()
        {
            verify(p, pr, Coverage::default()).unwrap();
            best = pr.clone();
            winner = STAGES[i];
        }
        compiled.push(result);
    }
    // Charge the extra search to W5 on its own branch. If a distinct
    // ensemble program won, also polish that program as an integrated run.
    let local = compiled[4].as_ref().unwrap_or(old);
    let same = local == &best;
    if let Some(q) = rewrite::refine(p, local) {
        scores.insert(STAGES[4], q.len());
        if q.len() < best.len() || (q.len() == best.len() && winner == "integrated") {
            winner = STAGES[4];
            best = q;
        }
    }
    if !same
        && winner != STAGES[4]
        && let Some(q) = rewrite::refine(p, &best)
    {
        scores.insert("integrated", q.len());
        winner = "integrated";
        best = q;
    }
    let (joint, joint_bits, joint_options) = bank::joint(p, &best);
    let joint_saved = joint.as_ref().map_or(0, |q| best.len() - q.len());
    if let Some(q) = joint {
        scores.insert("integrated", q.len());
        winner = "integrated";
        best = q;
    }
    let score = best.len();
    let search = SearchStats {
        lll_triples,
        shared_product_hypotheses,
        product_groups,
        gauss_pairs,
        bank_matching_visits,
        target_edges,
        factored_integers,
        cover_helpers,
        joint_bits,
        joint_options,
        joint_saved,
    };
    (
        best,
        Record {
            id: p.id.clone(),
            family_estimate: label.0,
            trees_voting_for_family: label.1,
            warm: old.len(),
            score,
            saved: old.len() - score,
            winner,
            scores,
            search,
        },
    )
}

fn digest(file: &str) -> String {
    file_sha256(std::path::Path::new(file)).unwrap()
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let arg = |k: &str, def: usize| {
        args.windows(2)
            .find(|a| a[0] == k)
            .map_or(def, |a| a[1].parse::<usize>().unwrap())
    };
    let threads = arg("--threads", 6);
    assert!((1..=6).contains(&threads));
    let rounds = arg("--rounds", 5);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .unwrap();
    let input = digest(INPUT);
    let source = digest(WARM);
    assert_eq!(
        input,
        "b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428"
    );
    assert_eq!(
        source,
        "d5074cf9dcead5202f679079965363e22817447d012dc577a18b56b9a6303431"
    );
    let p = read_puzzles(&fs::read(INPUT).unwrap()).unwrap();
    let (s, base) = read_submission(&fs::read(WARM).unwrap(), &p, Coverage::default()).unwrap();
    let practice = read_puzzles(&fs::read(PRACTICE).unwrap()).unwrap();
    assert_eq!(base, 153964);
    assert_eq!(p.len(), 1000);
    let start = Instant::now();
    let (labels, classification) = family::estimate(&practice, &p);
    println!("Family classifier {classification}");
    let mut out = s.clone();
    let mut total = Summary::default();
    let mut families = BTreeMap::new();
    let mut records = vec![];
    let mut stats: BTreeMap<_, Summary> = STAGES.iter().map(|&a| (a, Summary::default())).collect();
    let mut assigned: BTreeMap<_, Summary> = STAGES
        .iter()
        .chain([&"warm_start"])
        .map(|&a| (a, Summary::default()))
        .collect();
    let limit = arg("--limit", p.len());
    assert!(limit <= p.len());
    for (j, chunk) in p[..limit].chunks(25).enumerate() {
        let results: Vec<_> = chunk
            .par_iter()
            .enumerate()
            .map(|(i, p)| process(p, &s[&p.id], labels[25 * j + i], rounds))
            .collect();
        for (pr, r) in results {
            assert_eq!(pr.len(), r.score);
            assert_eq!(s[&r.id].len(), r.warm);
            total.add(r.warm, r.score);
            families
                .entry(r.family_estimate)
                .or_insert_with(Summary::default)
                .add(r.warm, r.score);
            for &a in &STAGES {
                stats.get_mut(a).unwrap().add(r.warm, r.scores[a])
            }
            assigned.get_mut(r.winner).unwrap().add(r.warm, r.score);
            if r.score < r.warm {
                out.insert(r.id.clone(), pr);
            }
            records.push(r);
        }
        println!(
            "{} {:.3}s score={} wins={} saved={}",
            chunk.last().unwrap().id,
            start.elapsed().as_secs_f64(),
            base - total.saved,
            total.improved,
            total.saved
        );
    }
    println!("Independent comparisons {stats:?}");
    println!("Attributed {assigned:?}");
    println!("Estimated families {families:?}");
    let mut bytes = Vec::new();
    assert_eq!(
        write_submission(&mut bytes, &p, &out, Coverage::default()).unwrap(),
        base - total.saved
    );
    let (roundtrip, score) = read_submission(&bytes, &p, Coverage::default()).unwrap();
    assert_eq!(roundtrip, out);
    assert_eq!(score, base - total.saved);
    if limit != p.len() {
        fs::write("pilot.csv", bytes).unwrap();
        fs::write("pilot.json", serde_json::to_vec_pretty(&records).unwrap()).unwrap();
        return;
    }
    let path = "candidate.csv";
    fs::write(path, &bytes).unwrap();
    let check = |path: &str| {
        let r = Command::new(CHECK)
            .args(["verify", "--input", INPUT, "--submission", path])
            .output()
            .unwrap();
        let log = String::from_utf8(r.stdout).unwrap();
        assert!(
            r.status.success(),
            "{log} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert!(log.contains(&format!("VERIFIED puzzles=1000 score={score} ")));
        assert!(log.contains(&format!("submission_sha256={}", sha256(&bytes))));
        log
    };
    check(path);
    fs::rename(path, OUTPUT).unwrap();
    let log = check(OUTPUT);
    print!("{log}");
    fs::write("verify.log", &log).unwrap();
    assert_eq!(digest(OUTPUT), sha256(&bytes));
    assert_eq!(source, digest(WARM));
    assert_eq!(input, digest(INPUT));
    let report = json!({
        "score":score,"summary":total,"submission":OUTPUT,"sha256":sha256(&bytes),"input_sha256":input,
        "warm_start_sha256":source,"practice_sha256":digest(PRACTICE),"verifier_sha256":digest(CHECK),
        "verification":{"exit_code":0,"errors":0,"stdout":log,"strict_per_row_minimum":true,"coverage":"InitialAndWrites"},
        "target_below":120000,"reached_target":score<120000,
        "threads":threads,"rounds":rounds,"elapsed_seconds":start.elapsed().as_secs_f64(),
        "families_estimated":families,"classification":classification,
        "comparisons_vs_warm":stats,"assigned_winners":assigned,
        "accounting":"W1-W5 run separately on the same lifted warm graph. Each score is capped by the original length. Independent wins can overlap. Integrated combines edits, polishes a distinct winning branch and tries joint radix coverage on the leading verified program. Attribution takes the first strictly shortest program in W1-W5, integrated order. All equal warm lengths retain the original.",
        "totals":{"lll_triples":records.iter().map(|r|r.search.lll_triples).sum::<usize>(),
        "factored_integers":records.iter().map(|r|r.search.factored_integers).sum::<usize>(),
        "gauss_pairs":records.iter().map(|r|r.search.gauss_pairs).sum::<usize>(),
        "tree_edges":records.iter().map(|r|r.search.target_edges).sum::<usize>(),
        "joint_radix_variables":records.iter().map(|r|r.search.joint_bits).sum::<usize>(), "joint_radix_options":records.iter().map(|r|r.search.joint_options).sum::<usize>(), "joint_radix_saved":records.iter().map(|r|r.search.joint_saved).sum::<usize>(), "selected_cover_variables":records.iter().map(|r|r.search.cover_helpers).sum::<usize>()},
        "rows":records
    });
    fs::write("report.tmp", serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    fs::rename("report.tmp", REPORT).unwrap();
}
