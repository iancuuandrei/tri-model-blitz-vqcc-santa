mod bench;
mod registry;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand};
use rayon::prelude::*;
use referee::{
    Coverage, Puzzle, Submission, read_puzzles, read_submission, sha256, write_submission,
};
use registry::{Entry, Registry, admit};
use serde::{Deserialize, Serialize};
use solvers::{bidir_beam, constructive_binary, lns_peephole, multi_target_chain};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    version,
    about = "Local Elf Calculator portfolio solver and independent verifier"
)]
struct Cli {
    #[command(subcommand)]
    command: Action,
    /// Experimental: only explicit writes count. Official coverage includes inputs.
    #[arg(long, global = true)]
    writes_only: bool,
}
#[derive(Subcommand)]
enum Action {
    /// Produce the deterministic 200-row synthetic suite.
    GenerateBench {
        #[arg(long, default_value = "data/synthetic_practice_200.csv")]
        output: PathBuf,
    },
    /// Initialize or resume a validated best-program portfolio.
    Solve(Solve),
    /// Reinterpret a complete CSV from scratch. Registry is optional.
    Verify {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        submission: PathBuf,
        #[arg(long)]
        registry: Option<PathBuf>,
    },
    /// SHA-256 of a file, or the running executable when no path is supplied.
    Checksum {
        path: Option<PathBuf>,
        #[arg(long)]
        expect: Option<String>,
    },
}

#[derive(Args)]
struct Solve {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    registry: PathBuf,
    /// Wall seconds for the improvement loop. Zero does baseline and imports only.
    #[arg(long, default_value_t = 30)]
    time_budget: u64,
    #[arg(long,default_value_t=16,value_parser=clap::value_parser!(u16).range(1..=256))]
    threads: u16,
    /// Repeatable NAME=path.csv. Validate the entire file, then accept strict improvements.
    #[arg(long = "import", value_name = "NAME=CSV")]
    imports: Vec<String>,
}

fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|x| !x.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}
fn distinct(paths: &[&Path]) -> Result<()> {
    let mut seen = HashSet::new();
    for path in paths {
        let absolute = if path.try_exists()? {
            path.canonicalize()?
        } else {
            parent(path)
                .canonicalize()?
                .join(path.file_name().context("missing file name")?)
        };
        let key = absolute.to_string_lossy().to_lowercase();
        ensure!(
            seen.insert(key),
            "input, imports, registry, output, report and lock must be separate files: {}",
            path.display()
        );
    }
    Ok(())
}

fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::create_dir_all(parent(path))?;
    let temp = sibling(path, &format!(".{}.partial", std::process::id()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&temp, path).with_context(|| format!("publishing {}", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}
fn save(path: &Path, reg: &Registry) -> Result<()> {
    atomic(path, &serde_json::to_vec(reg)?)
}

#[derive(Serialize, Deserialize)]
struct Report {
    input_sha256: String,
    submission_sha256: String,
    coverage: Coverage,
    winners: BTreeMap<String, String>,
}
impl Report {
    fn new(db: &Registry, output: &[u8]) -> Self {
        Self {
            input_sha256: db.input_sha256.clone(),
            submission_sha256: sha256(output),
            coverage: db.coverage,
            winners: db
                .entries
                .iter()
                .map(|(k, e)| (k.clone(), e.solver.clone()))
                .collect(),
        }
    }
}
fn print_scores(
    puzzles: &[Puzzle],
    programs: &Submission,
    mode: Coverage,
    report: Option<&Report>,
) {
    let mut families = BTreeMap::<String, (usize, usize, usize)>::new();
    let mut winners = BTreeMap::<String, (usize, usize)>::new();
    for p in puzzles {
        let family = p
            .family
            .as_deref()
            .or_else(|| {
                p.id.strip_prefix("synthetic_")
                    .and_then(|s| s.split_once('_').map(|s| s.0))
            })
            .unwrap_or("unlabelled");
        let length = programs[&p.id].len();
        let stats = families.entry(family.into()).or_default();
        stats.0 += 1;
        stats.1 += length;
        stats.2 += p.lower_bound(mode);
        if let Some(name) = report.and_then(|r| r.winners.get(&p.id)) {
            let w = winners.entry(name.clone()).or_default();
            w.0 += 1;
            w.1 += length;
        }
    }
    for (family, (puzzles, score, floor)) in families {
        println!("family={family} puzzles={puzzles} score={score} lower_bound={floor}");
    }
    for (name, (wins, score)) in winners {
        println!("solver={name} wins={wins} score={score}");
    }
}

fn verify_file(
    input: &Path,
    submission: &Path,
    registry: Option<&Path>,
    mode: Coverage,
) -> Result<()> {
    let data = fs::read(input)?;
    let puzzles = read_puzzles(&data)?;
    let bytes = fs::read(submission)?;
    let (programs, score) = read_submission(&bytes, &puzzles, mode)?;
    let input_hash = sha256(&data);
    let output_hash = sha256(&bytes);
    let meta = sibling(submission, ".report.json");
    let report = if let Some(path) = registry {
        let db = Registry::load(path, &puzzles, &input_hash, mode)?;
        ensure!(
            db.programs() == programs,
            "submission differs from registry"
        );
        Some(Report::new(&db, &bytes))
    } else if meta.try_exists()? {
        let candidate = fs::read(&meta)
            .ok()
            .and_then(|b| serde_json::from_slice::<Report>(&b).ok());
        let matched = candidate.filter(|r| {
            r.input_sha256 == input_hash
                && r.submission_sha256 == output_hash
                && r.coverage == mode
                && r.winners.keys().eq(programs.keys())
        });
        if matched.is_none() {
            eprintln!("Ignoring stale or invalid attribution sidecar")
        }
        matched
    } else {
        None
    };
    println!(
        "VERIFIED puzzles={} score={score} coverage={mode:?} input_sha256={input_hash} submission_sha256={output_hash}",
        puzzles.len()
    );
    print_scores(&puzzles, &programs, mode, report.as_ref());
    Ok(())
}

fn read_imports(specs: &[String]) -> Result<Vec<(&str, &Path)>> {
    specs
        .iter()
        .map(|s| {
            let (name, path) = s.split_once('=').context("--import needs NAME=CSV")?;
            ensure!(
                !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')),
                "invalid import label"
            );
            Ok((name, Path::new(path)))
        })
        .collect()
}

fn seed_portfolio(puzzles: &[Puzzle], db: &mut Registry, imports: &[(&str, &Path)]) -> Result<()> {
    let mode = db.coverage;
    let loaded = imports
        .iter()
        .map(|(name, path)| {
            let (programs, score) = read_submission(&fs::read(path)?, puzzles, mode)
                .with_context(|| format!("import {}", path.display()))?;
            println!("verified_import={name} score={score}");
            Ok((format!("import_{name}"), programs))
        })
        .collect::<Result<Vec<_>>>()?;
    let round = db.round;
    let entries=puzzles.par_iter().map(|p|->Result<_>{
        let mut current=db.entries.get(&p.id).cloned();
        let baseline=constructive_binary(p,mode);
        let baseline_len=baseline.as_ref().map(Vec::len);
        if let Some(prog)=baseline{admit(p,mode,&mut current,"constructive_binary",prog,round)?;}
        for (name,programs) in &loaded{admit(p,mode,&mut current,name,programs[&p.id].clone(),round)?;}
        if current.is_none(){
            for seed in 0..5{
                if let Some(prog)=multi_target_chain(p,mode,seed){
                    admit(p,mode,&mut current,"multi_target_chain",prog,round)?;
                    break
                }
            }
        }
        let entry=current.with_context(||format!("{}: no feasible seed within 4096 instructions. Supply a valid --import or check missing-target bound {}",p.id,p.lower_bound(mode)))?;
        Ok((p.id.clone(),entry,baseline_len))
    }).collect::<Result<Vec<_>>>()?;
    let baseline: Option<usize> = entries.iter().map(|(_, _, len)| *len).sum();
    db.entries = entries.into_iter().map(|(k, e, _)| (k, e)).collect();
    println!(
        "binary_score={} initial_portfolio={} resume_round={round}",
        baseline
            .map(|x| x.to_string())
            .unwrap_or("exceeds-cap".into()),
        db.score()
    );
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct Stats {
    checked: [usize; 3],
    improved: [usize; 3],
    unavailable: [usize; 3],
    rejected: usize,
}
impl Stats {
    fn add(&mut self, other: Stats) {
        for i in 0..3 {
            self.checked[i] += other.checked[i];
            self.improved[i] += other.improved[i];
            self.unavailable[i] += other.unavailable[i];
        }
        self.rejected += other.rejected;
    }
}
fn optimize(
    p: &Puzzle,
    mode: Coverage,
    old: &Entry,
    round: u64,
    end: Instant,
) -> (Option<Entry>, Stats) {
    let mut stats = Stats::default();
    let lower = p.lower_bound(mode);
    if old.best_length == lower || Instant::now() >= end {
        return (None, stats);
    }
    let mut entry = Some(old.clone());
    let seed = round - 1;
    for (i, name) in ["multi_target_chain", "bidir_beam", "lns_peephole"]
        .into_iter()
        .enumerate()
    {
        if Instant::now() >= end || entry.as_ref().unwrap().best_length == lower {
            break;
        }
        let proposal = match i {
            0 => multi_target_chain(p, mode, seed),
            1 => bidir_beam(p, mode, seed.wrapping_mul(3)),
            _ => lns_peephole(
                p,
                mode,
                &entry.as_ref().unwrap().program,
                round.wrapping_mul(0x9e3779b97f4a7c15),
                32,
            ),
        };
        if let Some(prog) = proposal {
            stats.checked[i] += 1;
            match admit(p, mode, &mut entry, name, prog, round) {
                Ok(true) => stats.improved[i] += 1,
                Ok(false) => (),
                Err(err) => {
                    stats.rejected += 1;
                    eprintln!("{err:#}")
                }
            }
        } else {
            stats.unavailable[i] += 1
        }
    }
    if entry.as_ref().unwrap().best_length == old.best_length {
        entry = None
    }
    (entry, stats)
}

fn solve(opts: Solve, mode: Coverage) -> Result<()> {
    let start = Instant::now();
    for path in [&opts.output, &opts.registry] {
        fs::create_dir_all(parent(path))?
    }
    let lock_path = sibling(&opts.registry, ".lockfile");
    let report_path = sibling(&opts.output, ".report.json");
    let imports = read_imports(&opts.imports)?;
    let mut paths = vec![
        opts.input.as_path(),
        &opts.output,
        &opts.registry,
        &lock_path,
        &report_path,
    ];
    paths.extend(imports.iter().map(|i| i.1));
    distinct(&paths)?;
    let _lock = lock(&lock_path)?;
    let data = fs::read(&opts.input)?;
    let puzzles = read_puzzles(&data)?;
    let hash = sha256(&data);
    let mut db = if opts.registry.try_exists()? {
        Registry::load(&opts.registry, &puzzles, &hash, mode)?
    } else {
        Registry::new(hash, mode)
    };
    println!(
        "puzzles={} threads={} coverage={mode:?} input_sha256={}",
        puzzles.len(),
        rayon::current_num_threads(),
        db.input_sha256
    );
    seed_portfolio(&puzzles, &mut db, &imports)?;
    save(&opts.registry, &db)?;
    let search = Instant::now();
    let end = search
        .checked_add(Duration::from_secs(opts.time_budget))
        .context("time budget overflow")?;
    let mut checkpoint = search;
    let mut stats = Stats::default();
    let floor: usize = puzzles.iter().map(|p| p.lower_bound(mode)).sum();
    while Instant::now() < end && db.score() > floor {
        db.round = db.round.checked_add(1).context("registry round overflow")?;
        let results = puzzles
            .par_iter()
            .map(|p| optimize(p, mode, &db.entries[&p.id], db.round, end))
            .collect::<Vec<_>>();
        for (p, (entry, counts)) in puzzles.iter().zip(results) {
            stats.add(counts);
            if let Some(entry) = entry {
                db.entries.insert(p.id.clone(), entry);
            }
        }
        if db.round == 1 || checkpoint.elapsed() >= Duration::from_secs(2) {
            save(&opts.registry, &db)?;
            println!(
                "elapsed={:.3}s round={} portfolio={}",
                search.elapsed().as_secs_f64(),
                db.round,
                db.score()
            );
            checkpoint = Instant::now();
        }
    }
    let search_time = search.elapsed();
    save(&opts.registry, &db)?;
    for (i, name) in ["multi_target_chain", "bidir_beam", "lns_peephole"]
        .into_iter()
        .enumerate()
    {
        println!(
            "candidate={name} checked={} improvements={} unavailable={}",
            stats.checked[i], stats.improved[i], stats.unavailable[i]
        );
    }
    let mut out = vec![];
    let programs = db.programs();
    let score = write_submission(&mut out, &puzzles, &programs, mode)?;
    let (roundtrip, checked) = read_submission(&out, &puzzles, mode)?;
    ensure!(
        score == checked && roundtrip == programs && score == db.score(),
        "serialization roundtrip failed"
    );
    let report = Report::new(&db, &out);
    atomic(&opts.output, &out)?;
    atomic(&report_path, &serde_json::to_vec_pretty(&report)?)?;
    ensure!(
        referee::file_sha256(&opts.output)? == report.submission_sha256,
        "on-disk checksum mismatch"
    );
    print_scores(&puzzles, &programs, mode, Some(&report));
    println!(
        "VERIFIED score={score} round={} rejected={} search_s={:.3} total_s={:.3} submission_sha256={}",
        db.round,
        stats.rejected,
        search_time.as_secs_f64(),
        start.elapsed().as_secs_f64(),
        report.submission_sha256
    );
    Ok(())
}

fn lock(path: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)?;
    file.try_lock()
        .with_context(|| format!("registry already locked or unavailable: {}", path.display()))?;
    Ok(file)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mode = if cli.writes_only {
        Coverage::WritesOnly
    } else {
        Coverage::InitialAndWrites
    };
    match cli.command {
        Action::GenerateBench { output } => {
            let bytes = bench::generate()?;
            let puzzles = read_puzzles(&bytes)?;
            ensure!(puzzles.len() == 200, "benchmark row count");
            if output.try_exists()? && fs::read(&output)? != bytes {
                bail!("refusing to overwrite unrelated file {}", output.display())
            }
            atomic(&output, &bytes)?;
            println!(
                "generated={} count={} seed={} sha256={}",
                output.display(),
                puzzles.len(),
                bench::SEED,
                sha256(&bytes)
            );
            Ok(())
        }
        Action::Verify {
            input,
            submission,
            registry,
        } => verify_file(&input, &submission, registry.as_deref(), mode),
        Action::Solve(opts) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(opts.threads.into())
                .build()?;
            pool.install(|| solve(opts, mode))
        }
        Action::Checksum { path, expect } => {
            let path = match path {
                Some(p) => p,
                None => std::env::current_exe()?,
            };
            let digest = referee::file_sha256(&path)?;
            println!("{digest}  {}", path.display());
            if let Some(expected) = expect {
                ensure!(digest.eq_ignore_ascii_case(&expected), "checksum mismatch")
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
