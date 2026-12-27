use anyhow::{Context, Result, ensure};
use referee::{Coverage, Program, Puzzle, Submission, verify};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Win {
    pub solver: String,
    pub length: usize,
    pub round: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub best_length: usize,
    pub solver: String,
    pub program: Program,
    pub history: Vec<Win>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registry {
    pub version: u32,
    pub input_sha256: String,
    pub coverage: Coverage,
    pub round: u64,
    pub entries: BTreeMap<String, Entry>,
}

impl Registry {
    pub fn new(input_sha256: String, coverage: Coverage) -> Self {
        Self {
            version: 1,
            input_sha256,
            coverage,
            round: 0,
            entries: BTreeMap::new(),
        }
    }
    pub fn load(path: &Path, puzzles: &[Puzzle], sha: &str, mode: Coverage) -> Result<Self> {
        let reg: Self = serde_json::from_slice(&fs::read(path)?)
            .context("registry is not valid JSON/schema")?;
        ensure!(
            reg.version == 1 && reg.input_sha256 == sha && reg.coverage == mode,
            "registry version, input hash or coverage differs. Select a separate registry."
        );
        ensure!(
            reg.entries.len() == puzzles.len(),
            "registry has wrong number of puzzles"
        );
        for p in puzzles {
            let entry = reg
                .entries
                .get(&p.id)
                .with_context(|| format!("registry lacks {}", p.id))?;
            let score = verify(p, &entry.program, mode)
                .with_context(|| format!("{} in saved registry", p.id))?;
            ensure!(
                entry.best_length == score
                    && entry.history.last().is_some_and(|h| h.length == score
                        && h.solver == entry.solver
                        && h.round <= reg.round),
                "{} inconsistent history or score",
                p.id
            );
            ensure!(
                entry
                    .history
                    .windows(2)
                    .all(|a| a[0].length > a[1].length && a[0].round <= a[1].round),
                "{} nonmonotone registry",
                p.id
            );
        }
        Ok(reg)
    }
    pub fn programs(&self) -> Submission {
        self.entries
            .iter()
            .map(|(id, e)| (id.clone(), e.program.clone()))
            .collect()
    }
    pub fn score(&self) -> usize {
        self.entries.values().map(|e| e.best_length).sum()
    }
}

/// Single admission boundary for fresh, optimized and imported programs.
pub fn admit(
    p: &Puzzle,
    mode: Coverage,
    entry: &mut Option<Entry>,
    solver: &str,
    program: Program,
    round: u64,
) -> Result<bool> {
    let length =
        verify(p, &program, mode).with_context(|| format!("{} rejected {solver}", p.id))?;
    if entry.as_ref().is_some_and(|old| old.best_length <= length) {
        return Ok(false);
    }
    let mut history = entry.take().map(|old| old.history).unwrap_or_default();
    history.push(Win {
        solver: solver.into(),
        length,
        round,
    });
    *entry = Some(Entry {
        best_length: length,
        solver: solver.into(),
        program,
        history,
    });
    Ok(true)
}
