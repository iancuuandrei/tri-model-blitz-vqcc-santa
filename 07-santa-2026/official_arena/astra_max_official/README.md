# Astra official Santa 2026 solver

This directory contains a native Rust solver, exact replay tools and two separate submissions. Only [the scored CSV](submission_official_astra.csv) targets the 1,000 scored IDs. The [practice CSV](submission_practice_astra.csv) targets 200 different IDs. [Results](RESULTS.md) and [input and output hashes](verification.json) record the local measurements.

## Run on Windows

Use PowerShell from this directory. The scripts keep Cargo artifacts and temporary files here. They expect the existing parent challenge directory and the read-only crates it contains.

```powershell
.\verify.ps1
.\replay_search.ps1 -Source checkpoint -Threads 16
```

The first command verifies both published programs. The second runs the final optimization stage on the saved [scored checkpoint](pass6.csv) and [practice checkpoint](pass6practice.csv) and checks the new files without replacing the published CSVs. The release profile uses native instructions, fat LTO and a single codegen unit. Rebuild on a different CPU with `verify.ps1 -Rebuild`.

```powershell
.\replay_search.ps1 -Source cold
.\replay_search.ps1 -Source fused
```

The cold mode needs no submission. Fused mode starts official search from the provided fused CSV and runs practice without external programs. These are fresh search experiments. Earlier checkpoints came from multiple revisions of this solver, so fresh single runs can differ from the retained results. Some shared portfolio routines also have wall-time ceilings. All accepted revisions must replay successfully, and ties keep the incumbent except for breadth-first solutions on tiny rows.

## What runs

- [Driver](src/main.rs) reads official data, validates warm files, runs a Rayon pool and replays serialized output. Its verification mode also compares the scored ID set with the sample. The local Rust package imports the read-only referee and Neon libraries through path dependencies. It uses Neon's instruction representation, checked DAG builder, liveness-based scheduling with rematerialization, bit-parallel monotone closure and helper mining. These dependencies remain outside the arena and are never edited.
- [Tiny search](src/tiny.rs) performs breadth-first search on the set of numbers simultaneously available. All legal values fit into the register file for the bounded instances. Earlier paths with the same set dominate later paths, so the first complete mask certifies the optimum.
- [Backward beam](src/beam.rs) indexes free DAG values and their one-instruction arithmetic frontier. It searches both signed remainders for every retained radix, uses dynamic intermediate values as operands, and joins the forward frontier at the opposite end. The small-depth search tests nested, balanced and reused operands through depth three for a fixed free pool. The wider repair search allows offsets larger than the radix and validates divisibility by exact multiplication.
- [Family search](src/structure.rs) handles independent integers with shuffled orderings. Mixed rows build lower-concentration targets first. Shared rows test finite differences, recurrences, nearby integer multiples and sibling expressions with a shared unobserved integer anchor. Multiplicative rows favor divisor reuse. Structured cases also call the Neon affine, sequence, power and signed exponent-vector portfolio where their prerequisites hold. Practice labels are present in the input. The scored search uses quick structural dispatch. The offline analysis uses a separate, more detailed classifier and reports its uncertainty.
- [DAG repair](src/lns.rs) removes a node and its exclusive upstream instructions, excludes every descendant from the repair pool, reconnects the cut and replays surviving uses. Controlled equal-cost moves are allowed between rounds. [Helper exchange](src/exchange.rs) reverses arithmetic edges to replace multiple expensive operands with one new helper. It checks dependencies for cycles and only accepts a shorter schedulable program.
- [Python analysis](analyze_official.py) uses standard-library integer arithmetic to replay all cells regardless of solver attribution. It emits per-ID ledgers, grouped totals, upper buckets for the ratio of value limit to largest target, sample-ID reconciliation, hashes and the Markdown report. Each first occurrence of an initially missing target requires one write. Other writes include any repeated values. This accounting does not assign arbitrary fractional costs to shared subexpressions.

## Evidence

[Scored ledger](official_ledger.csv) · [Practice ledger](practice_ledger.csv) · [Scored by inferred family and tier](official_by_family_tier.csv) · [Practice by supplied family and tier](practice_by_family_tier.csv) · [External scored replay](referee_official.log) · [External practice replay](referee_practice.log) · [Rust tests](tests.log)

The [retained test cases](src/tests.rs) use only the official practice and scored inputs, the official sample and invalid instruction mutations for negative checks. They can be rerun with `cargo test --locked --offline --profile quick`. No submission is uploaded.

