# Grand Hybrid v4

**142,596 operations on 1,000 puzzles and 26,902 targets** (5.3006 per target). The supplied verifier returned exit 0. Python independently replayed every initial value and write. The largest program used 307 instructions. The highest register index was 47 and the longest program field was 4,334 bytes. Nothing was uploaded.

The run saved **2,105** operations against 144,701. It improved 717 puzzles, tied 283 and regressed none. Strict scores below 135,000, 125,000, 123,790 and 118,811 still require 7,597, 17,597, 18,807 and 23,786 additional savings respectively.

[Submission](submission_grand_hybrid_v4.csv) · [Results and top 25](results_grand_hybrid_v4.json) · [All rows](per_puzzle.csv) · [Verifier](verify_v4.log) · [Replay](python_replay.log) · [Tests](tests.log)

SHA-256 `cc5444857179fa4c375d7809d4a140bb31080b8ed78709b435ef58a30e952865`

| Inferred group | Puzzles | Targets | Baseline | Final | Saved | Improved |
|---|---:|---:|---:|---:|---:|---:|
| dag_big | 255 | 7,664 | 30,947 | 30,249 | 698 | 216 |
| dag_med | 269 | 5,834 | 20,596 | 20,098 | 498 | 173 |
| mixed | 218 | 6,550 | 41,421 | 40,835 | 586 | 175 |
| indep | 242 | 6,809 | 51,680 | 51,357 | 323 | 153 |
| tiny | 16 | 45 | 57 | 57 | 0 | 0 |

The scored input has no official family labels. The grouping follows Theorem Lab B's size, starting-value and modal-decade rules. Shared and multiplicative puzzles are combined in the two DAG size groups. The wide search covered all 984 non-tiny puzzles. The 16 tiny rows were retained at 57 operations and checked by both verifiers.

## Search and evidence

All six CSV snapshots are in [inputs](inputs). Their hashes are pinned in [main.rs](src/main.rs). The named Neon bank file scored 144,709 at capture, compared with 147,753 in the brief. The whole-program minimum was **144,523**. Selecting rows saved 178 and subsequent search saved **1,927**. Stage deltas depend on pass order.

- Recovery and construction use continued fractions through denominator 300, GCD and square/triangle seeds, quotient expansion, canonical scale normalization and signed mixed-radix offsets. Mixed puzzles reuse a compact structured prefix. Inferred relations are search hints.
- [Bank search](src/bank.rs) chooses up to 44 paid operands by coordinate swaps over exact target and intermediate recipes. The proxy rewards lower costs and tie coverage. Residue buckets, Euclidean lattice vectors and division before multiplication generate candidates. Two bank passes saved 24 operations. [Wider search](src/wide.rs) uses a lossy index with checked arithmetic, shifted small-integer factors and gap expansions. The standalone wide searches saved 392 operations, including 205 with the additional scheduling pass enabled on high-cost and remaining independent/mixed rows.
- [Helper exchange](src/pivot.rs) disables values and rebuilds reachable arithmetic proofs, allowing temporary detours. [Paired repairs](src/deep.rs) can retire an old common helper using different replacement expressions. Those two pass families saved 1117. Fusion also cuts groups of 2–8 targets. A combined run of the engines on 48 diagnostic rows saved 30 operations. Every accepted change must fit the actual register file.
- Scheduling tries last uses, pressure reordering, farthest-next-use eviction and rematerialization. The optional [subset search](src/order.rs) optimizes target order exactly for up to 11 goals given a fixed order within each cone. Larger sets retain up to 24 labels per layer. The overall search is heuristic.

The solver adapts the adjacent Astra Theorem B Rust crate, including its Championship DAG allocator, exact public-integer routines, recovery and local repairs. All sources needed for the search are local. The unmodified official verifier and puzzle file remain in the supplied parent checkout.

## Reproduce from this directory in PowerShell 7

```powershell
.\reproduce.ps1 -VerifyOnly
.\reproduce.ps1
```

The first command audits frozen donors, stage lengths and the final Python replay, then invokes `elf-calc.exe verify --input ... --submission ...`. The second runs the release tests and rebuilds all checkpoints in [stage order](stages.txt). Its columns are name, mode, rounds, width, seed and optional filters. It uses Rust 1.94.1, the local offline Cargo cache, an MSVC toolchain and Python 3.13. All search runs use at most eight Rayon workers. The final binary also supports `--mode all` to run the engines in one pass. Rebuilding replaces intermediate checkpoints. The publisher rejects any regression relative to an existing final CSV.
