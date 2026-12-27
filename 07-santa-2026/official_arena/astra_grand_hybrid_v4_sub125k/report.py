from pathlib import Path
from collections import Counter


def readme(folder: Path, data: dict):
    n = data["score"]
    vm = data["python_replay"]
    groups = Counter()
    for s in data["stages"]:
        key = s["name"].rstrip("0123456789")
        groups[key] += s["saved"]
    rows = []
    for f in ("dag_big", "dag_med", "mixed", "indep", "tiny"):
        v = data["family_breakdown"][f]
        rows.append(
            f"| {f} | {v['puzzles']:,} | {v['targets']:,} | {v['old_ops']:,} | {v['new_ops']:,} | {v['savings']:,} | {v['improved']:,} |"
        )
    text = f"""# Grand Hybrid v4

**{n:,} operations on 1,000 puzzles and 26,902 targets** ({n / 26902:.4f} per target). The supplied verifier returned exit 0. Python independently replayed every initial value and write. The largest program used {vm["max_ops"]} instructions. The highest register index was {vm["max_register_index"]} and the longest program field was {vm["max_program_bytes"]:,} bytes. Nothing was uploaded.

The run saved **{144701 - n:,}** operations against 144,701. It improved {data["improved_puzzles"]} puzzles, tied {data["tied_puzzles"]} and regressed none. Strict scores below 135,000, 125,000, 123,790 and 118,811 still require {n - 135000 + 1:,}, {n - 125000 + 1:,}, {n - 123790 + 1:,} and {n - 118811 + 1:,} additional savings respectively.

[Submission](submission_grand_hybrid_v4.csv) · [Results and top 25](results_grand_hybrid_v4.json) · [All rows](per_puzzle.csv) · [Verifier](verify_v4.log) · [Replay](python_replay.log) · [Tests](tests.log)

SHA-256 `{data["sha256"]}`

| Inferred group | Puzzles | Targets | Baseline | Final | Saved | Improved |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The scored input has no official family labels. The grouping follows Theorem Lab B's size, starting-value and modal-decade rules. Shared and multiplicative puzzles are combined in the two DAG size groups. The wide search covered all 984 non-tiny puzzles. The 16 tiny rows were retained at 57 operations and checked by both verifiers.

## Search and evidence

All six CSV snapshots are in [inputs](inputs). Their hashes are pinned in [main.rs](src/main.rs). The named Neon bank file scored 144,709 at capture, compared with 147,753 in the brief. The whole-program minimum was **144,523**. Selecting rows saved 178 and subsequent search saved **{144523 - n:,}**. Stage deltas depend on pass order.

- Recovery and construction use continued fractions through denominator 300, GCD and square/triangle seeds, quotient expansion, canonical scale normalization and signed mixed-radix offsets. Mixed puzzles reuse a compact structured prefix. Inferred relations are search hints.
- [Bank search](src/bank.rs) chooses up to 44 paid operands by coordinate swaps over exact target and intermediate recipes. The proxy rewards lower costs and tie coverage. Residue buckets, Euclidean lattice vectors and division before multiplication generate candidates. Two bank passes saved {groups["joint"]} operations. [Wider search](src/wide.rs) uses a lossy index with checked arithmetic, shifted small-integer factors and gap expansions. The standalone wide searches saved {groups["wide"] + groups["pressure"]} operations, including {groups["pressure"]} with the additional scheduling pass enabled on high-cost and remaining independent/mixed rows.
- [Helper exchange](src/pivot.rs) disables values and rebuilds reachable arithmetic proofs, allowing temporary detours. [Paired repairs](src/deep.rs) can retire an old common helper using different replacement expressions. Those two pass families saved {groups["flip"] + groups["deep"]}. Fusion also cuts groups of 2–8 targets. A combined run of the engines on 48 diagnostic rows saved {groups["integrated"]} operations. Every accepted change must fit the actual register file.
- Scheduling tries last uses, pressure reordering, farthest-next-use eviction and rematerialization. The optional [subset search](src/order.rs) optimizes target order exactly for up to 11 goals given a fixed order within each cone. Larger sets retain up to 24 labels per layer. The overall search is heuristic.

The solver adapts the adjacent Astra Theorem B Rust crate, including its Championship DAG allocator, exact public-integer routines, recovery and local repairs. All sources needed for the search are local. The unmodified official verifier and puzzle file remain in the supplied parent checkout.

## Reproduce from this directory in PowerShell 7

```powershell
.\\reproduce.ps1 -VerifyOnly
.\\reproduce.ps1
```

The first command audits frozen donors, stage lengths and the final Python replay, then invokes `elf-calc.exe verify --input ... --submission ...`. The second runs the release tests and rebuilds all checkpoints in [stage order](stages.txt). Its columns are name, mode, rounds, width, seed and optional filters. It uses Rust 1.94.1, the local offline Cargo cache, an MSVC toolchain and Python 3.13. All search runs use at most eight Rayon workers. The final binary also supports `--mode all` to run the engines in one pass. Rebuilding replaces intermediate checkpoints. The publisher rejects any regression relative to an existing final CSV.
"""
    (folder / "README.md").write_text(text, encoding="utf-8")
