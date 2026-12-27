# Santa 2026 Official Island A — `neon_bank_mitm` (Gen-5.5 Grandmaster)

Native multi-threaded Rust (`--release`, fat LTO, `-C target-cpu=native`) solver combining 44-register Shared-Bank MITM, Theorem 1A–1C Canonical Bilinear Basis & General ACD Hidden-Hub Recovery, Theorem 4 Free-Bank Recycling, Hybrid Sub-DAG Grafting, Global `D_rem` Multi-Stage Backward Divisibility Beam Cone-MITM, and Cost-Aware Belady Register Allocation.

## Verified Official 1,000-Puzzle Score (`puzzles.csv`, 26,902 targets, LB = 26,898)

- **Official Referee Verified Score**: **`144,363`** (`5.366` ops/target)
- **Referee Command & Output**:
  ```powershell
  D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe verify `
    --input D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv `
    --submission D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\submission_neon_bank_mitm.csv
  ```
  ```
  VERIFIED puzzles=1000 score=144363 coverage=InitialAndWrites input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428 submission_sha256=adf9418e0b0da1b26ef8691b8a8896081c9b0d9e1db28b742f2c5dcbb440879c
  family=unlabelled puzzles=1000 score=144363 lower_bound=26898
  ```

### Score Progression (All 100% Referee Verified)
| Stage | Verified Score | Ops/Target | Delta vs Gen-1 (`217,903`) |
|---|---:|---:|---:|
| Gen-1 Fused Official Baseline (`sub_official_fused_v1.csv`) | `217,903` | `8.100` | `0` |
| Super-Fusion v2 (`sub_official_superfusion_v2.csv`) | `153,964` | `5.723` | `-63,939` |
| Super-Fusion v3 (`sub_official_superfusion_v3.csv`) | `149,582` | `5.560` | `-68,321` |
| **Island A Gen-4** (`442/1000` improved over v3) | **`147,753`** | `5.492` | **`-70,150`** |
| Super-Fusion v5 (`Astra + Neon`) | `145,013` | `5.390` | `-72,890` |
| **Island A Gen-5** (`168/1000` improved over v5) | **`144,709`** | `5.379` | **`-73,194`** |
| Fused (`v7 144,702` + `Gen-5 144,709` + `v5 145,013`) | `144,524` | `5.372` | `-73,379` |
| **Island A Gen-5.5 Final** (`95/1000` improved over fused) | **`144,363`** | **`5.366`** | **`-73,540`** |

### Verified Family Breakdown (`144,363`)
| Family | Puzzles | Targets | Ops | Ops/Target |
|---|---:|---:|---:|---:|
| `PlantedDag` | 521 | 13,417 | `51,160` | `3.813` |
| `Mixed` | 221 | 6,631 | `41,536` | `6.264` |
| `Independent` | 242 | 6,809 | `51,610` | `7.580` |
| `Tiny` | 16 | 45 | `57` | `1.267` |
| **Total** | **1,000** | **26,902** | **`144,363`** | **`5.366`** |

### Verified Bit-Width Breakdown (`144,363`)
| Bit Bucket | Puzzles | Targets | Ops | Ops/Target |
|---|---:|---:|---:|---:|
| `bits_01_10` | 16 | 45 | `57` | `1.267` |
| `bits_11_20` | 36 | 346 | `1,118` | `3.231` |
| `bits_21_30` | 98 | 1,273 | `4,401` | `3.457` |
| `bits_31_40` | 213 | 6,085 | `29,695` | `4.880` |
| `bits_41_50` | 307 | 9,225 | `49,689` | `5.386` |
| `bits_51_60` | 330 | 9,928 | `59,403` | `5.983` |

## Algorithmic Architecture

1. **`src/dag.rs` — Fast Primitives & 7-Order Min-Pressure SSA DAG**:
   - Open-addressing `FastU64Map<V>`, 2-hash L1/L2 `FastBloom`, exact 128-bit Barrett `FastDiv`.
   - SSA `Dag` with global CSE, DCE, and 7 zero-spill register-allocation orderings (insertion order, 4 min-pressure topological tie-breaking modes, forward/reverse DFS).
2. **`src/bank_v2.rs` — 44-Register Shared-Bank & Two-Pointer `f2_sorted` MITM**:
   - Full `F0/F1/F2` flat index + `f1_sorted`/`f2_sorted` + precomputed `mod_f0`/`mod_f1`.
   - Exact `F2 ± F2` two-pointer MITM, `F2 op F1` (`lookup_f4_fast`), two-pointer `Q * B ± R` approximation, and stack-allocated backward beam.
3. **`src/grandmaster_v4.rs` — Unified Gen-5.5 Grandmaster Engine**:
   - **Cost-Aware Belady Scheduler (`belady_schedule_v4`)**: Decouples DAG optimization from 48-register allocation; never evicts live starting values and scores evictions by `next_use_distance / remat_cost^2`.
   - **Theorem 1A + 1B + 1C + General ACD**: 4-stage CF hub clustering, exact GCD/CF & zero-square triangle basis recovery, canonical GCD basis normalization, exact `±5` polish, smooth-offset `SmartDag::build_value`, and register-aware 2-stage & 3-stage mixed-radix perturbation.
   - **Theorem 4 Free-Bank Recycling + Hybrid Sub-DAG Grafting (`graft_bilinear_into_incumbent`)**: Splices our Theorem 1A–1C Bilinear sub-DAG directly into an incumbent's independent half with global CSE and Cost-Aware Belady scheduling.
   - **Theorem 2 Living-Pool + Factorization-First Shift Search**: Deterministic 64-bit Miller-Rabin + bounded Brent Pollard-Rho factoring shifts `V ± b_k` to extract 13–24 bit divisors in `F1(D_rem)` / `P_1 ∪ P_2`.
   - **Global `D_rem` Cone-MITM LNS (`cone_mitm_lns_v4`)**: Single-build 512-bit bitset-masked `DagMitmIndex` (`|F1(D_all)| ~ 100k–140k`) driving Single-Target Exclusive Cones, Internal-Node Reverse-Dominator Cones, 2-Target Shared & Adjacent-Sorted Pair Cones, Live-Snapshot 44-Reg `BankIndex` (`F2`), and a multi-stage backward divisibility beam supporting `(u ± r)/d`, `(r - u)/d`, and `m_f1 * (m_2 * F1 ± r_2) ± r_0`.

## Build & Reproducibility

```powershell
$env:CARGO_TARGET_DIR='D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\target'
cargo build --manifest-path 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\Cargo.toml' --release --offline

& 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\target\release\neon_bank_mitm.exe' `
  --input 'D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv' `
  --warm-start 'D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_v7_144702.csv' `
  --warm-start 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\submission_neon_bank_mitm.csv' `
  --output 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\submission_neon_bank_mitm.csv' `
  --report-json 'D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\results_neon_bank_mitm.json' `
  --intensity 1 --lns-rounds 20 --threads 8 --seed 20261227
```

## Deliverables
- Verified Submission: `D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\submission_neon_bank_mitm.csv`
- Verified JSON Report: `D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\results_neon_bank_mitm.json`
- Documentation: `D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_bank_mitm\README.md`
