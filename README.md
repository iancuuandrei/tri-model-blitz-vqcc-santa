# VQCC & Santa 2026 — Open Research Workspace

I don't have the time to keep pushing these competitions, so I'm opening the entire research workspace here for anyone who wants to pick it up and take it further.

There are **370 dated experiments** in here from Dec 25–30, 2026 — circuit generators, GF(2)/Toffoli compilers, SAT/LP/bilinear-rank solvers, obstruction proofs, dead-end logs, and clean-room verified circuits across **Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC)** (`invsqrt`, `DQI`, `dfthcsos`) and **Santa 2026**.

**Take anything you want — code, proofs, circuits, ideas, negative results — no credit needed.** Everything original here is released under [Apache-2.0](LICENSE) so it stays cleanly usable in competition submissions without attribution headaches.

*(The Lean 4 + AVX-512 codec track lives separately at [`iancuuandrei/zen5-verified-codecs`](https://github.com/iancuuandrei/zen5-verified-codecs).)*

---

## Where I Stopped & Where to Pick Up

All VQCC results below are 100% clean-room (no `guarded.npz`, no `WSP`, reproducible from included source).

| Benchmark | Best Verified Result | Where to Start | What Was Being Tested When I Stopped |
|---|---|---|---|
| **VQCC `invsqrt`** (`Q = 36`) | **`59,693.53`** (`q35_m7_div12`, full 3.13M domain + all 8 branches, `0` `affine_erase`) · **`59,791.84`** (`chair/fusion36`, 3/3 official Google verifier) · **`59,755.84`** (`council58/skip`, 64-shot Google) | [`03-vqcc-invsqrt/README.md`](03-vqcc-invsqrt/README.md) · [`q35_m7_div12/REPORT.md`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) | Joint `DIV1_hyb` / `NORM+FOLD+END` / `MAIN+END` redesigns in [`q36_hybrid_div1/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/q36_hybrid_div1/), [`norm_joint_x123/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/norm_joint_x123/), and [`main_end_joint/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/main_end_joint/). |
| **VQCC `DQI`** (`Q = 889`) | **`306.231705B`** (`#76`, `325,266.924` T/shot, 3/3 official `0/307.2k`, 5/5 native `0/512k`, `0/4,352` historical) | [`04-vqcc-dqi/README.md`](04-vqcc-dqi/README.md) · [`dqi_astra76_grandfusion_q889/RESULTS.md`](04-vqcc-dqi/dqi_astra76_grandfusion_q889/RESULTS.md) | Rounds R38–R40 in [`dqi_v3_research/`](04-vqcc-dqi/dqi_v3_research/) (`dimension_38`, `tandem_39_40`: S1/S2/S3 cross-product reuse + `570 T` S3 candidate) and free-width architectures (`free_width_arch_01..31`, gate sims down to `259.7k T @ 879Q`). |
| **VQCC `dfthcsos`** (Chemistry) | **`254,934,597.01` (`254.93M`)** (`#170` = `#168+#169`, `3,585` CCX/pass, `T=13,415`, `Q=405`, `λ=46.9227`, 3/3 official WSL PASS) | [`05-vqcc-chemistry-dfthcsos/README.md`](05-vqcc-chemistry-dfthcsos/README.md) · [`chem_v10_170_certify_168_169_254m93_allgreen/`](05-vqcc-chemistry-dfthcsos/chem_v10_170_certify_168_169_254m93_allgreen/) | Multi-shape A100 training (`10/111/43`, `12/111/35`, `15/95/29`, etc.) in [`chem_v10_a100_overnight/`](05-vqcc-chemistry-dfthcsos/chem_v10_a100_overnight/) (`job_04de9d`, `job_04dk`, `job_04df`) + sub-300 `A=1,588` / dead-cell / XAG compilers. |
| **VQCC Combined** | **`33.167×`** (3/3 certified) · **`33.185×`** (with stacked `invsqrt` `59,693.53`) | [`00-master-archive/00_INDEX_AND_SCOREBOARD.md`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) | — |
| **Santa 2026** (`1,000` puzzles) | **`123,777`** Frontier · **`134,048`** Clean-room (`1,000/1,000` PASS) | [`07-santa-2026/`](07-santa-2026/) | Rust + C++20 solvers and verified DAG archives. |

---

## Dead Ends Already Proved (Save Yourself the Time)

A lot of the value in this repo is knowing what **doesn't** work and why. Full proofs and witnesses are in [`00-master-archive/05_BIBLIORAFT_ESECURI_SI_TEORII.md`](00-master-archive/05_BIBLIORAFT_ESECURI_SI_TEORII.md) and the per-track READMEs:

- **`invsqrt`:**
  - `m = 8` and `m = 9` on `Q = 36` lose net T (`+43..79 T` from `MAIN` & `BM_HEAD`, see [`q36_m8/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/q36_m8/)).
  - `U19_B` (`18b -> 19b`) hits 3 exact obstructions across all 3.13M inputs (precision, `1,996:1` non-unitarity in `DIV2`, Pigeonhole collisions — [`q35_q36_u19/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/q35_q36_u19/)).
  - `Q = 35` `m = 6` linear `DIV1` hits a `+20..52 T` floor above `58,000` ([`o35_lin_sub58/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/o35_lin_sub58/), [`o35_coarse_lin/`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/o35_coarse_lin/)).
  - Borrowing `q26` separately requires `>= 4` products (proved with 510 witness pairs in [`diagnostic-invsqrt.md`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/diagnostic-invsqrt.md)).
  - Zero-division / polynomial / Newton approaches sit `> 2.2×` worse ([`invsqrt_fable52_reinvent_zerodiv/`](03-vqcc-invsqrt/invsqrt_fable52_reinvent_zerodiv/)).
- **`DQI`:**
  - Isolated `GF(16)` multiplication is strictly `9` ANDs at arbitrary depth ([`dqi_astra68_kernel_forge_aligned_depth2/`](04-vqcc-dqi/dqi_astra68_kernel_forge_aligned_depth2/)).
  - `inv6 <= 18` in 12 wires returned 0 solutions across 10.42B plans; Chien point-reordering at `W=14` is bounded by `<= -70 T` ([`dqi_neon62_chien_order_and_inv6_q889/`](04-vqcc-dqi/dqi_neon62_chien_order_and_inv6_q889/)).
  - All 10 remaining `9×9×10` local windows in R39 are closed even with distinct left/right factors ([`tandem_39_40/`](04-vqcc-dqi/dqi_v3_research/tandem_39_40/)).
- **`dfthcsos` (Chemistry):**
  - `A > 1,473` causes `3+8` loader thrashing under `QUBIT_CAP = 128`; `J = 6` loses `0/32` against `J = 5` ([`chem_astra81_j6_sixlane_architect/`](05-vqcc-chemistry-dfthcsos/chem_astra81_j6_sixlane_architect/)).
  - Fixed shifts enforce a hard physical floor `Λ > 281.5237` (`λ_eff > 46.7862`, [`council_chem_v4/`](01-councils/council_chem_v4/)).
  - Real don't-care freedom on a passing table is `14%` (not `54%`, Door A no-go), and non-SHL quantizers (periodic `sin²`, STE, ADMM) all lost to `SHL320` on `9/127/48` ([`chem_astra_gpu102_doorB_nonshl_quant_r9_and_b95/`](05-vqcc-chemistry-dfthcsos/chem_astra_gpu102_doorB_nonshl_quant_r9_and_b95/)).

---

## Repository Map

Every folder in the index tables is dated (`YYYY-MM-DD HH:MM EET`) and tagged as **current**, **latest attempt**, **verified proof**, **superseded**, or **falsified/no-go** so you don't have to guess what's old vs. what's live.

| Path | What's Inside |
|---|---|
| [`00-master-archive/`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) | Scoreboard, per-benchmark notes (`01`–`04`), the full Biblioraft of failed theories & loopholes (`05`), and the 4-track `dfthcsos` deep research dossier (`07`). |
| [`EXPERIMENTS_CATALOG.md`](EXPERIMENTS_CATALOG.md) | Single searchable table of all **370** dated experiment folders with direct links to each report and code count. |
| [`03-vqcc-invsqrt/`](03-vqcc-invsqrt/README.md) | **120 modules** — progression from `62.8k` → `59,693.53`, 72 architecture sub-labs, SAT/LP bounds, `Q=35` prototypes, reciprocal lab, and `invsqrt.kmb` binaries. |
| [`04-vqcc-dqi/`](04-vqcc-dqi/README.md) | **97 modules** — `#76` (`306.232B` `source.zip` + receipts), `dqi_v3_research/` (`R01–R40`), `GF(2^12)` bilinear-rank orbits, and C++ flip-graph kernel forges. |
| [`05-vqcc-chemistry-dfthcsos/`](05-vqcc-chemistry-dfthcsos/README.md) | **146 modules** — certified ALL-GREEN progression `#48 (340.9M)` → `#170 (254.93M)`, V5–V10 compilers, `GL(11,2)` & dead-cell Givens, Schur stiffness, A100 scripts, and Pareto/forensic scripts. |
| [`01-councils/`](01-councils/README.md) | All **7** multi-model adversarial councils (`council_invsqrt`, `council_invsqrt_v2`, `council_dqi`, `council_dqi_v2`, `council_chem`, `council_chem_trainer`, `council_chem_v4`). |
| [`02-arena-and-forensics/`](02-arena-and-forensics/) · [`06-vqcc-shared-infra/`](06-vqcc-shared-infra/) | Arena harness, audit scripts, and shared Python/Rust VQCC utilities. |
| [`07-santa-2026/`](07-santa-2026/) | Complete Santa 2026 Rust + C++20 codebase and verified submission CSVs. |

---

## Practical Notes

- **Nothing important is missing:** Every original `.py`, `.cpp`/`.cc`/`.h`, `.rs`, `.lean`, `.md`, `.sh`/`.ps1`, `.diff`/`.patch`, receipt, witness, small `invsqrt.kmb`, and certified `source.zip`/`best.zip`/`evidence.zip` is included.
- **Left out for GitHub size limits (all regenerable from source):** 547 MB `dqi.kmb` binaries, raw `FeMoCo76o113e.fcidump` (`128 MB`), cached ERI tensors & intermediate GPU checkpoint `.npz`/`.npy` dumps, compiled `.exe`/`.dll`/`.so`, virtual environments, and third-party competitor files.
- **License:** [Apache-2.0](LICENSE). Use anything here however you want, with or without credit.
