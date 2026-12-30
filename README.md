# Tri-Model Blitz — Open Quantum Circuit Compilation & Mathematical Research Archive

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Open-source clean-room (Apache-2.0) research archive** containing **370 dated mathematical experiment workspaces, formal obstruction & lower-bound proofs, SAT/LP/bilinear-rank solvers, 7 Multi-Model Adversarial Scientific Councils, the Master Archive & Scientific Biblioraft**, and **100% clean-room certified champions** across **Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC)** (`invsqrt`, `DQI`, `dfthcsos`) and **Santa 2026 (`santa-2026-elf-calc`)**.

> **Complete Code Preservation & Provenance Policy:** Every line of original code, proof, solver, and experimental log written between **2026-12-25 and 2026-12-30** is preserved here — including both **current champions**, **latest ongoing/Dec 30 attempts**, **superseded historical milestones**, and **falsified/no-go negative proofs** — clearly dated and tagged so anyone reusing this archive immediately knows what is current vs. superseded vs. mathematically closed.
>
> **Sibling repository:** The Lean 4 + AVX-512 codec track (`01-codec-lean4-avx512`) is maintained separately at [`iancuuandrei/zen5-verified-codecs`](https://github.com/iancuuandrei/zen5-verified-codecs).

---

## Status Legend (Used Across All Tables)

| Badge | Meaning |
|---|---|
| 🏆 **CURRENT CHAMPION** | Best certified / verified end-to-end result as of **2026-12-30** — start here if you want the strongest working generator/circuit. |
| 🔥 **LATEST / ACTIVE (Dec 30)** | Most recent frontier attempts (Dec 30, 2026) pushing beyond the current champion (in-flight or just-completed research). |
| ✅ **VERIFIED / PROOF** | Valid mathematical theorem, compiler primitive, SAT/LP/bilinear-rank bound, or stacked component still active/reusable. |
| 🗄️ **SUPERSEDED** | Older milestone, earlier wave, or earlier champion now strictly surpassed by a newer result (kept intact for full reproducibility & historical lineage). |
| ❌ **FALSIFIED / NO-GO** | Rigorously closed dead end or structural obstruction proof — preserved so nobody wastes time re-testing it without breaking an explicit premise. |

---

## Quick Navigation

| Track / Hub | Entry Point | Modules | Current Champion (2026-12-30) | Latest Attempts (Dec 30) |
|---|---|---:|---|---|
| **Start Here (Master Scoreboard & Bibles)** | [`00-master-archive/00_INDEX_AND_SCOREBOARD.md`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) | 10 docs | Combined **`33.167×`** 3/3 (`33.185×` stacked) | Bibles `01`–`04`, Biblioraft `05`, Deep Research `07` |
| **Complete Catalog of ALL 370 Experiments** | [`EXPERIMENTS_CATALOG.md`](EXPERIMENTS_CATALOG.md) | **370** | Every module dated (`YYYY-MM-DD HH:MM`) & status-tagged | Searchable single-page master index |
| **Benchmark I: `invsqrt` (`1/sqrt(x)`)** | [`03-vqcc-invsqrt/README.md`](03-vqcc-invsqrt/README.md) | **120** | 🏆 **`59,693.53`** (`q35_m7_div12`, 3.13M+8-branch) · `59,791.84` 3/3 Google | 🔥 `q36_hybrid_div1/`, `norm_joint_x123/`, `main_end_joint/` |
| **Benchmark II: `DQI` (`[4095,4025,71]`)** | [`04-vqcc-dqi/README.md`](04-vqcc-dqi/README.md) | **97** | 🏆 **`306.231705B`** (`#76`, `0/307.2k` of., `0/512k` nat.) | 🔥 `tandem_39_40/` (R39 closed + R40 S1/S2/S3 `570 T` check), `dimension_38/` |
| **Benchmark III: `dfthcsos` (Chemistry)** | [`05-vqcc-chemistry-dfthcsos/README.md`](05-vqcc-chemistry-dfthcsos/README.md) | **146** | 🏆 **`254,934,597.01` (`254.93M`)** (`#170` = `#168+#169`, `3,585` CCX) | 🔥 `chem_v10_a100_overnight/` (`job_04de9d`, `job_04dk`, `job_04df`), `_live_04dc_v2_meta/` |
| **All 7 Adversarial Scientific Councils** | [`01-councils/README.md`](01-councils/README.md) | **7** | `council_chem_v4` (4 rounds + Door A) | Blind multi-model falsification rounds |
| **Arena, Forensics & Shared Infra** | [`02-arena-and-forensics/`](02-arena-and-forensics/) · [`06-vqcc-shared-infra/`](06-vqcc-shared-infra/) | — | AlphaEvolve arena, audit tools, Rust/Python shared VQCC code | — |
| **Santa 2026 (`1,000` puzzles)** | [`07-santa-2026/`](07-santa-2026/) | — | `123,777` Frontier / `134,048` Clean-room (`0` errors) | — |

---

## Certified ALL-GREEN Scoreboard & Chronology (`2026-12-25` → `2026-12-30`)

All VQCC champions below are **100% clean-room Apache-2.0** (ZERO `guarded.npz`, ZERO `WSP`, byte-identical isolated rebuilds, zero errors).

| Benchmark | Certified 3/3 (Unmodified Official Verifier) | Latest Exhaustive / Research Frontier | Multiplier | What Was Superseded |
|---|---:|---|---:|---|
| **VQCC `invsqrt` (`Q = 36`)** | **`59,791.84`** (`chair/fusion36`, 2026-12-29, 3×`200.5M` shots) · **`59,755.84`** (`council58/skip`, 2026-12-29, 64-shot PASS) | **`59,693.53`** (`q35_m7_div12`, 2026-12-30, exhaustive `3.13M` BitSim + all `8` branches, `0` `affine_erase`) | `34.733×` (`34.790×`) | Supersedes `#41 (62.8k)` → `#44 (62.5k)` → `#56 (61.3k)` → `#69 (61.05k)` → `key12 (60.74k)` → `key13 (59.87k)` → `fusion36 (59.79k)` → `skip (59.76k)` → `q36_front_mid (59.73k)` |
| **VQCC `DQI` (`Q = 889`)** | **`306.231705B`** (`#76`, 2026-12-27, `325,266.924` T/shot, `0/307.2k` official, `0/512k` native, `0/4,352` historical) | **`R01–R40`** (2026-12-27 → 2026-12-30: free-width `274.9k T @ 881Q`, `259.7k T @ 879Q`, R37–R40 bilinear rank & S3 proofs) | `79.807×` | Supersedes `#40 (307.65B)` → `#47 (307.47B)` → `#55-Clean (306.87B)` → `#63 (306.70B)`; `#66/#67/#62` are merged into `#76` |
| **VQCC `dfthcsos` (Chemistry)** | **`254,934,597.01` (`254.93M`)** (`#170` = `#168+#169`, 2026-12-30, `3,585` CCX/pass, `T=13,415`, `Q=405`, `λ=46.9227`, `282.8k` shots) | Active A100 multi-shape (`job_04de9d` Super-Bank98 + `job_04dk` 6 untested shapes + `job_04df` gentle `m=24`) | `13.163×` | Supersedes `#48 (340.9M)` → `#59 (284.7M)` → `#71 (279.2M)` → `#61 (277.7M)` → `#77 (276.9M)` → `#86 (274.3M)` → `#89 (267.5M)` → `#97 (261.8M)` → `#100 (259.4M)` → `#134 (259.1M)` → `#148 (255.45M)` → `#167 (255.22M)` |
| **VQCC Combined (ALL-GREEN)** | **`33.167×`** (3/3 certified geometric mean) | **`33.185×`** (with stacked `invsqrt` `59,693.53`) | — | Up from `31.94×` on 2026-12-27 |
| **Santa 2026 (`1,000` puzzles)** | **`123,777`** Frontier / **`134,048`** Clean-room (`1,000/1,000` PASS) | `30,572` persistent DAGs | — | Supersedes `#73` (`123,778`) |

---

## Timeline of Research Campaigns (`2026-12-25` → `2026-12-30`)

- **2026-12-25 – 2026-12-26 (Waves 1–12 & Councils #1–#6):** Initial clean-room baselines, Arena engine, 6 multi-model adversarial councils, `invsqrt #56` (`61,334.68`), `DQI #55-Clean` (`306.868B`), `Chemistry #59/#61` (`284.67M -> 277.68M`), `A <= 1,473` thrashing theorem, `GF(16)=9` ANDs proof (`#68`), `inv6` 10.42B search (`#62`).
- **2026-12-27 (Grand Fusions & V5–V7 APEX):** `DQI #76` Grand Fusion (`306.232B`, `0/512k`, slot-5 singular fix), `Chemistry #77 -> #86 -> #89` (`276.9M -> 274.3M -> 267.5M`), `14/14` sign-safe Givens tree (`#79`), `J=6` kill (`#81`), `276,821`-shape FeMoCo atlas (`#88`), start of `dqi_v3_research`.
- **2026-12-28 (V8/V9 GPU, Council Chem #4, `invsqrt` v3 Lab Launch):** `Chemistry #97 -> #100` (`261.8M -> 259.4M`), Council Chemistry #4 (`Λ > 281.5237` floor, Door A `14%` don't-care kill, Door B `#102` 4-quantizer kill), 4-track Deep Research Dossier, fast `127×127` Schur stiffness (`#104`), `invsqrt key13` (`59,869.15`) + `q26` 4-product lower bound (510 witnesses) + `invsqrt_v3_architecture_lab`.
- **2026-12-29 (V10-TITAN, `fusion36`/`skip`, DQI Free-Width R01–R31):** `Chemistry #134 (259.12M) -> #148 (255.45M)`, `GL(11,2)` compilers (`#125`), sub-300 `A=1,588` leader (`#131`, `#136`), `invsqrt fusion36 (59,791.84) -> council58/skip (59,755.84)` + `Q=35` zero-LUT circuits + 10-pair reciprocal recurrence, `DQI free_width_arch_01..31` & `pair_council_02..08` & `dqi_280b_moonshot`.
- **2026-12-30 (Latest Breakthroughs & Active Frontier):**
  - **Chemistry:** `#166/#167` dead-cell Givens (`255.22M`) → **`#168 + #169 -> #170` (`254.93M`, `3,585` CCX/pass)** + active A100 overnight queue (`job_04de9d`, `job_04dk`, `job_04df`).
  - **invsqrt:** `q36_back_end` (`r160` 0-T taps `59,747.53`) + `q36_front_mid` (`59,729.53`) + `router_opt` → **`q35_m7_div12` stacked champion (`59,693.53`, 0 `affine_erase`)**; obstruction proofs for `m=8/9` (`q36_m8`), `U19_B` (`q35_q36_u19`), `Q=35 m=6` (`o35_coarse_lin`, `o35_lin_sub58`); latest active tracks `q36_hybrid_div1`, `norm_joint_x123`, `main_end_joint`.
  - **DQI:** `binary_divsteps_01` (R36), `meta_flip_37` (R37), `dimension_38` (R38: 1,609 shortenings across 42,800 windows, 1,622/1,632 large windows excluded with independent C++ verifier), `tandem_39_40` (R39 closing all 10 remaining `9×9×10` windows + R40 S1/S2/S3 cross-product search), `dqi_astra_bilinear_rank` (exact GF(2^12) orbits), `dqi_meta_flip_forge`.

---

## Repository Hygiene & Open-Source License

- **Zero missing code:** 100% of original `.py`, `.cpp`/`.cc`/`.h`, `.rs`, `.lean`, `.sh`/`.ps1`, `.diff`/`.patch`, `.md`, receipts, witnesses, certificates, small `invsqrt.kmb` (`~200 KB`), and certified `source.zip`/`best.zip`/`evidence.zip` archives are included (max file size `9.16 MB`).
- **Excluded (regenerable from included source):** Multi-hundred-MB `.kmb`/`.kmx` circuit binaries (`dqi.kmb` ~547 MB), raw `FeMoCo76o113e.fcidump` (`128 MB`), cached ERI tensors / intermediate GPU `.npz`/`.npy` checkpoints, compiled `.exe`/`.dll`/`.so`, virtual environments, and third-party competitor notebooks/binaries.
- **License:** Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Retained upstream notices (`NOTICE`) remain intact inside certified archives.
