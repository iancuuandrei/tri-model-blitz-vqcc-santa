# Tri-Model Blitz — Open Quantum Circuit Compilation & Mathematical Research Archive

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Open-source clean-room (Apache-2.0) research archive** containing **369 mathematical experiment workspaces, formal obstruction & lower-bound proofs, SAT/LP/bilinear-rank solvers, 7 Multi-Model Adversarial Scientific Councils, the Master Archive & Scientific Biblioraft**, and **100% clean-room certified champions** across **Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC)** (`invsqrt`, `DQI`, `dfthcsos`) and **Santa 2026 (`santa-2026-elf-calc`)**.

> **Why this repository is public:** Every theorem, negative proof, GF(2)/Toffoli compiler, bilinear-rank search, SAT/LP bound, and clean-room generator in this archive is released openly under **Apache-2.0** so anyone working on quantum arithmetic, Reed–Solomon quantum decoding, DF-THC chemistry compilation, or reversible circuit synthesis can directly inspect, reproduce, and build upon these results.
>
> **Sibling repository:** The Lean 4 + AVX-512 codec track (`01-codec-lean4-avx512`) is maintained separately at [`iancuuandrei/zen5-verified-codecs`](https://github.com/iancuuandrei/zen5-verified-codecs).

---

## Quick Navigation

| Where do you want to go? | Entry Point | Contents |
|---|---|---|
| **Start Here (Master Scoreboard & Bibles)** | [`00-master-archive/00_INDEX_AND_SCOREBOARD.md`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) | Live scoreboard, per-benchmark Bibles (`01`–`04`), **Biblioraft of Failed Theories & Obstructions (`05`)**, and Deep Research Dossier (`07`). |
| **Complete Catalog of ALL 369 Experiments** | [`EXPERIMENTS_CATALOG.md`](EXPERIMENTS_CATALOG.md) | Single searchable table with clickable links to every mathematical experiment across all tracks. |
| **Benchmark I: `invsqrt` (`1/sqrt(x)`)** | [`03-vqcc-invsqrt/README.md`](03-vqcc-invsqrt/README.md) | **119 experiment modules** (`59,693.53` stacked `Q=36, m=7` champion, `59,791.84` 3/3 `fusion36`, `Q=35` circuits, `m=8/9` & `U19_B` obstruction proofs, `q26` 4-product lower bound, 10-pair reciprocal lab). |
| **Benchmark II: `DQI` (`[4095, 4025, 71]` over `GF(2^12)`)** | [`04-vqcc-dqi/README.md`](04-vqcc-dqi/README.md) | **97 experiment modules** (`306.232B` 3/3 certified `#76`, Rounds `R01–R40` in `dqi_v3_research/`, free-width architectures, direct pair councils, bilinear-rank orbits & C++ flip-graph forge). |
| **Benchmark III: `dfthcsos` (Chemistry, FeMoCo76o113e)** | [`05-vqcc-chemistry-dfthcsos/README.md`](05-vqcc-chemistry-dfthcsos/README.md) | **146 experiment modules** (`254.935M` 3/3 ALL-GREEN certified `#170`, progression `#48 -> #170`, V10-TITAN compilers, `GL(11,2)` & dead-cell Givens, Schur stiffness, A100 overnight suite). |
| **All 7 Adversarial Scientific Councils** | [`01-councils/README.md`](01-councils/README.md) | Blind multi-model rounds (`council_invsqrt`, `council_invsqrt_v2`, `council_dqi`, `council_dqi_v2`, `council_chem`, `council_chem_trainer`, `council_chem_v4`). |
| **Arena Engine, Audits & Shared Infra** | [`02-arena-and-forensics/`](02-arena-and-forensics/) · [`06-vqcc-shared-infra/`](06-vqcc-shared-infra/) | AlphaEvolve arena, audit scripts, Rust/Python shared VQCC tooling. |
| **Santa 2026 (`1,000` puzzles)** | [`07-santa-2026/`](07-santa-2026/) | Rust + C++20 solvers, verified Frontier (`123,777`) & Clean-room (`134,048`) archives. |

---

## Certified ALL-GREEN Scoreboard (Snapshot: 2026-12-30)

All VQCC champions below are **100% clean-room Apache-2.0** (ZERO `guarded.npz`, ZERO `WSP`, byte-identical isolated rebuilds, zero errors across exhaustive/multi-salt verification).

| Benchmark | Certified Score (3/3 Official Unmodified Verifier) | Latest Exhaustive / Research Frontier | Multiplier | Champion & Primary Navigation |
|---|---:|---|---:|---|
| **VQCC `invsqrt` (`Q = 36`)** | **`59,791.84`** (`chair/fusion36`, 3×`200.5M` shots, `0` errors) · **`59,755.84`** (`council58/skip`, 64-shot Google PASS) | **`59,693.53`** (`q35_m7_div12`, exhaustive `3.13M` BitSim + all `8` branches, `0` `affine_erase`) | `34.733×` (`34.790×` stacked) | [`03-vqcc-invsqrt/README.md`](03-vqcc-invsqrt/README.md) · [`q35_m7_div12/REPORT.md`](03-vqcc-invsqrt/invsqrt_v3_architecture_lab/architecture/q35_m7_div12/REPORT.md) |
| **VQCC `DQI` (`Q = 889`)** | **`306.231705B`** (`#76`, `325,266.924` mean T/shot, `0/307.2k` official, `0/512k` native, `0/4,352` historical) | **`R01–R40`** (`dqi_v3_research`: `274.9k T @ 881Q`, `259.7k T @ 879Q` partial gate sims; R37–R40 rank & S3 proofs) | `79.807×` | [`04-vqcc-dqi/README.md`](04-vqcc-dqi/README.md) · [`dqi_astra76_grandfusion_q889/RESULTS.md`](04-vqcc-dqi/dqi_astra76_grandfusion_q889/RESULTS.md) |
| **VQCC `dfthcsos` (Chemistry)** | **`254,934,597.01` (`254.93M`)** (`#170` = `#168 + #169`, `3,585` CCX/pass, `T=13,415`, `Q=405`, `λ=46.9227`, `282,816` official shots, `0` errors) | **−22.74M vs `#61` (`277.68M`)**; active A100 multi-shape + `GL(11,2)` / dead-cell / XAG compilers | `13.163×` | [`05-vqcc-chemistry-dfthcsos/README.md`](05-vqcc-chemistry-dfthcsos/README.md) · [`chem_v10_170_certify_168_169_254m93_allgreen/`](05-vqcc-chemistry-dfthcsos/chem_v10_170_certify_168_169_254m93_allgreen/) |
| **VQCC Combined (ALL-GREEN)** | **`33.167×`** (3/3 certified geometric mean) | **`33.185×`** (with stacked `invsqrt` `59,693.53`) | — | [`00-master-archive/00_INDEX_AND_SCOREBOARD.md`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) |
| **Santa 2026 (`1,000` puzzles)** | **`123,777`** Frontier / **`134,048`** Clean-room (`1,000/1,000` PASS) | `30,572` persistent DAGs | — | [`07-santa-2026/`](07-santa-2026/) |

---

## Major Mathematical Breakthroughs & Negative Proofs Documented Here

### 1. `invsqrt` (`03-vqcc-invsqrt/`)
- **Stacked Zero-`affine_erase` Champion (`59,693.53`, `Q=36, m=7`):** Exact algebraic in-place `c1` erasures in `DIV1 j=5`, bundled `DIV1 j=7+8` early `r[-5]` & 1-CCZ `c2_8`, `DIV2 j=12` in-place `c1` (`q36_front_mid`), certified `+11`-dim `r160` 0-T idle taps lifting worst-case margin `38.67M -> 40.03M` with exact Bareiss rational angles (`q36_back_end`), and universal `-1.00 T` `END.router` (`router_opt`, `q35_m7_div12`).
- **Complete Tightness & Obstruction Certificates:**
  - `q26` wire-borrow lower bound: **at least 4 products** proved via 510 witness pairs across 852 inputs (`diagnostic-invsqrt.md`, `check_witness.py`).
  - `U19_B` (`18b -> 19b`) 3-obstruction proof (precision, `1,996:1` non-unitarity in `DIV2`, Pigeonhole collisions on `19b -> 19b`) + fast 1.2s exact 3.13M LP solver (`q35_q36_u19/exact_lp_3m.py`).
  - `m = 8` & `m = 9` structural obstruction on `Q = 36` (`q36_m8/`), plus exact audit of true 32-rotation (`w & ~1`) feasibility.
  - `Q = 35` complete zero-LUT architectures (`o35_wide/`, `o35_front_v2/`, `o35_l7_mid/`, `o35_lin_sub58/`, `o35_coarse_lin/`), telescopic `DIV2_dm1` wire elimination (`-14.00 T`), and exact 10-pair reciprocal recurrence (`reciprocal/`).
  - Exact SAT/Grassmannian (`Gr(4,6)`, `Gr(4,7)`) optimality certificates for `NORM` (`S(L, L-1) = 2L - 5`), `U7` reverse `NORM`, `BM_HEAD`, `LIFT`, and `RECOVER`.

### 2. `DQI` (`04-vqcc-dqi/`)
- **Certified `#76` Grand-Fusion (`306.231705B`, `Q = 889`):** Combines `#66` (`S1` hoist/chart/norm handoff `-409 T`), `#67` (`Terminal` `-121 T`), `#63` (`S3` virtual denominator & transitions), `#62` (`Chien` 259-closure ordering), `phase17`, and the zero-cost slot-5 repair fixing all 14 historical singular rank witnesses (`0/512,000` native shots, `0/307,200` official shots).
- **40 Research Rounds (`dqi_v3_research/` R1–R40):**
  - **Free-Width & Clean-Sheet Architectures (`free_width_arch_01..31`, `clean_sheet_290`):** Direct `(D, Q, E)` transitions, elimination of `F_r` materialization, and verified gate-level simulators reaching `274,976 T @ 881Q`, `259,704 T @ 879Q`, and `163,477 T @ 877Q` (from monic pair) plus full `70`-moment reversible pipelines.
  - **Direct Pair Extraction Councils (`pair_council_02..08`)** & **S3/Chien/S2 Audits (`s3_scalar_01..02`, `s3_transport_01`, `phase_direct_01`, `binary_divsteps_01`)**.
  - **Bilinear Rank & Flip-Graph Theory (`dqi_astra_bilinear_rank/`, `dqi_meta_flip_forge/`, `meta_flip_37/`, `dimension_38/`, `tandem_39_40/`):** Exact `GF(16)` multiplication = `9` ANDs (`#68`), `inv6 <= 18` in 12 wires ruled out across 10.42B plans (`#62`), R37 local distinct-factor lower bounds, R38 dimensional-filter removal discovering 1,609 shortenings across 42,800 windows & excluding 1,622/1,632 large windows via independent C++ verification, and R39 closing all 10 remaining `9×9×10` windows.

### 3. `dfthcsos` Chemistry (`05-vqcc-chemistry-dfthcsos/`)
- **Certified 3/3 ALL-GREEN Progression (`340.89M -> 254.93M`, ZERO `guarded.npz`):**
  `#48 (340.89M)` → `#59 (284.67M)` → `#71 (279.20M)` → `#61 (277.68M)` → `#77 (276.91M)` → `#86 (274.28M)` → `#89 (267.48M)` → `#97 (261.82M)` → `#100 (259.43M)` → `#134 (259.12M)` → `#148 (255.45M)` → `#167 (255.22M)` → **`#170 (254.93M, 3,585 CCX/pass, Q=405)`**.
- **Compiler & Mathematical Breakthroughs (`#71–#170`):**
  - Exact `A <= 1,473` thrashing cliff (`#61/#71`), `X_o <= 512` prepare cliff, and `J = 6` definitive kill (`#81`).
  - `14/14` sign-safe Givens spanning tree (`#79`), pure `M = 16` gauge planting, `5+5+5` delayed monomials (`#84`), `GL(11,2)` orthogonal basis compilers (`#125`), `A = 1,588` sub-300 CCX leader & zero-carrier `B0` (`#131`, `#136`), exact dead-cell Givens & 3-slice minrank (`#166`), masked minrank + `H1` refit (`#168`), and nonseparable `4|7` XAG compiler (`#169`).
  - **Physics & Quantization Laws:** Exact `Λ > 281.5237` / `λ_eff > 46.7862` floor (`council_chem_v4`), Door A don't-care bound (`14%` real vs `54%` naive), Door B 4-quantizer kill-gate (`#102`), fast `127×127` Schur stiffness (`#104`), shared low-bit residue suffix chains, and `276,821`-shape exact FeMoCo atlas (`#88`).

---

## Repository Structure & Size Hygiene

To keep cloning fast and strictly within GitHub limits while preserving **100% of all code, proofs, reports, witnesses, and reproducible certified packages**:
- **Included:** Every `.py`, `.cpp`/`.cc`/`.h`, `.rs`, `.lean`, `.md`, `.sh`/`.ps1`, `.diff`/`.patch`, `.csv`/`.json` receipt/summary/witness/certificate, small certified `invsqrt.kmb` (`~200 KB`), and certified champion `source.zip` / `release/best.zip` / `evidence.zip` archives (max file size in the entire repo is `9.16 MB`).
- **Excluded (regenerable from included source):** Multi-hundred-MB `.kmb` / `.kmx` circuit binaries (`dqi.kmb` ~547 MB), raw `FeMoCo76o113e.fcidump` (`128 MB`), cached ERI tensors & intermediate GPU wave `.npz`/`.npy` checkpoints, virtual environments, compiled `.exe`/`.dll`/`.so`, and all third-party competitor notebooks/binaries.

## License

All original code, proofs, scripts, and documentation in this repository are released under the **Apache License 2.0** — see [`LICENSE`](LICENSE). Third-party notices retained inside certified sub-archives (`NOTICE`) remain intact for provenance.
