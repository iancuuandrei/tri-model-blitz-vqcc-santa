# Tri-Model Blitz — VQCC ($150k) & Santa 2026 Research Archive

**Private archive** containing the complete clean-room Apache-2.0 codebase, 6 Adversarial Scientific Councils, Master Archive & Scientific Biblioraft of failed theories/obstructions, modular patches, verification receipts, and certified 3/3 official-salt champions across **Google Quantum AI — Verifiable Quantum Circuit Compilation (VQCC)** (`invsqrt`, `DQI`, `dfthcsos`) and **Santa 2026 (`santa-2026-elf-calc`)**.

> **Sibling repository:** The Lean 4 + AVX-512 codec track (`01-codec-lean4-avx512`) is maintained separately at [`iancuuandrei/zen5-verified-codecs`](https://github.com/iancuuandrei/zen5-verified-codecs).

---

## Certified ALL-GREEN Scoreboard (Snapshot: 2026-12-27)

All VQCC cash-track champions below are **100% clean-room Apache-2.0** (ZERO `guarded.npz`, ZERO `WSP`, byte-identical isolated rebuilds, 3/3 independent official Google verifier salts PASS).

| Benchmark | Certified 3/3 Score | Multiplier | Champion Workspace | Pending Modular Patches |
|---|---:|---:|---|---|
| **VQCC `invsqrt` (`Q = 36`)** | **`61,334.68`** (`601.6M` shots, `0` errors) | `33.859×` | [`03-vqcc-invsqrt/invsqrt_neon_grandfusion56_q36/`](03-vqcc-invsqrt/invsqrt_neon_grandfusion56_q36/) | [`#69`](03-vqcc-invsqrt/invsqrt_astra69_main_ho_cubic_q36/) (`61,050.72` exhaustive `vqk`), `#64`, `#65` |
| **VQCC `DQI` (`Q = 889`)** | **`306.868B`** (`307.2k` official shots, `0` official errors) | `79.642×` | [`04-vqcc-dqi/dqi_astra_council5_build55_q889/`](04-vqcc-dqi/dqi_astra_council5_build55_q889/) | [`#66`](04-vqcc-dqi/dqi_astra66_s1_extract_hoist_q889/) (`-409 T`), [`#67`](04-vqcc-dqi/dqi_astra67_s2_synth_terminal_q889/) (`-121 T`), [`#62`](04-vqcc-dqi/dqi_neon62_chien_order_and_inv6_q889/) (`-4 T`), `#63` |
| **VQCC `dfthcsos` (Chemistry)** | **`277.678M`** (`4,086` CCX/pass, `Q=405`, `0` `guarded.npz`) | `12.086×` | [`05-vqcc-chemistry-dfthcsos/chem_neon61_allgreen_753092_sub255m/`](05-vqcc-chemistry-dfthcsos/chem_neon61_allgreen_753092_sub255m/) | [`#74` V5-APEX (`A<=1473`, `X_o<=512`)](05-vqcc-chemistry-dfthcsos/chem_astra_v5apex_rtx5050_allgreen/) |
| **VQCC Combined (ALL-GREEN)** | **`31.94×`** (geometric mean) | — | See [`00-master-archive/00_INDEX_AND_SCOREBOARD.md`](00-master-archive/00_INDEX_AND_SCOREBOARD.md) | — |
| **Santa 2026 (`1,000` puzzles)** | **`123,778`** Frontier / **`134,048`** Clean-room (`0` errors) | — | [`07-santa-2026/sota_strike/santa_astra73_shared_dag_sub122k/`](07-santa-2026/sota_strike/santa_astra73_shared_dag_sub122k/) | — |

---

## Repository Layout (Unique Folders)

| Top-Level Folder | Contents |
|---|---|
| [`00-master-archive/`](00-master-archive/) | **START HERE:** Live scoreboard, per-benchmark Bibles (`01`–`04`), **Master Biblioraft of Failed Theories, Negative Proofs & Loopholes (`05_BIBLIORAFT_ESECURI_SI_TEORII.md`)**, Operational Resume Playbook (`06`), and `ARCHIVE_LEDGER.json`. |
| [`01-councils/`](01-councils/) | All 6 Multi-Model Adversarial Scientific Councils (`council_chem`, `council_chem_trainer`, `council_dqi`, `council_dqi_v2`, `council_invsqrt`, `council_invsqrt_v2`) with blind Round 1–3 manifestos, diagnostic scripts, and JSON proofs. |
| [`02-arena-and-forensics/`](02-arena-and-forensics/) | AlphaEvolve arena engine, adapters, dashboard, public forum forensics, audit scripts (`vqcc_audit_v6`), harvest ledgers, and infrastructure scripts. |
| [`03-vqcc-invsqrt/`](03-vqcc-invsqrt/) | Every `invsqrt` subagent workspace in its own unique folder, including certified `#56` (`invsqrt.kmb` + `source.zip`), modular `#69` (`61,050.72`), `#70` (`m>=8` proofs), `#57`, `#52`, moonshots, and theorem lab. |
| [`04-vqcc-dqi/`](04-vqcc-dqi/) | Every `DQI` subagent workspace in its own unique folder, including certified `#55-Clean` (`source.zip` + receipts), `#66` (`S1` patch), `#67` (`Terminal` patch), `#62` (`Chien` & `inv6` proofs), `#68` (`GF(16)=9` proof), `#51`, `#53`, and arenas. |
| [`05-vqcc-chemistry-dfthcsos/`](05-vqcc-chemistry-dfthcsos/) | Every `dfthcsos` (FeMoCo76o113e) workspace in its own unique folder, including certified `#61` (`277.68M` `best.zip` + `source.zip`), `#59` (`284.67M`), `#71` (`279.20M`), `#72` (`V5_APEX.md` + `v5_guided.py`), `V3/V4/V5-APEX`, and Wave 6–12 runs. |
| [`06-vqcc-shared-infra/`](06-vqcc-shared-infra/) | Shared VQCC Python/Rust infrastructure (`src/`, `tests/`, `astra_optimizer/`, `neon_research_and_verifier/`, `vqcc_rust_compiler/`, and official verifier scripts). |
| [`07-santa-2026/`](07-santa-2026/) | Complete Santa 2026 Rust + C++20 codebase (`crates/`, `scripts/`, `official_arena/`, `sota_strike/` incl. `#73` & `research_fable52_santa_math/DOSSIER_FABLE52_SANTA.md`, plus verified Frontier & Clean-room submission CSVs). |

---

## Excluded Heavy / Regenerable Artifacts (GitHub Size Hygiene)

To keep the repository fast, clean, and strictly under GitHub's 100 MB file / 2 GB push limits, the following heavy binary/regenerable files were excluded (every certified circuit is 100% byte-identically reproducible from its included `source.zip`):

- Massive `.kmb` / `.kmx` circuit binaries (`dqi.kmb` ~595 MB each; small `199 KB` certified `invsqrt.kmb` files ARE included)
- Official competition raw dataset `FeMoCo76o113e.fcidump` (`128 MB`) and `254 MB` cached ERI tensors (`official_tei.npy`, `cache_femoco_official.npz`)
- Python virtual environments (`win_gpu_venv/`, `wsl_solver_venv/`, `.venv/`), Rust build artifacts (`target/`), compiled `.exe`/`.dll`/`.o`/`.so` binaries, intermediate GPU checkpoint waves (`runs/`), and duplicate unpacked replay folders
- Third-party upstream clones (`third_party/Qualtran/`, `research/sota_repos/`)
