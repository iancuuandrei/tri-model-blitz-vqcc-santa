# VQCC Benchmark II — `DQI` (`[4095, 4025, 71]` Reed–Solomon over $\mathrm{GF}(2^{12})$)

[← Back to Root README](../README.md) · [Master Scoreboard](../00-master-archive/00_INDEX_AND_SCOREBOARD.md) · [`DQI` Bible](../00-master-archive/02_DQI_BIBLE.md) · [Complete 370-Experiment Catalog](../EXPERIMENTS_CATALOG.md)

**Total indexed modules:** **97** (53 dated `dqi_v3_research` rounds + 44 top-level workspaces).

## Score Progression: Current Champion vs. Superseded Releases (`Q = 889`, Apache-2.0)

| Version | Date | Status | `Q` | Mean Charged T/shot | Official 3/3 Score | Errors (Official / Native / Historical) | Direct Path |
|---|---|---|---:|---:|---:|---|---|
| `#40` Wave 10 | `2026-12-26` | 🗄️ SUPERSEDED | 889 | `326,782` | `307.65B` | `0 / — / —` | [`dqi_astra_wave10_q889_sub295b/`](dqi_astra_wave10_q889_sub295b/) |
| `#47` Wave 11 (`inv6=19`) | `2026-12-26` | 🗄️ SUPERSEDED | 889 | `326,578.20` | `307.466B` | `0/307.2k` official | [`dqi_astra_wave11_q889_sub303b/`](dqi_astra_wave11_q889_sub303b/) |
| `#55-Clean` | `2026-12-27` | 🗄️ SUPERSEDED | 889 | `325,943.07` | `306.868B` | `0/307.2k` official (`1/512k` native) | [`dqi_astra_council5_build55_q889/RESULTS.md`](dqi_astra_council5_build55_q889/RESULTS.md) |
| `#63` Chart | `2026-12-27` | 🗄️ SUPERSEDED | 889 | `325,759.41` | `306.695B` | `0/307.2k` official (`1/512k` native) | [`dqi_astra63_s3_and_singular_q889/RESULTS.md`](dqi_astra63_s3_and_singular_q889/RESULTS.md) |
| **`#76` Grand-Fusion** | **`2026-12-27`** | **🏆 CURRENT CHAMPION** | **889** | **`325,266.924`** | **`306.231705B`** | **`0/307.2k` official · `0/512k` native · `0/4,352` historical** | [`dqi_astra76_grandfusion_q889/RESULTS.md`](dqi_astra76_grandfusion_q889/RESULTS.md) |
| `dqi_v3_research` `R01–R40` | `2026-12-27 → 2026-12-30` | 🔥 LATEST / ACTIVE | `876–889` | Partial sims down to `259.7k T @ 879Q` | Research frontier (`< 304.3B` / `< 290B`) | R39 closed all 10 `9×9×10` windows; R40 testing `570 T` S3 reuse | [`dqi_v3_research/RESULTS.md`](dqi_v3_research/RESULTS.md) |

## Key Latest Mathematical & Bilinear-Rank Labs

- [`dqi_v3_research/RESULTS.md`](dqi_v3_research/RESULTS.md) & [`COUNCIL.md`](dqi_v3_research/COUNCIL.md) — Charter, verified 9-stage `#76` T-budget, and Round 1–40 research program.
- [`dqi_astra_bilinear_rank/README.md`](dqi_astra_bilinear_rank/README.md) & [`DERIVATIONS.md`](dqi_astra_bilinear_rank/DERIVATIONS.md) (`2026-12-30`) — Exact `GF(2^12)` bilinear rank orbits (`a3_orbits`, `a4_orbits`, `all_pairs`, `cyclic`, `walk`).
- [`dqi_meta_flip_forge/`](dqi_meta_flip_forge/) (`2026-12-30`) — C++ flip-graph kernel forge (`meta_flip_forge.cpp`) and `mul12`/`mul24` verified seed bank.
- [`research_neon4_dqi_beyond_qv2/DOSSIER_DQI_BEYOND_QV2.md`](research_neon4_dqi_beyond_qv2/DOSSIER_DQI_BEYOND_QV2.md) — SAT/C++ proofs for `inv6`, Chien cosets, non-bilinear bounds, and return asymmetry.
- [`dqi_280b_moonshot/`](dqi_280b_moonshot/) (`2026-12-29`) — 6-track clean-sheet exploration toward sub-280B.

---

## Part A — `dqi_v3_research/` Rounds `R01–R40` (53 modules)

### 🔥 Latest Active & Dec 30 Bilinear-Rank / Dimension / Divsteps Rounds (`R36–R40`) (4 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`binary_divsteps_01/`](dqi_v3_research/binary_divsteps_01/) | `2026-12-29 22:43` | ✅ LATEST PROOF / ENGINE (R36–R38) | [`RESULTS.md`](dqi_v3_research/binary_divsteps_01/RESULTS.md) | 118 | DQI · R36 · Inversare cu plata fazei la reapariția normei |
| [`dimension_38/`](dqi_v3_research/dimension_38/) | `2026-12-30 11:46` | ✅ LATEST PROOF / ENGINE (R36–R38) | [`RESULTS.md`](dqi_v3_research/dimension_38/RESULTS.md) | 70 | DQI R38 · Filtrul dimensional |
| [`meta_flip_37/`](dqi_v3_research/meta_flip_37/) | `2026-12-30 08:05` | ✅ LATEST PROOF / ENGINE (R36–R38) | [`DISTANCE.md`](dqi_v3_research/meta_flip_37/DISTANCE.md) | 43 | R37 · Limita locală pentru factori binari diferiți |
| [`tandem_39_40/`](dqi_v3_research/tandem_39_40/) | `2026-12-30 13:29` | 🔥 LATEST / ACTIVE (R39 closed + R40 S1/S2/S3) | — | 65 | — |
### ✅ Free-Width & Clean-Sheet Architectures (`R01–R31` + `clean_sheet_290`) (32 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`clean_sheet_290/`](dqi_v3_research/clean_sheet_290/) | `2026-12-27 18:02` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/clean_sheet_290/RESULTS.md) | 24 | DQI · Consiliul pentru o arhitectură nouă sub 290B |
| [`free_width_arch_01/`](dqi_v3_research/free_width_arch_01/) | `2026-12-28 14:05` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_01/RESULTS.md) | 34 | DQI · Arhitecturi cu lățime variabilă, runda 01 |
| [`free_width_arch_02/`](dqi_v3_research/free_width_arch_02/) | `2026-12-28 15:39` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_02/RESULTS.md) | 34 | DQI · Eliminarea materializării seriei Fᵣ |
| [`free_width_arch_03/`](dqi_v3_research/free_width_arch_03/) | `2026-12-28 16:58` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_03/RESULTS.md) | 35 | DQI · Calculul comun al numitorului, cofactorului și reziduului |
| [`free_width_arch_04/`](dqi_v3_research/free_width_arch_04/) | `2026-12-28 18:46` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_04/RESULTS.md) | 34 | DQI · Eliminarea celor 32 de produse |
| [`free_width_arch_05/`](dqi_v3_research/free_width_arch_05/) | `2026-12-28 20:21` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_05/RESULTS.md) | 29 | DQI · Consiliul 05 · Numitorii succesivi |
| [`free_width_arch_06/`](dqi_v3_research/free_width_arch_06/) | `2026-12-28 21:05` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_06/RESULTS.md) | 24 | DQI · Consiliul 06 · Recuperarea momentelor consumate |
| [`free_width_arch_07/`](dqi_v3_research/free_width_arch_07/) | `2026-12-28 21:50` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_07/RESULTS.md) | 25 | DQI · Consiliul 07 · Fuziunea cu pivotul 7→9 |
| [`free_width_arch_08/`](dqi_v3_research/free_width_arch_08/) | `2026-12-29 03:17` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_08/RESULTS.md) | 28 | DQI · Ce am conectat pe porți și ce costă |
| [`free_width_arch_09/`](dqi_v3_research/free_width_arch_09/) | `2026-12-29 05:38` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_09/RESULTS.md) | 38 | DQI · De la perechi de coeficienți la ponderile pentru scanare |
| [`free_width_arch_10/`](dqi_v3_research/free_width_arch_10/) | `2026-12-29 05:55` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_10/RESULTS.md) | 23 | DQI · De la banda pregătită la fază și înapoi |
| [`free_width_arch_11/`](dqi_v3_research/free_width_arch_11/) | `2026-12-29 06:41` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_11/RESULTS.md) | 29 | DQI · 274.976 T la 881 Q de la banda pregătită la fază și înapoi |
| [`free_width_arch_12/`](dqi_v3_research/free_width_arch_12/) | `2026-12-29 08:09` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_12/RESULTS.md) | 28 | DQI · 259.704 T la 879 Q de la banda de perechi și 163.477 T la 877 Q de la perechea monică |
| [`free_width_arch_13/`](dqi_v3_research/free_width_arch_13/) | `2026-12-29 07:48` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_13/RESULTS.md) | 18 | DQI · Prima coloană directă la un singur loc pătratic |
| [`free_width_arch_14/`](dqi_v3_research/free_width_arch_14/) | `2026-12-29 09:11` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_14/RESULTS.md) | 12 | DQI · Patru cifre din intrarea brută și 31 pregătite |
| [`free_width_arch_15/`](dqi_v3_research/free_width_arch_15/) | `2026-12-29 09:44` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_15/RESULTS.md) | 19 | DQI · Pivoții excepționali trec la 889 Q |
| [`free_width_arch_16/`](dqi_v3_research/free_width_arch_16/) | `2026-12-29 09:16` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_16/RESULTS.md) | 11 | DQI · Sinteză în ordine directă și citirea amplitudinii inverse |
| [`free_width_arch_17/`](dqi_v3_research/free_width_arch_17/) | `2026-12-29 09:30` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_17/RESULTS.md) | 10 | DQI · Raportul par–impar al unei serii inversate |
| [`free_width_arch_18/`](dqi_v3_research/free_width_arch_18/) | `2026-12-29 09:25` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_18/RESULTS.md) | 9 | DQI · 4.181 de istorii ale pivoților și 309.791 T la 889 Q |
| [`free_width_arch_19/`](dqi_v3_research/free_width_arch_19/) | `2026-12-29 09:49` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_19/RESULTS.md) | 9 | DQI · Citire directă cu un singur bit de paritate |
| [`free_width_arch_20/`](dqi_v3_research/free_width_arch_20/) | `2026-12-29 10:07` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_20/RESULTS.md) | 11 | DQI · 14.396 T eliminate la 889 Q de la intrarea mixtă |
| [`free_width_arch_21/`](dqi_v3_research/free_width_arch_21/) | `2026-12-29 10:24` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_21/RESULTS.md) | 9 | DQI · Trei interfețe ale circuitului #76 |
| [`free_width_arch_22/`](dqi_v3_research/free_width_arch_22/) | `2026-12-29 12:55` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_22/RESULTS.md) | 12 | DQI · Pivotul direct din locator și momente |
| [`free_width_arch_23/`](dqi_v3_research/free_width_arch_23/) | `2026-12-29 12:21` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_23/RESULTS.md) | 11 | DQI · De la 70 de momente la perechea F,G fără banda de cifre |
| [`free_width_arch_24/`](dqi_v3_research/free_width_arch_24/) | `2026-12-29 12:56` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_24/RESULTS.md) | 12 | DQI · Citirea directă a numărătorului și 70 de puncte eliminate |
| [`free_width_arch_25/`](dqi_v3_research/free_width_arch_25/) | `2026-12-29 11:58` | ✅ FREE-WIDTH ROUND | [`RESULTS.md`](dqi_v3_research/free_width_arch_25/RESULTS.md) | 19 | DQI · Momentele în ordine inversă și tratarea salturilor de trei grade |
| [`free_width_arch_26/`](dqi_v3_research/free_width_arch_26/) | `2026-12-29 12:30` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_26/RESULTS.md) | 13 | DQI · Eliminarea rotațiilor lungi la 880 Q |
| [`free_width_arch_27/`](dqi_v3_research/free_width_arch_27/) | `2026-12-29 13:05` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_27/RESULTS.md) | 16 | DQI · Ce trebuie să încapă între 280 și 290 B |
| [`free_width_arch_28/`](dqi_v3_research/free_width_arch_28/) | `2026-12-29 14:05` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_28/RESULTS.md) | 33 | DQI · Conversie la 876 Q și eliminarea adaptorului din sinteză |
| [`free_width_arch_29/`](dqi_v3_research/free_width_arch_29/) | `2026-12-29 14:53` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_29/RESULTS.md) | 11 | DQI · Ultimul pivot și costul corecției |
| [`free_width_arch_30/`](dqi_v3_research/free_width_arch_30/) | `2026-12-29 15:43` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_30/RESULTS.md) | 17 | DQI · De la cele 70 de momente la fază și înapoi |
| [`free_width_arch_31/`](dqi_v3_research/free_width_arch_31/) | `2026-12-29 15:43` | ✅ LATEST FREE-WIDTH (R26–R31) | [`RESULTS.md`](dqi_v3_research/free_width_arch_31/RESULTS.md) | 10 | DQI · Transfer la 12 locuri publice |
### ✅ Direct Pair Extraction Councils (`pair_council_02..08`) (7 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`pair_council_02/`](dqi_v3_research/pair_council_02/) | `2026-12-27 19:23` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_02/RESULTS.md) | 30 | DQI · Consiliul 2 pentru extragerea perechilor |
| [`pair_council_03/`](dqi_v3_research/pair_council_03/) | `2026-12-27 20:26` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_03/RESULTS.md) | 27 | Consiliul DQI 3 · E₃₅ și E₃₄ împreună |
| [`pair_council_04/`](dqi_v3_research/pair_council_04/) | `2026-12-27 22:07` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_04/RESULTS.md) | 28 | Consiliul DQI 4 · Factorizarea Fᵣ |
| [`pair_council_05/`](dqi_v3_research/pair_council_05/) | `2026-12-27 22:41` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_05/RESULTS.md) | 41 | DQI · Consiliul 5 · Selectoarele F₃₅…F₅ și transformarea H |
| [`pair_council_06/`](dqi_v3_research/pair_council_06/) | `2026-12-27 23:58` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_06/RESULTS.md) | 47 | DQI · Consiliul 6 · Transformarea reversibilă a arborelui |
| [`pair_council_07/`](dqi_v3_research/pair_council_07/) | `2026-12-28 01:37` | ✅ DIRECT PAIR COUNCIL | [`RESULTS.md`](dqi_v3_research/pair_council_07/RESULTS.md) | 70 | Consiliul DQI 7 · Transformarea directă în turn și H |
| [`pair_council_08/`](dqi_v3_research/pair_council_08/) | `2026-12-28 10:24` | ✅ DIRECT PAIR COUNCIL | [`BRIEF.md`](dqi_v3_research/pair_council_08/BRIEF.md) | 5 | Council 8 · Direct reversible production of G₁ and R₁ for the public DQI circuit |
### ✅ S1 / S2 / S3 / Chien / Phase-Direct Stage Audits & Infra (10 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`architecture_review_07/`](dqi_v3_research/architecture_review_07/) | `2026-12-29 01:20` | ✅ INFRA / AUDIT | — | 1 | — |
| [`audit/`](dqi_v3_research/audit/) | `2026-12-27 16:45` | ✅ INFRA / AUDIT | — | 4 | — |
| [`council/`](dqi_v3_research/council/) | `2026-12-27 16:42` | ✅ INFRA / AUDIT | — | 12 | — |
| [`direct76_night_01/`](dqi_v3_research/direct76_night_01/) | `2026-12-29 03:21` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/direct76_night_01/RESULTS.md) | 8 | DQI · Trei teste pe aritmetica circuitului de referință |
| [`phase_direct_01/`](dqi_v3_research/phase_direct_01/) | `2026-12-29 18:42` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/phase_direct_01/RESULTS.md) | 23 | DQI · Faza direct din D și N |
| [`s3_chien_s2_council_01/`](dqi_v3_research/s3_chien_s2_council_01/) | `2026-12-28 11:27` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/s3_chien_s2_council_01/RESULTS.md) | 26 | DQI · S3, Chien și retururile din #76 |
| [`s3_scalar_01/`](dqi_v3_research/s3_scalar_01/) | `2026-12-29 15:48` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/s3_scalar_01/RESULTS.md) | 17 | DQI · S3 scalar pe interfața originală #76 |
| [`s3_scalar_02/`](dqi_v3_research/s3_scalar_02/) | `2026-12-29 17:13` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/s3_scalar_02/RESULTS.md) | 37 | DQI · S3 scalar II pe interfața #76 |
| [`s3_transport_01/`](dqi_v3_research/s3_transport_01/) | `2026-12-29 17:47` | ✅ VERIFIED STAGE AUDIT / MODEL | [`RESULTS.md`](dqi_v3_research/s3_transport_01/RESULTS.md) | 16 | Calculul simultan al interpolărilor și faza de retur |
| [`tests/`](dqi_v3_research/tests/) | `2026-12-27 16:41` | ✅ INFRA / AUDIT | — | 2 | — |

---

## Part B — Certified Builds, Kernel Forges, Arenas & Historical Waves (44 modules)

| Experiment / Module | Date (EET) | Status | Primary Doc | Code Files | Summary / Focus |
|---|---|---|---|---:|---|
| [`dqi_280b_moonshot/`](dqi_280b_moonshot/) | `2026-12-29 18:17` | ✅ LATEST ALGEBRAIC / RANK LAB | — | 15 | — |
| [`dqi_arena/`](dqi_arena/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | — | 159 | — |
| [`dqi_astra63_s3_and_singular_q889/`](dqi_astra63_s3_and_singular_q889/) | `2026-12-27 12:09` | 🗄️ SUPERSEDED CHAMPION (by `#76`) | [`RESULTS.md`](dqi_astra63_s3_and_singular_q889/RESULTS.md) | 7535 | DQI 63 Chart · 889 qubits |
| [`dqi_astra66_s1_extract_hoist_q889/`](dqi_astra66_s1_extract_hoist_q889/) | `2026-12-27 10:43` | ✅ MERGED INTO `#76` | [`RESULTS.md`](dqi_astra66_s1_extract_hoist_q889/RESULTS.md) | 192 | DQI #66 · S1 at 889 qubits |
| [`dqi_astra67_s2_synth_terminal_q889/`](dqi_astra67_s2_synth_terminal_q889/) | `2026-12-27 10:40` | ✅ MERGED INTO `#76` | [`RESULTS.md`](dqi_astra67_s2_synth_terminal_q889/RESULTS.md) | 203 | DQI #67 at Q = 889 |
| [`dqi_astra68_kernel_forge_aligned_depth2/`](dqi_astra68_kernel_forge_aligned_depth2/) | `2026-12-27 10:49` | ✅ PROOF (`GF(16)=9` ANDs) | [`RESULTS.md`](dqi_astra68_kernel_forge_aligned_depth2/RESULTS.md) | 379 | DQI 68 · Kernel search at Q = 889 |
| [`dqi_astra76_grandfusion_q889/`](dqi_astra76_grandfusion_q889/) | `2026-12-27 14:43` | 🏆 CURRENT CHAMPION (`306.232B`, 3/3 PASS) | [`RESULTS.md`](dqi_astra76_grandfusion_q889/RESULTS.md) | 0 | DQI 76 Grand Fusion · Q = 889 |
| [`dqi_astra_313b_to_sub295b/`](dqi_astra_313b_to_sub295b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_313b_to_sub295b/README.md) | 67 | DQI phase lift at 889 qubits |
| [`dqi_astra_4way_elliptic_sub300b/`](dqi_astra_4way_elliptic_sub300b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_4way_elliptic_sub300b/README.md) | 5 | DQI half-size converter at 889 qubits |
| [`dqi_astra_batshit_chien_gf64/`](dqi_astra_batshit_chien_gf64/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_batshit_chien_gf64/RESULTS.md) | 439 | DQI results |
| [`dqi_astra_bilinear_rank/`](dqi_astra_bilinear_rank/) | `2026-12-30 01:05` | ✅ LATEST ALGEBRAIC / RANK LAB | [`README.md`](dqi_astra_bilinear_rank/README.md) | 21 | DQI multiplication search and verified Kickmix primitives |
| [`dqi_astra_blitz_polarized_sub290b/`](dqi_astra_blitz_polarized_sub290b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_blitz_polarized_sub290b/RESULTS.md) | 13 | DQI verification and limits |
| [`dqi_astra_blitz_radical_q860_sub285b/`](dqi_astra_blitz_radical_q860_sub285b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_blitz_radical_q860_sub285b/README.md) | 40 | DQI width, extraction and root search |
| [`dqi_astra_compiler_rearchitect_sub300b/`](dqi_astra_compiler_rearchitect_sub300b/) | `2026-12-27 01:10` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`COMPILER_ARCHITECTURE_DOSSIER.md`](dqi_astra_compiler_rearchitect_sub300b/COMPILER_ARCHITECTURE_DOSSIER.md) | 254 | DQI compiler architecture at 889 qubits |
| [`dqi_astra_council5_build55_q889/`](dqi_astra_council5_build55_q889/) | `2026-12-27 04:19` | 🗄️ SUPERSEDED CHAMPION (by `#76`) | [`RESULTS.md`](dqi_astra_council5_build55_q889/RESULTS.md) | 0 | DQI Council 5 build 55 Â· Q = 889 |
| [`dqi_astra_cyclic_chien_sub304b/`](dqi_astra_cyclic_chien_sub304b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_cyclic_chien_sub304b/RESULTS.md) | 219 | DQI verification at 889 qubits |
| [`dqi_astra_extract_10k_sub304b/`](dqi_astra_extract_10k_sub304b/) | `2026-12-26 12:23` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`ANATOMY.md`](dqi_astra_extract_10k_sub304b/ANATOMY.md) | 5 | Where the extra return gates come from |
| [`dqi_astra_google_tools_hybrid/`](dqi_astra_google_tools_hybrid/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_google_tools_hybrid/README.md) | 148 | DQI local verification |
| [`dqi_astra_grandfusion_synthreturn/`](dqi_astra_grandfusion_synthreturn/) | `2026-12-26 11:51` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_grandfusion_synthreturn/RESULTS.md) | 18 | 889-qubit DQI verification |
| [`dqi_astra_m28_polarized_sub295b/`](dqi_astra_m28_polarized_sub295b/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_m28_polarized_sub295b/RESULTS.md) | 373 | DQI verification results |
| [`dqi_astra_nonbilinear_mul12_conv/`](dqi_astra_nonbilinear_mul12_conv/) | `2026-12-26 12:25` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_nonbilinear_mul12_conv/README.md) | 85 | DQI benchmark II at 889 qubits |
| [`dqi_astra_pareto_q900_sub865/`](dqi_astra_pareto_q900_sub865/) | `2026-12-26 13:12` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_pareto_q900_sub865/README.md) | 26 | DQI verified release |
| [`dqi_astra_q889_grand_fusion/`](dqi_astra_q889_grand_fusion/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_q889_grand_fusion/README.md) | 84 | Local DQI verification for RS(4095, 4025) |
| [`dqi_astra_q900_17k_gap/`](dqi_astra_q900_17k_gap/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_q900_17k_gap/README.md) | 93 | DQI on 889 and 900 qubits |
| [`dqi_astra_slay_return_asym_sub298b/`](dqi_astra_slay_return_asym_sub298b/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_astra_slay_return_asym_sub298b/README.md) | 168 | DQI return-pass results |
| [`dqi_astra_wave10_kernelforge/`](dqi_astra_wave10_kernelforge/) | `2026-12-26 20:01` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](dqi_astra_wave10_kernelforge/RESULTS.md) | 1105 | DQI Wave 10 kernel results |
| [`dqi_astra_wave10_q889_sub295b/`](dqi_astra_wave10_q889_sub295b/) | `2026-12-26 13:17` | 🗄️ SUPERSEDED CHAMPION (by `#76`) | [`RESULTS.md`](dqi_astra_wave10_q889_sub295b/RESULTS.md) | 438 | DQI Wave 10 at 889 qubits |
| [`dqi_astra_wave11_q889_sub303b/`](dqi_astra_wave11_q889_sub303b/) | `2026-12-26 19:59` | 🗄️ SUPERSEDED CHAMPION (by `#76`) | [`RESULTS.md`](dqi_astra_wave11_q889_sub303b/RESULTS.md) | 0 | DQI Wave 11 at 889 qubits |
| [`dqi_chem_neon_xhigh_paradigm/`](dqi_chem_neon_xhigh_paradigm/) | `2026-12-26 11:38` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`DOSSIER_DQI_CHEM_PARADIGM.md`](dqi_chem_neon_xhigh_paradigm/DOSSIER_DQI_CHEM_PARADIGM.md) | 13 | Paradigm Breakthrough Dossier: Google Quantum VQCC Task 2 (DQI) & Task 3 (dfthcsos Chemistry) |
| [`dqi_meta_flip_forge/`](dqi_meta_flip_forge/) | `2026-12-30 01:22` | ✅ LATEST ALGEBRAIC / RANK LAB | — | 7 | — |
| [`dqi_neon62_chien_order_and_inv6_q889/`](dqi_neon62_chien_order_and_inv6_q889/) | `2026-12-27 10:41` | ✅ MERGED INTO `#76` | [`RESULTS.md`](dqi_neon62_chien_order_and_inv6_q889/RESULTS.md) | 204 | `[Neon DQI Chien-Order & Non-Norm inv6<=15 #62]` — Complete Audit, Proofs & Receipts (`Q = 889`) |
| [`dqi_neon_clean_q890/`](dqi_neon_clean_q890/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_neon_clean_q890/README.md) | 72 | Neon Clean `Q = 889` DQI Circuit Generator (VQCC Benchmark II) |
| [`dqi_neon_conversion_bugfix_sub300b/`](dqi_neon_conversion_bugfix_sub300b/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | — | 81 | — |
| [`dqi_neon_elliptic_sub300b/`](dqi_neon_elliptic_sub300b/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_neon_elliptic_sub300b/README.md) | 91 | DQI on 889 and 900 qubits |
| [`dqi_neon_infotheory_adaptive/`](dqi_neon_infotheory_adaptive/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`THEORY_AND_AUDIT.md`](dqi_neon_infotheory_adaptive/THEORY_AND_AUDIT.md) | 73 | Mathematical & Information-Theoretic Audit of VQCC Benchmark II (DQI `[4095, 4025, 71]`) |
| [`dqi_neon_xhigh_reinvent_sub300b/`](dqi_neon_xhigh_reinvent_sub300b/) | `2026-12-27 00:19` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`BREAKTHROUGH_DOSSIER.md`](dqi_neon_xhigh_reinvent_sub300b/BREAKTHROUGH_DOSSIER.md) | 20 | DQI `[4095, 4025, 71]` at `Q = 889` — Pure-Mathematics & Quantum-Arithmetic Reinvention Dossier |
| [`dqi_neon_xhigh_sub275b_alggeom/`](dqi_neon_xhigh_sub275b_alggeom/) | `2026-12-26 15:21` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`DOSSIER_DQI_SUB275B.md`](dqi_neon_xhigh_sub275b_alggeom/DOSSIER_DQI_SUB275B.md) | 28 | DQI `[4095, 4025, 71]` Sub-285B / Sub-275B Algebraic Geometry, Non-Bilinear Complexity & Coding-Theory Dossier |
| [`dqi_opus55_alg_sub300b/`](dqi_opus55_alg_sub300b/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_opus55_alg_sub300b/README.md) | 36 | DQI [4095, 4025, 71] — Opus 5.5 algorithmic strike (target: below 304.51B) |
| [`dqi_opus55_conversion_v2/`](dqi_opus55_conversion_v2/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_opus55_conversion_v2/README.md) | 31 | DQI [4095, 4025] — conversion_v2 (Opus 5.5): failure root cause, module integration, verified −251 T variant |
| [`dqi_v3_research/`](dqi_v3_research/) | `2026-12-30 13:22` | 🔥 ACTIVE RESEARCH HUB (R01–R40) | [`RESULTS.md`](dqi_v3_research/RESULTS.md) | 1337 | DQI v3 · Consiliul de cercetare, runda 1 |
| [`dqi_wave6_opus55_width_alg/`](dqi_wave6_opus55_width_alg/) | `2026-12-26 12:25` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`README.md`](dqi_wave6_opus55_width_alg/README.md) | 10 | DQI wave 6: width and stage-algorithm study (Opus 5.5) |
| [`gf2_rank_forge_neon/`](gf2_rank_forge_neon/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | [`RESULTS.md`](gf2_rank_forge_neon/RESULTS.md) | 83 | `gf2-rank-forge` — Algebraic Complexity, Non-Bilinear MC, Frobenius-Pair Tensors & Sub-45k Chien Forge for VQCC DQI |
| [`moonshot_dqi/`](moonshot_dqi/) | `2026-12-26 12:24` | 🗄️ HISTORICAL WAVE / ARENA (Dec 25–27) | — | 10 | — |
| [`research_neon4_dqi_beyond_qv2/`](research_neon4_dqi_beyond_qv2/) | `2026-12-26 17:28` | ✅ LATEST ALGEBRAIC / RANK LAB | [`DOSSIER_DQI_BEYOND_QV2.md`](research_neon4_dqi_beyond_qv2/DOSSIER_DQI_BEYOND_QV2.md) | 14 | DQI `[4095, 4025, 71]` Beyond-QV2 Research Dossier: Alternative Decoders, Return-Asymmetry Surgery, Non-Norm `inv6 <= 15 |
