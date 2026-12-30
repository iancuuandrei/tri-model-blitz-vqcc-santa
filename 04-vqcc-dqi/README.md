# VQCC Benchmark II — `DQI` (`[4095, 4025, 71]` Reed–Solomon over $\mathrm{GF}(2^{12})$)

[← Back to Root README](../README.md) · [Master Scoreboard](../00-master-archive/00_INDEX_AND_SCOREBOARD.md) · [`DQI` Bible](../00-master-archive/02_DQI_BIBLE.md) · [Complete 369-Experiment Catalog](../EXPERIMENTS_CATALOG.md)

**Total indexed modules in this track:** **97** (53 `dqi_v3_research` rounds + 44 top-level workspaces).

## Certified Score Progression (`Q = 889`, 100% Clean-Room Apache-2.0)

| Version | `Q` | Mean Charged T/shot | Official 3/3 Score | Errors (Official / Native / Historical) | Direct Path |
|---|---:|---:|---:|---|---|
| `#40` Wave 10 | 889 | `326,782` | `307.65B` | `0 / — / —` | [`dqi_astra_wave10_q889_sub295b/`](dqi_astra_wave10_q889_sub295b/) |
| `#47` Wave 11 (`inv6=19`) | 889 | `326,578.20` | `307.466B` | `0/307.2k` official | [`dqi_astra_wave11_q889_sub303b/`](dqi_astra_wave11_q889_sub303b/) |
| `#55-Clean` | 889 | `325,943.07` | `306.868B` | `0/307.2k` official (`1/512k` native) | [`dqi_astra_council5_build55_q889/RESULTS.md`](dqi_astra_council5_build55_q889/RESULTS.md) |
| `#63` Chart | 889 | `325,759.41` | `306.695B` | `0/307.2k` official (`1/512k` native) | [`dqi_astra63_s3_and_singular_q889/RESULTS.md`](dqi_astra63_s3_and_singular_q889/RESULTS.md) |
| **`#76` Grand-Fusion (CHAMPION)** | **889** | **`325,266.924`** | **`306.231705B`** | **`0/307.2k` official · `0/512k` native · `0/4,352` historical** | [`dqi_astra76_grandfusion_q889/RESULTS.md`](dqi_astra76_grandfusion_q889/RESULTS.md) |

## Key Bilinear-Rank & Moonshot Labs

- [`dqi_v3_research/RESULTS.md`](dqi_v3_research/RESULTS.md) & [`dqi_v3_research/COUNCIL.md`](dqi_v3_research/COUNCIL.md) — Complete Round 1–40 research charter, verified 9-stage T-budget (`S1: 115,039`, `S3: 88,927`, `S2: 63,820`, `Chien: 43,965`, `Terminal: 13,516`), and mathematical proofs.
- [`dqi_astra_bilinear_rank/README.md`](dqi_astra_bilinear_rank/README.md) & [`DERIVATIONS.md`](dqi_astra_bilinear_rank/DERIVATIONS.md) — Exact `GF(2^12)` bilinear rank orbits (`a3_orbits`, `a4_orbits`, `all_pairs`, `cyclic`, `walk`) with C++ verifiers & evidence.
- [`dqi_meta_flip_forge/`](dqi_meta_flip_forge/) — C++ flip-graph kernel forge (`meta_flip_forge.cpp`) and verified `mul12`/`mul24` seed library.
- [`dqi_280b_moonshot/`](dqi_280b_moonshot/) — 6-track clean-sheet exploration toward sub-280B (`track1..track6`).

---

## Part A — `dqi_v3_research/` Rounds `R01–R40` (53 modules)

### Free-Width & Clean-Sheet Architectures (`R01–R31` + `clean_sheet_290`) (32 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`clean_sheet_290/`](dqi_v3_research/clean_sheet_290/) | [`RESULTS.md`](dqi_v3_research/clean_sheet_290/RESULTS.md) | 22 | DQI · Consiliul pentru o arhitectură nouă sub 290B |
| [`free_width_arch_01/`](dqi_v3_research/free_width_arch_01/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_01/RESULTS.md) | 33 | DQI · Arhitecturi cu lățime variabilă, runda 01 |
| [`free_width_arch_02/`](dqi_v3_research/free_width_arch_02/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_02/RESULTS.md) | 33 | DQI · Eliminarea materializării seriei Fᵣ |
| [`free_width_arch_03/`](dqi_v3_research/free_width_arch_03/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_03/RESULTS.md) | 34 | DQI · Calculul comun al numitorului, cofactorului și reziduului |
| [`free_width_arch_04/`](dqi_v3_research/free_width_arch_04/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_04/RESULTS.md) | 33 | DQI · Eliminarea celor 32 de produse |
| [`free_width_arch_05/`](dqi_v3_research/free_width_arch_05/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_05/RESULTS.md) | 28 | DQI · Consiliul 05 · Numitorii succesivi |
| [`free_width_arch_06/`](dqi_v3_research/free_width_arch_06/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_06/RESULTS.md) | 23 | DQI · Consiliul 06 · Recuperarea momentelor consumate |
| [`free_width_arch_07/`](dqi_v3_research/free_width_arch_07/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_07/RESULTS.md) | 24 | DQI · Consiliul 07 · Fuziunea cu pivotul 7→9 |
| [`free_width_arch_08/`](dqi_v3_research/free_width_arch_08/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_08/RESULTS.md) | 26 | DQI · Ce am conectat pe porți și ce costă |
| [`free_width_arch_09/`](dqi_v3_research/free_width_arch_09/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_09/RESULTS.md) | 36 | DQI · De la perechi de coeficienți la ponderile pentru scanare |
| [`free_width_arch_10/`](dqi_v3_research/free_width_arch_10/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_10/RESULTS.md) | 21 | DQI · De la banda pregătită la fază și înapoi |
| [`free_width_arch_11/`](dqi_v3_research/free_width_arch_11/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_11/RESULTS.md) | 27 | DQI · 274.976 T la 881 Q de la banda pregătită la fază și înapoi |
| [`free_width_arch_12/`](dqi_v3_research/free_width_arch_12/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_12/RESULTS.md) | 26 | DQI · 259.704 T la 879 Q de la banda de perechi și 163.477 T la 877 Q de la perechea monică |
| [`free_width_arch_13/`](dqi_v3_research/free_width_arch_13/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_13/RESULTS.md) | 16 | DQI · Prima coloană directă la un singur loc pătratic |
| [`free_width_arch_14/`](dqi_v3_research/free_width_arch_14/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_14/RESULTS.md) | 10 | DQI · Patru cifre din intrarea brută și 31 pregătite |
| [`free_width_arch_15/`](dqi_v3_research/free_width_arch_15/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_15/RESULTS.md) | 17 | DQI · Pivoții excepționali trec la 889 Q |
| [`free_width_arch_16/`](dqi_v3_research/free_width_arch_16/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_16/RESULTS.md) | 9 | DQI · Sinteză în ordine directă și citirea amplitudinii inverse |
| [`free_width_arch_17/`](dqi_v3_research/free_width_arch_17/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_17/RESULTS.md) | 8 | DQI · Raportul par–impar al unei serii inversate |
| [`free_width_arch_18/`](dqi_v3_research/free_width_arch_18/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_18/RESULTS.md) | 7 | DQI · 4.181 de istorii ale pivoților și 309.791 T la 889 Q |
| [`free_width_arch_19/`](dqi_v3_research/free_width_arch_19/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_19/RESULTS.md) | 7 | DQI · Citire directă cu un singur bit de paritate |
| [`free_width_arch_20/`](dqi_v3_research/free_width_arch_20/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_20/RESULTS.md) | 9 | DQI · 14.396 T eliminate la 889 Q de la intrarea mixtă |
| [`free_width_arch_21/`](dqi_v3_research/free_width_arch_21/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_21/RESULTS.md) | 7 | DQI · Trei interfețe ale circuitului #76 |
| [`free_width_arch_22/`](dqi_v3_research/free_width_arch_22/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_22/RESULTS.md) | 10 | DQI · Pivotul direct din locator și momente |
| [`free_width_arch_23/`](dqi_v3_research/free_width_arch_23/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_23/RESULTS.md) | 9 | DQI · De la 70 de momente la perechea F,G fără banda de cifre |
| [`free_width_arch_24/`](dqi_v3_research/free_width_arch_24/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_24/RESULTS.md) | 10 | DQI · Citirea directă a numărătorului și 70 de puncte eliminate |
| [`free_width_arch_25/`](dqi_v3_research/free_width_arch_25/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_25/RESULTS.md) | 17 | DQI · Momentele în ordine inversă și tratarea salturilor de trei grade |
| [`free_width_arch_26/`](dqi_v3_research/free_width_arch_26/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_26/RESULTS.md) | 11 | DQI · Eliminarea rotațiilor lungi la 880 Q |
| [`free_width_arch_27/`](dqi_v3_research/free_width_arch_27/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_27/RESULTS.md) | 14 | DQI · Ce trebuie să încapă între 280 și 290 B |
| [`free_width_arch_28/`](dqi_v3_research/free_width_arch_28/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_28/RESULTS.md) | 31 | DQI · Conversie la 876 Q și eliminarea adaptorului din sinteză |
| [`free_width_arch_29/`](dqi_v3_research/free_width_arch_29/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_29/RESULTS.md) | 9 | DQI · Ultimul pivot și costul corecției |
| [`free_width_arch_30/`](dqi_v3_research/free_width_arch_30/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_30/RESULTS.md) | 15 | DQI · De la cele 70 de momente la fază și înapoi |
| [`free_width_arch_31/`](dqi_v3_research/free_width_arch_31/) | [`RESULTS.md`](dqi_v3_research/free_width_arch_31/RESULTS.md) | 8 | DQI · Transfer la 12 locuri publice |
### Direct Pair Extraction Councils (`pair_council_02..08`) (7 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`pair_council_02/`](dqi_v3_research/pair_council_02/) | [`RESULTS.md`](dqi_v3_research/pair_council_02/RESULTS.md) | 29 | DQI · Consiliul 2 pentru extragerea perechilor |
| [`pair_council_03/`](dqi_v3_research/pair_council_03/) | [`RESULTS.md`](dqi_v3_research/pair_council_03/RESULTS.md) | 26 | Consiliul DQI 3 · E₃₅ și E₃₄ împreună |
| [`pair_council_04/`](dqi_v3_research/pair_council_04/) | [`RESULTS.md`](dqi_v3_research/pair_council_04/RESULTS.md) | 27 | Consiliul DQI 4 · Factorizarea Fᵣ |
| [`pair_council_05/`](dqi_v3_research/pair_council_05/) | [`RESULTS.md`](dqi_v3_research/pair_council_05/RESULTS.md) | 40 | DQI · Consiliul 5 · Selectoarele F₃₅…F₅ și transformarea H |
| [`pair_council_06/`](dqi_v3_research/pair_council_06/) | [`RESULTS.md`](dqi_v3_research/pair_council_06/RESULTS.md) | 46 | DQI · Consiliul 6 · Transformarea reversibilă a arborelui |
| [`pair_council_07/`](dqi_v3_research/pair_council_07/) | [`RESULTS.md`](dqi_v3_research/pair_council_07/RESULTS.md) | 69 | Consiliul DQI 7 · Transformarea directă în turn și H |
| [`pair_council_08/`](dqi_v3_research/pair_council_08/) | [`BRIEF.md`](dqi_v3_research/pair_council_08/BRIEF.md) | 5 | Council 8 · Direct reversible production of G₁ and R₁ for the public DQI circuit |
### Bilinear Rank, Dimension Filter & Tandem S1/S2/S3 (`R36–R40`) (4 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`binary_divsteps_01/`](dqi_v3_research/binary_divsteps_01/) | [`RESULTS.md`](dqi_v3_research/binary_divsteps_01/RESULTS.md) | 107 | DQI · R36 · Inversare cu plata fazei la reapariția normei |
| [`dimension_38/`](dqi_v3_research/dimension_38/) | [`RESULTS.md`](dqi_v3_research/dimension_38/RESULTS.md) | 63 | DQI R38 · Filtrul dimensional |
| [`meta_flip_37/`](dqi_v3_research/meta_flip_37/) | [`DISTANCE.md`](dqi_v3_research/meta_flip_37/DISTANCE.md) | 39 | R37 · Limita locală pentru factori binari diferiți |
| [`tandem_39_40/`](dqi_v3_research/tandem_39_40/) | — | 53 | — |
### S1 / S2 / S3 / Chien / Phase-Direct Focused Audits (10 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`architecture_review_07/`](dqi_v3_research/architecture_review_07/) | — | 1 | — |
| [`audit/`](dqi_v3_research/audit/) | — | 4 | — |
| [`council/`](dqi_v3_research/council/) | — | 12 | — |
| [`direct76_night_01/`](dqi_v3_research/direct76_night_01/) | [`RESULTS.md`](dqi_v3_research/direct76_night_01/RESULTS.md) | 6 | DQI · Trei teste pe aritmetica circuitului de referință |
| [`phase_direct_01/`](dqi_v3_research/phase_direct_01/) | [`RESULTS.md`](dqi_v3_research/phase_direct_01/RESULTS.md) | 21 | DQI · Faza direct din D și N |
| [`s3_chien_s2_council_01/`](dqi_v3_research/s3_chien_s2_council_01/) | [`RESULTS.md`](dqi_v3_research/s3_chien_s2_council_01/RESULTS.md) | 25 | DQI · S3, Chien și retururile din #76 |
| [`s3_scalar_01/`](dqi_v3_research/s3_scalar_01/) | [`RESULTS.md`](dqi_v3_research/s3_scalar_01/RESULTS.md) | 15 | DQI · S3 scalar pe interfața originală #76 |
| [`s3_scalar_02/`](dqi_v3_research/s3_scalar_02/) | [`RESULTS.md`](dqi_v3_research/s3_scalar_02/RESULTS.md) | 35 | DQI · S3 scalar II pe interfața #76 |
| [`s3_transport_01/`](dqi_v3_research/s3_transport_01/) | [`RESULTS.md`](dqi_v3_research/s3_transport_01/RESULTS.md) | 14 | Calculul simultan al interpolărilor și faza de retur |
| [`tests/`](dqi_v3_research/tests/) | — | 1 | — |

---

## Part B — Certified Builds, Kernel Forges, Arenas & Historical Waves (44 modules)

| Experiment / Module | Primary Doc | Code Files | Summary / Focus |
|---|---|---:|---|
| [`dqi_280b_moonshot/`](dqi_280b_moonshot/) | — | 15 | — |
| [`dqi_arena/`](dqi_arena/) | — | 147 | — |
| [`dqi_astra63_s3_and_singular_q889/`](dqi_astra63_s3_and_singular_q889/) | [`RESULTS.md`](dqi_astra63_s3_and_singular_q889/RESULTS.md) | 1613 | DQI 63 Chart · 889 qubits |
| [`dqi_astra66_s1_extract_hoist_q889/`](dqi_astra66_s1_extract_hoist_q889/) | [`RESULTS.md`](dqi_astra66_s1_extract_hoist_q889/RESULTS.md) | 184 | DQI #66 · S1 at 889 qubits |
| [`dqi_astra67_s2_synth_terminal_q889/`](dqi_astra67_s2_synth_terminal_q889/) | [`RESULTS.md`](dqi_astra67_s2_synth_terminal_q889/RESULTS.md) | 193 | DQI #67 at Q = 889 |
| [`dqi_astra68_kernel_forge_aligned_depth2/`](dqi_astra68_kernel_forge_aligned_depth2/) | [`RESULTS.md`](dqi_astra68_kernel_forge_aligned_depth2/RESULTS.md) | 362 | DQI 68 · Kernel search at Q = 889 |
| [`dqi_astra76_grandfusion_q889/`](dqi_astra76_grandfusion_q889/) | [`RESULTS.md`](dqi_astra76_grandfusion_q889/RESULTS.md) | 0 | DQI 76 Grand Fusion · Q = 889 |
| [`dqi_astra_313b_to_sub295b/`](dqi_astra_313b_to_sub295b/) | [`README.md`](dqi_astra_313b_to_sub295b/README.md) | 63 | DQI phase lift at 889 qubits |
| [`dqi_astra_4way_elliptic_sub300b/`](dqi_astra_4way_elliptic_sub300b/) | [`README.md`](dqi_astra_4way_elliptic_sub300b/README.md) | 3 | DQI half-size converter at 889 qubits |
| [`dqi_astra_batshit_chien_gf64/`](dqi_astra_batshit_chien_gf64/) | [`RESULTS.md`](dqi_astra_batshit_chien_gf64/RESULTS.md) | 411 | DQI results |
| [`dqi_astra_bilinear_rank/`](dqi_astra_bilinear_rank/) | [`README.md`](dqi_astra_bilinear_rank/README.md) | 19 | DQI multiplication search and verified Kickmix primitives |
| [`dqi_astra_blitz_polarized_sub290b/`](dqi_astra_blitz_polarized_sub290b/) | [`RESULTS.md`](dqi_astra_blitz_polarized_sub290b/RESULTS.md) | 12 | DQI verification and limits |
| [`dqi_astra_blitz_radical_q860_sub285b/`](dqi_astra_blitz_radical_q860_sub285b/) | [`README.md`](dqi_astra_blitz_radical_q860_sub285b/README.md) | 38 | DQI width, extraction and root search |
| [`dqi_astra_compiler_rearchitect_sub300b/`](dqi_astra_compiler_rearchitect_sub300b/) | [`COMPILER_ARCHITECTURE_DOSSIER.md`](dqi_astra_compiler_rearchitect_sub300b/COMPILER_ARCHITECTURE_DOSSIER.md) | 241 | DQI compiler architecture at 889 qubits |
| [`dqi_astra_council5_build55_q889/`](dqi_astra_council5_build55_q889/) | [`RESULTS.md`](dqi_astra_council5_build55_q889/RESULTS.md) | 0 | DQI Council 5 build 55 Â· Q = 889 |
| [`dqi_astra_cyclic_chien_sub304b/`](dqi_astra_cyclic_chien_sub304b/) | [`RESULTS.md`](dqi_astra_cyclic_chien_sub304b/RESULTS.md) | 205 | DQI verification at 889 qubits |
| [`dqi_astra_extract_10k_sub304b/`](dqi_astra_extract_10k_sub304b/) | [`ANATOMY.md`](dqi_astra_extract_10k_sub304b/ANATOMY.md) | 4 | Where the extra return gates come from |
| [`dqi_astra_google_tools_hybrid/`](dqi_astra_google_tools_hybrid/) | [`README.md`](dqi_astra_google_tools_hybrid/README.md) | 143 | DQI local verification |
| [`dqi_astra_grandfusion_synthreturn/`](dqi_astra_grandfusion_synthreturn/) | [`RESULTS.md`](dqi_astra_grandfusion_synthreturn/RESULTS.md) | 14 | 889-qubit DQI verification |
| [`dqi_astra_m28_polarized_sub295b/`](dqi_astra_m28_polarized_sub295b/) | [`RESULTS.md`](dqi_astra_m28_polarized_sub295b/RESULTS.md) | 358 | DQI verification results |
| [`dqi_astra_nonbilinear_mul12_conv/`](dqi_astra_nonbilinear_mul12_conv/) | [`README.md`](dqi_astra_nonbilinear_mul12_conv/README.md) | 75 | DQI benchmark II at 889 qubits |
| [`dqi_astra_pareto_q900_sub865/`](dqi_astra_pareto_q900_sub865/) | [`README.md`](dqi_astra_pareto_q900_sub865/README.md) | 25 | DQI verified release |
| [`dqi_astra_q889_grand_fusion/`](dqi_astra_q889_grand_fusion/) | [`README.md`](dqi_astra_q889_grand_fusion/README.md) | 72 | Local DQI verification for RS(4095, 4025) |
| [`dqi_astra_q900_17k_gap/`](dqi_astra_q900_17k_gap/) | [`README.md`](dqi_astra_q900_17k_gap/README.md) | 85 | DQI on 889 and 900 qubits |
| [`dqi_astra_slay_return_asym_sub298b/`](dqi_astra_slay_return_asym_sub298b/) | [`README.md`](dqi_astra_slay_return_asym_sub298b/README.md) | 166 | DQI return-pass results |
| [`dqi_astra_wave10_kernelforge/`](dqi_astra_wave10_kernelforge/) | [`RESULTS.md`](dqi_astra_wave10_kernelforge/RESULTS.md) | 1027 | DQI Wave 10 kernel results |
| [`dqi_astra_wave10_q889_sub295b/`](dqi_astra_wave10_q889_sub295b/) | [`RESULTS.md`](dqi_astra_wave10_q889_sub295b/RESULTS.md) | 414 | DQI Wave 10 at 889 qubits |
| [`dqi_astra_wave11_q889_sub303b/`](dqi_astra_wave11_q889_sub303b/) | [`RESULTS.md`](dqi_astra_wave11_q889_sub303b/RESULTS.md) | 0 | DQI Wave 11 at 889 qubits |
| [`dqi_chem_neon_xhigh_paradigm/`](dqi_chem_neon_xhigh_paradigm/) | [`DOSSIER_DQI_CHEM_PARADIGM.md`](dqi_chem_neon_xhigh_paradigm/DOSSIER_DQI_CHEM_PARADIGM.md) | 13 | Paradigm Breakthrough Dossier: Google Quantum VQCC Task 2 (DQI) & Task 3 (dfthcsos Chemistry) |
| [`dqi_meta_flip_forge/`](dqi_meta_flip_forge/) | — | 5 | — |
| [`dqi_neon62_chien_order_and_inv6_q889/`](dqi_neon62_chien_order_and_inv6_q889/) | [`RESULTS.md`](dqi_neon62_chien_order_and_inv6_q889/RESULTS.md) | 196 | `[Neon DQI Chien-Order & Non-Norm inv6<=15 #62]` — Complete Audit, Proofs & Receipts (`Q = 889`) |
| [`dqi_neon_clean_q890/`](dqi_neon_clean_q890/) | [`README.md`](dqi_neon_clean_q890/README.md) | 71 | Neon Clean `Q = 889` DQI Circuit Generator (VQCC Benchmark II) |
| [`dqi_neon_conversion_bugfix_sub300b/`](dqi_neon_conversion_bugfix_sub300b/) | — | 79 | — |
| [`dqi_neon_elliptic_sub300b/`](dqi_neon_elliptic_sub300b/) | [`README.md`](dqi_neon_elliptic_sub300b/README.md) | 83 | DQI on 889 and 900 qubits |
| [`dqi_neon_infotheory_adaptive/`](dqi_neon_infotheory_adaptive/) | [`THEORY_AND_AUDIT.md`](dqi_neon_infotheory_adaptive/THEORY_AND_AUDIT.md) | 66 | Mathematical & Information-Theoretic Audit of VQCC Benchmark II (DQI `[4095, 4025, 71]`) |
| [`dqi_neon_xhigh_reinvent_sub300b/`](dqi_neon_xhigh_reinvent_sub300b/) | [`BREAKTHROUGH_DOSSIER.md`](dqi_neon_xhigh_reinvent_sub300b/BREAKTHROUGH_DOSSIER.md) | 20 | DQI `[4095, 4025, 71]` at `Q = 889` — Pure-Mathematics & Quantum-Arithmetic Reinvention Dossier |
| [`dqi_neon_xhigh_sub275b_alggeom/`](dqi_neon_xhigh_sub275b_alggeom/) | [`DOSSIER_DQI_SUB275B.md`](dqi_neon_xhigh_sub275b_alggeom/DOSSIER_DQI_SUB275B.md) | 28 | DQI `[4095, 4025, 71]` Sub-285B / Sub-275B Algebraic Geometry, Non-Bilinear Complexity & Coding-Theory Dossier |
| [`dqi_opus55_alg_sub300b/`](dqi_opus55_alg_sub300b/) | [`README.md`](dqi_opus55_alg_sub300b/README.md) | 35 | DQI [4095, 4025, 71] — Opus 5.5 algorithmic strike (target: below 304.51B) |
| [`dqi_opus55_conversion_v2/`](dqi_opus55_conversion_v2/) | [`README.md`](dqi_opus55_conversion_v2/README.md) | 28 | DQI [4095, 4025] — conversion_v2 (Opus 5.5): failure root cause, module integration, verified −251 T variant |
| [`dqi_v3_research/`](dqi_v3_research/) | [`RESULTS.md`](dqi_v3_research/RESULTS.md) | 1228 | DQI v3 · Consiliul de cercetare, runda 1 |
| [`dqi_wave6_opus55_width_alg/`](dqi_wave6_opus55_width_alg/) | [`README.md`](dqi_wave6_opus55_width_alg/README.md) | 10 | DQI wave 6: width and stage-algorithm study (Opus 5.5) |
| [`gf2_rank_forge_neon/`](gf2_rank_forge_neon/) | [`RESULTS.md`](gf2_rank_forge_neon/RESULTS.md) | 83 | `gf2-rank-forge` — Algebraic Complexity, Non-Bilinear MC, Frobenius-Pair Tensors & Sub-45k Chien Forge for VQCC DQI |
| [`moonshot_dqi/`](moonshot_dqi/) | — | 10 | — |
| [`research_neon4_dqi_beyond_qv2/`](research_neon4_dqi_beyond_qv2/) | [`DOSSIER_DQI_BEYOND_QV2.md`](research_neon4_dqi_beyond_qv2/DOSSIER_DQI_BEYOND_QV2.md) | 14 | DQI `[4095, 4025, 71]` Beyond-QV2 Research Dossier: Alternative Decoders, Return-Asymmetry Surgery, Non-Norm `inv6 <= 15`, Non-Bil |
