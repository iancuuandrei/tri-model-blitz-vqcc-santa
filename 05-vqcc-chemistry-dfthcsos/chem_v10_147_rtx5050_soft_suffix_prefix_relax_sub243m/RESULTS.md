# FeMoCo76o113e · V10 #147

**Windows PASS · 255,472,672.92** on 11/127/35. Lower is better. The result improves on #144 (255,563,837.89) by **91,164.96**. It remains 7,472,672.92 above 248M and 11,742,672.92 above the supplied 243.73M target.

Raw FCIDUMP gave **e1 19.893271216493 mHa**, **e2 19.904613839631 mHa**, **λ_eff 46.923803497367** and E_gap 3.914912000000 Ha. Both errors must be at most 20 mHa. The walks use 405 qubits and 6,245 fixed Toffolis. All 15 angle loaders fit in 128 qubits.

**The winning table kept every H1 word and tree edge unchanged.** It uses m20 followers at B4, B5, B7 and B8 and L12 rank-16 followers at B10, B12 and B14. Refitting W and H2_I lowered λ_eff from 46.940550616778. The expected loader cost stayed at 3,599. The zero-stall compiler delayed two low functions at B0, retained two quadratic controls and finished with four terminal bridges and two conditional CCZ operations.

[Submission](best.zip) · [Raw replay](bank/receipts/floor100_3_610155.raw.json) · [Loader manifest](bank/compiled/floor100_3_610155/compile_manifest.json) · [Fault tests](bank/receipts/floor100_3_610155.native.json) · [Official result](official.json) · [All trials](trials.csv) · [Full ledger](results.json) · [Hashes](SHA256SUMS.txt)

ZIP SHA-256 `6eabd53db6be9b6dac2ee2f3d571fb35d0a4eb0d128626a914afa2be2be686c7`  
Table SHA-256 `79b74d8a0e0d17712be339614d8e8acc964014cf74748fb19619eae67b76615c`  
Official family SHA-256 `065573970076438e6738e4d9755f2a4ce12f227c11b573820a60b141074f571b`  
FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`

## Circuit verification

The [standalone ZIP check](bank/receipts/archive147.json) extracted exactly 19 files into a fresh directory. The original Windows verifier reproduced the score, resource counts, chemistry metrics and family hash without any compiler side files.

The winner has 3,598 unconditional CCX gates and 2 conditional CCZ gates per pass. The expected cost is 3,599.0 CCX equivalents. The four native batches measured 3,598.997077605, and the official empty-salt run measured **3,599.000350050916**. The official score uses this last value. At unchanged λ_eff and fixed costs, 248M allows at most 3,402 whole CCX per pass and 243.73M allows 3,290.

Native Kickmix checked both directions on all 1,473 addresses with 64 shots per address per direction, in four groups of 16. The full family recovered every word. There were zero word, phase, scratch and selection errors, zero Z_POW, zero cache stalls and zero follower evictions. All 166 symbolic mutations and 30 native terminal faults were rejected. The unmodified Windows verifier checked 94,272 shots. No upload or external certification was performed.

| Family | Raw e1 mHa | Raw e2 mHa | λ_eff | Measured CCX/pass | Stalls | Windows score |
|---|---:|---:|---:|---:|---:|---:|
| [floor100_3_610155](bank/receipts/floor100_3_610155.official.json) | 19.893271216 | 19.904613840 | 46.923803497 | 3599.000350051 | 0 | 255,472,672.92 |
| [fixed12_2_0](bank/receipts/fixed12_2_0.official.json) | 19.990233823 | 19.800714156 | 46.927511075 | 3599.000000000 | 5 | 255,492,845.21 |
| [floor100_3_210155](bank/receipts/floor100_3_210155.official.json) | 19.893271216 | 19.904613840 | 46.923803497 | 3600.000000000 | 0 | 255,510,667.90 |

The fixed12_2_0 trial passed the official check with five B0 stalls. Only zero-stall runs were eligible for final selection. Loaders were compiled against the same angle words and edges and checked again against each selected submission.

| Batch | Engine | CCX | CCZ_IF | Q | Rejected mutations |
|---|---|---:|---:|---:|---:|
| B0 | cache89_143 | 280 | 2 | 128 | 12 |
| B1 | cache89_143 | 270 | 0 | 128 | 11 |
| B2 | cache89_143 | 270 | 0 | 128 | 11 |
| B3 | cache89_143 | 270 | 0 | 128 | 11 |
| B4 | priority66_143 | 225 | 0 | 128 | 11 |
| B5 | priority66_143 | 225 | 0 | 128 | 11 |
| B6 | cache89_143 | 270 | 0 | 128 | 11 |
| B7 | priority66_143 | 225 | 0 | 128 | 11 |
| B8 | priority66_143 | 225 | 0 | 128 | 11 |
| B9 | cache89_143 | 270 | 0 | 128 | 11 |
| B10 | priority66_143 | 176 | 0 | 128 | 11 |
| B11 | cache89_143 | 270 | 0 | 128 | 11 |
| B12 | priority66_143 | 176 | 0 | 128 | 11 |
| B13 | cache89_143 | 270 | 0 | 128 | 11 |
| B14 | priority66_143 | 176 | 0 | 128 | 11 |

## Search results

Fresh raw replay covered 124 tables, including six inputs. 41 exported tables passed. The [on-disk audit](receipts/audit147.json) checks input hashes, parity, frozen reference and follower words, mixed ranks and active low dimensions. The chemistry checks use the original FCIDUMP and fixed shifts. Only families in the circuit table have official scores.

### Inputs and exact preprocessing

The edge order used the dependency-constrained followers.reorder heuristic and the #98 five-lane sign gauge. All vectors agreed with the original rays to within 5 × 10⁻¹⁶ in absolute overlap error. The stiffness order is subject to the tree dependencies. Reordering preserved both errors within 10⁻⁷ mHa.

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate |
|---|---:|---:|---:|---:|---|
| [base35](inputs/base35.npz) | 35 | 17.828345358192 | 17.201343303233 | 46.983299589819 | [pass](receipts/base35.raw.json) |
| [base37](inputs/base37.npz) | 37 | 16.914995417927 | 15.961994260434 | 46.952189855876 | [pass](receipts/base37.raw.json) |
| [H135](inputs/H135.npz) | 35 | 19.992571450494 | 19.973208314255 | 46.940550616778 | [pass](receipts/H135.raw.json) |
| [H2B335](inputs/H2B335.npz) | 35 | 19.995641968981 | 20.489152336510 | 47.055396425680 | [miss](receipts/H2B335.raw.json) |
| [H4full35](inputs/H4full35.npz) | 35 | 19.981428719801 | 20.822328235156 | 47.029443520764 | [miss](receipts/H4full35.raw.json) |
| [H4full37](inputs/H4full37.npz) | 37 | 19.995194433235 | 19.969556603514 | 46.933764126356 | [pass](receipts/H4full37.raw.json) |
| [order35](exports/order35.npz) | 35 | 17.828345358192 | 17.201343303233 | 46.983299589819 | [pass](receipts/order35.raw.json) |
| [order37](exports/order37.npz) | 37 | 16.914995417926 | 15.961994260434 | 46.952189855876 | [pass](receipts/order37.raw.json) |

### Warm starts and near-miss recovery

H2B3 and H4full already use B2 as a reference. Only B0 and B1 could change. H1 additionally allowed B2. The GPU attempts applied v9_lock to the free columns, then discrete sweeps, one-body absorption and coupled fits with 12× one-body weighting. The second version transported the original offset fit across the basis change. The constrained regrow98 variant accepted proposals only on unlocked columns. Neither near-miss passed. The table shows the best exported attempt for each method and seed by worst error, then λ_eff.

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate |
|---|---:|---:|---:|---:|---|
| [retryH2B335](exports/retryH2B335.npz) | 35 | 24.801546502769 | 21.817150270256 | 47.227942236068 | [miss](receipts/retryH2B335.raw.json) |
| [regrowH2B335_1](exports/regrowH2B335_1.npz) | 35 | 21.228260830293 | 21.228195022300 | 47.117618696409 | [miss](receipts/regrowH2B335_1.raw.json) |
| [h2_4](exports/h2_4.npz) | 35 | 20.036946887231 | 20.475330018416 | 47.047361548671 | [miss](receipts/h2_4.raw.json) |
| [retryH4full35](exports/retryH4full35.npz) | 35 | 25.664766467179 | 24.923040751260 | 47.574102518366 | [miss](receipts/retryH4full35.raw.json) |
| [regrowH4full35_1](exports/regrowH4full35_1.npz) | 35 | 21.102377999976 | 21.136221978247 | 47.084433605919 | [miss](receipts/regrowH4full35_1.raw.json) |
| [h4_4](exports/h4_4.npz) | 35 | 19.996394310650 | 20.744838849657 | 47.089282726066 | [miss](receipts/h4_4.raw.json) |
| [retryH135](exports/retryH135.npz) | 35 | 24.449540655873 | 20.580850162069 | 47.180670783057 | [miss](receipts/retryH135.raw.json) |
| [regrowH135_1](exports/regrowH135_1.npz) | 35 | 20.218720572110 | 20.118460220707 | 47.078731227128 | [miss](receipts/regrowH135_1.raw.json) |
| [floor100_3](exports/floor100_3.npz) | 35 | 19.893271216493 | 19.904613839631 | 46.923803497367 | [pass](receipts/floor100_3.raw.json) |
| [retryH4full37](exports/retryH4full37.npz) | 37 | 24.632534209549 | 21.036306709525 | 47.259985629306 | [miss](receipts/retryH4full37.raw.json) |
| [regrowH4full37_1](exports/regrowH4full37_1.npz) | 37 | 20.973308816065 | 20.398069248774 | 47.128423618823 | [miss](receipts/regrowH4full37_1.raw.json) |

### Right-to-left waves

The 35-copy chain reached **6 followers**. The 37-copy chain reached **7**. B14 used a two-batch coset93 projection. Subsequent projections changed only the new left endpoint. Both endpoints of every existing transition stayed frozen during all subsequent fits. The first screen considered L12, L13, L14 and m16, m18, m20, m22. A shortlist received full refits, so a failed wave does not prove infeasibility.

Each row lists the full measured layout. L12 here has mixed rank 16. Angle costs for uncompiled tables are estimates using 279 at B0, 270 per other dense leader, 176 per L12 and 215, 225 or 235 per m18, m20 or m22. These estimates use the screening model. The JSON ledger recalculates projections from the selected λ_eff, including for the deeper refits.

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate | Followers | Projected CCX/pass |
|---|---:|---:|---:|---:|---|---|---:|
| [B14_35](exports/B14_35.npz) | 35 | 19.830729886238 | 17.318405151360 | 46.957231757544 | [pass](receipts/B14_35.raw.json) | B14·L12 | 3965 |
| [R35b13m18L15](exports/R35b13m18L15.npz) | 35 | 19.870354888157 | 17.684991138178 | 46.965540135633 | [pass](receipts/R35b13m18L15.raw.json) | B13·m18 B14·L12 | 3910 |
| [R35b13m20L15](exports/R35b13m20L15.npz) | 35 | 19.860145514814 | 17.525498620649 | 46.962230593264 | [pass](receipts/R35b13m20L15.raw.json) | B13·m20 B14·L12 | 3920 |
| [R35b12m20L15](exports/R35b12m20L15.npz) | 35 | 19.944246456278 | 17.893769610724 | 46.968631933282 | [pass](receipts/R35b12m20L15.raw.json) | B12·m20 B13·m18 B14·L12 | 3865 |
| [R35b12m22L15](exports/R35b12m22L15.npz) | 35 | 19.850968291191 | 17.797565477716 | 46.968196219541 | [pass](receipts/R35b12m22L15.raw.json) | B12·m22 B13·m18 B14·L12 | 3875 |
| [R35b11m20L15](exports/R35b11m20L15.npz) | 35 | 19.864363039145 | 18.140214030931 | 47.045610350551 | [pass](receipts/R35b11m20L15.raw.json) | B11·m20 B12·m20 B13·m18 B14·L12 | 3820 |
| [R35b11m22L15](exports/R35b11m22L15.npz) | 35 | 19.949159605602 | 18.102083853396 | 46.974093991961 | [pass](receipts/R35b11m22L15.raw.json) | B11·m22 B12·m20 B13·m18 B14·L12 | 3830 |
| [R35b10m20L15](exports/R35b10m20L15.npz) | 35 | 19.909355342102 | 18.516575638126 | 47.057871036805 | [pass](receipts/R35b10m20L15.raw.json) | B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3785 |
| [R35b10m22L15](exports/R35b10m22L15.npz) | 35 | 19.878754513202 | 18.282466112871 | 47.052064621362 | [pass](receipts/R35b10m22L15.raw.json) | B10·m22 B11·m22 B12·m20 B13·m18 B14·L12 | 3795 |
| [branch14722_deepR35b9m22L15one](exports/branch14722_deepR35b9m22L15one.npz) | 35 | 19.987406701958 | 19.701429216176 | 47.121007042897 | [pass](receipts/branch14722_deepR35b9m22L15one.raw.json) | B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3750 |
| [fine35b9m20](exports/fine35b9m20.npz) | 35 | 19.990250230285 | 19.989470159934 | 47.204556805328 | [pass](receipts/fine35b9m20.raw.json) | B9·m20 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3740 |
| [B14_37](exports/B14_37.npz) | 37 | 19.857280235190 | 16.178571644116 | 46.944628389936 | [pass](receipts/B14_37.raw.json) | B14·L12 | 3965 |
| [R37b13m18L15](exports/R37b13m18L15.npz) | 37 | 19.842490723045 | 16.368129540991 | 47.023835625881 | [pass](receipts/R37b13m18L15.raw.json) | B13·m18 B14·L12 | 3910 |
| [R37b12m18L15](exports/R37b12m18L15.npz) | 37 | 19.871512083125 | 16.776030313382 | 47.036059213563 | [pass](receipts/R37b12m18L15.raw.json) | B12·m18 B13·m18 B14·L12 | 3855 |
| [R37b12m20L15](exports/R37b12m20L15.npz) | 37 | 19.854566558839 | 16.591091294135 | 47.029202369852 | [pass](receipts/R37b12m20L15.raw.json) | B12·m20 B13·m18 B14·L12 | 3865 |
| [R37b11m20L15](exports/R37b11m20L15.npz) | 37 | 19.890027763068 | 17.230897485487 | 47.054175102990 | [pass](receipts/R37b11m20L15.raw.json) | B11·m20 B12·m18 B13·m18 B14·L12 | 3810 |
| [R37b10m20L15](exports/R37b10m20L15.npz) | 37 | 19.996478931739 | 17.571188239840 | 47.116777515344 | [pass](receipts/R37b10m20L15.raw.json) | B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3765 |
| [deepR37b9m22L15one](exports/deepR37b9m22L15one.npz) | 37 | 19.911526826278 | 18.174655199735 | 47.124357563997 | [pass](receipts/deepR37b9m22L15one.raw.json) | B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3730 |
| [branch378_extra37b8m22s19227](exports/branch378_extra37b8m22s19227.npz) | 37 | 19.985859043797 | 19.874320735320 | 47.115461426350 | [pass](receipts/branch378_extra37b8m22s19227.raw.json) | B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3695 |

#### Unsuccessful right-to-left and recovery attempts

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate | Followers | Projected CCX/pass |
|---|---:|---:|---:|---:|---|---|---:|
| [R35b9m20L15](exports/R35b9m20L15.npz) | 35 | 20.840881805229 | 19.746315738361 | 47.146425164160 | [miss](receipts/R35b9m20L15.raw.json) | B9·m20 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3740 |
| [R35b9m22L15](exports/R35b9m22L15.npz) | 35 | 20.829757439864 | 19.367213234227 | 47.134105408172 | [miss](receipts/R35b9m22L15.raw.json) | B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3750 |
| [branch14720_deepR35b9m20L15one](exports/branch14720_deepR35b9m20L15one.npz) | 35 | 19.969404291854 | 20.001704274898 | 47.096229668845 | [miss](receipts/branch14720_deepR35b9m20L15one.raw.json) | B9·m20 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3740 |
| [cpualt35](exports/cpualt35.npz) | 35 | 30.349468500793 | 25.130156922656 | 47.796755683082 | [miss](receipts/cpualt35.raw.json) | B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3750 |
| [deepR35b9m20L15one](exports/deepR35b9m20L15one.npz) | 35 | 20.158126152014 | 20.056759874907 | 47.186274079004 | [miss](receipts/deepR35b9m20L15one.raw.json) | B9·m20 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3740 |
| [deepR35b9m22L15one](exports/deepR35b9m22L15one.npz) | 35 | 20.052869629011 | 19.710434553132 | 47.149203924641 | [miss](receipts/deepR35b9m22L15one.raw.json) | B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3750 |
| [branch358_cpuPrefix35b8m22s19227](exports/branch358_cpuPrefix35b8m22s19227.npz) | 35 | 21.348074405748 | 21.458021039787 | 47.210200850226 | [miss](receipts/branch358_cpuPrefix35b8m22s19227.raw.json) | B8·m22 B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3715 |
| [cpuPrefix35b8m22s19227](exports/cpuPrefix35b8m22s19227.npz) | 35 | 22.377941622440 | 21.071648519977 | 47.233317280194 | [miss](receipts/cpuPrefix35b8m22s19227.raw.json) | B8·m22 B9·m22 B10·m20 B11·m22 B12·m20 B13·m18 B14·L12 | 3715 |
| [R37b11m22L15](exports/R37b11m22L15.npz) | 37 | 20.187016828080 | 17.119089665132 | 47.169556558492 | [miss](receipts/R37b11m22L15.raw.json) | B11·m22 B12·m18 B13·m18 B14·L12 | 3820 |
| [R37b10m18L15](exports/R37b10m18L15.npz) | 37 | 20.057126392101 | 17.902613907030 | 47.124841560651 | [miss](receipts/R37b10m18L15.raw.json) | B10·m18 B11·m20 B12·m18 B13·m18 B14·L12 | 3755 |
| [R37b9m20L15](exports/R37b9m20L15.npz) | 37 | 20.462835297024 | 18.425102730653 | 47.151043809126 | [miss](receipts/R37b9m20L15.raw.json) | B9·m20 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3720 |
| [R37b9m22L15](exports/R37b9m22L15.npz) | 37 | 20.279603260266 | 18.168546883328 | 47.141991500216 | [miss](receipts/R37b9m22L15.raw.json) | B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3730 |
| [cpuPrefix37b8m22s64982](exports/cpuPrefix37b8m22s64982.npz) | 37 | 21.741324424772 | 20.719751668718 | 47.344826510648 | [miss](receipts/cpuPrefix37b8m22s64982.raw.json) | B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3695 |
| [cpualt37](exports/cpualt37.npz) | 37 | 36.606924562177 | 30.755023164999 | 48.324346532011 | [miss](receipts/cpualt37.raw.json) | B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3695 |
| [extra37b8m22s19227](exports/extra37b8m22s19227.npz) | 37 | 20.774477318536 | 19.291621347724 | 47.199187991775 | [miss](receipts/extra37b8m22s19227.raw.json) | B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3695 |
| [branch377_cpuPrefix37b7m22s19227](exports/branch377_cpuPrefix37b7m22s19227.npz) | 37 | 22.621846251745 | 22.690738063118 | 47.344591927677 | [miss](receipts/branch377_cpuPrefix37b7m22s19227.raw.json) | B7·m22 B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3660 |
| [cpuPrefix37b7m22s19227](exports/cpuPrefix37b7m22s19227.npz) | 37 | 24.465480304614 | 22.081161836413 | 47.410610265858 | [miss](receipts/cpuPrefix37b7m22s19227.raw.json) | B7·m22 B8·m22 B9·m22 B10·m20 B11·m20 B12·m18 B13·m18 B14·L12 | 3660 |

The 35-copy chain passed B9 at m22 after a fixed-assignment continuation and at m20 after one further fit. The 37-copy chain passed B8 at m22 after a one-body refit. Both runs retained the earlier endpoints. The final 35-copy B8 and 37-copy B7 screens compared all seven rank and low-dimension choices. In each, m22 had the lowest two-body projection error. A six-stage CPU relaxation and further one-body fits missed the gates. The 35-copy continuation used the m22 B9 table because it had more two-body margin. These last CPU results and the second B8 seed on 37 copies are distinct from the main GPU experiments. See [35-copy screen](receipts/final35b8.screen.json) and [37-copy screen](receipts/final37b7.screen.json).

### Joint bank assignments

All twelve tested 9–11-follower layouts missed chemistry. B4 through B14 contain eleven eligible follower positions. A twelfth would require compressing B3 or an earlier batch, which would violate the specified suffix boundary. B3 stays a full-price leader. When B4 is locked, B3 becomes its frozen reference, leaving B0–B2 for relaxation. The long-chain version uses a shared row syndrome and disjoint islands, so the exact mix differs from the overlapping examples. S9 uses three three-link chains. S9mix ends with two L12 islands. S10 ends with a single L12 island. S11 uses a single chain at the stated rank, with m20 as the default.

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate | Followers | Projected CCX/pass |
|---|---:|---:|---:|---:|---|---|---:|
| [S9_35](exports/S9_35.npz) | 35 | 45.259872400260 | 37.859639877199 | 48.630802968046 | [miss](receipts/S9_35.raw.json) | B4·m20 B5·m20 B6·m20 B8·m20 B9·m20 B10·m20 B12·m20 B13·m20 B14·m20 | 3654 |
| [S9mix_35](exports/S9mix_35.npz) | 35 | 57.252601055634 | 54.354446890869 | 49.799298555288 | [miss](receipts/S9mix_35.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B12·L12 B14·L12 | 3556 |
| [S10_35](exports/S10_35.npz) | 35 | 56.252419412855 | 53.674032806722 | 49.652503609580 | [miss](receipts/S10_35.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B11·m20 B12·m20 B14·L12 | 3560 |
| [S11_35](exports/S11_35.npz) | 35 | 62.031458670513 | 44.796585432083 | 48.974070952662 | [miss](receipts/S11_35.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B11·m20 B12·m20 B13·m20 B14·m20 | 3564 |
| [S11m18_35](exports/S11m18_35.npz) | 35 | 79.713160847015 | 43.926783290386 | 48.453400074953 | [miss](receipts/S11m18_35.raw.json) | B4·m18 B5·m18 B6·m18 B7·m18 B8·m18 B9·m18 B10·m18 B11·m18 B12·m18 B13·m18 B14·m18 | 3454 |
| [S11m22_35](exports/S11m22_35.npz) | 35 | 46.927930917247 | 42.311315118547 | 48.808985261319 | [miss](receipts/S11m22_35.raw.json) | B4·m22 B5·m22 B6·m22 B7·m22 B8·m22 B9·m22 B10·m22 B11·m22 B12·m22 B13·m22 B14·m22 | 3674 |
| [S9_37](exports/S9_37.npz) | 37 | 47.056603069901 | 36.897391645060 | 48.642589658415 | [miss](receipts/S9_37.raw.json) | B4·m20 B5·m20 B6·m20 B8·m20 B9·m20 B10·m20 B12·m20 B13·m20 B14·m20 | 3654 |
| [S9mix_37](exports/S9mix_37.npz) | 37 | 66.546322616622 | 38.258324547232 | 48.162928640196 | [miss](receipts/S9mix_37.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B12·L12 B14·L12 | 3556 |
| [S10_37](exports/S10_37.npz) | 37 | 59.561737027110 | 57.400514935613 | 50.388728980777 | [miss](receipts/S10_37.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B11·m20 B12·m20 B14·L12 | 3560 |
| [S11_37](exports/S11_37.npz) | 37 | 58.285720076060 | 55.490462103409 | 50.216338853931 | [miss](receipts/S11_37.raw.json) | B4·m20 B5·m20 B6·m20 B7·m20 B8·m20 B9·m20 B10·m20 B11·m20 B12·m20 B13·m20 B14·m20 | 3564 |
| [S11m18_37](exports/S11m18_37.npz) | 37 | 70.895787485522 | 77.604063641809 | 51.890411169410 | [miss](receipts/S11m18_37.raw.json) | B4·m18 B5·m18 B6·m18 B7·m18 B8·m18 B9·m18 B10·m18 B11·m18 B12·m18 B13·m18 B14·m18 | 3454 |
| [S11m22_37](exports/S11m22_37.npz) | 37 | 50.086467019980 | 25.438916687027 | 47.393744995626 | [miss](receipts/S11m22_37.raw.json) | B4·m22 B5·m22 B6·m22 B7·m22 B8·m22 B9·m22 B10·m22 B11·m22 B12·m22 B13·m22 B14·m22 | 3674 |

### All passing fixed-word refits

| Table | C | e1 mHa | e2 mHa | λ_eff | Gate |
|---|---:|---:|---:|---:|---|
| [floor100_3](exports/floor100_3.npz) | 35 | 19.893271216493 | 19.904613839631 | 46.923803497367 | [pass](receipts/floor100_3.raw.json) |
| [floor200_3](exports/floor200_3.npz) | 35 | 19.938188983699 | 19.910694250102 | 46.924035495935 | [pass](receipts/floor200_3.raw.json) |
| [floor100_2](exports/floor100_2.npz) | 35 | 19.932986889796 | 19.917387061542 | 46.924047764559 | [pass](receipts/floor100_2.raw.json) |
| [floor45_3](exports/floor45_3.npz) | 35 | 19.906100609345 | 19.873855083312 | 46.924224892018 | [pass](receipts/floor45_3.raw.json) |
| [floor45_2](exports/floor45_2.npz) | 35 | 19.860922561111 | 19.867846907163 | 46.924789599905 | [pass](receipts/floor45_2.raw.json) |
| [floor200_1](exports/floor200_1.npz) | 35 | 19.962624115419 | 19.893057336557 | 46.924912617939 | [pass](receipts/floor200_1.raw.json) |
| [floor100_1](exports/floor100_1.npz) | 35 | 19.901212421424 | 19.875247852307 | 46.925022895474 | [pass](receipts/floor100_1.raw.json) |
| [floor45_1](exports/floor45_1.npz) | 35 | 19.869174998766 | 19.855418649278 | 46.925333261947 | [pass](receipts/floor45_1.raw.json) |
| [floor45_0](exports/floor45_0.npz) | 35 | 19.940302375999 | 19.851151061441 | 46.925626784456 | [pass](receipts/floor45_0.raw.json) |
| [fixed12_2](exports/fixed12_2.npz) | 35 | 19.990233823496 | 19.800714155789 | 46.927511075053 | [pass](receipts/fixed12_2.raw.json) |
| [fixed12_1](exports/fixed12_1.npz) | 35 | 19.992217369375 | 19.802695289030 | 46.927731971523 | [pass](receipts/fixed12_1.raw.json) |
| [fixed12_0](exports/fixed12_0.npz) | 35 | 19.981121142660 | 19.810633014154 | 46.927921364590 | [pass](receipts/fixed12_0.raw.json) |
| [h1_0](exports/h1_0.npz) | 35 | 19.972051317945 | 19.796383199495 | 46.930260400351 | [pass](receipts/h1_0.raw.json) |
| [h1_1](exports/h1_1.npz) | 35 | 19.987786899383 | 19.768806186078 | 46.934595120433 | [pass](receipts/h1_1.raw.json) |
| [h1_basis](exports/h1_basis.npz) | 35 | 19.992571450494 | 19.973208314255 | 46.939208316549 | [pass](receipts/h1_basis.raw.json) |
| [h1_2rot](exports/h1_2rot.npz) | 35 | 19.989831055155 | 19.738575380726 | 46.946534022016 | [pass](receipts/h1_2rot.raw.json) |
| [h1_2](exports/h1_2.npz) | 35 | 19.989831055156 | 19.738575380726 | 46.947337517110 | [pass](receipts/h1_2.raw.json) |
| [h1_3](exports/h1_3.npz) | 35 | 19.990393972924 | 19.694622714283 | 47.000123980686 | [pass](receipts/h1_3.raw.json) |
| [h1_4rot](exports/h1_4rot.npz) | 35 | 19.996248306452 | 19.669291211587 | 47.043499005050 | [pass](receipts/h1_4rot.raw.json) |
| [h1_4](exports/h1_4.npz) | 35 | 19.996248306453 | 19.669291211587 | 47.059424314942 | [pass](receipts/h1_4.raw.json) |

## Runtime and evidence limits

[Input hashes](receipts/sources147.json) cover six seeds and twelve source or numerical dependencies. The [event index](receipts/history147.json) identifies the interrupted record and the [merged log](receipts/search_history147.jsonl) contains only complete events.

During the monitored worker intervals, peak sampled device use was 1787.10 MiB and minimum free memory was 6122.90 MiB. The largest logged PyTorch reservation was 1620.00 MiB. The largest recorded GPU worker working set was 1,020,010,496 bytes. The largest recorded working set across raw replay and the three compiled families was 222,003,200 bytes per process. Device readings are samples. Other GPU users were left untouched. TF32 was disabled and the four requested CPU thread limits were one.

An interruption left a truncated event log, a blank duplicate circuit receipt and a blank B8 screening file. The surviving complete native manifest matched all 15 circuit hashes. The duplicate receipt was reconstructed, then the native fault tests and official verification completed. The truncated event log is retained separately from the resumed worker’s log. The resumed GPU worker stopped after its first complete B8 refit and before exporting its second. No release event was recorded for that worker. Subsequent device readings showed another process. The saved peak samples cannot certify a device-wide maximum during that transition. The final fits ran on CPU. No external process was stopped.

All #147 CUDA processes had exited. The [final NVIDIA receipt](receipts/final_nvidia_smi.txt) showed 4,040 MiB in use by other activity. A final device-wide 0 MiB reading could not be confirmed. The [last idle check](receipts/idle147.csv) preceded the resumed run. The [exit readings](receipts/exit_samples.csv) cover the wait after our worker stopped.

[Reproduction notes](REPRODUCE.md) · [Source and output checksums](SHA256SUMS.txt)
