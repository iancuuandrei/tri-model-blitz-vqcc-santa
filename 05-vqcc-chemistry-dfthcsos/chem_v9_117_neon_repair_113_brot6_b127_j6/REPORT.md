<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN #117 · Forensic Repair Audit of `#113` & `#107` (`brot=6` on `B=127 / B=95` + `J=6` 13-Loader Architecture & Official Verifier Audit)

## Executive Verdict: **`KILL`** (Grouped `brot=6` Chemistry for GPU / Submission Escalation)

| Pillar | Verdict | Bottom-Line Evidence (`VERIFIED` vs `PROJECTED`) |
|---|---|---|
| **Overall Escalation Decision** | **`KILL`** | **Do NOT escalate grouped `brot=6` to GPU/Colab.** Even after fully repairing `#113`'s `B <= 63` blind spot up to **`B = 127`** and scaling dictionary size to **`D = 2,032`** (`16/127/28`, exceeding `#107`'s 1-group passing `1,920` vectors) + 110 exact quadratic discrete sweeps + exact-76-axis Group 16, grouped 6-bit **saturates geometrically at `74.89 mHa` PSD (`60.78 mHa` exact grouped signed floor)** — **`3.74×` above the `20 mHa` gate**. |
| **Test 1 — Official Verifier & `J=6` 13-Loader Architecture** | **`VERIFIED BREAKTHROUGH` (Compiler Only, `A <= 1,501`)** | Unmodified official `dfthcsos/verify.py` & `circuits.py` **100% accept `brot=6` with `J=5` (15 ld, 30b), `J=6` (13 ld, 36b, 3 zero-padded words), and `J=7` (11 ld, 42b, 2 padded words)**. `brot` is strictly global across 1-body & 2-body. On **28/28 real 64-shot native-Kickmix-verified circuits** (`Q <= 128`), `brot=6, J=6` carrier beats `244.3M` public SOTA **completely uncoded** on `9/127/48` (`243.87M`, `13×247`) and `15/95/29` (`243.93M`, `13×282`) (`PROJECTED` at `λ_eff = 47.0`, assuming passing chemistry). However, for `A >= 1,786` (`18/95/25`, `15/127/29`), `3|8` hits a hard 2-AND cliff (`303.7–366.9M` dense). |
| **Test 2 — `B=127 / B=95` Grouped 6-Bit Physics Repair** | **`PARTIAL REPAIR, HARD WALL (`KILL`)`** | Increasing `B` from `31 -> 47 -> 63 -> 95 -> 127` **decisively outperforms `#113`'s `124.74 mHa`**: `9/127/48` hits **`109.44 mHa`** (`D=1,143`, `-15.3 mHa` with 369 fewer vectors!), `15/95/29` hits **`107.25 mHa`**, `11/127/37` hits **`93.62 mHa`** (**`87.68 mHa`** at 108 sweeps, signed floor **`77.94 mHa`**), `13/127/32` hits **`87.54 mHa`**, `15/127/29` hits **`84.19 mHa`** (signed floor **`70.39 mHa`**), and `16/127/28` hits **`80.34 mHa`** (**`74.89 mHa`** at 110 sweeps, signed floor **`60.78 mHa`**). All 12 saved dictionaries passed **independent raw FCIDUMP streaming replay** (`max_abs_diff == 0.0`). Yet **no grouped 6-bit dictionary comes within `3×` of `20 mHa`**. |
| **Test 3 — 6-Bit Tree Topology & Shared-Tree 1-Body** | **`RAZOR-THIN / TREE-CONFLICTED`** | 2,500-step SA over vertex labels + edge rewirings cuts initial weighted 6-bit projector roundoff by **`14.2%–18.8%`** (`-41 to -84 mHa` raw snap), **but post-sweep `e₂` gains collapse to `-1.87 to +0.38 mHa`**. Worse, 2-body-optimized SA trees **degrade 6-bit 1-body** by `+0.87 to +7.79 mHa`: deep 90-wave SHL 6-bit 1-body on exact ideal `h1_prime` passes `<= 20 mHa` **only on `11/127/37` with `#88`'s `sixbit` tree (`19.8356 mHa`)** and **FAILS** on `11/127/37` SA tree (`20.70 mHa`), `9/127/48` (`20.96 mHa`), and `15/95/29` (`22.07 mHa`). |

---

## 1. Test 1 — Official Verifier Rules Audit, Exact `brot=6` Atlas (`J=5/6/7`), and Real 64-Shot Dense Loader Synthesis

### 1.1 Exact Official Verifier Audit (`VERIFIED` from unmodified `dfthcsos` source)
Directly executed unmodified `dfthcsos.scoreinfra.circuits.register_layout`, `recover_words_from_circuits`, `dfthcsos.verify.resource_costs`, and `score_from_metrics` (pinned source SHA-256s in [results.json](results.json)):
1. **`brot = 6` is 100% legal** (`evaluate_dfthc_angle_words` only requires `1 <= brot <= 63`).
2. **`J = 5, 6, 7` are all 100% legal:** `circuits.py` enforces `len(circuits) == ceil((N - 1) / J) = ceil(75 / J)` and checks zero-padding beyond column `74`:
   - `brot=6, J=5`: `15` circuits, `0` padded words, `30` output qubits (`87` free workspace qubits under `Q=128` at `ns=11`).
   - `brot=6, J=6`: **`13` circuits** (`-2` loaders!), `3` zero-padded words on `angle_k_12`, **`36` output qubits** (`81` free workspace qubits — only `+1` output qubit vs `brot=7, J=5`!).
   - `brot=6, J=7`: **`11` circuits** (`-4` loaders!), `2` zero-padded words on `angle_k_10`, `42` output qubits (`75` free workspace qubits).
3. **`brot` is strictly global across 1-body and 2-body:** `register_layout` enforces `len({len(word) for word in words}) == 1` and identical `word_0..word_{J-1}` registers across all `ANGLE_k` circuits; `evaluate_words` decodes all `N + R*B` rows and prices `SpinFreeData_V1(beta=brot)` with a single global `brot`. **Mixed 7-bit 1-body + 6-bit 2-body is disallowed by the official verifier.**
4. **Exact 5-active-bit sign-extension canonicalization at `brot=6`:** Mapping 5-bit canonical words `w in [0..31]` to 6-bit sign-extended words with `bit5 = bit4 ^ carrier[h,j]` adds `0` or `π` to each Givens angle (leaving rank-1 projectors `u u^T` invariant up to `1e-16`) while enabling exact 0-CCX `CX(word_j[4], word_j[5])` brackets. This reduces active payload rank to **`r = 25` (`J=5`), `r = 30` (`J=6`), `r = 35` (`J=7`)** — giving `brot=6, J=6` the **exact same `r = 30` active rank as `brot=7, J=5` with 2 fewer loaders!**

### 1.2 Exact Official Verifier Cost & Score Atlas (`VERIFIED` resource costs via `verify.resource_costs`, `PROJECTED` ceilings at `λ_eff = 47.0`)

| Shape `R/B/C` | `A` (`ns`, `H8`) | `brot` | `J` (`L` ld) | `T_nl` | `Q` | `T₀` Score (`0` CCX) | `Max <200M` (`/ld`) | `Max <244.3M` (`/ld`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `9/127/45` | `1,219` (`11, 153`) | `6` | `5` (`15`) | `6,122` | `400` | `115.09M` | `2,258` (`150.5`) | `3,436` (`229.1`) |
| `9/127/45` | `1,219` (`11, 153`) | `6` | `6` (`13`) | `6,122` | `406` | `116.82M` | `2,179` (`167.6`) | `3,340` (`256.9`) |
| `9/127/45` | `1,219` (`11, 153`) | `6` | `7` (`11`) | `6,122` | `412` | `118.55M` | `2,103` (`191.2`) | `3,247` (`295.2`) |
| `9/127/48` | `1,219` (`11, 153`) | `6` | `5` (`15`) | `6,358` | `400` | `119.53M` | `2,140` (`142.7`) | `3,318` (`221.2`) |
| `9/127/48` | `1,219` (`11, 153`) | `6` | `6` (`13`) | `6,358` | `406` | `121.32M` | `2,061` (`158.5`) | `3,222` (`247.8`) |
| `9/127/48` | `1,219` (`11, 153`) | `6` | `7` (`11`) | `6,358` | `412` | `123.12M` | `1,985` (`180.5`) | `3,129` (`284.5`) |
| `9/127/48` *(ref)* | `1,219` (`11, 153`) | `7` | `5` (`15`) | `6,658` | `405` | `126.74M` | `1,924` (`128.3`) | `3,088` (`205.9`) |
| `11/127/37` | `1,473` (`11, 185`) | `6` | `5` (`15`) | `6,139` | `400` | `115.41M` | `2,249` (`149.9`) | `3,427` (`228.5`) |
| `11/127/37` | `1,473` (`11, 185`) | `6` | `6` (`13`) | `6,139` | `406` | `117.14M` | `2,171` (`167.0`) | `3,331` (`256.2`) |
| `11/127/37` | `1,473` (`11, 185`) | `6` | `7` (`11`) | `6,139` | `412` | `118.88M` | `2,094` (`190.4`) | `3,238` (`294.4`) |
| `13/127/32` | `1,727` (`11, 216`) | `6` | `5` (`15`) | `6,217` | `400` | `116.88M` | `2,210` (`147.3`) | `3,388` (`225.9`) |
| `13/127/32` | `1,727` (`11, 216`) | `6` | `6` (`13`) | `6,217` | `406` | `118.63M` | `2,132` (`164.0`) | `3,292` (`253.2`) |
| `15/127/29` | `1,981` (`11, 248`) | `6` | `5` (`15`) | `6,385` | `400` | `120.04M` | `2,126` (`141.7`) | `3,304` (`220.3`) |
| `15/127/29` | `1,981` (`11, 248`) | `6` | `6` (`13`) | `6,385` | `406` | `121.84M` | `2,048` (`157.5`) | `3,208` (`246.8`) |
| `16/127/28` | `2,108` (`12, 264`) | `6` | `5` (`15`) | `6,512` | `402` | `123.04M` | `2,036` (`135.7`) | `3,209` (`213.9`) |
| `16/127/28` | `2,108` (`12, 264`) | `6` | `6` (`13`) | `6,512` | `408` | `124.87M` | `1,958` (`150.6`) | `3,113` (`239.5`) |
| `15/95/29` | `1,501` (`11, 188`) | `6` | `5` (`15`) | `5,451` | `400` | `102.48M` | `2,593` (`172.9`) | `3,771` (`251.4`) |
| `15/95/29` | `1,501` (`11, 188`) | `6` | `6` (`13`) | `5,451` | `406` | `104.02M` | `2,515` (`193.5`) | `3,675` (`282.7`) |
| `15/95/29` | `1,501` (`11, 188`) | `6` | `7` (`11`) | `5,451` | `412` | `105.55M` | `2,438` (`221.6`) | `3,582` (`325.6`) |
| `15/95/29` *(ref)* | `1,501` (`11, 188`) | `7` | `5` (`15`) | `5,751` | `405` | `109.47M` | `2,377` (`158.5`) | `3,541` (`236.1`) |
| `18/95/25` | `1,786` (`11, 224`) | `6` | `5` (`15`) | `5,566` | `403` | `105.43M` | `2,496` (`166.4`) | `3,665` (`244.3`) |
| `18/95/25` | `1,786` (`11, 224`) | `6` | `6` (`13`) | `5,566` | `409` | `107.00M` | `2,419` (`186.1`) | `3,571` (`274.7`) |
| `24/63/24` | `1,588` (`11, 199`) | `6` | `5` (`15`) | `5,162` | `385` | `93.41M` | `2,945` (`196.3`) | `4,169` (`277.9`) |
| `24/63/24` | `1,588` (`11, 199`) | `6` | `6` (`13`) | `5,162` | `391` | `94.86M` | `2,860` (`220.0`) | `4,065` (`312.7`) |
| `28/47/20` | `1,392` (`11, 174`) | `6` | `6` (`13`) | `4,466` | `390` | `81.86M` | `3,222` (`247.8`) | `4,430` (`340.8`) |
| `36/31/18` | `1,192` (`11, 149`) | `6` | `6` (`13`) | `4,030` | `373` | `70.65M` | `3,689` (`283.8`) | `4,952` (`380.9`) |

> **Note:** At `36/31/18`, `SpinFreeData_V1` hits an inner-QROAM `k₂` cliff (`Q = 627` at `brot=7` vs `Q = 367` at `brot=6`), while for all `B >= 47` shapes, `k₂ = 4` at both `brot=6` and `brot=7`, so `brot=6` cleanly saves `-300` Givens Toffolis and `-5` persistent qubits (`J=5`) or eliminates 2 full loaders for `+1` persistent qubit (`J=6`).

### 1.3 Real 64-Shot Native-Kickmix-Verified Dense `brot=6` Loader Synthesis (`28/28 PASS`)
Using clean-room `#103` Dynamic-Cut `3|8` (with generalized `CX(word_j[brot-2], word_j[brot-1])` bracket in [test1_verifier_atlas.py](test1_verifier_atlas.py)), **28/28 real `.kmb` circuits** (`Q <= 128`, 0 `Z_POW`, 23/23 negative mutations rejected, 64 shots/address forward & reverse on native Windows `kickmix.Simulator`) passed with zero bit, phase, or workspace errors:

| Target Shape (`A`, `H8`) | `J` (`L` ld, `r`) | Strict-XOR CCX/ld (`hi/flr`, `W`, `2a`) | Carrier CCX/ld (`hi/flr`, `W`, `2a`) | Strict Dense Pass (`PROJECTED` M) | Carrier Dense Pass (`PROJECTED` M) |
|---|---:|---|---|---:|---:|
| **`9/127/48`** (`1,219`, `153`) | `5` (`15`, `r=25`) | **`228`** (`144/144`, `80`, `0`) | **`223`** (`139/139`, `80`, `0`) | `3,420` (`248.12M`) | `3,345` (`245.30M`) |
| **`9/127/48`** (`1,219`, `153`) | **`6` (`13`, `r=30`)** | **`257`** (`157/144`, `96`, `0`) | **`247`** (`147/138`, `96`, `0`) | `3,341` (`248.83M`) | **`3,211` (`243.87M`)** |
| **`9/127/48`** (`1,219`, `153`) | `7` (`11`, `r=35`) | `300` (`183/144`, `113`, `0`) | `287` (`170/137`, `113`, `0`) | `3,300` (`250.92M`) | `3,157` (`245.38M`) |
| **`9/127/45`** (`1,219`, `153`) | **`6` (`13`, `r=30`)** | `257` *(same `A`)* | `247` *(same `A`)* | `3,341` (`244.33M`) | **`3,211` (`239.37M`)** |
| **`11/127/37`** (`1,473`, `185`) | `5` (`15`, `r=25`) | **`267`** (`175/175`, `88`, `0`) | **`262`** (`170/170`, `88`, `0`) | `4,005` (`266.00M`) | `3,930` (`263.18M`) |
| **`11/127/37`** (`1,473`, `185`) | **`6` (`13`, `r=30`)** | **`288`** (`188/175`, `96`, `1`) | **`276`** (`176/169`, `96`, `0`) | **`3,744` (`260.03M`)** | **`3,588` (`254.08M`)** |
| **`11/127/37`** (`1,473`, `185`) | `7` (`11`, `r=35`) | `410` (`293/175`, `113`, `81`) | `317` (`200/168`, `113`, `0`) | `4,510` (`293.54M`) | `3,487` (`253.92M`) |
| **`15/95/29`** (`1,501`, `188`) | `5` (`15`, `r=25`) | **`271`** (`179/179`, `88`, `0`) | **`266`** (`174/174`, `88`, `0`) | `4,065` (`255.32M`) | `3,990` (`252.50M`) |
| **`15/95/29`** (`1,501`, `188`) | **`6` (`13`, `r=30`)** | `306` (`205/179`, `97`, `13`) | **`282`** (`181/173`, `97`, `0`) | `3,980` (`255.91M`) | **`3,666` (`243.93M`)** |
| **`15/95/29`** (`1,501`, `188`) | `7` (`11`, `r=35`) | `431` (`314/179`, `113`, `97`) | `328` (`211/172`, `113`, `9`) | `4,741` (`289.16M`) | `3,608` (`245.28M`) |
| **`18/95/25`** (`1,786`, `224`) | `5` (`15`, `r=25`) | `395` (`303/200`, `88`, `98`) | `349` (`257/200`, `88`, `50`) | `5,925` (`329.88M`) | `5,235` (`303.74M`) |
| **`18/95/25`** (`1,786`, `224`) | `6` (`13`, `r=30`) | `458` (`349/215`, `105`, `125`) | `428` (`319/209`, `105`, `103`) | `5,954` (`335.90M`) | `5,564` (`320.91M`) |
| **`15/127/29`** (`1,981`, `248`) | `5` (`15`, `r=25`) | `425` (`333/200`, `88`, `122`) | `413` (`321/200`, `88`, `117`) | `6,375` (`359.74M`) | `6,195` (`352.97M`) |
| **`15/127/29`** (`1,981`, `248`) | `6` (`13`, `r=30`) | `494` (`385/239`, `105`, `143`) | `481` (`372/233`, `105`, `137`) | `6,422` (`366.93M`) | `6,253` (`360.48M`) |

**Compiler Verdict:**
1. **The `brot=6, J=6` 13-loader synergy is 100% REAL and VERIFIED for `A <= 1,501`**: eliminating 2 loaders at only `+6` qubits (`36` output bits, `0` 2-ANDs in carrier mode) saves **`-8.58M`** on `15/95/29` (`243.93M` uncoded!) and **`-9.10M`** on `11/127/37` (`254.08M` uncoded vs `#100`'s `259.43M`!). Padded final batch `angle_k_12` still unloads all 30 bits from batch 11 (`257` CCX at `A=1,219`; `308` CCX at `A=1,501`).
2. **Hard 128-qubit `3|8` cliff kills large-`D` shapes (`A >= 1,786`):** At `A = 1,786` (`H8 = 224`) and `A = 1,981` (`H8 = 248`), `3|8` requires `50–143` 2-ANDs, exploding dense scores to **`303.7–366.9M`** (and `16/127/28` crosses `A = 2,048` into `ns = 12`). Thus `15/127/29` and `16/127/28` are **NOT sub-200M compiler candidates** even before physics!

---

## 2. Test 2 — `B = 127` & `B = 95` Native 6-Bit Grouped Physics Repair (`VERIFIED` Raw FCIDUMP Replay)

All entries below were optimized on CPU (`OMP_NUM_THREADS=1`, peak RSS `<= 290.00 MB`) using 6-bit-SA-optimized Givens trees ([test3_tree_and_1body.py](test3_tree_and_1body.py)), C++ exact 64-word quadratic sweeps ([givens6.cpp](givens6.cpp)), `#113`-style exact rank-2 cost + cross-term greedy batching, exact grouped Cholesky/eigh PSD `W` refit, and **independently verified against all 4,282,201 2-electron records of `FeMoCo76o113e.fcidump`** (`max_abs_diff_vs_M_npy == 0.0` on all 12 replayed dictionaries!).

### 2.1 Complete Grouped 6-Bit Physics Table (`#113` Small-`B` vs `#117` High-`B` & Large-`D` Stress Tests)

| Run / Shape `R/B/C` | `D` | `B²` | Init / Strategy | Round `e₂` | W-Base `e₂` | **Final PSD `e₂` (Raw FCIDUMP)** | **Exact Grouped Signed Floor** (`CG res Ha`) | Two-Supergroup Floor | 1-Group Span (`rank`) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `#113` `36/31/18` | 1,116 | 961 | `#109` pruned (`B=31`) | 2383.89 | 1513.72 | **527.3539** | 508.7482 (`3.96e-12`) | 193.2476 | — |
| `#113` `28/47/20` | 1,316 | 2,209 | `#109` (`B=47`) | 663.71 | 465.93 | **154.4661** | 146.5881 (`3.72e-12`) | 84.5099 | — |
| `#113` `24/63/24` | 1,512 | 3,969 | `#105` (`B=63`) | 738.51 | 448.04 | **124.7378** | 116.9644 (`3.81e-12`) | 59.3711 | — |
| **`#117` `9/127/48`** | **1,143** | **16,129** | `#105` direct snap + 28 sw | 565.47 | 369.81 | **109.4424** | **102.0250** (`9.60e-12`) | 78.4712 | 73.6538 (`1,143`) |
| `#117` `9/127/48` *(SHL)* | 1,143 | 16,129 | `#105` 6-wave SHL + 24 sw | 360.20 | 357.05 | 112.8904 | 105.5061 | 80.5262 | 75.3539 (`1,143`) |
| **`#117` `15/95/29`** | **1,425** | **9,025** | `#105` direct snap + 28 sw | 607.57 | 393.89 | **107.2460** | **95.6445** (`7.66e-10`) | 62.5858 | 57.4699 (`1,425`) |
| `#117` `15/95/29` *(SHL)* | 1,425 | 9,025 | `#105` 6-wave SHL + 24 sw | 381.48 | 377.47 | 111.0378 | 99.1423 | 64.1468 | 58.9451 (`1,425`) |
| `#117` `11/127/37` *(cont)* | 1,397 | 16,129 | `#88` cont + 28 sw | 503.61 | 306.70 | 94.6970 | 85.3952 | 60.7397 | 55.9467 (`1,397`) |
| `#117` `11/127/37` | 1,397 | 16,129 | `#100` release + 28 sw | 551.69 | 322.16 | 93.6246 | 83.3879 | 59.5235 | 54.7578 (`1,397`) |
| **`#117` `11/127/37` *(DEEP)*** | **1,397** | **16,129** | **`#100` + 108 total sw** | 551.69 | 322.16 | **87.6825** | **77.9438** (`9.19e-12`) | **55.6244** | **51.0157** (`1,397`) |
| **`#117` `18/95/25`** | **1,710** | **9,025** | Warm-aug `15/95` + 76 axes | 333.03 | 320.83 | **99.7299** | **83.1400** (`1.99e-06`) | 44.2416 | 40.3491 (`1,654`) |
| `#117` `18/95/25` *(cold)* | 1,710 | 9,025 | Piv-Chol spectral + 16 axes | 1714.45 | 883.24 | 290.3169 | 271.5942 | 131.2164 | 116.2175 (`1,707`) |
| **`#117` `13/127/32`** | **1,651** | **16,129** | Warm-aug `11/127` + 76 axes | 258.54 | 250.57 | **87.5375** | **73.2665** (`5.17e-11`) | 44.2899 | 40.4385 (`1,636`) |
| `#117` `13/127/32` *(cold)* | 1,651 | 16,129 | Piv-Chol spectral + 16 axes | 1795.15 | 815.52 | 242.7832 | 225.7191 | 121.1066 | 102.7715 (`1,651`) |
| **`#117` `15/127/29`** | **1,905** | **16,129** | Warm-aug `15/95` + 32/grp | 301.73 | 296.09 | **84.1942** | **70.3920** (`2.07e-06`) | 39.5986 | 36.3517 (`1,852`) |
| `#117` `15/127/29` *(cold)* | 1,905 | 16,129 | Piv-Chol spectral + 24 axes | 1457.35 | 730.92 | 207.9475 | 185.8070 | 98.7438 | 86.6653 (`1,905`) |
| `#117` `16/127/28` | 2,032 | 16,129 | Warm-aug + Grp16 76 axes | 282.30 | 272.06 | 80.3354 | 65.2052 | 35.2318 | 32.3623 (`1,940`) |
| **`#117` `16/127/28` *(DEEP)*** | **2,032** | **16,129** | **Warm-aug + 110 total sw** | 282.30 | 272.06 | **74.8897** | **60.7822** (`2.94e-06`) | **33.2518** | **30.4104** (`1,967`) |
| `#117` `16/127/28` *(cold)* | 2,032 | 16,129 | Piv-Chol spectral + 24 axes | 1557.02 | 717.58 | 207.3620 | 182.9739 | 93.1546 | 81.6944 (`2,032`) |

*All error columns in mHa. Every `#117` warm/deep PSD value matched independent raw FCIDUMP replay to `< 1e-6 mHa`.*

### 2.2 Deep Convergence Asymptotes & Forensic Explanation of the Hard Wall
1. **Why `#113`'s `B <= 63` hypothesis was physically right — yet insufficient:**
   - Holding total dictionary size `D ≈ 1,400` roughly fixed, raising `B` from `63` (`24/63/24`, `D=1,512`, `124.74 mHa`) -> `95` (`15/95/29`, `D=1,425`, `107.25 mHa`) -> `127` (`11/127/37`, `D=1,397`, **`87.68 mHa`**) slashes grouped 6-bit error by **`-37.06 mHa` (`-29.7%`)** with `115` fewer vectors! Even `9/127/48` (`D=1,143`, `109.44 mHa`) beats `#113`'s best `24/63/24` by `-15.3 mHa` with 24% fewer vectors.
2. **Geometric saturation proves this is NOT an under-training artifact:**
   - Extending `11/127/37` from 28 -> 108 sweeps gave per-10-sweep drops of `-2.09, -1.32, -0.85, -0.58, -0.39, -0.28, -0.22, -0.19 mHa` (geometric ratio `r ≈ 0.72` -> infinite-sweep asymptote **`~87.0 mHa`**).
   - Extending `16/127/28` (`D=2,032`) from 30 -> 110 sweeps gave per-10-sweep drops of `-1.66, -1.13, -0.75, -0.56, -0.46, -0.34, -0.28, -0.19 mHa` -> infinite-sweep asymptote **`~74.2 mHa`**.
3. **Exact Variance Decomposition on `16/127/28_deep` (`74.89 mHa`, `5,608 mHa²`):**
   - Single-group unrestricted 6-bit span (`30.41 mHa`, `925 mHa²`): **`16.5%`** of squared error.
   - **Grouping / block-diagonality penalty** (`1-group 30.41` -> `16-group signed 60.78 mHa`, `+2,770 mHa²`): **`49.4%`** of squared error!
   - **PSD + copy-rank `C=28` penalty** (`60.78` -> `74.89 mHa`, `+1,914 mHa²`): **`34.1%`** of squared error.
   - **Root physical cause:** Even at `brot=7` (`Δθ = π/128`), `11/127/37` barely clears `20 mHa` (`19.997 mHa` vs `~12.5 mHa` continuous, i.e., `~15.6 mHa` 7-bit lattice quantization floor). Doubling `Δθ` to `π/64` (`brot=6`) increases angular variance by `4×` on quartic rank-1 outer products `(u u^T) ⊗ (u u^T)`, lifting the irreducible grouped quantization floor by `~4×` into **`61–78 mHa` signed / `75–88 mHa` PSD** — which matches our measured CG floors quantitatively.

---

## 3. Test 3 — 6-Bit Tree Topology Synthesis & Shared-Tree 6-Bit 1-Body Audit

### 3.1 6-Bit-Native SA Topology Search (`labels + edge rewirings`) vs 18 Baseline Trees
Benchmarked 18 existing trees (`106_margin`, 9 `#107` trees, 8 `#88` trees) + 2 analytical trees (`117_coupling_mst`, `117_balanced_heavy`) + 2,500-step C++ SA over BOTH vertex permutations and parent-child edge rewirings:

| Shape | Best `#106/#107` Tree (raw loss) | Best `#88` Tree (raw loss) | `#117` SA Topology (raw loss, `%` vs `#106/#107`) | Raw Snap `e₂` (`#107` -> SA) | Post-10-Sweep `e₂` (`#107` -> SA, `Δ`) |
|---|---|---|---|---:|---:|
| `11/127/37` | `107_refined` (`0.06390`) | `88_sixbit` (`0.05644`) | **`0.05486` (`-14.15%`)** | `544.40 -> 503.61 mHa` | `116.16 -> 114.29` (`-1.87 mHa`) |
| `15/95/29` | `107_refined` (`0.09104`) | `88_sixbit` (`0.08058`) | **`0.07396` (`-18.76%`)** | `650.56 -> 607.57 mHa` | `130.66 -> 129.86` (`-0.80 mHa`) |
| `9/127/48` | `107_refined` (`0.08947`) | `88_sixbit` (`0.08437`) | **`0.07369` (`-17.64%`)** | `649.16 -> 565.47 mHa` | `129.39 -> 129.77` (`+0.38 mHa`) |

### 3.2 Shared-Tree 6-Bit 1-Body Audit (`VERIFIED` via unmodified `dfthc_math.h1_thc_reconstruction_error`)
Using verified physical `h1_prime` (`E_gap = 3.914912 Ha`, `Lambda = 283.43–283.72`, correcting `#105`'s direct `W_rho_c` storage convention in `H2_I` vs official `submission.npz`):

| Shape & Exact `h1_prime` Source | `∑|λ_j|` | Standard 22-Wave SHL (`88_sixbit` / SA) | **Deep 90-Wave SHL (`#88 deep6`-grade) on `88_sixbit`** | **Deep 90-Wave SHL on 2-Body SA Tree** | Verdict (`<= 20 mHa`) |
|---|---:|---:|---:|---:|---|
| `11/127/37` (`#100` certified) | `11.681` | `30.88 / 30.34 mHa` | **`19.8356 mHa` (`PASS`)** | `20.7036 mHa` (`FAIL`) | **Passes ONLY on `88_sixbit` (`0.164 mHa` margin)** |
| `9/127/48` (`#105` continuous) | `12.796` | `29.32 / 40.53 mHa` | `20.9634 mHa` (`FAIL`) | `28.7557 mHa` (`FAIL`) | **`FAIL`** |
| `15/95/29` (`#105` continuous) | `12.791` | `29.92 / 36.73 mHa` | `22.0736 mHa` (`FAIL`) | `25.4400 mHa` (`FAIL`) | **`FAIL`** |

**Key Discovery:** Even on an **ideal** 7-bit/continuous `h1_prime`, 6-bit 1-body has almost zero margin (`19.84 mHa` on `#100` `11/127/37`, failing on `#105` `9/127/48` and `15/95/29` whose `∑|λ_j|` is 9.5% larger) and **directly conflicts with 2-body tree optimization** (2-body SA trees push 1-body up by `+0.87 to +7.79 mHa`). Combined with the verifier's strict global-`brot` rule, 6-bit 1-body provides no safe headroom even if 2-body were solved.

---

## 4. Hardware Safety, Peak RSS & Reproduction

- **Hardware / Compliance:** 100% clean-room Apache-2.0, CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero WSL, `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1`, zero Kaggle uploads, zero access to `guarded.npz` or any external process.
- **Peak RSS (across ALL guarded Python workers in `rss.log`):** **`290,004,992 bytes` (`290.00 MB`)** — strictly under the `300 MB` limit!
- **All artifacts & canonical hashes:** [results.json](results.json).

### Exact Reproduction Commands (from this directory)
```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
g++ -O3 -march=native -shared -static-libgcc -static-libstdc++ givens6.cpp -o givens6.dll
python -B guard.py test1_verifier_atlas.py
python -B guard.py test3_tree_and_1body.py --force
python -B guard.py test3_1body_exact.py
python -B guard.py test2_b127_b95_repair.py 9_127_48 11_127_37 15_95_29
python -B guard.py test2_b127_b95_repair.py 13_127_32 15_127_29 16_127_28 18_95_25
python -B guard.py test4_deep_converge_and_audit.py part1
python -B guard.py test4_deep_converge_and_audit.py deep16
python -B guard.py test4_deep_converge_and_audit.py audit_all
python -B assemble_results.py
```
