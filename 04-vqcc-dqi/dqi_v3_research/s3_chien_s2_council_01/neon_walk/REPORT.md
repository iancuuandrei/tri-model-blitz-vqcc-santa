<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport `neon_walk` — Serviciile de mers S3 E1–E8 și deflația/reconstrucția locatorului pe reperul fix `#76` (`Q <= 889`)

## 1. Verdict executiv

- **Verdict (`VERIFIED`)**: **EXCLUDERE DECISIVĂ LA `Q <= 889` (`net_saved_T = 0`)** pentru înlocuirea izolată a serviciilor de mers S3 E1–E8 și a schemelor de deflație/reconstrucție a locatorului la interfața fizică `#76`.
- Nicio înlocuire verificată nu economisește T la `Q <= 889` (cu atât mai puțin pragul de `>= 500 T` net sau ținta competitivă `> 2017.7902 T` pentru a depăși `304.332 B`). Fiecare direcție examinată intră în una dintre patru clase dovedite:
  1. **Deja prezent în `source76`**: multiplicarea `GF(64)` în 15 CCX (R7) este deja folosită în `tower_inverse.py:kernel(6)` (`0 T` net); inversarea `GF(8)` în 3 CCX este deja implementată *in-place* cu `0` ancile în `lowspace_field.py:inverse_three` la toate cele 73 de situri `GF(64)` din S3, alături de `narrow19` (`19 CCX, 6 aux`), `erase_norm` (`0 T`), `phase_inverse_six` (`4 CCX, 4 aux`) și `phase17` (`17 T, 9 aux`).
  2. **Perete exact de spațiu la `Q = 889` (`entry = 865`, `24` ajutoare libere)**: noua noastră fuziune de colaps al urmei pe numere duale (`Exp 3B`: `(u, T) -> (N, X) -> (C, R) -> phase17`) reduce exact costul unui apel `return_pass.py:stream` de la **`218 T` la `158 T` (`-60 T/apel`, `-960 T` pe cele 16 apeluri din S3, `-1,320 T` pe toate 22 apelurile din `#76`)**, verificat pe porți exacte cu `0` erori și `4,615,875` căi HMR validate — dar cere `45` ajutoare (`Q = 910`, adică `+21 Q` peste `889` și `+10 Q` peste chiar limita de redesenare `Q = 900`). Varianta cu recalculare pentru reducerea spațiului atinge tot `Q = 901` și regresează la `257 T (+39 T/apel)`.
  3. **Regresie în T la `Q = 889`**: fuziunea alternativă cu păstrarea lui `hi + child`, HMR timpuriu pe `lo` și recalcularea celor 6 biți `lo` (`Exp 3C`) încape exact în `Q = 889`, dar costă **`225 T` static (`+7 T/apel`, `+112 T` pe S3)**. Inversarea *in-place* `GF(2^24)` cu plată amânată (`Exp 3D`: `190 T` pe sens / `380 T` dus-întors la `Q = 889`) regresează pe `multi_div` (`k = 3`: `677 T` față de `655 T`, `+22 T/apel`) și pe `r2_early.sequential` (`k = 2`: `753 T` față de `726 T`, `+27 T/apel`), iar diviziunea înainte cu păstrarea normei (`npclose`) regresează cu `+30 / +90 / +150 T` pentru `k = 1, 2, 3`.
  4. **Obstrucții algebrice exacte ale locatorului**: deflația *in-place* pe o singură linie obligă pasul de grad `d <= 2` (`n - 1 <= n + 1 - d`); amânarea cozii (`virtual63`) are rang plin `(2, n-4, n-2)` la toate cele 7 niveluri `i = 0..6` (cu martor explicit de pivot nul `m_{i+1}`); pragul `xform3_polarized` (`m >= 9`) este optim (verificare exhaustivă pe toate $\binom{16}{5} = 4368$ submulțimi pentru `CROSS_R5` și `CROSS_R6_Hermitian`); iar interfața fixă `chien` (`trace_scan.py`) cere toți cei 36 de coeficienți expliciți ai lui `D(X)`.

---

## 2. Distincția epistemică (`CERTIFIED` / `VERIFIED` / `PROJECTED`)

| Etichetă | Semnificație și domeniu exact |
| --- | --- |
| **`CERTIFIED`** | Exclusiv valorile arhivate ale reperului `#76` din `dqi_astra76_grandfusion_q889/RESULTS.json`: `Q = 889`, `325,796` T static, `325,266.92369466147` T taxat, scor `306.231705418 B`, S3 `41,921 + 47,038 = 88,959` T static și `41,921 + 47,005.763743 = 88,926.763743` T taxat. |
| **`VERIFIED`** | Rezultatele reproduse determinist de [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/check.py) sub `python -I -B ..\guard.py check.py` (`7.142 s` intern / `7.488 s` guard, `peak_RSS = 62,124,032 B` << `400 MB`) și salvate în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/receipt.json): reconcilierea disjunctă a întregului S3 din `evidence.zip`, auditul primitivelor `source76` vs. R7 (exhaustiv pe `64 / 4,032 / 4,096` intrări), simularea exactă pe planuri de biți a porților (`X, CX, CCX, CCZ, CZ, SWAP, HMR`) pentru `3A`, `3B`, `3C`, `3D` + control negativ pe **102,400 intrări ponderate `w_k^2` + 14 cazuri istorice (`112` perechi S3)** din `../tmp/dn.npy` (SHA-256 `f352f4f26d1b82c49438c100bf9c4b74104b05f5d1c324a6a6cc96edaed50530` verificat contra `../receipts/fixtures.json`) + **7 martori din `zero_witnesses.json` (`56` perechi S3)** + **7 cazuri limită forțate** (`u = 0`, `T = 0`, `scalar != 0`, martorul `moments.json`), plus verificările algebrice și exhaustive (`4,368` submulțimi) ale obstrucțiilor locatorului. |
| **`PROJECTED`** | Orice cifră condițională privind economii potențiale dacă ar fi disponibil spațiu global suplimentar (de ex. `-960 T` în S3 / `-1,320 T` global pentru `Exp 3B` dacă ar fi eliberați `>= 21` qubiți global) — **nu este eligibilă** la `Q <= 889` și nu este revendicată ca economie. Nicio construcție `.kmb` și nicio rulare a verificatorului oficial nu au fost efectuate (`build: false`). |

---

## 3. Registrul disjunct exact S3 în `#76` (`VERIFIED` din `evidence.zip`)

Ambele etape S3 (`converter` și `converter_return`) intră la `865 Q`, ating exact `peak = 889 Q` (`24` qubiți liberi) și ies la `865 Q`. Totalul S3 se reconciliază exact fără suprapuneri la `42,194 - 273 (post-procesare jet) + 47,038 = 88,959` T static (`88,926.763743` T taxat, primă de retur `5,117` T static / `5,084.763743` T taxat):

| Categorie disjunctă S3 | Locație exactă `source76` | Înainte (`converter`) | Retur (`converter_return`) | Total static T |
| --- | --- | ---: | ---: | ---: |
| Servicii mers `fwalk_unified` (`W1`–`W9`) | `polarized_gf16_kernels.py:1190-1309`, `return_pass.py`, `emit_pairwalk.py`, `fused_cell.py` | `12,440` | `13,424` | **`25,864`** |
| Celule terminale Hermite (`W10` + `fused0` + `top_trace`) | `final_cells_fused0`, `r2_early.py:sequential`, `converter.py` | `2,445`* | `6,480` (`5,808 + 672`) | **`8,925`** |
| `direct_cross` (`i = 0..7`) | `polarized_gf16_kernels.py:1212, 1245` | `6,600` | `6,600` | `13,200` |
| `locator_xform_c` (`xform(c, r, B)`) | `polarized_gf16_kernels.py:1199, 1256` | `6,048` | `6,048` | `12,096` |
| `xform3_polarized` (`i = 0..3`) | `polarized_gf16_kernels.py:1217, 1235` | `5,520` | `5,520` | `11,040` |
| `locator_xform_e` (`xform(e, q, c)`) | `polarized_gf16_kernels.py:1213, 1224, 1238, 1244` | `3,276` | `3,276` | `6,552` |
| Bordură și scalar de vârf | `converter` / `converter_return` (în afara `fwalk_unified`) | `2,154` | `2,240` | `4,394` |
| `centre_outer154` | `polarized_gf16_kernels.py` (`outer2x2_gf12_154`) | `1,904` | `1,904` | `3,808` |
| `payload_xform_tail` (`i = 4..7`) | `polarized_gf16_kernels.py:1222, 1241` | `1,344` | `1,344` | `2,688` |
| `leaf_div` | `leaf_schedule.py:leaf_div`, `phase6.py` | `190` | `202` | `392` |
| **Total S3 (reconciliat exact)** | | **`41,921`** | **`47,038`** | **`88,959`** |

*\*`final_cells_fwd`: `366` (`fused0`) + `2,352` (`1..7` brut) `- 273` (post-procesare `jet.json`) = `2,445 T`. Remarcă: `W10` (`r2_early.sequential`: `8 × 726 = 5,808 T`) + `top_trace` (`672 T`) explică singure `4,035 T` (`78.9%`) din prima totală de retur S3 (`5,117 T`).*

Defalcarea serviciilor de mers `W1`–`W10` (`25,864 + 5,808 = 31,672 T`):
- **Înainte (`12,440 T`)**: `W1 divide_deferred` (`8 × 289 = 2,312`), `W2 multi_div` (`8 × 655 = 5,240`), `W3 source_return` (`9 × 99 = 891`), `W4 source_to_payloads` (`7 × 571 = 3,997`).
- **Retur (`13,424 + 5,808 = 19,232 T`)**: `W5 restore_divide` (`7 × 557 = 3,899`), `W6 restore_divide_fused0` (`1 × 557 = 557`), `W7 source_reentry` (`8 × 289 = 2,312`), `W8 return_pass.restore` (`8 × (297 + 218) = 4,120`), `W9 return_pass.single` (`8 × (99 + 218) = 2,536`), `W10 r2_early.sequential` (`8 × 726 = 5,808`).

---

## 4. Auditul metodelor deja prezente (`Exp 2`, `VERIFIED`)

| Primitivă propusă / evaluată | Stare în `source76` | Verificare exactă (`check.py`) | Impact net la `Q <= 889` |
| --- | --- | --- | --- |
| **R7 15-CCX `GF(64)` mult** (`pair_council_07/neon_tower/gf_gates.py:GF64_TERMS`) | **DEJA PREZENT** în `tower_inverse.py:kernel(6)` (`total rank 15`, 5 locuri $\mathbb{P}^1(\mathrm{GF}(4))$) | Verificat exhaustiv pe toate `4,096` perechile `(a, b)` | **`0 T`** |
| **R7 `inv8_wire` (3 CCX, `+3 aux`, HMR `0 T`)** | **DEJA PREZENT** în variantă superioară *in-place*: `lowspace_field.py:inverse_three` (`3 CCX, 0 aux`) la toate 73 de situri `GF(64)` din S3 (`48` `nested_norm_inverse` + `16` `stream` + `8` `npclose` + `1` `leaf_div/phase6`) | La `72/73` situri, `erase_norm` costă deja `0 T`. La singurul sit cu copil reținut (`leaf_div` retur, `leaf_schedule.py:15,52`), `s` (`12 Q`) este alocat înainte de `phase6.phase` (`entry = 877`), iar `phase6` alocă `norm` (`6 Q -> 883`), lăsând **doar `6` qubiți liberi** (exact `narrow19 -> Q = 889`). `inv8_wire` cere `+3 Q -> Q = 892` (depășește `889`) și chiar la `Q = 892` ar economisi maxim **`2 T`** (înlăturând un singur `retire_child.retire`). | **Ineligibil (`Q = 892`), max `2 T`** |
| **R7 `inv64_wire`** (`compact=False`: `21 T, 12 aux`; `compact=True`: `27 T, 9 aux`) | **STRICT DOMINAT** de `kernel19.py:narrow19` (**`19 CCX, 6 aux`**) | `narrow19` verificat exhaustiv pe toate `64` intrările cu `0` erori HMR și `peak = 6 aux` (`Q = 889`). R7 costă `+2 T / +6 Q` (`Q = 895`) sau `+8 T / +3 Q` (`Q = 892`). | **Regresie (`+2..+8 T` și `Q = 892..895`)** |
| **`phase_inverse_six` & `phase17`** | **DEJA PREZENTE** în `scalar_inverse_phase.py` (`4 CCX, 4 aux`) și `phase17_component.py` (`17 T, 9 aux`) | Verificate exhaustiv: `phase_inverse_six` pe toate `4,032` perechile `(x, cm != 0)` (`0` erori); `phase17` pe toate `4,096` perechile (`36,864` căi HMR, `0` erori). | **`0 T`** (deja în `#76`) |
| **Alte optimizări deja incluse în `#76`** | `xform3_polarized`, `fused0` fwd, `outer2x2_gf12_154`, `leaf_div`, `pair67`, `held_pencil`, `transitions63`, `jet_macros`, `held_mask_timing`, `phase_lift`, `return_pass.stream`, `r2_early.sequential` | Confirmate direct în `source76` și `evidence.zip` | **`0 T`** (evităm dubla contabilizare) |

---

## 5. Rezultatele experimentelor pe porți exacte (`Exp 3A–3D`, `VERIFIED`)

**Cohorta de test (`VERIFIED`)**:
- `102,400` eșantioane ponderate `w_k^2` din `../tmp/dn.npy` (`seed = 0x76D310 = 7787280`, SHA-256 `f352f4f26d1b82c49438c100bf9c4b74104b05f5d1c324a6a6cc96edaed50530` verificat exact contra `../receipts/fixtures.json`; `102,373` pe scară originală non-monică, normalizate exact cu `I[D[-1]]`; `0` singularități S3 pe toate cele `102,400` cazuri);
- `14` cazuri istorice din `../tmp/dn.npy[102400:102414]` (toate `14` non-monice pe scara originală, `14 × 8 = 112` perechi S3 E1–E8, `0` singularități la locurile `#76`);
- `7` martori de slot din `council/chair/zero_witnesses.json` (`56` perechi S3, `0` singularități S3);
- `7` cazuri limită forțate (`u = 0` cu măști nenule, `u = 0, T = 0, scalar != 0`, `u = 1`, `u = 4096`, cuvinte din `rank_loss_witness` în `moments.json`).
- Total perechi reale/martor/limită simulate la nivel de poartă: **`102,575` (`102,400 + 175`)**.

| Exp | Circuit / fuziune testată | T static / apel | T taxat mediu / apel | $\Delta$T față de `#76` | Ajutoare / `peak_Q` | Erori fază / HMR | Căi HMR verificate | Eligibil `Q <= 889` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`3A`** | Reper `#76`: `return_pass.py:stream` | `218` | `217.703125` | `0` | `24` / **`889`** | `0` / `0` | `12,514,150` | Reper |
| **`3B`** | **Nou: Colaps al urmei pe numere duale** `(u,T) -> (N,X) [99] -> (C,R) [42] -> phase17 [17]` | **`158`** | **`158.0`** | **`-60` / apel** (`-960` S3, `-1,320` total) | `45` / **`910`** (`+21 Q`) | `0` / `0` | `4,615,875` | **NU** (`Q = 910 > 900`) |
| **`3B-neg`** | Control negativ (`3B` fără 1 termen HMR din `dual99`, `1,024` shots) | `158` | — | — | `45` / `910` | `0` / **`230` erori** | — | Confirmă detectorul HMR |
| **`3B-rec`** | Varianta `3B` cu recalculare `(N, X)` pentru eliberare spațiu | `257` | `257.0` | **`+39` / apel** | `36` / `901` (`+12 Q`) | — | — | **NU** (regresie T și `Q = 901`) |
| **`3C`** | Alternativă `Q = 889`: păstrare `hi + child`, HMR timpuriu pe `lo`, `phase_lift` (`42+70`), recalculare 6 biți `lo` (`30 T`) | `225` | `224.703125` | **`+7` / apel** (`+112` S3) | `24` / **`889`** | `0` / `0` | `12,206,425` | **NU** (regresie `+7 T`) |
| **`3D`** | Inversare *in-place* `GF(2^24)` amânată `inv24_190` (`4,096 + 175` shots) | `190` / sens (`380` RT) | — | `+22` pe `multi_div` (`k=3`), `+27` pe `sequential` (`k=2`) | `24` / **`889`** | `0` / `0` | `555,230` | **NU** (regresie; rentabil doar la `k >= 4`) |

### Detalierea identității `Exp 3B` și motivul exact al blocajului la `Q = 889`
Identitatea algebrică exactă (valabilă inclusiv la $u = 0$ și măști nule):
$$\bigoplus_{k=1}^{r} \langle m_k, t_k \cdot \mathrm{inv}_0(u)\rangle \;\oplus\; \langle s, \mathrm{inv}_0(N_{12}(u))\rangle \;=\; \mathrm{Tr}_{12}\!\left((T_0 c \oplus T_1 a \oplus \sigma)\cdot \mathrm{inv}_0(N_{12}(a, c))\right) \;=\; \mathrm{Tr}_6\!\left(R \cdot \mathrm{inv}_0(C)\right),$$
unde $T = \bigoplus_k \mu(m_k) t_k$ și $\sigma = \mu_{12}(s)$ sunt liniar-clasice (`0 T`), iar transformările `(a + \varepsilon T_0)(c + \varepsilon T_1)` în $\mathrm{GF}(2^{12})[\varepsilon]/(\varepsilon^2)$ (`99 CCX`) și `(N_0 + \varepsilon X_0)(N_1 + \varepsilon X_1)` în $\mathrm{GF}(64)[\varepsilon]/(\varepsilon^2)$ (`42 CCX`) sunt pur biliniare, astfel încât toate cele `36` ancile `(N, X, C, R)` se șterg prin HMR cu **`0 T`**. Costul total este exact `99 + 42 + 17 = 158 T` (eliminând complet și garda `19 T` din `stream`). Însă `phase17(C, R)` cere simultan live `(N, X)` (`24 Q`, necesari pentru plata HMR a lui `(C, R)` cu `0 T`), `(C, R)` (`12 Q`) și cei `9` auxiliari ai lui `phase17` = **`45` ajutoare (`Q = 865 + 45 = 910`)**.

Alte variante testate/excluse la `Q <= 889`:
- Păstrarea lui `C` intact + `w3` pe 3 fire: `227 T` (`+9 T/apel`) și `Q = 892`.
- Diviziune înainte cu păstrarea normei (`npclose`): `76 + 144k` vs. `106 + 84k` (`+30, +90, +150 T` pentru `k = 1, 2, 3`).
- `fused0` pe retur la `i = 0`: `Be_0 = q_0 * s_0` ocupă exact aceleași `24` fire ca `q_0`, materializarea lui `s_0 = 1 + (q_top + theta) r_0` consumă toate cele `24` ajutoare fără a lăsa spațiu pentru diviziune, iar chiar neconstrâns nu ar putea economisi mai mult de `352 T < 500 T`.

---

## 6. Obstrucțiile deflației și reconstrucției locatorului (`Exp 4`, `VERIFIED`)

1. **Deflație pe o singură linie cu pas de grad `d` (`d <= 2`)**: pentru $\deg A = n$, $\deg B = n-1$, $\deg M = d$, câtul $(A + RB)/M$ are grad $n - 2$ ($n - 1$ cuvinte), dar coada disponibilă `A[d:]` are $n + 1 - d$ cuvinte. Condiția *in-place* $n - 1 \le n + 1 - d$ echivalează cu **`d <= 2`** (deficit de `2` cuvinte la `d = 4` și `4` cuvinte la `d = 6`). Compoziția pe $k$ pași în matrice $2 \times 2$ cere `240 Q` ($k=2$) sau `432 Q` ($k=4$) față de `24 Q` disponibili, iar nivelurile intermediare necesită oricum polinoamele $c_j$ pentru deflația sarcinilor utile și `direct_cross`.
2. **Amânarea cozii (`virtual63`)**: verificat pe toate cele `7` niveluri ne-frunză $i = 0 \dots 6$ că `(next_pivot_rank, tail_rank, joint_rank) = (2, n - 4, n - 2)` cu martor explicit $m_{i+1}$ de pivot următor nul și coadă complet nenulă; amânarea împinge vârful la `913 Q`.
3. **Optimalitatea pragului `xform3_polarized` (`m >= 9`)**: verificarea exhaustivă pe toate $\binom{16}{5} = 4,368$ submulțimi de 5 puncte din $\mathrm{GF}(16)$ demonstrează `dim(Qu(a + p b)) = 16` pentru `CROSS_R5` pentru orice $m \ge 5$ (și `12` la $m = 3$), deci `95m + 240 > 126m` la orice $m \in \{3, 5, 7\}$. Pentru `CROSS_R6_Hermitian`, `dim = 8` (`MC = 12`) dă `105m + 180 > 126m` la $m = 7$ (`915 > 882`) și este strict mai slab decât `R5` la $m \ge 9$. Legea de conservare polarizată (`THEOREM_POLARIZED_GF16_R5.md`, Teorema 2: $R_{\text{pol}} + \mathrm{MC}(Q_g) \ge R_{\text{bil}}$) blochează înlocuirile unilaterale ale `xform(c, r, B)` (`12,096 T`) și `xform(e, q, c)` (`6,552 T`).
4. **Interfața fixă `chien`**: păstrarea perechii `(A, B)` în formă deflatată peste `chien` este blocată deoarece `trace_scan.py` necesită explicit cei `36` de coeficienți ai lui `D(X)` pentru FFT-ul aditiv, iar menținerea simultană a lui `D` și a cadrelor deflatate `(r_i, q_i)` necesită `+384 Q` (`Q = 1,249`).

---

## 7. Limite explicite și direcții deschise în afara acestei piste

- **Limite ale verificării**: nu s-a construit niciun fișier `.kmb` și nu s-a rulat verificatorul oficial (interzise de `BRIEF.md`). Simulările de porți au testat direct apelurile izolate S3 (`stream`, `dual_trace`, `keep_hi_225`, `inv24_190`, `narrow19`, `phase17`, `phase_inverse_six`) pe operanzii reali ai mersului S3 din `../tmp/dn.npy` (102,400 ponderate + 14 istorice) + `zero_witnesses.json` + cazuri limită, fără recompilarea globală a întregului circuit `#76`.
- **Ce ar mai putea mișca S3 în alte piste ale consiliului**:
  - Nu modificările locale de servicii de mers E1–E8 la `Q = 889` (acestea sunt închise decisiv).
  - Singurele suprafețe neblocate aici sunt: (a) eliberarea globală a `>= 21` qubiți la intrarea S3 (care ar debloca instant `Exp 3B` pentru `-960 T` în S3 / `-1,320 T` în întregul circuit, tot sub `2,018 T`), sau (b) o redesenare structurală a blocurilor mari din S3 (`direct_cross` `13,200 T`, `locator_xform_c` `12,096 T`, `xform3_polarized` `11,040 T`, `W10 r2_early.sequential` `5,808 T`) combinată cu schimbări de interfață S2/Chien.

---

## 8. Reproductibilitate

- Script determinist: [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/check.py) (Apache-2.0)
- Recipisă din rularea verificată (`7.142 s` / guard `7.488 s`, `peak_RSS = 62,124,032 B`): [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/receipt.json)
- Predare structurată: [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_walk/handoff.json)
