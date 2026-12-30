<!-- SPDX-License-Identifier: Apache-2.0 -->
# S1, Terminal și S2 Retur · Audit de obstrucții, transplant și micro-înlocuire la `Q <= 889` (`neon_s2`)

## 1. Rezumat executiv și verdict epistemic

**Verdict principal: excludere netă pentru o înlocuire cu `>= 500 T` net la `Q <= 889` pe retururile S1, Terminal și S2 în arhitectura `#76`**, însoțită de **o micro-înlocuire reală, complet verificată la nivel de poartă** (`retire_flag_opt` pentru `source76/seam76.py:retire_flag`, `-1,75 T` medie / `-7 T` static / `-42` biți HMR pe cele 7 apeluri la `Q = 889`), **explicit sub pragul de revizuire de 500 T și fără credit de build**.

Distincție epistemică strictă:
- **CERTIFIED** (exclusiv arhiva `#76`, `dqi_astra76_grandfusion_q889/RESULTS.json`): `Q = 889`, `325.796` T static (`326.113` brut înainte de post-pass `-317`), `325.266,92369466147` T mediu taxat/shot, scor oficial `306,231705418 B`, prime medii de retur `4.614,801885 T` (S1), `870,387555 T` (Terminal), `8.379,930104 T` (S2).
- **VERIFIED** (verificat determinist prin `python -I -B ..\guard.py check.py` -> `receipt.json`, `5,1 s`, `194,3 MB` RSS `< 400 MB`):
  1. Recensământul complet pe apeluri al returului `#76` din `evidence.zip` (`calls.json`, `fusion_counts.json`, `inverse20.json`).
  2. Reluarea exactă a tuturor celor **33 de închideri S2** pe `../tmp/dn.npy` (`102.400` eșantioane ponderate `w_k^2` + `14` cazuri istorice = `102.414` traiectorii, **`3.379.662` tranziții**, SHA-256 `f352f4f2...50530` verificat față de `../receipts/fixtures.json`, `0` erori de normă și `0` erori de rest pe toate cazurile regulate și pe cele `128.753` + `14` tranziții singulare `d = 0`).
  3. Obstrucția exactă **Griesmer** pentru HMR parțial al normei `N_12(source)` în `npclose.py` (verificată exhaustiv pe toate cele `4.095` măști nenule ale `N_12`, rang polar exact `d = 12`, `g(k, 12)` strict net-negativ pentru orice `k = 1..12`).
  4. Legea de conservare a înmulțirii polarizate verificată exhaustiv pe martorul `#76` `CROSS_GF16_5` (`256/256` perechi), obstrucția turnurilor de subcorpuri (`24->12->6` minim unic la `338 T`) și fuziunea Pas 1 + Pas 2 (`Q = 901`, `143 > 141 T`).
  5. Limitele de spațiu-vs-T pentru `inv6` (`reduced17` DP `>= 17` fire / `11` lucru; `narrow19` `post0` 10-fire `null_dim = 0`, rang polar `{2:6, 3:15, 4:42}`, `0/10` reduceri pe 9 fire; căutare mod-null pe 11 fire blocată la `R = 10` = `19 T`) și tabelul exact al deficitelor de qubiți/T pentru transplant din `pair_council_04..07` și din primitive interne `#76`.
  6. Programarea dinamică exactă pe arbori HMR multi-nivel pentru operațiile de zero/flag pe 24 biți (`zero20`, `zero24`, `zero_xor`, `erase_zero_flag` dovedite optime globale; `retire_flag` la `H = 12` optimizat exact de la `13,50 T` la `13,25 T` cu 1 bit HMR în loc de 7) + simulare reversibilă la nivel de poartă (`BitPlaneSim`) pentru `retire_flag_opt` pe **toate cele `2^24 = 16.777.216` intrări × toate cele 3 ramuri HMR accesibile (`50.331.648` evaluări)**, `102.400 × 3` round-trip-uri `forward + cswap + return`, și control negativ (`8.192/8.192` erori de fază prinse).
- **PROJECTED** (condiționat de reconstrucția completă a circuitului `#76`, neexecutată): integrarea `retire_flag_opt` în cele 7 apeluri `seam76.retire_flag` din `extract_return` ar reduce circuitul cu `-1,75 T` mediu (`-7 T` static, `-42` biți HMR) la `Q = 889` (`325.265,17 T` vs `325.266,92 T`), de `> 1.150×` sub ținta `> 2.017,79 T` (`304,332 B`) și sub pragul de `500 T`.

---

## 2. Recensământul exact al returului `#76` (`CERTIFIED` / `VERIFIED`)

| Etapă / Familie de apeluri | Sursă `#76` | Apeluri | T static (`calls.json` pre-postpass) | T mediu oficial (`RESULTS.json`) | Vârf Q |
|---|---|---:|---:|---:|---:|
| `extract` (dus) | `confluent_ext.py:prefix` | 1 | 55.213 (`55.212` post) | 55.212,00 | 889 |
| `extract_return` (retur S1) | `confluent_ext.py:closing` | 1 | 59.973 (`59.972` post) | 59.826,80 (primă `+4.614,80`) | 889 |
| `terminal` (dus) | `endnode.py:SeqEnd.forward` | 1 | 6.365 (`6.323` post) | 6.323,00 | 889 |
| `terminal_return` (retur Terminal) | `endnode.py:SeqEnd.reverse` | 1 | 7.222 | 7.193,39 (primă `+870,39`) | 889 |
| `synthesis` (dus S2) | `fused_crt_synthesis.py` | 33 pași | 27.720 | 27.720,00 | 889 |
| `synthesis_return` (retur S2) | `fused_crt_synthesis.py` + `npclose.py` | 33 pași | 36.102 (primă `+8.382`) | 36.099,93 (primă `+8.379,93`) | 889 |
| `npclose._body` (S2 + Converter) | `stack/code/npclose.py` | 41 (`33 + 8`) | 13.858 (`41 × 338`) | ~13.855,44 | 889 |
| `r2_early.sequential` (Converter ret) | `r2_early.py:sequential` | 8 | 5.808 (`8 × 726`, incl. 8 `npclose`) | — | 889 |
| `return_pass.stream` (S1 + Conv) | `return_pass.py:stream` | 22 (`6 + 16`) | 4.796 (`22 × 218`) | ~4.789,47 | 888–889 |
| `s1_dual.finish` (S1 ret `a=7..16`) | `s1_dual.py:finish` | 10 (`2×293 + 8×294`) | 2.938 | ~2.935 | 889 |
| `phase6.phase` (`inverse_closed`) | `phase6.py:phase` | 15 (`14 + 1`) | 1.140 (`15 × 76`) | 1.140 | 889 |
| `kernel19.narrow19` (`inv6`) | `kernel19.py:narrow19` | 195 | 3.705 (`195 × 19`) | 3.705 | 889 |
| `phase_inverse_six` (`4 T` cond) | `scalar_inverse_phase.py` | 75 | 300 (`75 × 4`) | ~295,31 | 889 |
| Toată logica zero/flag (întreg `#76`) | `seam76`, `terminal67`, `ripple22`, `Tail` | — | **904** (`224` `retire_flag`, `175` `zero20`, `48` `zero24`, rest) | ~725 | 888–889 |

Observație structurală imediată (**VERIFIED**): întreaga logică zero/flag din tot circuitul `#76` (inclusiv dus + retur pe S1 și Terminal) totalizează doar **904 T static (~725 T mediu)**, iar `cswap(E, W1, carry)` are rang pătratic exact `24` (`24 T/nod`), excluzând a priori economii `>= 500 T` doar din flaguri.

---

## 3. Excluderi structurale pe returul S2 (`npclose.py` și `FusedCRTSynthesis`)

### 3.1. Validare pe cohorta reală `../tmp/dn.npy` (`VERIFIED`)
Pe fixture-ul verificat (`SHA-256 = f352f4f26d1b82c49438c100bf9c4b74104b05f5d1c324a6a6cc96edaed50530`, `102.400` traiectorii ponderate `w_k^2` + `14` cazuri istorice = `102.414` traiectorii), reluarea tuturor celor 33 de închideri S2 (`3.379.662` tranziții) confirmă:
- **Tranziții singulare `d = 0`**: exact `128.753` în cohorta ponderată (identic cu `RETUR.md`) și `14` în cazurile istorice (plus cei `7` martori din `zero_witnesses.json` pe sloturile `19, 21, 23, 25, 27, 29, 31`).
- **Invarianți `inv0`**: `N_12(d) = 0 <=> d = 0` (`0` excepții), `N_6(N_12(d)) = 0 <=> d = 0` (`0` excepții pe toate cele `4.096` elemente), și `0` erori de rest atât pe tranzițiile regulate cât și pe cele singulare.

### 3.2. Epuizarea turnurilor de subcorpuri pentru închiderea `GF(2^24)` la `Q <= 889` (`VERIFIED`)
În `npclose.py`, intrarea are `865` qubiți ocupați (`24` liberi până la `889`). Comparând toate turnurile de normă pentru `v <- v / s`:
- `24 -> 12` direct: `99 + 42 + 64 + 84 + 42 + (17..27) >= 348 T`.
- **`24 -> 12 -> 6` (`npclose.py`)**: `99 + 42 + 84 + 15 + 19 + 60 + 15 + 4 = 338 T` (**minim unic** la `Q <= 889`).
- `24 -> 12 -> 6 -> 3`: `99 + 42 + 84 + 15 + 36 + 3 + 48 + 15 + 15 + 6 = 363 T`.
- `24 -> 12 -> 4`: `>= 368 T` și depășește `Q = 889`.
- `24 -> 8 -> 4`: `> 400 T` (înmulțirile cubice peste `GF(2^8)` penalizează pasul de scalare).

### 3.3. Obstrucția Griesmer pentru HMR parțial pe `norm = N_12(source)` (`VERIFIED`)
Pentru a economisi cele `15 T` (recalcularea lui `C = N_6(N)` la Pas 6, necesită `+6` qubiți -> `Q = 895`) sau `19 T` (transplant `divide_opt_retained` cu `C` și `w3` reținuți, necesită `+9` qubiți -> `Q = 898`, adică `-779 T` pe 41 apeluri), o idee naturală este **HMR parțial pe `k` biți ai lui `norm`** după Pas 3 pentru a elibera `k` qubiți, plătind măștile din Pas 3 (`scaled` pe `N v_0`) pe cei `k` biți eliminați.

**Teoremă de obstrucție (verificată exhaustiv în `check.py`):**
1. Pentru toate cele `2^12 - 1 = 4.095` măști nenule `m` ale lui `N_12(s_0, s_1) = s_0^2 + s_0 s_1 + 2048 s_1^2`, forma biliniară `<m, s_0 s_1>` are rang antisimetric exact `24`, deci rang polar (număr minim de porți AND) exact **`d = 12`**.
2. Prin urmare, orice subspațiu de dimensiune `k` al lui `N_12(source)` ce trebuie reconstruit/plătit la Pas 7 induce un cod binar `[L, k, d = 12]` peste porțile AND, guvernat de **limita Griesmer** `L >= g(k, 12) = sum_{i=0}^{k-1} ceil(12 / 2^i)`:
   - `k = 3` (pentru `w3`, economisește cel mult `2 T`): `g(3, 12) = 21 > 2` (net `+19 T`).
   - `k = 6` (pentru `C`, economisește cel mult `15 T`): `g(6, 12) = 25 > 15` (net `+10 T`).
   - `k = 9` (pentru `divide_opt_retained`, economisește cel mult `19 T`): `g(9, 12) = 28 > 19` (net `+9 T`).
   - Pentru **toți** `k in {1..12}`, `g(k, 12)` depășește strict economia maximă realizabilă în `npclose.py`.

### 3.4. Partajarea controalelor neliniare (`FusedCRTSynthesis`, `two_scales`, `four_scales`, Pas 1+2, `phase_inverse_six`) (`VERIFIED`)
- **Evaluările CRT S2 (`594 × 42 = 24.948 T`, dus și retur)** și **scalările unilaterale `1 × K`** din `npclose.py` (`two_scales` `84 T`, `four_scales` `60 T`) și `endnode.py` (`PA`/`PB`, `132 × 84`): legea de conservare a înmulțirii polarizate (`R_pol + MC(Q_u) = R_bil`: `GF(4): 2+1=3`, `GF(8): 4+2=6`, `GF(16): 5+4=9`, martorul `CROSS_GF16_5` verificat pe toate `256/256` perechi) blochează strict orice câștig polarizat atât pe `M = 1` polinom `P(x)` în CRT (`45r + 80 > 42r`), cât și pe loturi unilaterale `1 × K` (`(R_pol + MC(Q_u))K + MC(Q_g) > R_bil K`). Căutarea flip-graph ne-biliniară pe `GF(4)` (`K = 2, 3, 4`) rămâne blocată la `3K = 6, 9, 12`.
- **Fuziunea Pas 1 (`conj(s)*v`, 99 T) + Pas 2 (`N_12(s)`, 42 T) în `npclose.py`**: blocată dublu — atât de vârful de qubiți (`865 + 24 + 12 = 901 > 889`), cât și de costul polarizat `GF(16)` (`55 + 44 + 44 = 143 > 141 T`).
- **`phase_inverse_six` (`75` apeluri = `300 T` static) și faza directă `Tr(1 / N_6(lo, hi))` (`34` apeluri × `19 T` = `646 T`)**: certificatul `#76` (`4` AND + `2` CZ, mod `0x43`) verificat `64/64` are grad ANF 5 (`x_1 x_2 x_3 x_4 x_5`) cu toți cei 6 termeni de grad 4 divizibili prin `x_5`; toate cele 10 perechi de plane din `span(x_1..x_4)` pentru o realizare paralelă `3`-AND + CZ au eșuat (`0/10` SAT; și chiar un ipotetic `3 T` ar economisi doar `73,8 T`). Faza directă pe 12 variabile `Tr(1 / N_6(lo, hi))` are grad ANF **10** cu **`1.891` termeni ANF**, fără structură de grad mic exploatabilă sub `19 T`.

---

## 4. Excluderi S1 / Terminal / Converter și auditul de transplant (`VERIFIED`)

### 4.1. Frontiera exactă spațiu-vs-T pentru `inv6` (`reduced17` vs `narrow19`, 195 apeluri)
- **`reduced17.py` (`G17`, `17 T` = `6` raw + `3` inv3 + `8` final)**: DP exact pe toate cele `256` stări de planificare demonstrează un minim de **`17` fire live** (`6` intrări + **`11` qubiți de lucru**), confirmând că `reduced17.py` este strâns și are un deficit de **`+5` qubiți** față de bugetul de `6` qubiți de lucru al `narrow19` (`Q = 894 > 889`).
- **`narrow19.py` (`19 T`, `6` qubiți de lucru)**:
  - Subspațiul de 10 fire `post0` (după retragerea lui `x_0, x_1` înainte de `inv3`) are **`null_dim = 0`** (toate cele 45 produse pătratice sunt independente mod liniar) și histograma exactă de rang polar `{2: 6, 3: 15, 4: 42}` (suma greutăților `225`, limită inferioară imediată `L >= 8` pentru stratul final).
  - Niciuna dintre cele `10` proiecții pe `9` fire (`5` qubiți de lucru) nu acoperă `(aW, bW)` (`0/10`).
  - Pe toate cele 3 superspații pe `11` fire ale lui `post0` (`post0 + x0`, `post0 + x1`, `post0 + (x0^x1)`, compatibile cu scratch-ul de 1 qubit al lui `norm_zero_payment.at_inverse` și având `null_dim = 6`), căutarea flip-graph cu mutări `plus` și injecții `null_q` (`~300.000` flip-uri) a rămas blocată la `R = 10` (`19 T`).

### 4.2. Tabel complet de transplant (`pair_council_04..07` și primitive interne `#76`)

| Sursă (primitivă / reordonare) | Țintă în `#76` | T bază | T candidat | Ancile bază -> cand | Verdict (`VERIFIED`) |
|---|---|---:|---:|---:|---|
| `pair_council_07/neon_tower/gf_gates.py:inv64_wire` | `kernel19.narrow19` (195×) | 19 | 21 (12 anc) / 27 (9 anc) | 6 -> 9..12 | **Dominat** (`+2..+8 T`, `+3..+6 Q`) |
| `pair_council_07/neon_tower/gf_gates.py:scale12_by_6_inplace` | `npclose.py:four_scales` | 60 | 60 (`2×30`) | 6 -> 6 | **Egalitate exactă** (`0 T`) |
| `pair_council_07/neon_h/bit_ops.py:inv_alloc/inv_erase` | `lift64` / `nested_norm_inverse` (115×) | 63–64 | 120 | 12–13 -> 27 | **Exclus** (`+56 T`, `Q = 892 > 889`) |
| `pair_council_07/neon_h/bit_ops.py:low_bit`, `chair/series7.py`, `shift_moments.py` | Capete CRT `#76` S1/S2 | — | 6.174 | 0 -> 0 | **Incompatibil** (reprezentare Hankel `(S,D)` vs capete confluente `#76`) |
| `source76/polarized_gf16_kernels.py:divide_opt_retained` | `npclose.py` (41×) | 338 | 319 | 24 -> 33 | **Exclus Q + Griesmer** (`Q = 898 > 889`; `g(9,12) = 28 > 19`) |
| `source76/retire_child.py` (reținere `w3`) | `s1_dual.finish` (10×) / `stream` (22×) / `npclose` (41×) | 294 / 218 / 338 | 292 / 216 / 336 | 24 -> 26..27 | **Exclus Q** (`Q = 892 / 891..892 / 892 > 889`) |
| `source76/lift64.py:inverse12` (`63 T`) | `nested_norm_inverse` / `last_return_retained_norm` (71× la `865`) | 64 | 63 | 12 -> 13 | **Exclus Q** (`Q = 890 > 889` cu 1 qubit) |
| `source76/reduced17.py` (`17 T`) | `kernel19.narrow19` (195×) | 19 | 17 | 6 -> 11 | **Exclus Q** (DP `>= 11` lucru -> `Q = 894 > 889`) |
| `r2_early.py:sequential` (inversare `s` întâi / `npclose` amânat / reținere `inv`) | `r2_early.py:sequential` (8×) | 726 | 753 / 756 / Q=901 | 24 -> 24 / 24 / 36 | **Exclus** (`+27 T`, `+30 T`, sau `Q = 901 > 889`) |
| `carry_flip.py:reverse` (împărțire înainte de inversare) | `carry_flip.py:reverse` (13×) | 803 | 997 | 24 -> 24 | **Exclus** (`+194 T`: `4×84` depășește `1×84 + 4×99`) |
| `inverse_closed` în stil `npclose` | `inverse_closed` (14×) | 266 | 308 | 24 -> 24 | **Exclus** (`+42 T`: `N(s_orig) != N(s_inv)`, necesită `phase_inv12`) |
| `endnode.py`: reutilizare `z32` / handoff `norm(heads[32])` peste `F1` | `SeqEnd.reverse` | 23,5 / 42 | 0 / 11 | 22 -> 23 / 34 | **Exclus Q** (`Q = 890 > 889`, `Q = 900 > 889`) |

---

## 5. Optimizare exactă pe logica zero/flag și micro-înlocuirea `retire_flag_opt` (`VERIFIED`)

### 5.1. Programare dinamică exactă pe arbori HMR multi-nivel (`n = 24`)
Modelând toate schemele reversibile pe `n = 24` intrări cu `H` qubiți auxiliari curați (incluși arbori HMR multi-nivel și intrări nemăsurate / singletons):
- **`zero_xor(24, H)`**: `H = 22 -> 23,00 T` (`Tail.zero_xor`, optim), `H = 21 -> 23,50 T` (`ripple22.zero24`, optim), `H = 20 -> 24,00 T` (`terminal67.zero20`, optim; un singur partial de 4 biți obține același `24,00 T` cu 1 bit HMR în loc de 2).
- **`zero_phase(24, H)` (cu HMR exterior `prob = 1/2`)**: `H = 21 -> 11,00 T` (`Tail.erase_zero_flag`, optim), `H = 11 -> 13,50 T` (`1` partial de 12 biți + `12` singletons, `1` bit HMR), iar la **`H = 12`** (`seam76.py:retire_flag`, intrare `878 -> 877` după `HMR(E)`, `12` auxiliari liberi până la `889`):
  - **Baseline `#76` (`seam76.py:retire_flag`)**: 7 grupuri măsurate `(3,3,3,3,4,4,4)` -> `32 T` static, **`13,50 T` mediu**, `7` biți HMR interni, vârf `Q = 888`.
  - **Optim global `retire_flag_opt` (`('part', (11,), 13, ('direct', 14))`)**: **1 singur partial măsurat `z = AND(word[0:11])`** (`10 T`, vârf `877+1+9 = 887`), apoi **`_phase([z, *word[11:24]])`** pe `14` controale (`12 T`, vârf **`877+1+11 = 889`**), apoi `HMR(z)` (`1` bit) și condiționat `_phase(word[0:11])` (`9 T`, prob `1/2`, vârf `877+8 = 885`).
  - **Cost exact**: `31 T` static (`-1`), `0,5 × (10 + 12 + 0,5 × 9) =` **`13,25 T` mediu (`-0,25 T/apel`)**, `1` bit HMR intern (`-6/apel`). Pe cele `7` apeluri din `extract_return`: **`-1,75 T` mediu, `-7 T` static, `-42` biți HMR, vârf exact `Q = 889`**.
- **`cswap(E, W1, carry)` (24 biți)**: rangul pătratic exact al lui `E · carry_i` în `Lambda^2(F_2^25)` este **`24`** chiar sub promisiunea `E = 1 => W1 = 0`, deci `>= 24 T` este limită inferioară exactă și ne-fuzibilă cu `retire_flag`.

### 5.2. Verificare exhaustivă la nivel de poartă (`check.py` -> `receipt.json`)
Simulatorul `BitPlaneSim` (64 de stări în paralel pe cuvânt `uint64`, cu urmărire exactă a mediului `#76` de `853` spectatori + `24` `word` + `1` `flag` = `878` la intrare) a verificat:
- **`retire_flag_opt` exhaustiv**: toate cele **`2^24 = 16.777.216`** cuvinte pe 24 de biți × toate cele **3 ramuri HMR accesibile** (`m0=0`: `0 T`; `m0=1,m1=0`: `22 T`; `m0=1,m1=1`: `31 T`) = **`50.331.648` evaluări**, **`0` erori de valoare**, **`0` erori de fază**, `Q_max = 889`, `static_T = 31`, `E[T] = 13,25`.
- **Baseline `seam76.retire_flag`**: toate cele `129` ramuri HMR accesibile verificate pe `4.096` stări (incl. `0`, greutate 1, greutate 2 și toate cele `14` cazuri istorice din `dn.npy`), `0` erori, `Q_max = 888`, `static_T = 32`, `E[T] = 13,50`.
- **Round-trip complet (ambele direcții)** `forward (zero_xor + cswap)` + `return (cswap + retire_flag_opt)`: `102.400` perechi `(W1, carry)` (incl. `512` cazuri `W1 = 0`, `512` cazuri `carry = 0`, și cazurile istorice) × `3` ramuri HMR -> **`0` erori de valoare**, **`0` erori de fază**, `Q_max = 889`.
- **Control negativ**: omiterea rambursării pentru `m_part = 1` pe toate `2^24` stările a fost detectată imediat cu exact **`8.192 = 2^13`** erori de fază (toate cuvintele cu `word[0:11] = 0`).

---

## 6. Limite și ce rămâne neacoperit

1. **Verificarea `retire_flag_opt` este la nivel de sub-circuit izolat** (fără asamblare în `dqi.kmb` și fără rularea verificatorului oficial). Deși exactă și complet verificată pe `2^24 × 3` ramuri HMR, economia de `-1,75 T` mediu este mult sub pragul de `500 T` (nu justifică un build separat).
2. **Căutarea `narrow18` pe 11 fire (`post0 + 1`)** este o evidență negativă de flip-graph (`300k` flip-uri + `plus`/`null_q`), nu o demonstrație SAT completă de nesatisfiabilitate; chiar dacă un `narrow18` pe 6 qubiți de lucru ar exista, câștigul maxim ar fi `195 T < 500 T`.
3. **Excluderea `phase_inverse_six` la `3`-AND + CZ** acoperă exhaustiv cele 10 perechi de plane din `span(x_1..x_4)` (cazul paralel aliniat cu `x_5`), nu și cazul secvențial complet `g1 -> g2 -> g3`; câștigul maxim ar fi oricum `<= 73,8 T`.
4. **Concluzie strategică pentru consiliu**: la `Q <= 889`, returul S1, Terminal și S2 din `#76` este strâns constrâns simultaneu de vârful `889`, de limita Griesmer pe `N_12`, de legea de conservare polarizată și de lipsa qubiților pentru reținerea martorilor `C`/`w3`. Economii `>= 500 T` (și `> 2.017,79 T` pentru `304,332 B`) nu pot proveni din returul local la `Q = 889`, ci fie din etapele S3/Chien, fie dintr-o redesenare structurală la `Q = 900` (`> 10.000 T`).
