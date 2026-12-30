<!-- SPDX-License-Identifier: Apache-2.0 -->
# Transport direct de coadă prin perechi Galois, decalculare HMR multi-termen și rutare covariantă

**VERIFIED, porți (`ExactGateSim` pe frontiera exactă de 71 cuvinte).** Furnizăm în [check.py](check.py) un înlocuitor apelabil direct (`drop-in`) pentru operația comună de coadă `common_ext` din [R12/neon_regular/check.py](../../free_width_arch_12/neon_regular/check.py), fără nicio modificare a semnelor de oprire, a istoricului unar sau a serviciului de cifre:

- **`common_ext(..., anc_cap=39)` (implicit, exact aceiași `39 Q` auxiliari locali):** coboară `common_ext` de la `19.652` la **`18.530 CCX/trecere`** (`-1.122/trecere`, **`-4.488 CCX`** pe ambele sensuri, `-552 HMR/sens`), aducând rezolvitorul complet de la `184.836 T @ 939 Q` la **`180.348 T @ 939 Q`**. Supraprețul pur al numitorului scade la jumătate (`+504 -> +252 CCX/trecere`, de la `+12 M` la `+6 M`), iar supraprețul pur al sarcinii utile scade cu `-1.042 CCX/trecere` (`+5.570 -> +4.528 CCX/trecere`).
- **`common_ext(..., anc_cap=48)` (același vârf global `939 Q`, deoarece `852 + 39 + 48 = 939`):** coboară `common_ext` la **`18.424 CCX/trecere`** (**`-4.912 CCX`** pe ambele sensuri, `-240 HMR/sens`), ducând rezolvitorul `drop-in` la **`179.924 T @ 939 Q`**.
- **`common_ext(..., anc_cap=26)` (economie strictă de `-13 Q` auxiliari locali):** coboară `common_ext` la **`19.134 CCX/trecere`** (**`-2.072 CCX`** pe ambele sensuri, `-1.152 HMR/sens`, `26 Q` vs `39 Q` auxiliari locali).
- **Transport secundar verificat (`solve_gates_covariant`, 0 qubiți persistenți suplimentari):** păstrarea parității covariante $\rho_m = \text{noflip}[m+1]$ fuzionează `post_nf_swap(m+1)` și `pre_bad_swap(m)` într-o singură permutare pe coada `2:m`, economisind încă **`-4.264 CCX`** pe ambele sensuri (`routing`: `6.864 -> 4.680 T/sens`, `stop_detect`: `+52 T/sens`). Împreună cu `common_ext`, rezolvitorul exact atinge **`176.084 T @ 939 Q`** (`-8.752 CCX`, `cap=39`) și **`175.660 T @ 939 Q`** (`-9.176 CCX`, `cap=48`).

Toate rezultatele sunt verificate bit cu bit (valori, toate semnele HMR, inversare exactă și ancile curate) pe teste unitare (`m = 2..17`, direct și transpus, auto-invers), pe toate cele **3.325** de coloane excepționale dirijate (`m = 17..3`, multiplicități `1..8`, `bad+stop`, `Q|B`), pe toate cele **8 suporturi problematice** (**2.768** rânduri în bază completă $\mathbb{F}_2$) și pe toate cele **103.078** de intrări reale ale benchmark-ului VQCC DQI.

---

## 1. Obstrucții matematice exacte ale candidaților respinși

În [check.py](check.py) (`verify_obstructions`) demonstrăm și verificăm numeric patru obstrucții exacte care elimină scurtăturile naive pe frontiera de 71 cuvinte:

1. **Suprapunere nemascată $c_m + E_m$ (corupere Bézout și reziduu neanulat).** La ceasul $m$ cu deficit $r_m > 0$, cuvintele superioare $c_{\text{slot}}[m-r_m:m]$ găzduiesc surplusul inversat $E_m$ al lui $b_m$. Evaluarea cozii fără mascarea lui $c_{\text{slot}}$ alterează $b'_m$ cu $\delta_b = (\alpha_m E_m)//Q$ și $F'_m$ cu $\delta_F = (\gamma_m E_m)//Q$. Matricea Bézout $\operatorname{Bez}(b'_m, c_m)$ este coruptă (ex. $m=16, r=1$: **196** intrări diferite), iar reziduul ecuației de sarcină utilă $\delta_b x_m + \delta_F$ rămâne nenul (grad **27**). Corecția ulterioară ar necesita cel puțin $2(r_m+1)$ produse suplimentare, mai scump decât mascarea directă.
2. **Eliminare biliniară antisimetrică $\alpha_m F_m + \gamma_m b_m$.** În caracteristica 2, termenul în $c_m$ se anulează exact deoarece $\alpha_m \gamma_m + \gamma_m \alpha_m = 0$, rezultând identitatea verificată $\alpha_m F'_m + \gamma_m b'_m = (\alpha_m F_m + \gamma_m b_m)/Q$. Totuși, reconstrucția lui $F'_m$ necesită împărțirea la $\alpha_m$, care se anulează atât pe intrările regulate cu $Q \mid B$, cât și pe toate ceasurile `bad` ($\alpha_m = 0$). În plus, formarea $\alpha_m F_m + \gamma_m b_m$ cere $\ge 3m$ înmulțiri față de $2m$ direct.
3. **Limita dimensională de mascare și rangul Ja'Ja (separat vs. comun).** Orice împachetare fixă a perechii $(b_m, c_m)$ în $2m+1$ cuvinte trebuie să blocheze cel puțin $R_m$ cuvinte din `c_slot` la ceasul $m$, deci $\sum_{m=2}^{17} R_m = 64$ cuvinte mascate/trecere ($\ge 768\text{ CCX/trecere}$). Similar, orice actualizare separată de sarcină utilă pe un $b_m$ arbitrar de lungime $m+1+R_b(m)$ are rang biliniar cel puțin $151 + 64 = 215\text{ M}$ (`+64 M/trecere`), în timp ce rangul **comun** pe cele două rânduri rămâne $2 \times 151 = 302\text{ M}$ deoarece pe ceasurile `bad = 1` avem $\alpha_m = 0$ (înmulțirile numitorului sunt inactive în timp ce $P_{\text{hi}}$ folosește cel mult $m$ înmulțiri). Multiplexarea lui $P_{\text{hi}}$ peste `xorprod`-urile inactive ale numitorului necesită însă simultan registrele `c_eff`, `h_eff`, `y_in` și `prod` (`> 48 Q`), pierzând sub bugetul fizic $\le 48\text{ Q}$ față de schema pe perechi Galois.
4. **Parcarea în sloturi nule ale benzii, deplasarea la capătul inferior și ancilele „murdare”.** Deși `tape[m+1..17]` conține $\ge 2r_m$ zerouri când $r_m > 0$, pozițiile lor depind de date pentru $m \le 15$ (iar chiar la $m=16$, parcarea+deparcarea în `tape[17][0]` costă `24 CCX` față de `14 CCX` pentru mascare directă). Împachetarea la capătul inferior introduce o deplasare $Q^{\lfloor(r+1)/2\rfloor}$ incompatibilă cu alinierea lui `f_slot` și `c_m[:2]`. Împrumutarea unui cuvânt spectator nenul $d$ ca ancilă murdară dublează numărul de `xorprod` prin biliniaritate: $x(d \oplus w) = xd \oplus xw$.

---

## 2. Construcția exactă a înlocuitorului apelabil `common_ext`

Pornind de la operatorul de cât $(\text{cifră} \cdot P[\text{lo}:\text{hi}]) // Q$ în baza $Q(X) = X^2 + X + D$ ($D = 2048$, $\operatorname{Tr}(D) = 1$), exploatăm simultan cinci structuri algebrice și de circuit:

1. **Factorizarea pe perechi Galois $Q(x+1) = Q(x)$.** Pentru orice pereche $\{2j, 2j+1\} \subset \mathbb{F}_{4096}$, $q_j = Q(2j) = Q(2j+1) = (2j)^2 + 2j + D$ este invariant sub $x \mapsto x+1$. În baza $Q$, combinațiile lineare pare și impare $S_e(q_j) = \sum_{2k \in [\text{lo},\text{hi})} c_e(2k, q_j) w_{2k}$ și $S_o(q_j) = \sum_{2k+1 \in [\text{lo},\text{hi})} c_o(2k+1, q_j) w_{2k+1}$ depind **doar de $q_j$**, fiind reutilizate fără nicio poartă CCX între punctele $2j$ și $2j+1$ (doar factorii liniari $1, x$ sau $x+1$ în `hold`).
2. **Decalculare HMR multi-termen cu `0 CCX`.** Un acumulator curat de 12 biți care conține o combinație liniară controlată $\bigoplus_i c_i (\lambda_i w_i)$ se decalculează cu **zero porți CCX**: aplicăm `ms = s.hmr(acc)` urmat pentru fiecare termen activ de multiplicare liniară prin $\lambda_i$, `s.pay_bipartite_hmr([c_i], w_i, ms, _MASK_TERMS)` (exclusiv `CZ_IF`), și inversa $\lambda_i^{-1}$, apoi `s.settle(ms)`. Acumulatorul evoluează între perechi Galois prin scalare liniară gratuită `sf = tgt/cur` (economisind câte un termen pe fiecare tranziție) și `cadd_scaled` diferențiale.
3. **Fuziunea de frontieră $P_{\text{lo}} + P_{\text{hi}}$ cu $\infty$ plasat ultimul.** În [R12/neon_regular/check.py](../../free_width_arch_12/neon_regular/check.py), frontiera $m$ dintre `c_slot[:m]` și `P_hi` (cuvintele $b_{\text{slot}}[m], b_{\text{slot}}[m-1], \dots$) rupea interpolarea în două blocuri separate. Noi reunim intervalul $[\text{lo}, \text{hi})$ traversând $m$ și plasăm punctul $\infty$ (`None`) la indexul `r_pay - 1` în `galois_points(r_pay)`. Astfel orice prefix de lungime $r_{\text{den}} \le r_{\text{pay}} - 1$ conține exclusiv puncte finite (matrice Vandermonde inversabilă pentru numitor), permițând partajarea evaluărilor finite între numitor și sarcina utilă, iar executarea primului punct la $\infty$ inițializează acumulatorul direct pe cuvântul superior `hi - 1` fără tranziții suplimentare.
4. **Decuplarea de rang 1 `[1:2)` și eliminarea `and_bit` pentru $k \ge R_b$.** Pentru feliile care încep la $\text{lo}=1$, cuvântul `c_slot[1]` singur are rang `1` (față de $w+1$ pentru $w \ge 2$). Pentru orice index $\text{idx} = m - 1 - k$ din `c_slot`, masca exactă de activare este $M_{\text{idx}} = \neg u_k \vee \text{bad}_m = \neg(u_k \wedge \neg\text{bad}_m)$ (când $\text{bad}_m = 1$, după `pre_bad_swap`, toate cele $m$ cuvinte din `c_slot[:m]` aparțin lui $b_m$ și sunt active). Întrucât $\text{bad}_m = 1 \implies r_m \le R_b(m)$, pentru orice $k \ge R_b(m)$ rezultă $u_k \wedge \text{bad}_m \equiv 0$, deci $M_{\text{idx}} \equiv \neg u_k$ exact, fără nicio poartă `and_bit` (economisind `14` porți `and_bit` pe trecere).
5. **Planificare DP exactă sub buget `anc_cap`.** Funcția `build_chunk_schedule(m, anc_cap)` optimizează exact partiția intervalului $[1, m+1+R_b(m))$, alegând pentru fiecare felie numărul de cuvinte păstrate individual (`kept`) față de cele fuzionate în acumulatoare Galois (`acc_e`, `acc_o`) și setul de biți `and_bit` păstrați în cache, minimizând exact totalul `CCX` sub constrângerea strictă $\le \text{anc\_cap}$ qubiți auxiliari locali.

---

## 3. Transport secundar verificat: rutarea cu paritate covariantă

În `solve_gates_ext`, fiecare ceas $m+1$ se încheie cu `post_nf_swap(m+1)` pe perechile `(b_{m+1}[2:m+1], c_{m+1}[2:m+1])`, care în geometria de ceas $m$ coincid exact cu `(c_m[:m], b_m[:m])` asupra cărora acționează imediat `pre_bad_swap(m)`!

În `solve_gates_covariant` păstrăm paritatea covariantă $\rho_m = \text{noflip}[m+1]$ (**0 qubiți persistenți suplimentari**, bitul fiind deja prezent în `nf_raw`):
- Înainte de detecție executăm doar `cswap(nf_prev, b[:2], c[:2])` (2 cuvinte în loc de $m$ cuvinte), pentru ca `c[:2]` să conțină restul modulo $Q$ cerut de `step_A`.
- În `step_B` protejăm testul de oprire cu 1 bit suplimentar $\neg \text{nf}_{m+1}$ (`+52 CCX/sens` cumulat pentru $m \in \{3 \dots 15\}$): orice oprire autentică la ceasul $m$ are $r_m = 0$ și (prin conservarea lui $r$ la pasul anterior regulat) $\text{nf}_{m+1} = 0$, deci garda elimină falsul pozitiv atunci când coada `2:m` este încă în paritate inversată.
- După `do_noflip`, aplicăm `cswap(bad, b[:2], c[:2])` și o **singură** permutare fuzionată `cswap(nf_prev ^ bad, b[2:m], c[2:m])` calculată in-place cu două `CX` (`nf_prev -> bad`).

Economia netă verificată: `routing` scade de la `6.864` la **`4.680 CCX/sens`** (`-2.184/sens`), `stop_detect` crește cu `+52/sens`, rezultând **`-2.132 CCX/sens` = `-4.264 CCX`** pe ambele sensuri, la **`+0 Q`** și **`+0 HMR`**.

---

## 4. Contabilitate separată (numitor vs. sarcină utilă) și rezultate verificate

### 4.1. Descompunerea exactă a `common_ext` pe o trecere (`VERIFIED`, direct = transpus)

Baza regulată `quad.common` consumă `12.684 CCX/trecere` (`151 M` numitor = `6.342`, `151 M` sarcină utilă = `6.342`). Tabelul separă exact supraprețul pur al numitorului, supraprețul pur al sarcinii utile și supraprețul partajat `c_slot` (inclusiv `and_bit` partajate):

| Variantă `common_ext` | Total/trecere | $\Delta$ vs R12 (ambele sensuri) | Anc. locale | Numitor (`M` / suprapreț T) | Sarcină utilă (`M` / suprapreț pur T) | Partajat `c_slot` (T) | HMR / trecere |
|---|---:|---:|---:|---:|---:|---:|---:|
| `quad.common` (incomplet) | 12.684 | — | 0 Q | 151 M / 0 | 151 M / 0 | 0 | 0 |
| `R12/neon_regular` | 19.652 | 0 | 39 Q | 163 M / +504 | 263 M / +5.570 | +894 | 1.536 |
| **`neon_transport` (`cap=26`)** | **19.134** | **-2.072** | **26 Q (-13 Q)** | **158 M / +294** | **238 M / +4.848** | **+1.308** | **960** |
| **`neon_transport` (`cap=39`, default)** | **18.530** | **-4.488** | **39 Q (+0 Q)** | **157 M / +252** | **235 M / +4.528** | **+1.066** | **1.260** |
| **`neon_transport` (`cap=48`)** | **18.424** | **-4.912** | **48 Q (`peak_Q` 939)** | **157 M / +252** | **235 M / +4.492** | **+996** | **1.416** |

Defalcare exactă a măștilor și `and_bit` pe trecere (inclusă integral în [receipt.json](receipt.json)):
- `cap=26`: `denom_mult=6.636`, `payload_mult=9.996`, `c_slot_mask_galois=1.152`, `p_hi_mask_galois=1.044`, `and_bits_c_only=148`, `and_bits_p_hi_only=150`, `and_bits_shared=8`.
- `cap=39`: `denom_mult=6.594`, `payload_mult=9.870`, `c_slot_mask_galois=960`, `p_hi_mask_galois=888`, `and_bits_c_only=96`, `and_bits_p_hi_only=112`, `and_bits_shared=10`.
- `cap=48`: `denom_mult=6.594`, `payload_mult=9.870`, `c_slot_mask_galois=852`, `p_hi_mask_galois=840`, `and_bits_c_only=142`, `and_bits_p_hi_only=124`, `and_bits_shared=2`.

### 4.2. Nucleul complet pe 71 cuvinte (`VERIFIED_GATES`, `ExactGateSim`)

| Configurație | `tails`/sens | `routing`/sens | `forward_T` | `return_T` | `both_T` | $\Delta$ `both_T` | `peak_Q` | HMR (dus / retur) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R12/neon_regular` (bază) | 39.304 | 6.864 | 93.090 | 91.746 | 184.836 | 0 | 939 Q | 18.840 / 18.456 |
| `drop-in common_ext (cap=26)` | 38.268 | 6.864 | 92.054 | 90.710 | 182.764 | **-2.072** | 939 Q | 17.688 / 17.304 |
| **`drop-in common_ext (cap=39)`** | **37.060** | **6.864** | **90.846** | **89.502** | **180.348** | **-4.488** | **939 Q** | **18.288 / 17.904** |
| **`drop-in common_ext (cap=48)`** | **36.848** | **6.864** | **90.634** | **89.290** | **179.924** | **-4.912** | **939 Q** | **18.600 / 18.216** |
| `covariant + common_ext (cap=26)` | 38.268 | 4.680 | 89.922 | 88.578 | 178.500 | **-6.336** | 939 Q | 17.688 / 17.304 |
| **`covariant + common_ext (cap=39)`** | **37.060** | **4.680** | **88.714** | **87.370** | **176.084** | **-8.752** | **939 Q** | **18.288 / 17.904** |
| **`covariant + common_ext (cap=48)`** | **36.848** | **4.680** | **88.502** | **87.158** | **175.660** | **-9.176** | **939 Q** | **18.600 / 18.216** |

---

## 5. Verificări

- **Teste unitare `common_ext` (`m = 2..17`, direct și transpus, auto-invers):** pentru toate cele trei bugete `cap = 26, 39, 48`, egalitate exactă pe vectorii de biți cu `R12/neon_regular.common_ext`, fază nulă, ancile curate și involuție exactă `common_ext(common_ext(x)) == x` pe toate perechile valide $(\text{bad}, r)$ (170.112 / 230.016 / 259.584 perechi semn–bandă verificate).
- **Lot excepțional independent dirijat (`3.325` coloane):** verificat pe porți pentru toate cele 6 combinații (`drop-in` și `covariant` $\times$ `cap = 26, 39, 48`), acoperind toate ceasurile $m = 17 \dots 3$, multiplicități $1 \dots 8$, cazuri `bad+stop`, ceasuri `bad` multiple și $Q \mid B$ regulat (116.348.400 / 120.338.400 / 122.413.200 perechi semn–bandă, zero erori).
- **Toate cele 8 suporturi anterior eșuate (`2.768` rânduri, bază completă $\mathbb{F}_2$ de sarcini utile Lagrange):** acoperă greutățile $w \in \{6, 29, 31, 31, 32, 33, 34, 34\}$ și primele ceasuri neunitare $m \in \{17, 10, 14, 15, 7, 8, 17, 14\}$. Verificat pe porți pentru `dropin39`, `dropin48`, `cov39` și `cov48` (100.179.456 / 101.906.688 perechi semn–bandă, zero erori).
- **Toate cele `103.078` intrări reale ale benchmark-ului VQCC DQI** (14 istorice, 664 dirijate, 102.400 ponderate): amprente `input_sha` și `output_sha` identice bit cu bit cu [R12/neon_regular/receipt.json](../../free_width_arch_12/neon_regular/receipt.json) și cu R09. Verificat integral pe porți în felii de 32.768 pentru `dropin39`, `dropin48`, `cov39` și `cov48`: **3.730.598.976** (`cap=39`) și **3.794.919.648** (`cap=48`) perechi semn–bandă verificate, zero erori de valori, fază sau ancile; vârf RSS măsurat de `guard.py` **146,4 MB** (sub limitele de 295 MB commit / 400 MB RSS).

---

## 6. PROJECTED

Nu integrăm aici istoricul comprimat, testele de oprire ale președintelui, `digit_service` amânat, extracția celor 31 de cifre ulterioare din momentele brute sau scanarea globală; niciun scor global nou nu este revendicat. În [receipt.json](receipt.json) și [handoff.json](handoff.json): `build = false`, `net_saving = null`, `new_score = null`, `full_T = null`, `full_Q = null`.

---

## 7. Proveniența primitivelor (Apache-2.0) și reproducere

Primitive reutilizate read-only (Apache-2.0): baza $Q$, `Qsplit`, `mat_inv`, `change`, `matrix`, `solve`, `TOP` din [max_place/check.py](../../free_width_arch_11/max_place/check.py); `quad.fixture`, `quad.common`, `quad.top`, `quad.linear`, `digit.service`, `marker.param`/`mark`, `exceptional.detect`/`lift` din [R12/chair](../../free_width_arch_12/chair); infrastructura de referință `solve_gates_ext`, `build_exceptional_suite`, `gate_test_sliced`, `middle_ext`, `and_bit`, `zero_narrow`, `unary_inc`/`unary_dec`, `cswap_words` din [R12/neon_regular/check.py](../../free_width_arch_12/neon_regular/check.py); simulatorul `ExactGateSim` și porțile `cswap`, `cadd`, `mask`, `hold`, `xorprod`, `ag.spread`, `zero`, `axpy`, `linear_ops` din bibliotecile read-only R09–R11.

Contribuții clean-room originale în [check.py](check.py): planurile Galois `galois_points`/`galois_plan`/`galois_pair_coeffs`, decalcularea HMR multi-termen `pay_scaled_mask`/`cadd_scaled`, programarea dinamică `build_chunk_schedule`, înlocuitorul apelabil `common_ext`, rutarea cu paritate covariantă `solve_gates_covariant`/`_detect_and_stop_cov` și suita de verificări a obstrucțiilor `verify_obstructions`.

Artefacte: [check.py](check.py) · [receipt.json](receipt.json) · [handoff.json](handoff.json) · [REPORT.md](REPORT.md).
Reproducere din directorul `neon_transport` (cu prefixul CPU convenit): `python -I -B ..\guard.py check.py`.
