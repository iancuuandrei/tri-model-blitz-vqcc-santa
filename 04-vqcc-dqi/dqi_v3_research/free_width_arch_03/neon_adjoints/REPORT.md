<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI consiliul 03 · `neon_adjoints` · Principii de transpunere, covectori de reziduu și dezcalcul sensibil la fază

**Verdict final.** **NEGATIV pentru un câștig global sub 300 B sau 290 B** (`"build": false`, `"net_saving": null`). Păstrăm reperul **CERTIFIED #76** (`306,231705418 B`, `889 Q`, `325.266,923695 T`).

Am obținut o combinație strânsă între **două teoreme restrictive de obstrucție (no-go)**, **trei primitive cuantice locale exacte verificate pe porți** pe toate cele **102.400 + 14 + 664 = 103.078** de cazuri în ambele sensuri (**162.038.616** verificări de semn HMR, 0 erori de valoare, 0 erori de fază, 0 ancile murdare, incluzând toți cei 840 de qubiți de date) și un **ecran global exhaustiv** peste toate cele 65.536 de partiții fixe și 262 de lățimi (`889…1150 Q`).

1. **Partajare biliniară rând–reziduu (Teorema 1, NO-GO restrictiv).** Produsele de rând (`b·D`, `b_urm·A`, `D·v`, `D·q_t`) și produsele triunghiulare de reziduu (`D·V mod z^L`, `A·E mod z^(L+2)`) au rang biliniar **strict aditiv**: partajarea biliniară între ieșiri disjuncte cu același operand stâng este exact **zero**. Singura partajare biliniară reală apare când două contribuții se **însumează** pe aceleași ieșiri — produsul mijlociu unificat `[z^(2t..2t+L-1)](A·E)` (rang exact `L + d − 1 = 46` la `m=18, t=5, L=24`, verificat constructiv) — dar ecranul vechi de `102.228 T` omisese deja transportul `⌊A·H/z^(2t)⌋` (taxând 45 în loc de 46), iar execuția unificată necesită simultan `A` și `E` (rang afin 1.176 biți).
2. **Covectori de reziduu pentru facturi HMR (Teorema 2 + Primitivele P1 și P2).** Un covector clasic de reziduu `μ` poate **înlocui lățimea** operandului vechi `D` (18 cuvinte = 216 biți → 12 biți ancilă în **P1** la **883 Q ≤ 889 Q**, `900 T/sens`; respectiv 7 cuvinte = 84 biți → 24 biți ancilă în **P2** la `t=5, L=8`, `1.134 T/sens`, dar `973 Q` total incluzând `(p₅, u₅)`). Însă el **nu poate** plăti la `0 T` (Clifford `CZ_IF`) facturile HMR ale operanzilor suprascriși: plata lui `D·V` fără `D` rămâne **triliniară** (`(A, p_t, V)` și `(B, u, V)`), plata lui `E` sau `T` necesită covectorul cuantic rațional `ν = T_A^(−T) μ`, iar inversarea covectorului `ω = T_V^(−T) γ` pentru `D` eșuează **dimensional** (`L ≤ m`) pe **100%** dintre blocurile de după `18→23` și **singular** (`V₀ = 0`) pe 252 de cazuri locale (145/379 dirijate) chiar pe primul bloc.
3. **Purtarea produselor intermediare și munca doar pe retur (Audit + Primitiva P3).** Toate ștergerile biliniare locale (`R_k ← c·R_k` și `xorprod` în loc pentru `b·D_k`) sunt **deja gratuite (0 T)** în modelul vechi de `102.228 T` (`42 T/produs/sens = 84 T` dus-întors); nu există ștergeri locale de dublu-contabilizat. Purtarea lui `b₁D` sau `c₁R` în pasul următor crește numărul de produse de la `2m+1` la `3m−1` și adaugă `+12m` qubiți. În schimb, la actualizarea pe bloc LDU `(D, Q) → (A, B)`, purtarea cozii `Q[m−t:m]` și ștergerea ei prin relația de ieșire `z^(2t) Q = v·B + q_t·A` produce o **asimetrie reală tur/retur de 8,1×** verificată pe porți în **P3** (`120 T` tur HMR față de `972 T` reconstrucție doar pe retur), dar necesită lățimea `(v, q_t, Q_hi)` (`1.033 Q` total la `t=5`).
4. **Ecranul global (`j.budget3`, `j.whole3`).** Orice schemă pe blocuri (`2×2` prin evaluare cu `det M = z^(2t)` și ștergere HMR la `0 T`, varianta Winograd `3m+7t−2`, sau LDU sensibil la fază) **pierde** în fața căii secvențiale la `889 Q` (`310,703 B`) sub penalizarea `q²·T`. Chiar și contrafactualul ultra-optimist `D1` — acordând **gratuit** construcția și dezcalculul lui `M(z)` și **gratuit** lățimea lui `(q_t, p_t)` (doar `2t+2` cuvinte extra) — scade T la `73.584 T` (`t_cap = 4`), dar la `960 Q` obține **`321,367 B`** (cu `19.462 T` peste plafonul de `300 B`).

---

## 1. Reperul fix, integritatea datelor și auditul de dublă contabilizare

Lucrăm exclusiv pe reperul structurat Reed–Solomon `[4095, 4025, 71]` peste `GF(4096)` (caracteristica 2, cel mult 35 de erori nenule), fără a construi seria `F_r` sau un echivalent al ei.

- **Amprente canonice VERIFIED** ([check.py](check.py), [receipt.json](receipt.json)):
  - `source_sha256` (102.400 ponderate + 14 istorice = 102.414): `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`
  - `extras_sha256` (664 dirijate, toate cele 19 tăieturi `m = 0…18` și salturi până la 35): `13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b`
  - `local_frame_sha` = `dcb2b5fad77ec69803894c5bcca27f83be273d53ed5655215f064db58b671ee7` (identic cu `sweep.json`)
  - `local_final_DQ_sha` = `4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174` (identic cu `sweep.json`)
  - `designed_frame_sha` = `c4c067eca8154ff60b2732725ba8c82a06f52b2275581db625991b6738129129` (identic cu `sweep.json`)
  - `designed_final_DQ_sha` = `eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852` (identic cu `sweep.json`)
  - Etichetele ramurii `m=18, t=5, s=0` (`flag_sha`) coincid bit cu bit cu `opening.json` pe toate cele trei cohorte (`weighted`: `48fc9e911b4865c220de8056013f0803aa0732d518f930f671d6cdacf3a444a4`, `historical`: `194d6115ffe486e570a88927c3387303507b8084dd01625a19625b9b7df4fed0`, `designed`: `95d1a68a80b544732dcf469534ea925de86f8b57b7ee349b3c4edacfb50eb21d`).
- **Auditul dublei contabilizări.** În modelul vechi pe traseul normal la `889 Q` (`1.217` produse/sens = `102.228 T` dus-întors):
  - Cele `867 = Σ(2i−1)` produse de rând (`i = 18…34`) și `51 = 17 + 34` scalări de capăt (`pack`/`unpack`) presupun deja că fiecare scalare în loc `R_k ← c·R_k` își șterge vechiul operand prin `payprod(c⁻¹, R_k, ms)` la **0 T** (Clifford `CZ_IF`), iar fiecare `xorprod(b, D_k, A_{k+1})` acționează în loc cu **0 T** ștergere.
  - Cele `299` produse triunghiulare (`102` interne + `197` de graniță pe partiția `23, 27, 30, 32, 34, 35`) taxează doar `tri(n, d) = n − 2 + min(n − 1, d)` (rangul biliniar optim în afara locului, fără costul de transport `⌊A·H/z^(2t)⌋`, fără diviziune în loc `O(n log n)`, fără controale și fără `Q→N`).
  - Prin urmare, niciun algoritm care doar „economisește ștergerea HMR a produselor biliniare locale” sau „absoarbe `⌊A·H/z^(2t)⌋` în produsul `A·E`” nu obține reduceri față de `102.228 T`.

---

## 2. Principii de transpunere și Teorema 1 (nepartajare biliniară rând–reziduu)

### 2.1. Enunț și domeniu exact (Teorema 1)

Fie `F = GF(4096)` (câmp de cardinal ≥ `L + m`). Considerăm orice algoritm **biliniar** care calculează perechea de aplicații biliniare `(F₁(X, Y₁), F₂(X, Y₂))` cu același operand stâng `X ∈ F^a` și operanzi drepți disjuncți `(Y₁, Y₂) ∈ F^{b₁} × F^{b₂}` prin `R` produse de rang unu `p_r = ℓ_r(X) · m_r(Y₁, Y₂)` (`r = 1…R`) și combinații liniare de ieșire `F₁ = U₁ p`, `F₂ = U₂ p`.

**Teorema 1 (Aditivitate strictă la rang plin al ieșirilor).** *Dacă numărul de coordonate liniar independente ale lui `F₁`, `c₁ = rank(U₁)`, este egal cu rangul biliniar exact `R_bilin(F₁)`, atunci:*
$$R_{\text{bilin}}(F_1 \oplus_X F_2) = R_{\text{bilin}}(F_1) + R_{\text{bilin}}(F_2).$$

*Demonstrație (6 linii).* Fie `q_r(X, Y₂) = ℓ_r(X) m_r(0, Y₂)` formele biliniare de rang 1 obținute la `Y₁ = 0`, și fie `Q₂ = span{q₁, …, q_R}`. Aplicația liniară `Φ: (F^R)* → Q₂`, `Φ(w^T) = Σ_r w_r q_r`, are `dim(im Φ) = dim(Q₂)` și deci `dim(ker Φ) = R − dim(Q₂)`. Deoarece `U₁ p(X, 0, Y₂) = F₁(X, 0) = 0` identic în `(X, Y₂)`, toate cele `c₁` linii independente ale lui `U₁` aparțin lui `ker Φ`, deci `R − dim(Q₂) ≥ c₁ = R_bilin(F₁)`. Pe de altă parte, `Q₂` admite o bază de dimensiune `s = dim(Q₂)` formată din forme de rang unu `{q_{r₁}, …, q_{r_s}}` din care se exprimă liniar toate ieșirile lui `F₂ = U₂ p(X, 0, Y₂)`, deci `s ≥ R_bilin(F₂)`. Rezultă `R ≥ R_bilin(F₁) + R_bilin(F₂)`. ∎

**Lemă de completare (rangul exact al produsului trunchiat).** Pentru `Φ_{n,k}(f, g) = f·g mod z^n` (`len(f) = k ≤ n`, `len(g) = n`), metoda substituției pe `(f₁, …, f_{k−1})` cu `f₀ = 1` anulează `k − 1` forme liniare păstrând matricea Toeplitz unitară de rang `n`, deci `R_bilin(Φ_{n,k}) = n + k − 1`. Pentru partea strict inferioară `(T_a − I)x` de lungime `L` și grad `d`, aceasta dă exact `R_bilin = (L − 1) + min(L − 1, d) − 1 = tri(L, d)`.

### 2.2. Aplicații directe în actualizarea comună DQI

Toate perechile relevante de produse cu operand comun din actualizarea `(D, Q, E) → (A, B, V)` satisfac ipoteza `c₁ = R_bilin(F₁)`:

| Pereche cu operand comun `X` | `F₁(X, Y₁)` (`c₁ = R_bilin(F₁)`) | `F₂(X, Y₂)` (`R_bilin(F₂)`) | Rang biliniar comun | Economie biliniară |
|---|---|---|---:|---:|
| Pas `h=1`: rând + reziduu pe `D` | `b·D` (`c₁ = m`) | `(D−1)V mod z^(L−1)` (`tri(L, m)`) | `m + tri(L, m)` | **0** |
| Pas `h=1`: reziduu + rând următor pe `A` | `b_urm·A` (`c₁ = m+1`) | `(A−1)E mod z^(L+1)` (`tri(L+2, m+1)`) | `(m+1) + tri(L+2, m+1)` | **0** |
| Bloc `m→m+t`: `D·v`, `D·q_t` și `D·V` pe `D` | `(D−1)(v−1)`, `(D−1)q_t` (`c₁ = m+t−1` fiecare) | `(D−1)V mod z^(L−1)` (`tri(L, m)`) | `2(m+t−1) + tri(L, m)` | **0** |
| Pas `h=1`: suma de rând `(bD₁, bD_k + cR_{k−1})` | `N(b, c) = [b I_m \| c [0; I_{m−1}]]` | — (rang coloană verificat `2m−1`) | `2m − 1` | **0** |

### 2.3. Verificări constructive și contraexemple strânse care delimitează ipotezele

Verificate exact în [check.py](check.py) (`verify_theorem1_constructive`):
- **Fasciculul Kronecker `m=2, L=3`:** `N(D₁, D₂) = L₁^T ⊕ J₂(0)` are rang exact `5 = 2 + tri(3, 2)` (nu `4`), deoarece orice combinație de linii `w^T N` de rang 1 impune `det([[w₃, w₄], [w₄, 0]]) = w₄² = 0 ⇒ w₄ = 0`.
- **Rang coloană `2m − 1` pe pasul de rând:** verificat explicit pentru `m ∈ {18, 23, 27, 34}` (`35, 45, 53, 67`).
- **Contraexemplul 1 (ieșiri ÎNSUMATE — încalcă disjuncția ieșirilor):** produsul mijlociu unificat `[z^(2t..2t+L-1)](A·E) = A·T + ⌊A·H/z^(2t)⌋ mod z^L` la `m=18, t=5, L=24, d=23` este transpusa lui `A_rev(z)·μ(z)` (lungimi `23` și `24`) și se calculează constructiv în exact **46** de produse Vandermonde (față de `45` pentru `A·T` plus `~28` pentru `⌊A·H/z^10⌋`). Totuși, ecranul vechi `102.228 T` acordase deja `⌊A·H/z^(2t)⌋` gratuit (45 produse), deci unificarea adaugă `+1` produs per bloc ne-terminal (`+4` produse/sens pe partiția optimă ⇒ `102.564 T`, `311,019 B`) și necesită acces simultan la `A` și `E` (rang afin `1.176` biți).
- **Contraexemplul 2 (partajare NELINIARĂ Winograd pe blocul `2×2` — încalcă ipoteza biliniară):** pe blocul `m=18, t=5`, aplicarea matricei `M(z) = [[v, z²u], [q_t, z²p_t]]` la `(D, Q)` în `23` puncte nenule partajează `D(α_i)·Q(α_i)` între `A(α_i)` și `B(α_i)`, verificat constructiv în exact **87** de produse (`3·23 + 10 + 8 = 87`, față de `92 = 4·23` biliniar și `195` secvențial). Costul de lățime al acestei scheme este evaluat complet în Secțiunea 5.

---

## 3. Covectori de reziduu pentru facturi HMR (Teorema 2 și recensământul obstrucțiilor)

### 3.1. Criteriul de grad algebric (Teorema 2, NO-GO restrictiv)

În modelul de porți `ExactGateSim` (Clifford+T cu măsurare HMR în baza `X`), ștergerea unui registru `X` generează o mască clasică `m` echivalentă prin dualitatea de urmă `Tr₁₂(μ·x) = ⟨m, x⟩₂` cu un covector clasic `μ ∈ F^k`. Factura HMR `(-1)^{Tr₁₂(⟨μ, X⟩)}` poate fi plătită la **0 T** (doar `Z_IF` și `CZ_IF`) **dacă și numai dacă** expresia fazei în registrele cuantice vii curente are **grad algebric ≤ 2** peste `GF(2)` (în particular, formă biliniară în cuvintele vii).

Analiza exhaustivă a tuturor operanzilor vechi în raport cu starea post-actualizare `(A, B, V)` (cu `M(z) = [[v, z²u], [q_t, z²p_t]]`, `det M = z^(2t)`, deci `z^(2t−2) D = A·p_t + B·u` și `z^(2t) Q = A·q_t + B·v`):

1. **Factura lui `E` sau `T` din `(A, B, V)`:** `⟨μ, E⟩ = ⟨T_A^(−T) μ, u + z^(2t) D·V⟩`. Covectorul adjunct `ν = T_A^(−T) μ` este o funcție **rațională cuantică** de grad `L` în `A`: nu poate fi ștearsă HMR la `0 T` (necesită două operații triunghiulare `T_A^(±T)` plus `L` cuvinte ancilă), iar `⟨ν[2t:], D·V⟩` rămâne **triliniară** (grad 3 în `(ν, D, V)`, sau grad 4 fără `D`).
2. **Factura lui `D` printr-un covector de reziduu `ω = T_V^(−T) γ`:** din `D·V = W` rezultă `⟨γ, D⟩ = ⟨T_V^(−T) γ, W⟩`, dar:
   - **Obstrucție dimensională:** rezolvarea sistemului `T_V^T ω = γ` pentru `m` coeficienți ai lui `D` din `L = 70 − 2(m+t)` ecuații este imposibilă când `L ≤ m` (adică `3m + 2t ≥ 70`), ceea ce lovește **100%** dintre blocurile de după `18→23`.
   - **Obstrucție de singularitate:** chiar când `L > m` (blocul `18→23`, `L=24 > m=18`), invertibilitatea directă cere `V₀ ≠ 0`, care eșuează la fiecare salt `h > 1` sau terminare.
   - **Obstrucție cuantică și triliniară:** chiar unde `ω` există, `ω = T_V^(−T) γ` este cuantic rațional în `V`, iar `⟨ω, A·T + ⌊A·H/z^(2t)⌋⟩` rămâne triliniar și necesită încă `E`.
3. **Factura intermediarului `W = D·V` fără `D` (cu `(A, B, V, p_t, u)` vii):** `⟨μ, D·V⟩ = c₀(μ, V) + Σ_{k=1}^K c_k(μ, V)·[z^(2t−2+k)](A·p_t + B·u)` este **triliniară** (nu poate fi 0 T), dar **contracția adjunctă** o execută cu **12–24 biți ancilă** în locul materializării lui `D` (216 biți la `m=18`, 84 biți la `L=8`) — **Primitivele P1 și P2**.
4. **Factura lui `D` și `Q` când `(A, B, v, u, q_t, p_t)` sunt vii:** deoarece `det M(z) = z^(2t)` este un monom **clasic**, inversele `D = z^(2−2t)(A·p_t + B·u)` și `Q = z^(−2t)(A·q_t + B·v)` sunt **biliniare (grad 2)**, deci ștergerea HMR a lui `(D, Q)` costă **0 T** (dar lățimea de stocare a lui `M(z)` lovește plafonul `q²·T`, Secțiunea 5).

### 3.2. Recensământ VERIFIED al identităților și obstrucțiilor pe `18→23→27→30→32→34→35`

Am verificat identitățile Bézout (`v·p_t + u·q_t = z^(2t−2)`), relațiile directe și inverse ale lui `M(z)`, identitatea LDU de coadă și produsul mijlociu unificat pe **396.083** de tranziții de bloc din cohorta locală (102.414 cazuri, 0 erori) și **1.276** de tranziții din cohorta dirijată (664 cazuri, 0 erori). Pe ancora ordinară `18→23→27` avem **99.146** trasee complete locale (`102.257` pe `18→23` cu `s=0`, `99.203` pe `23→27` cu `s=0`) și **85** dirijate.

| Prag bloc | Tranziții locale (`102.414`) | `L ≤ m` (eșec dim., local) | `V₀ = 0` (local) | `V ≡ 0` / eșec deplasat (local) | Tranziții dirijate (`664`) | `L ≤ m` (dirijat) | `V₀ = 0` (dirijat) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `→ 23` | 102.414 | 0 (`L=24 > 18`) | 252 | 206 | 379 | 0 | 145 |
| `→ 27` | 102.208 | **102.208 (100%)** | 6.485 | — | 327 | 279 (`85,3%`) | 119 (`21/48` pe `L>m`) |
| `→ 30` | 95.766 | **95.766 (100%)** | 31.024 | — | 246 | 225 (`91,5%`) | 87 |
| `→ 32` | 64.763 | **64.763 (100%)** | 36.659 | — | 168 | 159 (`94,6%`) | 63 |
| `→ 34` | 28.114 | **28.114 (100%)** | 25.299 | — | 110 | 105 (`95,5%`) | 67 |
| `→ 35` | 2.818 (`L=0`) | terminal | — | — | 46 (`L=0`) | terminal | — |

---

## 4. Trei primitive exacte pe porți (VERIFIED pe 103.078 cazuri, ambele sensuri)

Toate cele trei primitive au fost simulate bit cu bit în `ExactGateSim` pe toate cele trei cohorte (`designed` 664, `historical` 14, `weighted` 102.400; total **103.078**), cu injecție de fază externă `z_ext` între tur și retur, verificare completă a valorilor, a fazei externe, a fiecărui semn HMR, a resetării ancilelor și cu ramura dezactivată (`c = 0`) purtând date reale ocupate (inclusiv `B₀ = 0` în 235 de cazuri dirijate la **P1**).

| Primitivă (VERIFIED) | Ancoră & operație | T tur | T retur | Vârf Q (incl. 840 date) | Ancile proprii | HMR dus+întors / caz | Total verificări semn HMR |
|---|---|---:|---:|---:|---:|---:|---:|
| **P1** (`emit_h1_covector_pay_dv`) | `h=1, m=18, L=32`: faza `(-1)^{c·Tr⟨μ, D·V⟩}` fără a materializa `D` (18 cuvinte) | **900** | **900** | **883 Q** (`≤ 889 Q`) | 42 biți (`12` pt. `acc` + `30` pt. `inv`) | 168 | **17.317.104** |
| **P2** (`emit_t5_covector_pay_dv`) | `t=5, m=18→23, s=0, L=8`: contracție adjunctă prin produs mijlociu transpus (21 pct.) fără `D₁…D₇` | **1.134** | **1.134** | **973 Q** (`840 + 108(p₅,u₅) + 1(c) + 24`) | **24 biți** | 1.008 | **103.902.624** |
| **P3** (`emit_ldu_tail_*`) | `t=5, m=18→23, s=0`: ștergere HMR asimetrică a lui `Q[13:18]` prin `z¹⁰Q = vB + q₅A` | **120** | **972** | **1.033 Q** (`840 + 120(v,q₅) + 60(Q_hi) + 1(c) + 12`) | **12 biți** | 396 | **40.818.888** |
| **Total verificat pe porți** | Toate 103.078 cazuri, 0 erori valoare/fază/ancile | — | — | — | — | — | **162.038.616** |

**Detalii structurale verificate:**
- **P1 (883 Q ≤ 889 Q):** termenul `k = 0` (`D₀ = 1`) costă **0 T** (`CZ`), inversul condițional `c·B₀⁻¹` costă `78 T` pe tur + `66 T` la dezcalcul (eliberând cei 30 biți din `inv_into` înainte de alocarea lui `acc`), contracția `acc = Σ_{k=1}^{18} B_k · c_k(μ, V)` costă `18 × 42 = 756 T` pe 1 cuvânt ancilă, faza `Tr₁₂(yi·acc)` costă **0 T** (`trace_cz`), iar ștergerea HMR a lui `acc` costă **0 T** (`payprod`). Se economisesc 17 cuvinte (204 biți) față de materializarea lui `D = ρ·B` (1.056 Q).
- **P2 (24 biți ancilă, 973 Q total):** folosește transpunerea lui `C(z)·P_rev(z)` (`10` puncte Vandermonde × `54 T = 540 T`) și `C(z)·U_rev(z)` (`11` puncte × `54 T = 594 T`), contractând `V₈`, `A[6:16]`/`B[5:16]` și `(p₅, u₅)` punct cu punct cu numai 24 biți ancilă (`tmp` + `mask`), în loc de 84 biți pentru `D₁…D₇`. Lățimea totală onestă `973 Q` arată însă direct de ce menținerea lui `(p₅, u₅)` (108 biți) scoate schema din bugetul de `889 Q`.
- **P3 (asimetrie verificată 8,1×: 120 T tur vs. 972 T retur):** demonstrează constructiv munca comună doar pe retur pe identitatea de ieșire `Q[13+k] = [z^(23+k)](v·B + q₅·A)`. Pe tur, măsurarea HMR a celor 5 cuvinte `Q[13:18]` este plătită la `120 T` (doar 10 măști condiționale `c` a câte `12 T`, câte una pe rând pe 12 biți ancilă; `0 T` dacă ar fi necondiționată), pe când pe retur reconstrucția lui `Q[13:18]` necesită două apeluri `couple` în 9 puncte (`18 × 54 = 972 T`).

---

## 5. Ecranul global de buget (`j.budget3`, `j.whole3`, 65.536 partiții × 262 lățimi)

### 5.1. Eroziunea bugetului cu lățimea `q` (PROJECTED)

La `q = 889`, plafonul disponibil pentru înlocuirea părții drepte (inclusiv fuziunea la părinte, cu `Q→N` gratuit) este `90.860,054 T` la `300 B` și `80.238,459 T` la `290 B`. Fiecare cuvânt suplimentar (+12 Q) penalizează `q²` cu ~2,7% din întregul circuit (~325k T), reducând rapid bugetul rămas (chiar ținând cont de ieftinirea copilului stâng `left_T(q)` din `j.budget3`):

| Lățime `Q` | Cuvinte libere | `budget3(Q, 300)` (T) | `budget3(Q, 290)` (T) | Scor bază `102.228 T` (B) |
|---:|---:|---:|---:|---:|
| 889 | 4 | **90.860,054** | **80.238,459** | 310,703 |
| 913 | 6 | 76.595,671 | 66.525,155 | 325,453 |
| 936 | 8 | 64.786,537 | 55.204,859 | 339,076 |
| 948 | 9 | 59.823,372 | 50.482,732 | 345,398 |
| 960 | 10 | 54.121,676 | 45.013,094 | 352,814 |
| 973 | 11 | 47.372,611 | 38.505,797 | 361,866 |
| 996 | 13 | 37.077,116 | 28.615,085 | 376,992 |
| 1033 | 16 | 24.083,907 | 16.210,337 | 399,517 |
| 1092 | 21 | 1.628,202 | −5.411,399 | 442,906 |
| 1150 | 25 | −18.969,049 | −25.316,474 | 490,939 |

Ultima lățime cu buget pozitiv este **`1096 Q`** la `300 B` și **`1075 Q`** la `290 B`.

### 5.2. Comparația exhaustivă a tuturor familiilor adjuncte / pe bloc (PROJECTED)

Pentru fiecare familie pe bloc am optimizat exact (DP peste toate cele 65.536 de partiții ale lui `18…35`) și peste fiecare prag de bloc `t_cap = 2…17`, permițând alegerea hibridă optimă bloc/secvențial. În **toate** familiile, optimul neconstrâns (`t_cap = 0`) colapsează la calea secvențială de bază `A` la `889 Q` (`310,703 B`). Mai jos este cel mai bun rezultat **netrivial** (cu economie efectivă de produse față de secvențial):

| Familie (PROJECTED, optim peste 65.536 partiții) | `t_cap` optim netrivial | Tăieturi optime | `Q` cerut | T dus+întors | Marjă față de 300 B (T) | Scor global (B) |
|---|---:|---|---:|---:|---:|---:|
| **A.** Bază 2-factori (`frontier.py`, Teorema 1 biliniar) | 0 | `23, 27, 30, 33, 35` | **889** | 102.228 | −11.367,946 | **310,703** |
| **C.** Produs mijlociu unificat `A·E` (contrafactual la `889 Q`) | — | `23, 27, 30, 33, 35` | 889* | 102.564 | −11.703,946 | 311,019 |
| **D1.** Bloc `2×2` (`4b`), **contrafactual ultra-optimist** (`M` gratuit, `(q_t,p_t)` gratuit, doar `2t+2` cuvinte) | 4 | `22, 26, 30, 34, 35` | 960 | **73.584** | −19.462,324 | **321,367** |
| **E.** Bloc LDU sensibil la fază (`3t` cuvinte, `M` gratuit, coadă asimetrică HMR) | 3 | `23, 26, 29, 32, 35` | 948 | 90.804 | −30.980,628 | 333,168 |
| **D4.** Bloc `2×2` Winograd (`3b+4t−2`, `4t+1` cuvinte, `M` gratuit) | 2 | `23, 27, 29, 31, 33, 35` | 948 | 97.524 | −37.700,628 | 340,362 |
| **D5.** Bloc `2×2` Winograd (`4t+1` cuvinte, cu marginea `2t(t−1)` pt. `M`) | 2 | `23, 27, 29, 31, 33, 35` | 948 | 98.868 | −39.044,628 | 341,801 |
| **D2.** Bloc `2×2` (`4b`, lățime `4t+1` cuvinte, `M` gratuit) | 3 | `23, 26, 29, 32, 35` | 996 | 88.116 | −51.038,884 | 360,315 |
| **D3.** Bloc `2×2` (`4b`, lățime `4t+1` cuvinte, cu marginea `2t(t−1)` pt. `M`) | 3 | `23, 26, 29, 32, 35` | 996 | 92.148 | −55.070,884 | 365,080 |

*\*Nota C: produsul mijlociu unificat necesită de fapt acces simultan la `A` și `E` (rang afin 1.176 biți, peste `1096 Q` unde bugetul de `300 B` devine negativ); chiar acordat contrafactual la `889 Q`, este mai scump cu `+336 T` decât baza `A`.*

### 5.3. Ecranul de sensibilitate asimetrică la `889 Q` (PROJECTED)

La `889 Q`, pragurile cer economii **dus-întors** de cel puțin **11.367,946 T** (`≥ 271` produse dus-întors) pentru `300 B` și **21.989,541 T** (`≥ 524` produse dus-întors) pentru `290 B`, **înainte** de controale, termeni de cap, normalizare, acces și `Q→N`. Chiar în scenariul contrafactual extrem în care **întreaga** transportare triunghiulară a reziduului pe un sens întreg (`299` produse = `12.558 T`) ar dispărea gratuit la `889 Q`, totalul ar rămâne `89.670 T` (`298,880 B`), lăsând doar **`1.190,054 T`** pentru toate omisiunile și fiind încă cu **`9.431,541 T`** peste plafonul de `290 B`.

---

## 6. Concluzie și reproducere

**Concluzie.** Adjoncțiile, principiul de transpunere, covectorii de reziduu și dezcalculul sensibil la fază furnizează primitive locale exacte și utile pentru comprimarea lățimii în plăți de fază (**P1** la `883 Q`, **P2** cu `24` biți ancilă) și pentru dezcalcul asimetric (**P3**, raport `8,1×`), însă **nu** produc un câștig global sub `300 B` sau `290 B` pe reperul DQI `[4095, 4025, 71]`: partajarea biliniară rând–reziduu este identic nulă (Teorema 1), covectorii de reziduu nu pot anula costul T al facturilor raționale sau triliniare și se blochează dimensional după primul bloc (Teorema 2), iar orice comprimare pe blocuri `2×2` sau LDU pierde în fața penalizării `q²·T`. Nu se recomandă trecerea la build (`"build": false`, `"net_saving": null`).

**Reproducere deterministă:** în directorul `neon_adjoints`, comanda unică:
```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_03\neon_adjoints'; python -I -B ..\guard.py check.py
```
generează determinist [receipt.json](receipt.json) și [handoff.json](handoff.json) (rulat în `56,7 s` CPU activ, vârf RSS `105,6 MB`, 0 avertismente, 0 erori). *(Notă de mediu Windows PowerShell 5.1: atribuirea `$env:CUDA_VISIBLE_DEVICES=''` elimină variabila în PS 5.1; în PS 7 / `ProcessStartInfo` variabila este păstrată ca șir vid `""` conform `assert` din `guard.py`.)*
