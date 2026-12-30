<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 7 · `neon_h` · Reproiectarea structurală a lui H prin recurență Block-Padé și fuziune Horner

**Rezumat executiv.** Am preluat modulul `H` din runda 5 ([MATH.md](../../pair_council_05/astra_link/MATH.md), [bridge.py](../../pair_council_05/astra_link/bridge.py), `3.215.440 T/sens` `PROJECTED` la `Q=876`) și l-am reproiectat structural în trei piese compozabile, fără recalcularea modelului de 3,2M și fără ramificații clasice dependente de date:

1. **VERIFIED la nivel de biți (`102.440 + 176 = 102.616` intrări, `Q=876`, zero erori HMR).** Am înlocuit faza `merge` cubică `O(n^3)` din R5 (`636.846 T/sens` pe cuvinte) cu o **fuziune reversibilă Horner `O(n^2)`** care descompune orice salt de grad variabil $h \in \{1,\dots,35\}$ în $h$ pași elementari de grad 1, cu inversare pe 3 biți fără ancile în $\mathrm{GF}(8)$ (`3 CCX`), deplasare non-ciclică de cost $k - 2^b$ și scanare într-o singură trecere cu checkpoint-uri `B=12`.
   - **Port monic `(N, D)` (840 biți, exact `Q=876`, 36 biți curați):** **`150.486 T` dus / `150.416 T` întors** (**reducere `4,23×`** față de R5 `merge`), cu **7.209.574.400** de semne HMR ponderate verificate independent, zero erori de valoare și restaurare exactă bit cu bit.
   - **Port proiectiv unitar `(\beta_s N, \beta_s D, \beta_s)` (852 biți, `Q=888`, zero scalări ale lui $E$):** **`132.114 T` dus / `132.044 T` întors** (**reducere `4,82×`** față de R5 `merge`), cu **6.273.228.800** de semne HMR ponderate verificate.
   - **Adaptorul `low_bit` `(N, D) ↔ (S_0…S_34, D)`:** compilat și verificat pe biți în ambele sensuri pe toate cele `102.616` cazuri cu **`6.174 T/sens`, `Q=840`, 0 ancile, 0 HMR**.
   - **Inversarea de serie `dc_series_inv_bit` `O(n log n)` + HMR:** verificată pe biți ca involuție exactă pentru pasul central rădăcină (`min_P=24, max_P=58`) la **`53.178 T`, 24 ancile (`Q<=864`), `2.268 HMR`** (reducere **`>12×`** față de `power()` din R5 la `n=35`).
2. **VERIFIED la nivel de cuvinte (`102.440 + 176` intrări, ambele sensuri fără istoric).** Am construit recurența asimetrică **Block-Padé / Half-GCD (`BlockH`)** care încorporează pivotul central de grad variabil $d + h_{s+1} \ge m + 1$ direct în zerourile coloanei `u` (fără stivă de decizii) și folosește identitatea exactă Möbius de tranziție pe blocuri. Pe întregul lot comun de `102.440` intrări, toate cele patru amprente SHA-256 (`pair`, `initial`, `numerator`, `locator`) coincid exact cu [linked_H.json](../../pair_council_05/receipts/linked_H.json), iar inversa din stare proaspătă reface exact toate cele `70` de momente `S_0…S_69`.
3. **PROJECTED calibrat pe biți pentru `BlockH` complet (`6,49×` reducere față de R5, dar încă peste plafonul 290 B).** Folosind costurile exacte măsurate pe biți ale fiecărei primitive pe fiecare dimensiune a arborelui DP, cel mai bun `BlockH` complet monic la `Q=876` (`SPLIT_MONIC`: `35 → 8 | 1 | 26 → 7 | 1 | 18 → …`) atinge **`495.686 T` dus / `495.616 T` întors** (`501.860 / 501.790 T` spre portul `(S_0…S_34, D)`), reducând faza `series` de **`7,47×`** (`2.578.594 → 345.200 T`) și întregul `H` de **`6,49×`** față de `3.215.440 T/sens`. Totuși, dus–întors **`991.302 T`** depășește în continuare bugetul rămas înainte de `h=9` (`251.855,432 T` la `Q=876`). **Nu revendicăm un scor nou sau build.** Statutul `CERTIFIED` aparține exclusiv arhivei istorice `#76`.

---

## 1. Diagnoza barierei `O(n^3)` din R5 și legea de conservare pe 70 de cuvinte

În [receipt.json](../../pair_council_05/astra_link/receipt.json) din R5 (citit direct, fără recalculare), costul `H` de `3.215.440 T/sens` se împarte în `series = 2.578.594 T` și `merge = 636.846 T`, dominate de trei termeni cubici `O(n^3)` și normalizări repetate `O(n^2)`:

- `series.reciprocal = 1.801.800 T` (56,0%): inversarea întregii serii de lungime $2n$ prin $c \leftarrow c \cdot c^{2^p}$ ($p=1,2,4$) la fiecare dintre cei 35 de cursori `off = 0…34`, cu dublă calculare+ștergere a temporarului $z$.
- `series.CSWAP + merge.CSWAP = 416.760 T` (13,0%): rotații și intercalări repetate pentru fiecare $h \in \{2,\dots,n\}$ la fiecare cursor.
- `merge.convolution = 299.880 T` (9,3%): $7.140$ produse $\mathrm{GF}(4096)$ deoarece fiecare cursor $n$ plătește $n(n-1)/2$ produse pentru un $h$ necunoscut cuantic.
- `series.transfer + merge.transfer + inverses = 232.476 T` (7,2%): $35^2 + \binom{35}{2} = 1.820$ scalări controlate la `120 T/cuvânt`.

**De ce algoritmii clasici `O(n^2)` (Berlekamp–Massey / `riBM` / Euclid Sugiyama) nu încap direct în `Q=876`.** La `Q=876` există exact `840` biți de date (70 de cuvinte) și `36` biți curați (3 cuvinte auxiliare). În algoritmul Euclid Sugiyama $(A_{t-1}, A_t, U_{t-1}, U_t)$ sau în `riBM` $(\Lambda, B, \delta, \theta)$, starea intermediară la grad $d$ necesită $(140 - 2d)$ cuvinte (`105` cuvinte = `1.260` biți la $d=17$, `138` cuvinte la $d=1$). Orice schemă în `Q=876` trebuie să mențină o bijecție comprimată pe exact `70` de cuvinte — adică `2d` cuvinte pentru prefixul deja rezolvat și `2(n-d)` cuvinte pentru raportul rezidual $F_s(z) = A_s / A_{s-1} \bmod z^{2(n-d)}$.

---

## 2. Reproiectarea structurală: trei identități exacte

### 2.1 Identitatea de tranziție Block-Padé cu pivot de grad variabil

Fie $F(X) = \sum_{i \ge 0} S_i X^{-1-i} = z S(z)$ cu $z = X^{-1}$, dată până la $z^{2n}$. La o tăietură publică $m \in \{1,\dots,n-1\}$, rulăm recursiv `series(m)` pe primele $2m$ cuvinte $S_0\dots S_{2m-1}$. Se extrage prefixul maximal de fracție continuă $CF_1 = [(a_1, Q_1),\dots,(a_s, Q_s)]$ de grad total $d = \sum_{r=1}^s h_r \le m$, cu matricea unimodulară (până la $\alpha = \prod_{r=1}^s a_r \neq 0$):
$$M_1(X) = \prod_{r=1}^{s} \begin{pmatrix} 0 & a_r \\ 1 & Q_r(X) \end{pmatrix} = \begin{pmatrix} A(X) & B(X) \\ C(X) & D_1(X) \end{pmatrix}, \qquad A D_1 + B C = \alpha.$$

În cele $2m$ cuvinte ale prefixului, `u[0..d-1], v[0..d-1]` conțin $CF_1$ (cu `u[d-1] = a_s != 0`), `u[d..m-1] = 0`, iar `v[d..m-1]` conține coada nenulă a seriei reziduale $f_s[m-d \dots 2(m-d)-1]$ (primele $m-d$ cuvinte ale lui $f_s$ fiind nule prin maximalitatea lui $d$).

Definind $D_1^*(z) = z^d D_1(1/z)$ ($D_1^*(0)=1$), $C^*(z) = z^{d-h_s} C(1/z)$, $B^*(z) = z^{d-1} B(1/z)$ și $\hat{C}^*(z) = \alpha^{-1} C^*(z)$, obținem exact:
$$D_1^*(z) S(z) = B^*(z) + z^{2d} u(z) \pmod{z^{2n}}, \qquad u(z) = \frac{\alpha f_s(z)}{D_1^*(z) + z^{h_s+1} C^*(z) f_s(z)} \pmod{z^{2(n-d)}}.$$

Această ecuație produce **patru proprietăți structurale decisive** (verificate în [block_h.py](block_h.py) și [check.py](check.py)):

1. **Liniarizarea cozii la $d < m$:** Deoarece $f_s(z) = O(z^{m-d})$, termenul neliniar $z^{h_s+1} C^* f_s^2 = O(z^{2(m-d)+h_s+1})$ se anulează identic modulo $z^{2(m-d)}$. Prin urmare, pe primele $2(m-d)$ cuvinte ale lui $u(z)$, $u_{\text{tail}}(z) = \alpha f_{s,\text{tail}}(z) / D_1^*(z) \bmod z^{m-d}$ (o simplă deconvoluție triunghiulară).
2. **Reconstrucția reversibilă a ferestrei LFSR cu $D_1(0) = 0$ permis:** Din $(B^*, D_1^*)$ obținem $S_0\dots S_{d-1}$ în loc prin `low`. Fie $L \le d$ cel mai mare indice cu $d_L \neq 0$ ($d_{L+1}=\dots=d_d=0$). Coada $\text{tail}_r = \sum_{j=r+1}^d d_j S_{2m+r-j}$ depinde **exclusiv** de fereastra activă $S_{2m-L}\dots S_{2m-1}$ de lungime $L$, unde pivotul $d_L \neq 0$ garantează inversibilitatea pasului LFSR $S_t = d_L S_{t-L} \oplus \sum_{j=1}^{L-1} d_j S_{t-j} \oplus [t \ge m+d]\,u_{\text{tail}}[t-m-d]$. După adăugarea lui $\text{tail}_r$ în `u_high`, LFSR-ul se rulează exact înapoi, restaurând $S_0\dots S_{d-1}$.
3. **Absorbția neliniarității în pasul pivot central (o singură inversare de serie):** Fie $h_{s+1} \ge 1$ prima poziție nenulă în $u[0\dots n-d-1]$, deci $u(z) = z^{h_{s+1}-1} \tilde{u}(z)$ cu $\tilde{u}(0) = \alpha a_{s+1} \neq 0$. Inversând identitatea Möbius, obținem direct ieșirea pasului pivot central $(Q_{s+1}, f_{s+1})$:
   $$\frac{a_{s+1}}{\tilde{f}_s(z)} = \frac{1}{D_1^*(z)} \left( \frac{\alpha a_{s+1}}{\tilde{u}(z)} + (\alpha a_{s+1}) z^{h_s + h_{s+1}} \hat{C}^*(z) \right) \pmod{z^{P_{\text{len}}+1}},$$
   unde $P_{\text{len}} = 2(n-d) - h_{s+1}$. Când $h_{s+1} = 0$ (într-un subapel cu salt care traversează sub-blocul), coada nenulă a lui $u$ se reconvertește reversibil la $f_{s,\text{tail}} = \alpha^{-1} D_1^* u_{\text{tail}}$.
4. **Mărginirea exactă a preciziei și eliminarea stivei de indici (`d` și `d'` incluși în date):** Prin maximalitatea lui $d$, orice pivot central nenul satisface **$d' = d + h_{s+1} \ge m + 1$**, garantând două proprietăți universale pe 100% din intrări:
   - **Precizia maximă scade la $P_{\text{len}} \le 2n - m - 1$** (iar $P_{\text{len}} \ge n - m$ este necondiționat activ, permițând `O(n log n)` necontrolat pe $[1\dots n-m]$).
   - **Subproblema dreaptă are dimensiune garantată $n - d' \le n - m - 1$**, iar atât $d$ (ultimul `u[j] != 0` cu $j < m$) cât și $d'$ (primul `u[j] != 0` cu $j \ge m$) rămân permanent lizibile din coloana `u` atât înainte, cât și după apelul drept — eliminând complet orice jurnal de ramificații în recurența inversă. În plus, ori de câte ori $d < m$, cuvântul `u[d]` este garantat `0` și poate găzdui $\alpha$ temporar cu 0 ancile suplimentare.

### 2.2 Fuziunea reversibilă Horner `O(n^2)` și inversarea în loc în $\mathrm{GF}(8)$

Pentru a elimina factorul cubic din `merge` (`7.140` produse în R5), descompunem fiecare salt $(a, Q(X) = X^h + q_1 X^{h-1} + \dots + q_h)$ în $h$ pași Horner de grad 1, executați câte unul pe cursor $j = n-1,\dots,0$:

- La capătul drept al saltului (`cnt == 0` și `U[j] != 0`), interschimbăm `U[j+1..n-1] ↔ V[j+1..n-1]`.
- În interiorul saltului (`cnt > 0`), deplasăm `U[j..n-1]` la stânga cu 1 (păstrând $a$ la `U[j]` și $X^{\text{cnt}} E$ aliniat exact la `U[j+1..n-1]`, cu zerouri la coadă).
- Efectuăm o singură convoluție liniară `V[j+i] ^= V[j] * U[j+i]` ($i=1\dots n-1-j$): total **exact $\binom{35}{2} = 595$ produse** (`24.990 T`, reducere **`12×`** față de `299.880 T` din R5).
- La frontiera stângă `boundary = (j == 0) ∨ (U[j-1] != 0)`, adăugăm $X^h E$ în `V`, scalăm `U[j+1..n-1]` cu $a$ prin `retain.py` HMR (`78 T/cuvânt`), deplasăm `U[j..n-1]` înapoi la dreapta cu `cnt` printr-o rețea non-ciclică de exact $\sum_b (k - 2^b)$ `CSWAP` pe cuvinte (economisind `6.924 T` față de rotația ciclică) și decodăm/anulăm simultan `cnt`, `stay_jump` și `close_jump` printr-o singură scanare de zerouri inițiale cu checkpoint-uri `B=12`.
- **Inversare pe 3 biți fără ancile în $\mathrm{GF}(8)$ (`inv3_inplace_ops`):** În `retain.py`, calculul $t \mapsto t^6$ peste $\mathrm{GF}(8)$ aloca 3 biți separați (`z`), împingând vârful la `39` biți auxiliari (`> 36`). Prin sinteză BFS exactă pe 3 biți, realizăm involuția $t \mapsto t^6$ **în loc** cu exact **`3 CCX` și 0 ancile**, reducând vârful `inv_alloc` la `27` biți și încadrând întreaga fuziune monică în exact **`Q = 876`** (`aux = 36`).

### 2.3 Portul proiectiv unitar și teorema de compatibilitate / lățime în turn

Prin conjugarea diagonală $L_{j-1}^{-1} \begin{pmatrix}0 & a_j\\ 1 & Q_j\end{pmatrix} L_j = \begin{pmatrix}0 & 1\\ 1 & \tilde{Q}_j\end{pmatrix}$ cu $\beta_0=\beta_{-1}=1$, $\beta_j = \beta_{j-2}/a_j$, $c_j = \beta_j/\beta_{j-1}$ și $\tilde{Q}_j = c_j Q_j$, produsul matricial devine simetric și fără scalări pe $E$:
$$\begin{pmatrix} \tilde{N} \\ \tilde{D} \end{pmatrix} = \prod_{j=1}^{s} \begin{pmatrix} 0 & 1 \\ 1 & \tilde{Q}_j \end{pmatrix} \begin{pmatrix} 0 \\ 1 \end{pmatrix} = \beta_s \begin{pmatrix} N \\ D \end{pmatrix}.$$

**Compatibilitate cu turnul R6 (VERIFIED, 26 cazuri diverse).** Sub cele 6 plieri aditive `GF(4096) → GF(64)` din [transfer.py](../../pair_council_06/synthesis/transfer.py), factorul global $\lambda = \beta_s \in \mathrm{GF}(4096)^*$ se ridică omogen la $\lambda^{64}$ atât în $J_0$ cât și în $J_1$, deci se simplifică identic în `diagonal(a, b, u, m)`, producând exact aceleași polinoame locale $(D_u, N_u)$ la `h=6` și `h=9`.

**Constrângerea cuantică a portului proiectiv (măsurată pe biți).** Spre deosebire de un model analitic care presupune termen dominant $1$ pentru $\tilde{Q}_j$, compilarea exactă pe biți arată că:
1. Termenul $c_j X^h \tilde{E}$ cere produs `cj_masked * U[k]` (`42 T/cuvânt`) în loc de `add_word` (`12 T/cuvânt`) + scalare `E` (`78 T/cuvânt`), deci câștigul real la `n=35` este **`18.372 T/sens`** (`150.486 → 132.114 T`), nu `49k T`; iar pentru sub-blocuri mici $m \le 11$, fuziunea monică este chiar mai ieftină decât cea proiectivă (crossover la $m=15$) din cauza celor două scalări ale cuvântului `lead_D` per cursor.
2. Coeficientul dominant $\beta_s = \tilde{D}_{35}$ ocupă **12 fire vii suplimentare** (`852` biți în loc de `840`) și nu poate fi șters local din $(N, D)$ fără inversarea lui `H`. Păstrarea sa vie ridică vârful la **`Q = 888`** (reducând plafonul 290 B înainte de `h=9` de la `251.855,43 T` la `243.339,41 T`, penalizare `8.516 T` dus–întors).

---

## 3. Rezultate verificate pe biți și comparație pe aceleași `102.440` intrări

Toate experimentele au fost rulate determinist pe CPU prin `python -I -B ..\guard.py check.py` ([receipt.json](receipt.json), `peak_RSS = 177.762.304` octeți, `608,188 s` total).

### 3.1 Circuite complete VERIFIED la nivel de biți (`X, CX, CCX, CSWAP, HMR, CZ_IF, Z_IF`)

| Circuit verificat pe biți | Interfață | `T_forward` | `T_inverse` | `peak_Q` | HMR (dus / întors) | Cazuri verificate | Comparație cu R5 |
|---|---|---:|---:|---:|---:|---:|---|
| **`low_bit`** | `(N, D) ↔ (S_0…34, D)` | **6.174** | **6.174** | **840** | `0 / 0` | `102.440 + 176` | R5 `low` era doar pe cuvinte (`6.174 T`) |
| **`horner_merge_monic_bit`** | `CF ↔ (N, D)` (840 b) | **150.486** | **150.416** | **876** | `35.168 / 35.238` | `102.440 + 176` | **`4,23×` sub R5 `merge`** (`636.846 T`) |
| **`horner_merge_proj_bit`** | `CF_proj ↔ (\beta_s N, \beta_s D, \beta_s)` (852 b) | **132.114** | **132.044** | **888** | `30.596 / 30.666` | `102.440 + 176` | **`4,82×` sub R5 `merge`**, 0 scalări pe `E` |
| **`dc_series_inv_bit`** (rădăcină `35,11`) | `c(z) ↔ 1/c(z) mod z^{L+1}` (`24≤L≤58`) | **53.178** | **53.178** | **≤864** (`aux=24`) | `2.268 / 2.268` | `176` (involuție) | **`>12×` sub R5 `power(n=35)`** |

- **Semne HMR ponderate verificate fără nicio eroare:** `7.209.574.400` pentru `horner_merge_monic_bit` și `6.273.228.800` pentru `horner_merge_proj_bit`.
- **Legătură criptografică SHA-256 cu R5 [linked_H.json](../../pair_council_05/receipts/linked_H.json) pe aceleași `102.440` intrări (`102.400` ponderate $w_k^2$ + `40` dirijate):**
  - `pair_sha256` = `2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c` (identic R5)
  - `initial_sha256` = `13bb8968e8252b5ce08e2edc276bed7853776a029440711b54363017c961e75d` (identic R5)
  - `numerator_sha256` = `d6af49f39e7742bd2b0dfd384973054fdc76f2e2da0dd02797ccf17da3c4d938` (identic R5)
  - `locator_sha256` = `85978249d06d3c2ab72f16928ca92e6385a5a54aa4e5e8187592c599ee447715` (identic R5)
- **Amprente de circuit (`ledger_sha256` pe 176 cazuri limită, op-count identic pe 102.440):**
  - `low_bit`: fwd `e483196f…`, inv `a9d6ecae…`
  - `horner_merge_monic_bit`: fwd `46e006d5…`, inv `507f1b5f…`
  - `horner_merge_proj_bit`: fwd `2d5eb71c…`, inv `2d79fac4…`
  - `dc_series_inv_bit (24..58)`: `be22a040…`

### 3.2 `BlockH` complet calibrat pe biți (`PROJECTED`) față de R5 (`3.215.440 T/sens`)

Algoritmul complet `BlockH` (dus + inversă din stare proaspătă fără istoric) este **VERIFIED pe cuvinte** pe toate cele `102.440` intrări R5 (0 erori de valoare, 0 erori de restaurare) și pe toate cele `176` cazuri limită (`k=0…35`, toate salturile `h=1…35`, `D_1(0)=0`, pivoturi ce traversează tăietura $d<m$, vectorul nul). Costurile de mai jos sunt **PROJECTED calibrat pe biți**, folosind tabelele exacte măsurate în `BitSim` pentru fiecare `horner_merge(m)` și `dc_series_inv(n, m)` din arbore:

| Variantă `H` | Arbore de scindare | `series` T | `final_merge` T (dus / întors) | Total `(N,D)` dus / întors | Total `(S_0…34,D)` dus | `peak_Q` | Factor față de R5 |
|---|---|---:|---:|---:|---:|---:|---:|
| R5 `bridge.py` (`PROJECTED`, coerent) | secvențial `35…1` | `2.578.594` | `636.846 / 636.846` | `3.215.440 / 3.215.440` | `3.221.614` | 876 | `1,00×` |
| **`BlockH` monic (`SPLIT_MONIC`)** | `35 → 8\|1\|26 → 7\|1\|18 → 5\|1\|12 → …` | **`345.200`** | **`150.486 / 150.416`** | **`495.686 / 495.616`** | **`501.860`** | **876** | **`6,49×`** |
| `BlockH` monic (`SPLIT_ASYM`) | `35 → 11\|1\|23 → 7\|1\|15 → 4\|1\|10 → …` | `352.564` | `150.486 / 150.416` | `503.050 / 502.980` | `509.224` | 876 | `6,39×` |
| `BlockH` proiectiv complet (`SPLIT_ASYM`) | `35 → 11\|1\|23 → 7\|1\|15 → …` | `370.084` | `132.114 / 132.044` | `502.198 / 502.128` | `508.372` | 888 | `6,40×` |

**Descompunerea exactă a `series = 345.200 T` pentru `BlockH` monic (`SPLIT_MONIC`, `Q=876`):**
- `inv_series` (inversări de serie `dc_series_inv_bit` măsurate pe biți): `123.548 T` (față de `1.801.800 T` în R5 — **`14,6×` reducere**)
- `merges` (4 fuziuni interne Horner pe nivel, măsurate pe biți): `67.820 T`
- `conv` (convoluții/deconvoluții pe benzi de grad $m$): `51.198 T`
- `ctrl` (rotații și scanări `d`, `d'`): `45.486 T`
- `lfsr` (reconstrucția și restaurarea ferestrei active de lungime $L$): `30.142 T`
- `scale` (normalizările pivoturilor centrale): `27.006 T` (față de `154.140 T` în R5 `series` — **`5,7×` reducere**)

---

## 4. Compatibilitatea interfeței, limite reale și concluzie strategică

**Rectificare la integrare.** Coordonatorul a verificat [tăietura 8 pe lotul mare](../receipts/monic7.json) și a corectat aici suprapunerea porturilor H și efectivul testului de inversare. [Buget consolidat](../chair/JOINT.md).

1. **Compatibilitatea exactă a ieșirii `H` (`(N, D)` ascendent vs. forma `U` monică):**
   - **Compatibil direct cu `(N, D)` ascendent (840 biți, `Q=876`):** **DA.** Atât `BlockH` complet monic, cât și circuitul verificat pe biți `horner_merge_monic_bit` produc `(N, D)` monic exact (inversarea ordinii cuvintelor din descendent în ascendent este o simplă redenumire/permutare statică de fire, `0 T`, `0` ancile), cu amprentele `numerator_sha256` și `locator_sha256` identice cu [linked_H.json](../../pair_council_05/receipts/linked_H.json) pe toate cele `102.440` intrări. Această ieșire coincide cu cea a lui `series7` după reordonarea statică. Prin `low_bit` (`6.174 T/sens`, `Q=840`, `0` HMR) se obține reversibil și portul `(S_0…S_34, D)`.
   - **Compatibil cu forma `U` monică preformată (consumată de `compact`, `2.720 T/sens`):** **NU.** Nici `BlockH`, nici `horner_merge_monic_bit` nu produc forma `U` monică preformată (lipsește transformarea din `(N, D)` sau din `S_0…S_69` în `U`). Varianta proiectivă `horner_merge_proj_bit` produce `(\beta_s N, \beta_s D, \beta_s)` ne-monic pe `852` biți (`Q=888`), compatibil algebric cu plierile proiective (`\beta_s^{64}` se simplifică în `diagonal`), dar incompatibil direct atât cu un port strict de `840` biți monic, cât și cu `U` monic fără normalizare și fără rezolvarea celor `12` fire vii ale lui $\beta_s$.
2. **Costuri reale și comparație cu bugetul `290 B`:**
   - **Câștig structural real față de R5:** Trecerea de la `bridge.py` (`O(n^3)`, `3.215.440 T/sens`) la recurența asimetrică Block-Padé + fuziunea Horner `O(n^2)` + `dc_series_inv_bit` `O(n log n)` cu HMR și `inv3` în loc reduce `H` de **`6,49×`** la exact `Q=876` (**`495.686 T` dus / `495.616 T` întors** `PROJECTED` calibrat pe biți; fuziunea finală `horner_merge_monic_bit` este **VERIFIED pe biți** la **`150.486 / 150.416 T`**, reducere `4,23×` față de `636.846 T` din R5).
   - **Bilanț real combinat și limite nerezolvate:** Chiar și cu reducerea de `6,49×`, `BlockH` singur (`991.302 T` dus–întors la `Q=876`) depășește de **`3,94×`** întregul plafon rămas înainte de `h=9` (`251.855,432 T` dus–întors). Alegând BlockH și coada h=9, subtotalul proiectat este 1.056.683 T plus transferul încă necunoscut. În plus, faza `series` internă din `BlockH` (`345.200 T/sens`: LFSR pe fereastra activă $L$, convoluțiile pe benzi, fuziunea stânga–dreapta spre $\hat{C}$) este verificată pe cuvinte (`102.616` cazuri, ambele sensuri fără istoric) și calibrată pe primitive verificate pe biți, dar nu a fost compilată integral la nivel de porți ca un singur bloc.
   - **Motivul structural al pragului:** Constrângerea de `70 + 3` cuvinte (`Q=876`) exclude algoritmii clasici `O(n^2)` pe perechi de resturi (`riBM`/Sugiyama cer `105–140` cuvinte), iar amortizarea pe blocuri de dimensiune $m$ impune simultan `inv_series` (`123,5k T`), `final_merge` (`150,5k T`) și tranzițiile interne (`221,7k T`).
3. **Ce oferă `neon_h` consiliului:**
   - **Efective la porți.** Cele două fuziuni Horner și adaptorul low_bit au 102.616 intrări. Fuziunea proiectivă are Q=888. Proba de inversare de la rădăcină are 176 de intrări.
   - **Bugetul variantei monice.** Cele două fuziuni monice și coada cunoscută de la h=9 consumă 366.283 T. Această compunere depășește bugetul chiar înainte de taxarea seriei și a transferului. Nu rezultă o limită generală pentru alte familii de algoritmi. CERTIFIED rămâne exclusiv #76.

---

## 5. Reproducere și surse primare verificate

Comanda exactă de reproducere (în PowerShell 7.5+; în PowerShell 5.1 este necesară setarea variabilei goale `CUDA_VISIBLE_DEVICES` prin `SetEnvironmentVariableW` înainte de `python`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_07\neon_h'; $env:TEMP=$env:TMP=$PWD.Path; python -I -B ..\guard.py check.py
```

**Fișiere produse (`Apache-2.0`):** [gf.py](gf.py), [bit_ops.py](bit_ops.py), [block_h.py](block_h.py), [opt_schedule.py](opt_schedule.py), [check.py](check.py), [receipt.json](receipt.json), [handoff.json](handoff.json), [REPORT.md](REPORT.md).

**Surse primare verificate efectiv în proiect:**
- [pair_council_07/BRIEF.md](../BRIEF.md)
- [pair_council_06/RESULTS.md](../../pair_council_06/RESULTS.md), [synthesis/SYNTHESIS.md](../../pair_council_06/synthesis/SYNTHESIS.md), [synthesis/transfer.py](../../pair_council_06/synthesis/transfer.py), [synthesis/graded.py](../../pair_council_06/synthesis/graded.py), [chair/TAIL.md](../../pair_council_06/chair/TAIL.md), [chair/OBSTRUCTION.md](../../pair_council_06/chair/OBSTRUCTION.md), [chair/tower.py](../../pair_council_06/chair/tower.py), [chair/roll.py](../../pair_council_06/chair/roll.py), [chair/norm.cpp](../../pair_council_06/chair/norm.cpp)
- [pair_council_05/astra_link/MATH.md](../../pair_council_05/astra_link/MATH.md), [astra_link/bridge.py](../../pair_council_05/astra_link/bridge.py), [astra_link/receipt.json](../../pair_council_05/astra_link/receipt.json), [chair/linked_H.py](../../pair_council_05/chair/linked_H.py), [receipts/linked_H.json](../../pair_council_05/receipts/linked_H.json)
- [pair_council_02/chair/boolean.py](../../pair_council_02/chair/boolean.py), [chair/retain.py](../../pair_council_02/chair/retain.py), [chair/check.py](../../pair_council_02/chair/check.py)
- [pair_council_03/chair/dual.py](../../pair_council_03/chair/dual.py)
