<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 `direct_cross` (13.200 T) și celulele Hermite (8.925 T) în `#76` exact · Excludere decisivă la Q ≤ 889

**Verdict (`VERIFIED`): EXCLUDERE DECISIVĂ (nu există înlocuire eligibilă de build la $Q \le 889$).**
Am auditat exact `direct_cross` (**13.200 T** statice și taxate) și cele opt celule Hermite (**8.925 T** statice / **8.924,50 T** media analitică taxată; total în domeniu **22.125 T** statice) în codul exact `#76`, investigând toate cele trei direcții propuse:
1. evaluări transpuse comune între cele două capete/rânduri ale `direct_cross`;
2. partajarea cuadraticii ridicate la pătrat $X^4 + s^2 X^2 + p^2$ (și a identității locale $L_i(t)^2 = s_i^2$ în celulele Hermite);
3. combinarea unei celule Hermite cu produsele încrucișate vecine.

Toate cele trei direcții sunt blocate decisiv de obstrucții algebrice exacte și de plafonul strict de **24 qubiți liberi** ($865 + 24 = 889$). Singurul candidat nou complet funcțional la $Q = 889$ (celula Hermite inversă cu $N^{-1}$ partajat prin $L_i(t)^2 = s_i^2$ și ridicare la pătrat Frobenius $N^{-2}$) a fost implementat și verificat integral pe planuri de biți cu toate semnele HMR pe **102.400 probe $w_k^2$** (`0` erori de valoare, curățare sau fază): el economisește **86 T/celulă** la normă/diviziune (`429 → 343 T`), dar adaugă un al patrulea produs în $\mathrm{GF}(2^{24})$ (`+99 T/celulă`), rezultând o **regresie netă exactă de $+13\text{ T/celulă}$ ($+104\text{ T}$ static, $+104,447\text{ T}$ mediu taxat pe cele 8 celule)**. Nu revendicăm nicio economie și nu propunem build.

Verificarea reproductibilă este în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_cross/check.py), cu chitanța completă în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_cross/receipt.json) și sumarul structurat în [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_cross/handoff.json) (rulat prin `python -I -B ..\guard.py check.py`, RSS maxim **90,76 MB** `< 400 MB`, 1 CPU logic, `34,36 s`).

---

## 1. Contabilitate exactă `#76` în domeniu (`CERTIFIED` / `VERIFIED`)

- **`CERTIFIED` (exclusiv din arhiva `#76` [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra76_grandfusion_q889/RESULTS.json))**: circuit complet `Q = 889`, `325.796` T statice, medie oficială `325.266,923695` T/shot, scor `306,231705418 B`. S3: `converter` = `41.921` static (`41.921,000` taxat), `converter_return` = `47.038` static (`47.005,763743` taxat în reconstituirea oficială).
- **`VERIFIED` (reconciliere exactă din `evidence.zip/isolated/stack/calls.json`, `jet.json`, [levels.csv](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/levels.csv))**: la intrarea și ieșirea din `converter` și `converter_return` sunt ocupați **865 qubiți** (71 cuvinte = 852 date + 13 control/gauge), rămânând strict **24 qubiți auxiliari** până la `Q = 889`.

| Bloc S3 exact `#76` | Apel sursă (`source76`) | Dus (T) | Retur (T) | Total static (T) | Mediu taxat estimat (T) | Vârf Q |
|---|---|---:|---:|---:|---:|---:|
| `direct_cross` ($i = 0..4$, $k = 7..3$) | [held_pencil.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_pencil.py) `42(2k+1)` | 4.620 | 4.620 | **9.240** | 9.240,000 | 889 |
| `direct_cross` ($i = 5, 6$, $k = 2, 1$) | [held_phase_splice.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py) `99k` | 594 | 594 | **1.188** | 1.188,000 | 889 |
| `direct_cross` exterior (`dest ^= q_i * temp`) | `28 x 99` ($\mathrm{GF}(2^{24})$) | 1.386 | 1.386 | **2.772** | 2.772,000 | 889 |
| **Subtotal `direct_cross`** | `fwalk_unified` `:1245` / `:1212` | **6.600** | **6.600** | **13.200** | **13.200,000** | **889** |
| Celula Hermite 0 dus (`fused0`) | [polarized_gf16_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/polarized_gf16_kernels.py#L1261-L1306) | 366 | — | **366** | 366,000 | 889 |
| Celulele Hermite 1..7 dus (post-jet) | [jet_macros.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/jet_macros.py#L36-L52) `7 x 297` | 2.079 | — | **2.079** | 2.079,000 | 889 |
| Celulele Hermite 0..7 retur (`sequential`) | [r2_early.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/r2_early.py#L121-L138) + [npclose.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/stack/code/npclose.py) `8 x 726` | — | 5.808 | **5.808** | 5.807,500 | 889 |
| `top_trace` retur (celulele 0..7) | `8 x 84` (`2 x 42` / celulă) | — | 672 | **672** | 672,000 | 865 |
| **Subtotal celule Hermite** | `final_cells_fused0` + `fused0` | **2.445** | **6.480** | **8.925** | **8.924,500** | **889** |
| **Total domeniu investigat** | `direct_cross` + Hermite | **9.045** | **13.080** | **22.125** | **22.124,500** | **889** |

Diferența static–taxat pe `converter_return` se reconciliază exact analitic: `27,0` (ramura alternativă mutual-exclusivă `multi_qphase`) `+ 16 x 19/64 = 4,75` (`stream220`) `+ 8 x 4/64 = 0,50` (cele 8 gărzi `phase_inverse_six` din returul Hermite) `= 32,25`, deci `47.038 - 32,25 = 47.005,75` față de `47.005,763743` oficial.

---

## 2. Pista 1 · `direct_cross` (13.200 T) și evaluări transpuse comune între capete

### 2.1. Structura algebrică exactă (`VERIFIED` pe toate 28/28 perechile `#76`)
Cele 8 locuri `#76` (`converter_places = [3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502]`) au toate forma $m_i(X) = X^2 + X + \delta_i$. Prin urmare, pentru orice $i < j$, $m_j(X) \equiv \delta_j + \delta_i \in \mathbb{F}_{2^{12}}^* \pmod{m_i(X)}$ este un **scalar din corpul de bază**. Verificarea pe toate cele **28/28** perechi confirmă identitatea exactă:
$$s_i = P_{>i} \bmod m_i = \prod_{l=i+1}^7 (\delta_l + \delta_i) \in \mathbb{F}_{2^{12}}^*, \qquad M_{i,j}(f) = \frac{s_i}{\delta_j + \delta_i}\big(u_j f \bmod m_j\big), \quad u_j = (P_{>i}/m_j)^{-1} \bmod m_j.$$

La nivelul $i \in \{0..6\}$ ($k = 7 - i$), forma transpusă a contracției $T_i^{(r)}(c, y^{(r)}) = (c^T A_i y^{(r)}, c^T B_i y^{(r)})$ este înmulțirea $\Phi_i : U(X) \times Y(X) \mapsto U(X) Y(X) \bmod P_{>i}(X)$ a unui polinom liniar $U(X) = u_0 + u_1 X$ cu $Y(X)$ de grad $2k - 1$.

### 2.2. Obstrucții decisive (`VERIFIED`)
1. **Optimalitate exactă prin teorema lui Ja'Ja' peste $\mathbb{F}_{2^{12}}$ (1 rând și 2 rânduri simultane):** pe toate cele 7 niveluri $i = 0..6$, `check.py` a verificat că $A_i^{-1} B_i$ este **ciclic regulat** peste $\mathbb{F}_{2^{12}}$, cu polinom minimal exact $\prod_{j=i+1}^7 (X^2 + \delta_j^{-1} X + \delta_j^{-1})$ (fără rădăcini în $\mathbb{F}_{2^{12}}$, deoarece $\operatorname{Tr}(\delta_j) = 1$). Prin teorema lui Ja'Ja':
   - pentru **1 rând**, rangul biliniar exact peste $\mathbb{F}_{2^{12}}$ este $2k + 1$, atins exact de `held_pencil` (`42(2k+1)` T);
   - pentru **ambele rânduri $Y^{(0)}, Y^{(1)}$ simultan**, fasciculul $(A_i \oplus A_i, B_i \oplus B_i)$ are **2 factori invarianți identici nereproductibili**, deci rangul exact peste $\mathbb{F}_{2^{12}}$ este $4k + 2 = 2(2k + 1)$ — **economie zero** prin evaluări transpuse comune între capete peste $\mathbb{F}_{2^{12}}$.
2. **Bariera de qubiți la $Q \le 889$:** acumularea simultană a ambelor rezultate `temp[0]` (24 q) și `temp[1]` (24 q) necesită $865 + 48 = \mathbf{913 > 889}$ qubiți. Împărțirea pe jumătăți de 12 biți $(t_0^{(0)}, t_0^{(1)})$ urmate de $(t_1^{(0)}, t_1^{(1)})$ distruge fasciculul de grad 1 și dublează numărul de produse $\mathbb{F}_{2^{12}}$ de la $2k + 1$ la $4k$ (`168k` față de `84k + 42` T/rând).
3. **Subcorpuri, locuri de grad superior și polarizare $\mathbb{F}_4 / \mathbb{F}_{16}$:**
   - Locurile de grad $r \ge 2$ peste $\mathbb{F}_{2^{12}}$ costă $49{,}5;\; 55;\; 66$ T/grad ($> 42$ T/grad). Reducerea directă mod $m_j$ (`99k` T) bate `held_pencil` (`84k + 42` T) exact pentru $k \in \{1, 2\}$, selecție deja prezentă în `#76`.
   - Restricția $u_1 = 0$ dă înmulțirea $1 \times 2k$ în $\mathbb{F}_{2^{12}}$: peste $\mathbb{F}_{64}$, rangul Ja'Ja' este $\ge 6k$ (+ $\ge 2$ pentru $u_1$), adică $\ge 90k + 30\text{ T} > \min(84k + 42,\, 99k)$ pentru toate $k \in \{1..7\}$; peste $\mathbb{F}_{16}$, evaluarea bivariată a $U(X, z) Y(X, z)$ cere $5(2k+1)$ produse = $90k + 45\text{ T} > 84k + 42\text{ T}$.
   - Prin Teorema 2 din [THEOREM_POLARIZED_GF16_R5.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/THEOREM_POLARIZED_GF16_R5.md) ($R_{\mathrm{pol}} + \mathrm{MC}(Q_u) \ge R_{\mathrm{bil}}$), partajarea polarizată a unui singur operand stâng $c_j$ între 2 operanzi drepți independenți $(y_j^{(0)}, y_j^{(1)})$ pierde strict (`98 > 84` T peste $\mathbb{F}_4$, `110 > 90` T peste $\mathbb{F}_{16}$); fuziunea cu `xform(e, q, c)` pierde de asemenea (`20 + 25 + 45 + 45 = 135 > 126` T/punct, plus `80` T pentru $Q(q)$).
   - Fiecare mască binară nenulă pe cei 24 de biți de ieșire ai lui $T_i$ are rang exact $24k$ peste $\mathbb{F}_2$ (cu limitele binare Griesmer `[L, 24, 24k]_2` și `[L, 48, 24k]_2` raportate în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_cross/receipt.json)).
4. **Anularea lui `q_i` în `h[r] ^= q_i * temp` (2.772 T):** deși algebric $\frac{q_i T_i}{B_i} = \frac{T_i}{C_i}$ după `source_to_payloads`, evitarea înmulțirii cu `q_i` revine exact la etalonul $1/B_i$ din `emit_fusion.py`, care reintroduce `with_normalized_head` (`198` T/nivel = `2.772` T) și pierde `xform3_polarized` (`-1.056` T), `outer2x2_154` (`-224` T) și `fused0` (`-360` T).
5. **Verificare pe planuri de biți (`VERIFIED`):** `check.py` a simulat toate cele 7 niveluri `direct_cross` (ambele rânduri, dus + retur, `Q = 889`) pe **102.400 probe $w_k^2$** (`13.200` T exact, `0` erori de valoare/curățare/HMR; control negativ la nivelul 0: **50.248 / 102.400** inversări de fază).

---

## 3. Pista 2 · Celulele Hermite (8.925 T) și partajarea cuadraticii $X^4 + s^2 X^2 + p^2$

### 3.1. De ce $m_i^2 = X^4 + X^2 + \delta_i^2$ nu are cost în `fwalk_unified`
Spre deosebire de [SQUARE.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/chair/SQUARE.md) (unde cuadratica $q(X) = X^2 + sX + p$ era un registru cuantic), în `#76` factorii $m_i(X) = X^2 + X + \delta_i$ și pătratele lor $m_i(X)^2 = X^4 + X^2 + \delta_i^2$ sunt **constante publice**, astfel încât împărțirea și restul modulo $m_i$ sau $m_i^2$ costă deja **0 T** (hărți Clifford `chart`, `change63`, `entry63`).

### 3.2. Candidat testat pe planuri de biți: celula Hermite inversă cu $L_i(t)^2 = s_i^2$ (`VERIFIED`, +13 T/celulă)
În celula Hermite locală, $m_i(t^2) = t^4 + t^2 + \delta_i = (t^2 + t + \sqrt{\delta_i})^2$, iar locatorul satisface $L_i(t)^2 = (s + a\varepsilon)^2 = s^2 \in \mathbb{F}_{2^{24}}$, de unde identitatea exactă de inversă:
$$(s + a\varepsilon)(U + V\varepsilon) = s^2 u_0 + (s^2 v_0)\varepsilon \iff V \leftarrow s V + a U = s^2 v_0,\quad U \leftarrow \overline{s} U = N u_0,\quad V \leftarrow \overline{s}^2 V = N^2 v_0.$$
Deoarece ridicarea la pătrat Frobenius ($N \mapsto N^2$, $N^{-1} \mapsto N^{-2}$, $\overline{s} \mapsto \overline{s}^2$) este **0 T** (Clifford), putem calcula un **singur** $N^{-1}$ (`106` T), împărți $U$ la $N$ (`84` T) și $V$ la $N^2$ (`84` T), apoi achita măștile cu un singur `init_norm` (`42` T) + `phase_inverse_twelve_polynomial` (`27` T, 12 auxiliari $\implies$ vârf exact `889`).

Am implementat și verificat **ambele** celule (dus `jet_macros.joint` 297 T + mască $Z$ murdară + retur + `top_trace` 84 T) pe **102.400 probe reale $w_k^2$** (`seed = 0x76D310`), pe **64 cazuri de margine dirijate** și cu **control negativ pe 1.024 probe $w_k^2$**:

| Varianta celulei Hermite retur (cu `top_trace` 84 T) | Produse $\mathrm{GF}(2^{24})$ | Normă + diviziune + fază | Total static / celulă | Mediu taxat observat (102.400) | Vârf Q | Biți HMR / shot | Erori val. / HMR | Flips control neg. (1.024) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `#76` `r2_early.sequential` + `top_trace` | 297 (`3 x 99`) | 429 (`190 + 239`) | **810 T** | **809,937422 T** | 889 | 244 | 0 / 0 | 488 |
| Candidat $s^2$-partajat + `phase_inverse12` + `top_trace` | 396 (`4 x 99`) | 343 (`106 + 168 + 69`) | **823 T** | **822,993145 T** | 889 | 221 | 0 / 0 | 503 |
| **Diferență (candidat − `#76`)** | **+99 T** | **−86 T** | **+13 T** | **+13,055723 T** | 0 | −23 | — | — |

Pe toate cele 8 celule inverse, candidatul $s^2$-partajat pierde exact **$+104$ T statice** ($+104,447$ T medii taxate, deoarece cele 8 gărzi `phase_inverse_six` ale `#76` economisesc $0,50$ T, față de $8 \times 27/4096 = 0,0527$ T pentru `phase_inverse12`).

### 3.3. Obstrucții asupra tuturor variantelor de compresie Hermite (`VERIFIED`)
- **Algebra de jet răsucit $\mathcal{B} = \mathbb{F}_{2^{24}}[\varepsilon;\sigma]/(\varepsilon^2)$:** compresia $(\overline{s} U, s V + a U)$ sub 3 produse $\mathrm{GF}(2^{24})$ este blocată de necomutativitatea lui $\sigma(s) = \overline{s}$: comutatorul $[L(t,0), L(0,1)]$ are rang exact **6** peste $\mathbb{F}_{16}$ (`check.py`), teorema Alder–Strassen + Bläser impune $\ge 24$ produse $\mathbb{F}_{16}$, iar perechea `terminal_jet_tensor` + `pair24_conj_154` costă `153 + 154 = 307 T > 297 T`.
- **Comutarea scalarului $N^{-1}$ înainte de $\overline{s} V$ (`inv`-întâi):** reduce costul dinaintea rambursării la `571 T` (față de `726 T`), dar masca HMR $\mu_V$ cade pe cubicul $v_0 / \overline{s}$, a cărui plată prin [return_pass.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/return_pass.py) (`stream`) costă `218 T` $\implies 571 + 218 = \mathbf{789\text{ T} > 726\text{ T}}$ (`+63 T/celulă`).
- **Spațiul auxiliar în `npclose._body` și inversare în lot Montgomery:** la apelul `inv6`, `N` (12 q) și `child` (6 q) ocupă 18 auxiliari, lăsând strict **6 qubiți liberi** (`889 - 883 = 6`), ceea ce fixează `narrow19` (`19` T, 6 auxiliari; verificat exhaustiv `64/64` în `check.py`, iar `inv12_deferred` verificat `4.096/4.096`) și blochează `divide_opt_retained` (`865 + 33 = 898 > 889`) și `lift64` (`13 > 12` auxiliari). Inversarea Montgomery pe 8 celule cere `865 + 84 = 949 > 889` qubiți și `126 > 64` T/celulă.
- **Celulele Hermite dus (`jet_macros.joint`, 297 T/celulă):** codarea par/impar $P(x) = S(x^2) + x A(x^2)$ dă $E(t) = su + t(aw)$ și $O(t) = sw + au$; deoarece $E(t)$ amestecă $su$ cu $t(aw)$, calculul separat al lui $su$ (99 T după `HMR(w)`) nu poate înlocui 6 observații ale lui $P \cdot Q$. Recuperarea completă cere 23 observații, dar $|\mathbb{P}^1(\mathbb{F}_{16})| = 17 < 23$ (3 locuri de grad 2 $\implies 234 + 99 = 333\text{ T} > 297\text{ T}$; peste $\mathbb{F}_{64}$, 15 locuri $\implies 225 + 99 = 324\text{ T} > 297\text{ T}$).

---

## 4. Pista 3 · Combinarea unei celule Hermite cu produsele încrucișate vecine

### 4.1. Identitatea exactă nivel-0 + celulele 1..7 (`VERIFIED` pe 716.800 perechi)
Din $A_0 = m_0 C_0 + r_0 B_0$, $B_e = B_0 + q_{\text{top}} A_0$ și $m_0 \equiv \delta_0 + \delta_j \pmod{m_j}$, produsele din `direct_cross` la nivelul 0 se exprimă exact prin ieșirile Hermite $(\mathrm{ep}_j, \mathrm{op}_j)$ ale celulelor $j \in \{1..7\}$:
$$(\delta_0 + \delta_j) C_0 \xi_j^{(0)} \equiv r_0\,\mathrm{ep}_j + (1 + q_{\text{top}} r_0) A_0 \xi_j^{(0)} + X r_0 A_0 \xi_j^{(1)} \pmod{m_j},$$
$$(\delta_0 + \delta_j) C_0 \xi_j^{(1)} \equiv r_0\,\mathrm{op}_j + r_0 A_0 \xi_j^{(0)} + (1 + q_{\text{top}} r_0) A_0 \xi_j^{(1)} \pmod{m_j}.$$
`check.py` a verificat această identitate pe toate cele **102.400 probe $w_k^2$** (`seed = 0x76D310`, `102.400/102.400` regulate S3 pe locurile `#76`, `16/16` verificări de referință cu `diagnose63.trace`), totalizând **716.800 / 716.800** verificări cu **0 erori**.

### 4.2. Obstrucții decisive la $Q \le 889$ (`VERIFIED` / `PROJECTED`)
1. **Stocare vs. flux în loturi de 2 cuvinte (`PROJECTED` pe modelul [S3.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/council/chair/S3.md) §4–5):**
   - Materializarea celor 3 momente brute $(P_0, P_1, P_1^*)$ la nivelul 0 necesită $865 + 72 = \mathbf{937 > 889}$ qubiți (iar cele 12 momente $J$ din `S3.md` necesită $865 + 96 = \mathbf{961 > 889}$).
   - Evaluarea în flux a celor 12 momente din `S3.md` §4–5 în loturi de maximum 2 cuvinte (24 q liberi) impune **5 treceri de 2 cuvinte + 2 treceri de 1 cuvânt** peste $j = 1..7$. Chiar cu `held_pencil` optim (`630` T / lot de 2 cuvinte, `588` T / lot de 1 cuvânt), costul minim pe ambele sensuri este $2(5 \times 630 + 2 \times 588) + 1.008 = \mathbf{9.660\text{ T}}$ față de plafonul optimist de **5.907 T** din `S3.md` §5 (**pierdere $\ge 3.753$ T**).
   - Contracția locală completă $W_j$ în fiecare celulă atinge deja limita inferioară din [budget.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/budget.json): $\ge \mathbf{13.202\text{ T}} > \mathbf{12.753\text{ T}}$ (**pierdere $\ge 449$ T**).
2. **Necoexistență pe nivelurile $i = 1..6$ (`VERIFIED`):** `direct_cross` folosește $(C_i, q_i)$ în interiorul recursiei `fwalk_unified`, în timp ce celulele Hermite folosesc $(A_0, B_e)$ abia după restaurarea completă a lui $A_0, B_0$; cele două perechi nu coexistă niciodată în memorie.
3. **Fuziunea celulei 0 pe retur (`restore_divide_fused0`):** înlocuirea `restore_divide_fused0` (`557` T) cu `289` T are un plafon total de doar **268 T** (`< 500` T poarta de revizuire), iar formarea/păstrarea lui $\sigma_0 = 1 + (q_{\text{top}} + \theta_0) r_0$ (24 q) în paralel cu diviziunea (24 q) necesită $865 + 48 = \mathbf{913 > 889}$ qubiți și cel puțin `84` T + gestionarea vieții lui `r_0`.

---

## 5. Limite și ipoteze deschise

- Fișierele [cases63.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/cases63.json) (5 intrări) și [additional76.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/additional76.json) (7 intrări) conțin doar digest-uri SHA-256 și metadate (`batch`, `lane`, `salt`), nu sindroamele brute; prin urmare verificarea noastră acoperă cele 102.400 probe $w_k^2$ (`seed = 0x76D310`), 64 cazuri de margine dirijate și testele exhaustive `narrow19` (`64/64`) și `inv12_deferred` (`4.096/4.096`).
- În absența modulului `kickmix`, `BitPlaneSim` din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_cross/check.py) execută la nivel de poartă elementară (`CX`, `CCX`, `CZ`, `HMR`) toți tensorii (`GF8`, `GF64`, `GF4096`, `GF24`), `narrow19`, `inv12_deferred`, `direct_cross`, `jet_macros.joint`, `r2_early.sequential` și candidatul $s^2$-partajat; doar fazele terminale `phase_inverse_six` (4 T, 6 auxiliari) și `phase_inverse12` (27 T, 12 auxiliari) folosesc tabela exactă de fază + alocarea exactă a auxiliarilor, cu auditul surselor din `vendor/dqi_source.zip`.
- Concluzie operațională pentru Consiliu: în `#76` la $Q \le 889$, blocurile `direct_cross` (`13.200` T) și celulele Hermite (`8.925` T) sunt **local strânse și algebric blocate** sub cele 3 mecanisme analizate; orice economie $> 2.017,79$ T necesită fie reducerea lățimii persistente sub 865 (deblocând operanzi simultani), fie un atac pe alte etape ale `#76` (S1/S2/Chien) sau o reproiectare globală a S3 la $Q = 900$ (`> 10.000` T).
