<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · S3 scalar II · Înlocuirea scalară a nivelurilor pătratice interioare $L \in \{1, 2, 3\}$ (`neon_leaf`)

**Verdict (`NO_300B_PATH_FROM_INNER_1_TO_3_SCALAR_REPLACEMENT`).** Am derivat caracterizarea algebrică exactă (fără excepții) a pachetului interior `#76` pe $L \in \{1, 2, 3\}$ niveluri ($n = 2L + 1 \in \{3, 5, 7\}$) și a cuplării sale cu cele $8 - L$ cadre exterioare din `centre`, am verificat toate identitățile pe cuvinte pe **toate cele `103.004` intrări reale `#76` admise** (plus `6` martori singulari construiți) și am simulat fizic pe planuri de biți la exact **`889` Q** (`852` date + `13` spectatori externi `#76` neatinși + `24` scratch, toate semnele HMR și returul complet) două primitive scalare exacte pentru $L = 1$:
1. **`L1_root_rho` (fără nicio împărțire în $\mathbb{F}_{2^{24}}$ la nivelul 7):** **`2.004` T dus + `2.106` T retur = `4.110` T** **VERIFIED** față de **`4.664` T** dislocate din `#76` (**`-554` T** pe ramura regulată; **PROJECTED** **`3.926` T / `-738` T** cu primitivele `#76` `fresh57`/`phase6`/`multi_qphase`/`pinv27`). Verificat pe **`102.961`** probe și **`89.473.109`** perechi semn–intrare HMR, `0` erori.
2. **`L1_hybrid_scalar_c` (elimină împărțirea $\mathbb{F}_{2^{24}}$ la $c$ în interiorul nivelului 7):** **`1.102` T dus + `1.140` T retur = `2.242` T** **VERIFIED** față de **`2.594` T** dislocate (**`-352` T** pe ramura regulată; **PROJECTED** **`2.190` T / `-404` T** cu primitivele `#76`). Verificat pe **`102.976`** probe și **`41.396.352`** perechi semn–intrare HMR, `0` erori.

**Falsificator cantitativ:** niciuna dintre înlocuirile scalare pentru $L \in \{1, 2, 3\}$ nu atinge pragul intermediar `86.900` T (`-2.027` T) sau `300 B` (`-6.619` T), din două motive structurale demonstrațiv separate:
- **Panta marginală (fără gărzi de salt):** un nivel pătratic `#76` la $n \in \{5, 7\}$ costă exact **`351n + 1.333` T** la dus (`3.088` T la $n=5$, `3.790` T la $n=7$), pe când doi pași scalari $LDL^T$ cu evaluare în puncte pe sursă costă **`504n + 594` T** (`3.114` T la $n=5$, `4.122` T la $n=7$). Punctul exact de încrucișare este **$n_{\text{cross}} = 739/153 \approx 4{,}83$**: doar nivelul 7 ($n = 3$) economisește marginal; nivelul 6 ($n = 5$) și nivelul 5 ($n = 7$) pierd deja chiar pe ramura regulată.
- **Condițiile de zero în $\mathbb{F}_{2^{12}}$ (`1/4096` per pivot):** pe cele `102.400` probe ponderate `#76`, pivoții scalari nepăziți se anulează efectiv (`43` rânduri în `L1_root_rho`: `23` cu $b_2 = 0$ și `20` cu $r_1 = 0$; `28` cu $c_1 = 0$ în `L1_hybrid_scalar_c`; `96` în `L2`; `128` în `L3`), adică `~75–450` eșecuri așteptate pe `307.200` probe oficiale. Păzirea coerentă cu un bit de control la tariful verificat în [R29](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_29/RESULTS.md) ($\ge 644$ T ambele sensuri per pivot) anulează integral câștigul regular de la $L = 1$ (`+550` T la `L1_root_rho`, `+240` T la `L1_hybrid_scalar_c`).

**CERTIFIED (exclusiv arhiva [#76](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra76_grandfusion_q889/RESULTS.json)):** `306,231705418 B`, `325.266,923695` T taxate/probă, `Q = 889`, `0/307.200` erori; S3 `#76` = `41.921` dus + `47.005,763743` retur = `88.926,763743` T taxate (`88.959` statice). Ținta `300 B` (restul fix) cere S3 `< 82.307,698458` T. `build = false`, `net_saving = null`.

---

## 1. Teoremele algebrice și legătura exactă cu `centre` (`VERIFIED`)

Fie $L \in \{1, \dots, 8\}$, $s_0 = 8 - L$, $n = 2L + 1$, $P(X) = \prod_{j=s_0}^7 Q_j(X)$ (monic de grad $2L$, din lista `#76` `PLACES_76 = (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)`), și perechea $(a, b)$ cu $\gcd(a, b) = 1$, $\max(\deg a, 1 + \deg b) = n$, și sarcinile $y_0, y_1$ de grad $< n$ la intrarea în `fwalk(n)`.

1. **Teorema pachetului polinomial interior (generalizează [R29](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_29/chair/DERIVATION.md) la orice $L$):** pachetul exact produs de nivelurile interioare $j = s_0, \dots, 7$ — polinomul $T(X)$ de grad $< 2L$ cu resturi CRT $T_j \equiv T \pmod{Q_j}$, scalarul $\tau^{\text{in}} = \tau^{(s_0)}$ și contribuția interioară la acumulatorul centrului $\sigma^{\text{in}} = \sum_{j=s_0}^7 [X] h'_j$ — este caracterizat unic de
   $$P \cdot y = a \cdot U + b \cdot (V + P \cdot \tau^{\text{in}}), \qquad U = b T \bmod P,\quad V = a T \bmod P,\quad \sigma^{\text{in}} = [X^{2L-1}] U,$$
   cu legea exactă a coeficientului de vârf $a_{2L+1}\sigma^{\text{in}} + b_{2L}\tau^{\text{in}} = y_{2L}$. **Dovada prin inducție pe $L$:** la pasul $a = Q c + r b$, $b = Q e + q c$, $P = Q P'$, identitatea CRT $U = Q U' + q V' + P' h'$ dă $[X^{2L-1}] U = [X^{2L-3}] U' + [X] h' = \sigma^{\text{in}}$, iar $V = Q V' + r U + r_1 \sigma^{\text{in}} P$ anulează termenii $r_1\sigma^{\text{in}}P$ în caracteristica 2 și reduce $b(P\tau + V) + a U$ la $Q P' y = P y$.
2. **Teorema punții universale $P \leftrightarrow X^{2L}$ (fără excepții, inclusiv $a_{2L+1} = 0$ și $[b]_{Q_j} = 0$):** definim operatorul Bézoutian normalizat $\widetilde{B}_n(a, b)(\hat w, \tilde\tau) = b\tilde\tau + a\lfloor b\hat w / X^{2L}\rfloor + b\lfloor a\hat w / X^{2L}\rfloor$, inversabil **dacă și numai dacă** $\gcd(a, b) = 1$ și $\max(\deg a, 1 + \deg b) = n$. Atunci:
   $$T(X) = \left\lfloor \frac{P(X)\hat w(X)}{X^{2L}} \right\rfloor \text{ (liniar public, } 0\text{ T)}, \qquad \tau^{\text{in}} = \tilde\tau + a_{2L+1}\gamma, \qquad \sigma^{\text{in}} = [X^{2L-1}](b\hat w) + b_{2L}\gamma,$$
   unde $\gamma = [X^{2L-1}](P\hat w)$. Prin urmare, niciun produs al blocului interior nu depinde de cadrele exterioare $j < s_0$.
3. **Interfața exactă cu `centre` pe cele $8 - L$ cadre exterioare:** bucla exterioară din `centre` primește exact perechea $(\tau^{\text{in}}_k, \sigma^{\text{in}}_k)$ ($k \in \{0, 1\}$), actualizează $h_{j,k} \mapsto h'_{j,k}$ ($j < s_0$) și $\tau^{\text{in}}_k \mapsto \tau^{(0)}_k$. La final, scăderea $\sum_{j=0}^{s_0-1} h'_{j,k,1}$ (`0` T) lasă în `sig[k]` exact $\sigma^{\text{in}}_k = \sum_{r=0}^{2L-1} (M_{\text{sig}} b)_r T_{\text{crt}, k, r}$ (formă biliniară în $(b, T)$, calculată în $42 \cdot 4L$ T și eliberată prin HMR + `phase_product` în **`0` T**).
4. **Teorema de decuplare ($b_{2L} \ne 0$) și trei factorizări exacte la $L = 1$ ($n = 3$):** cu $a = (q_1 X + q_0)b + r$, $f = y_{2L}/b_{2L}$, $y' = y + f b$, sistemul se decuplează exact în $B_{2L}(b, r)\hat w = y'$ și $\tau^{\text{in}} = f + q_1\sigma^{\text{in}}$. Pentru $L = 1$, $B_2(b, r) = \bigl(\begin{smallmatrix} b_2 r_0 & b_0 r_1 + b_1 r_0 \\ b_2 r_1 & b_2 r_0 \end{smallmatrix}\bigr)$ are $\det B_2 = b_2 \operatorname{Res}_{2,1}(b, r)$ și admite:
   - **Factorizarea Root-$\rho$ ($r_1 \ne 0$):** $B_2(b, r)^{-1} = \bigl(\begin{smallmatrix}1&\rho\\0&1\end{smallmatrix}\bigr)\bigl(\begin{smallmatrix}0&(b_2 r_1)^{-1}\\(c r_1)^{-1}&0\end{smallmatrix}\bigr)\bigl(\begin{smallmatrix}1&\rho\\0&1\end{smallmatrix}\bigr)$, cu $\rho = r_0/r_1$, $c = b(\rho) = b_0 + b_1\rho + b_2\rho^2 \ne 0$; $b$ rămâne nemodificat, $a \to (r, q)$ folosește Karatsuba în punctele $0, 1$ (`5` produse), iar masca lui $c = b(\rho)$ este biliniară în $(b, \rho)$ (`0` T la achitare).
   - **Involuția rezultantului (fără condiția $r_1 \ne 0$):** $B_2(b, r)^{-1} = (b_2 \operatorname{Res}_{2,1})^{-1} B_2(b, r)$, iar $(r_0, r_1) \mapsto (r_0/R, r_1/R)$ este involuție cu norma $1/R$, dar înmulțirea modulo $\tilde b$ variabil devine triliniară (`~5.475` T model, pierde `+811` T).
   - **Identitatea hibridă Scalar-$c$ ($c_1 \ne 0$, păstrând $[b]_{Q_7}$ pătratic):** $y_k + b\tau_{\text{leaf}, k} = h'_k c$, deci cu $\xi = c_0/c_1$, $\tau_{\text{leaf}, k} = y_k(\xi)/b(\xi)$ și $h'_k = (y_k + b\tau_{\text{leaf}, k})/c$ prin împărțire scalară la $c_1$.

---

## 2. Verificare pe cuvinte pe `103.078` rânduri `#76` și martori singulari (`VERIFIED`)

Reconstrucția exactă a portului `#76` (`run_76_batch`, orientare originală, fără inversare sau Frobenius) reproduce exact amprentele brute din [R32 front.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_scalar_01/receipts/front.json) și verifică $D'K \equiv P_8^2 N \pmod D$, teorema polinomială și puntea $P \leftrightarrow X^{2L}$ pe **toate cele `103.004` intrări admise** (`0` erori):

| Lot `#76` (orientare originală) | Admise S1/S2 | Punte $L=1,2,3$ & $K$ exact | `L1_root_rho` reg. ($b_2{=}0$ / $r_1{=}0$ / $a_3{=}0$) | `L1_inv` ($b_2{\ne}0$) | `L1_hyb_c` reg. ($c_1{=}0$) | `L2` $LDL^T$ reg. (zero) | `L3` $LDL^T$ reg. (zero) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `historical` (`14`) | `14` | `14/14` | `14` (`0`/`0`/`0`) | `14` | `14` (`0`) | `14` (`0`) | `14` (`0`) |
| `directed` (`664`, `74` eșec S1) | `590` | `590/590` | `590` (`0`/`0`/`0`) | `590` | `590` (`0`) | `590` (`0`) | `590` (`0`) |
| `weighted` (`102.400`) | `102.400` | `102.400/102.400` | `102.357` (`23`/`20`/`19`) | `102.377` | `102.372` (`28`) | `102.304` (`96`) | `102.272` (`128`) |

- Toate cele `19` rânduri ponderate cu $a_3 = 0$ trec exact în `L1_root_rho`, `L1_inv` și `L1_hyb_c` (niciun algoritm nu împarte la $a_3$). Pe cele `590` rânduri dirijate admise, deflațiile pătratice exterioare $Q_0, \dots, Q_4$ elimină salturile lungi din R32, lăsând `0` pivoți nuli în $L = 1, 2, 3$.
- **Suita de `6` martori singulari construiți la $L = 1$:** `quad_b_zero_R29` ($b = \beta Q_7$), `a3_zero`, `b2_zero`, `r1_zero_jump2`, `c1_zero_hybrid`, `b_const_jump3`. Puntea universală $\widetilde B_3$ trece **`6/6`**; `L1_root_rho` trece exact `quad_b_zero_R29`, `a3_zero`, `c1_zero_hybrid` (eliminând singularitatea R28/R29); `L1_inv` trece în plus `r1_zero_jump2`; `L1_hyb_c` trece `a3_zero`, `b2_zero`, `r1_zero_jump2`, `b_const_jump3`.

---

## 3. Contabilitatea dislocării `#76`, verificarea pe porți (`889` Q) și proiecții

Toate cifrele `#76` dislocate sunt verificate la zero eroare față de [intake.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/intake.json) și [levels.csv](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/levels.csv) (incluzând `leaf_div`: `190` dus + `202` retur = `392` T, și `238` T/sens/cadru în `centre`):

| Variantă și domeniu | Statut | Dus (T) | Retur (T) | Total (T) | Dislocat `#76` (T) | $\Delta T$ regulat | Eșecuri `102,4k` | Cu gărzi R29 (`PROJECTED`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`L1_root_rho` (clean-room `889` Q)** | **VERIFIED** | `2.004` | `2.106` | **`4.110`** | `4.664` | **`-554`** | `43` | — |
| `L1_root_rho` (primitive `#76`) | **PROJECTED** | `1.952` | `1.974` | `3.926` | `4.664` | `-738` | `43` (`~150`/307k) | `5.214` (`+550` T) |
| **`L1_hybrid_scalar_c` (clean-room `889` Q)** | **VERIFIED** | `1.102` | `1.140` | **`2.242`** | `2.594` | **`-352`** | `28` | — |
| `L1_hybrid_scalar_c` (primitive `#76`) | **PROJECTED** | `1.088` | `1.102` | `2.190` | `2.594` | `-404` | `28` (`~75`/307k) | `2.834` (`+240` T) |
| `L1_resultant_involution` ($r_1$-liber) | **PROJECTED** | `2.725` | `2.750` | `5.475` | `4.664` | `+811` | `23` | `> 6.100` |
| `L2` ($n=5$, $LDL^T$ eval. puncte) | **PROJECTED** | `5.124` | `5.200` | `10.324` | `10.904` | `-580` (`+158` L6) | `96` (`~300`/307k) | `12.900` (`+1.996` T) |
| `L3` ($n=7$, $LDL^T$ eval. puncte) | **PROJECTED** | `9.246` | `9.350` | `18.596` | `18.548` | **`+48`** (`+628` L5) | `128` (`~450`/307k) | `22.460` (`+3.912` T) |

*(Taxat `#76` dislocat: `4.663,41` T la $L=1$, `10.902,81` T la $L=2$, `18.546,22` T la $L=3$, `2.593,70` T la `hybrid_c`.)*

**Detalii verificare fizică pe porți (`Sim`, exact `889` Q = `852` + `13` spectatori + `24` scratch):**
- Primitive clean-room: `mul12` (`42` T), `outer2x2_gf12_154` (`154` T, `576/576` perechi de bază verificate din constanta publică `OUTER2X2_GF4_11`), `inv12_64` (`64` T, `+12` Q), `fresh64` (`64` T, vârf `+18` Q), `qphase83` (`15+19+30+15+4 = 83` T, vârf `+12` Q, permițând fuzionarea `inv_b2 + qphase83(r1) = 24` Q în `L1_root_rho`).
- Ambele circuite includ bucla exactă a celor `7` cadre exterioare din `centre` (`1.666` T/sens), probă de fază biliniară pe toate ieșirile (`T_7`, $\tau^{(0)}$, $h'_{0..6}$), verificare de restaurare integrală pe toți `865` qubiții vii și `0` biți HMR rămași după retur (`132` biți în așteptare peste probă la `L1_root_rho`, `96` la `L1_hybrid_scalar_c`).
- **Controale negative verificate (`5/5` prinse):** omiterea plății `qphase` și a plății `sig` în `L1_root_rho`, omiterea `qphase` în `L1_hybrid_scalar_c`, precum și eșecul real pe porți al martorului ponderat `#1614` ($b_2 = 0$) în `L1_root_rho` și al martorului ponderat `#4188` ($c_1 = 0$) în `L1_hybrid_scalar_c`.

---

## 4. Reproducere, proveniență și livrabile

Execuție CPU-only deterministă prin `python -I -B ..\guard.py check.py` (sub `pwsh`, cu prefixul CPU prescris): **`0` erori**, RSS maxim **`85.979.136` octeți (`82,0 MB` $\ll 295$ MB commit / `400` MB RSS)**, identică bit-cu-bit pe 2 rulări (`receipt.json` SHA-256 `344ce85b77956933bd5b4556322ab4d4f787367909aa1baf389ce05200df97ef`). Fără GPU, rețea, KMB/KMX, compilator, emitere sau scriere externă.

- **Proveniență (Apache-2.0 clean-room):** `run_76_batch`, `Sim`, `narrow19`, `inv12_64`, `phase_inverse_six` din [R30 neon_bridge](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_30/neon_bridge/check.py) (SHA-256 fixat `1da17fea...`); constanta `OUTER2X2_GF4_11` din [source76/polarized_gf16_kernels.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/source76/polarized_gf16_kernels.py) (`e254d08b...`); date brute din [tape.npy](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_06/tmp/tape.npy); bilanțuri `#76` din [RESULTS.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra76_grandfusion_q889/RESULTS.json), [intake.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/intake.json) și [levels.csv](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/audit/levels.csv).
- **Livrabile în `neon_leaf`:** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_scalar_02/neon_leaf/check.py) · [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_scalar_02/neon_leaf/receipt.json) · [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_scalar_02/neon_leaf/handoff.json) · [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_scalar_02/neon_leaf/REPORT.md).
