<!-- SPDX-License-Identifier: Apache-2.0 -->
# S3 + Chien pe locatorul deflatat și în baze liniarizabile alternative · `neon_chien`

**Verdict (contraexemplu și obstrucție structurală decisivă, 0 T economisiți).** Eliminarea trecerilor mediane ale locatorului din `#76` (`fwalk_unified` retur+reintrare și forfecarea de bordură $B_e = B_0 + \gamma A$, total **18.128 T** static) prin evaluarea lui Chien direct pe locatorul deflatat la **orice** tăietură $k \in \{0, 1, \dots, 8\}$, prin scanare directă a câtului pre-deflație (`D1`), prin materializarea sau suprascrierea cofactorului $W$ din $D' W \equiv P_X^4 \pmod D$ (`D4`/`V4b`) ori printr-o bază liniarizabilă alternativă de 36 de cuvinte (`V5`) nu poate reduce costul `#76` la $Q \le 889$ și produce regresii masive chiar contabilizând explicit ștergerea HMR la **0 T**. Nu propunem nicio modificare eligibilă de build (`candidate_T = null`, `net_saved_T = null`).

**CERTIFIED (exclusiv din arhiva `#76`).** Circuitul oficial `#76` (`cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6`) are $Q = 889$, `325.796` T statice, media taxată `325.266,923695` T/shot (`99.921.998.959 / 307.200`), scor `306,231705418 B`, cu `0 / 307.200` erori oficiale (`0 / 512.000` native, `0 / 4.352` istorice). Nu am emis niciun `.kmb`, nu am rulat verificatorul oficial și nu am făcut niciun upload.

---

## 1. Contabilitatea exactă a trecerilor de locator în `#76` (`VERIFIED`, din `evidence.zip`)

Din `isolated/stack/calls.json`, `stages.json`, `jet.json` și `trace_scan.json` ([receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_chien/receipt.json)), blocul `S3 + Chien + S3_ret` totalizează **133.245 T statice** și **132.891,804150 T taxate/shot** (`41.921,000000` dus + `43.965,040407` reziduu Chien + `47.005,763743` retur), toate trei etapele având exact `(entry, peak, exit) = (865, 889, 865)` qubiți.

Cele patru treceri pe locator din `fwalk_unified` sunt: (1) deflație dus, (2) **restaurare dus înainte de Chien**, (3) **re-deflație retur după Chien**, (4) restaurare retur spre `S2_return`. Trecerile mediane (2+3) — singurele impuse de cerința ca $(A_0, B_e)$ să fie în bază liniară la `final_cells` și `Chien` — formează un buget exact, disjunct, de **18.128 T**:

| Componentă mediană de locator în `#76` (`VERIFIED`) | T statice (dus + retur) | Detaliere pe adâncime |
|---|---:|---|
| Forfecarea de bordură $B_0 \leftrightarrow B_e = B_0 + \gamma A$ (`finish_map:77,69`) | 1.428 | $2 \times 17 \times 42$ T (`k = 0`) |
| `xform(c, r, B)` median (`fwalk_unified:1256` dus + `:1199` retur, $i=0..7$) | 6.048 | $1344, 1176, 1008, 840, 672, 504, 336, 168$ |
| `xform(e, q, c)` median (`fwalk_unified:1244` dus + `:1213` retur, $i=0..6$) | 5.292 | $1260, 1092, 924, 756, 588, 420, 252, 0$ |
| Restaurare + reintrare $q_i$ (`source_return` `99` + `source_reentry` `289`, $i=0..7$) | 3.104 | $8 \times 388$ T |
| Cota exclusiv $r_i$ din `source_to_payloads` / `restore_divide` ($i=0..7$) | 2.256 | $8 \times (99 + 99 + 84)$ T (fără cota $h_i$) |
| **Total treceri mediane de locator (`k = 8`)** | **18.128** | **`4,504` T/punct** pe `4.025,017` puncte active |

Partiția completă și disjunctă a celor `88.959` T statice din `S3 + S3_ret` (`receipt.json`): `xform_c_all4 = 12.096`, `xform_e_mid2 = 5.292`, `xform_e_outer2_low = 1.260`, `xform_payload_outer2_low = 2.688`, `xform3_polarized_both = 11.040`, `direct_cross_both = 13.200`, `centre_and_leaf_both = 4.200`, `fwalk_divs_and_restores = 25.864`, `fused0_forward = 366`, `final_cells_after_jet = 8.559`, `border_and_shears = 4.394` (sumă `88.959` exact). Chiar eliminarea **întregului** `S3 + S3_ret` (`88.926,76` T taxate) acordă un buget maxim de **22,09 T/punct** peste cele `10,92` T/punct ale lui Chien (`33,02` T/punct total).

---

## 2. Obstrucția decisivă: Chien direct pe locatorul deflatat (toate tăieturile $k = 0 \dots 8$)

### 2.1 Teorema 1 — Limita inferioară de grad pentru sinteza de fază cu HMR la 0 T (`VERIFIED`, demonstrație exactă)

Fie un circuit reversibil peste porți Clifford $\{X, \text{CNOT}, \text{CZ}\}$, măsurări `HMR` cu corecții Clifford controlate clasic (**0 T**), și $M$ porți taxate (`CCX`, `CCZ`, `init_and`, `CSWAP`; `del_and` = 0 T), aplicând o fază diagonală $(-1)^{F(x)}$ cu polinom boolean $F \in \mathbb{F}_2[x]$.

**Teoremă.** $M \ge \deg(F) - 2$.  
*Demonstrație (inducție după $M$).* La $M = 0$, Clifford + HMR controlat clasic produc faze de grad $\le 2$. La $M \ge 1$, primul control neconstant $L(x)$ al primei porți taxate este afin în $x$; restricția la fiecare hiperplan $L(x) = 0$ sau $L(x) = 1$ elimină sau reduce poarta la o poartă Clifford (`CNOT`/`SWAP`/`CZ`), deci ambele restricții $F|_{L=0}, F|_{L=1}$ folosesc cel mult $M - 1$ porți taxate și au grad $\le M + 1$. Din $F = L \cdot Q + R$ rezultă $\deg(F) \le 1 + \max(\deg(F|_{L=0}), \deg(F|_{L=1})) \le M + 2$. $\square$

Limita este **exact strânsă** pe Chien-ul `#76`, unde $F_x = [D(x) = 0] \cdot \langle m_x, K(x)\rangle$ are $\deg(F_x) = 12 + 1 = 13$ și costul real este $11 = 13 - 2$ T/punct (`10` `init_and` + `1` `CCZ`, redus cu 1 T doar pe cele 259 de închideri $\mathrm{Tr}(D^3)$).

### 2.2 Teorema 2 — Gradul exact al testului $[D(x) = 0]$ pe locatorul deflatat la tăietura $k \in \{1 \dots 8\}$ (`VERIFIED`)

La tăietura $k$, starea deflatată conține $(\gamma, r_0, q_0, \dots, r_{k-1}, q_{k-1}, c_k, e_k)$ cu $L(\sqrt{x}) = \tilde{a}_k(\sqrt{x}) e_k(x) + \tilde{b}_k(\sqrt{x}) c_k(x)$, pornind din $(\tilde{a}_0, \tilde{b}_0) = (1, \gamma + \sqrt{x})$ și aplicând pasul $(\tilde{a}_{i+1}, \tilde{b}_{i+1}) = \big(m_i(\tilde{a}_i + r_i \tilde{b}_i),\; m_i \tilde{b}_i + q_i(\tilde{a}_i + r_i \tilde{b}_i)\big)$ cu $m_i(x) \ne 0$ (ireductibil peste $\mathbb{F}_{2^{12}}$).

Pe specializarea $e_k(x) = 0$, predicatul $[L(\sqrt{x}) = 0]$ pe cei $2bk + 2b$ biți independenți $(\gamma', r_0, q_0, \dots, r_{k-1}, q_{k-1}, c_k)$ este $[\tilde{b}_k = 0 \lor c_k = 0]$. Cu $q = 2^b$, $Z_i = \#\{\tilde{b}_i = 0\}$ și $U_i = q^{2i+1} - Z_i$, recurența exactă este $Z_0 = 1$, $U_0 = q - 1$, $Z_{i+1} = q Z_i + (q - 1) U_i \equiv U_i \pmod 2$. Prin inducție, $Z_k \equiv 1 \pmod 2$ pentru orice $k \ge 1$, deci ponderea Hamming totală $q^{2k+1} + (q - 1) Z_k$ este **impară**, ceea ce certifică prezența monomului de grad maxim $2bk + 2b$ în ANF.

- **VERIFIED exhaustiv (transformata Möbius completă în `check.py`):** toate cele 6 cazuri pe corpuri mici confirmă ponderea impară și gradul exact $2bk + 2b$: $\mathbb{F}_4$ ($k=1$: `103`/256, grad `8`; $k=2$: `1.639`/4.096, grad `12`; $k=3$: `26.215`/65.536, grad `16`), $\mathbb{F}_8$ ($k=1$: `911`/4.096, grad `12`; $k=2$: `58.255`/262.144, grad `18`), $\mathbb{F}_{16}$ ($k=1$: `7.711`/65.536, grad `16`), precum și gradul exact `2b` pentru forfecarea de bordură și `D1`.
- **La $b = 12$ ($q = 4.096$):** recurența pe întregi certifică $Z_k \equiv 1 \pmod 2$ pentru toți $k = 1 \dots 8$; cu bitul independent $\langle m_x, K(x)\rangle$ la un punct activ ($m_x \ne 0$), $\deg(F_{k,x}) \ge 24k + 25 \implies M_x \ge \mathbf{24k + 23}$ T/punct activ, **fără nicio ipoteză de topologie, lățime sau cost HMR**.

| Tăietură | Treceri locator `#76` eliminate (T) | Grad minim $F_x$ | Limită fără ipoteze (T/pt) | Minim Chien pe `4.025,02` pt active (T) | Regresie minimă vs trecerile eliminate (T) | Regresie minimă vs **tot** S3 (`132.891,8` T) |
|---|---:|---:|---:|---:|---:|---:|
| `k = 0` (doar bordura $B_e = B_0 + \gamma A$) | 1.428 | 25 | **23** | 92.575,39 | **+47.182,35** (`+167.932,87` explicit 53 T/pt) | — |
| `k = 1` (nivel 0 deflatat) | 4.702 | 49 | **47** | 189.175,80 | **+140.508,76** | **+56.284,00** |
| `k = 2` (nivele 0–1 deflatate) | 7.640 | 73 | **71** | 285.776,21 | **+234.171,17** | **+152.884,41** |
| `k = 4` (nivele 0–3 deflatate) | 12.508 | 121 | **119** | 478.977,03 | **+422.503,99** | **+346.085,23** |
| `k = 8` (frunză complet deflatată) | 18.128 | 217 | **215** | 865.378,67 | **+803.285,63** | **+732.486,87** |
| Oracol infinit-Q pentru $M_{<k}$ (`0` T) | $\le 18.128$ | 25 | **23** | 92.575,39 | **+30.482,35** (Griesmer `[L,12,24]` `65` T/pt = `261.626,11` T) | — |

### 2.3 Verificare explicită la nivel de porți cu HMR la 0 T (`Circuit B`, `VERIFIED`) și anularea numitorilor în `SCAN`

- **`Circuit B` (`k = 0`, forfecarea de bordură):** implementat pe simulatorul exact pe planuri de biți în `check.py` folosind tensorul real `#76` de `42` T (`source76/tower_terms.json`): `tmp = B_0 ^ (gamma + sqrt(x)) * A` (`42` T) + test zero + CCZ (`11` T, `10` fire scară) + `hmr(tmp)` plătit prin `phase_product` și `cz` (**0 T**). **VERIFIED** pe `1.024` probe (incluzând `g = 0`, `A = 0` și `256` rădăcini exacte): `53` T/punct, `22` fire auxiliare (`865 + 22 = 887 <= 889` Q), `22` variabile HMR formale (`12` tmp + `10` `del_and`), `0` erori de valoare/fază/HMR și **`12/12`** omitere-plată detectate. Chiar cu ștergere HMR la 0 T (corectând costul de `84` T/produs din Runda 1), `53 x 4.025,02 = 213.325,91` T pierde **+167.932,87 T** față de `#76`.
- **Anularea numitorilor pe `SCAN` (`VERIFIED` pe toate cele `102.414` intrări reale din `../tmp/dn.npy`):** orice scurtătură rațională de tip $e_0/c_0 = k_0/(m_0 g_0)$ eșuează masiv pe distribuția reală $w_k^2$ (`102.400` probe ponderate, plus `14` cazuri istorice):
  - $g_0(\sqrt{x}) = 1 + (\gamma + \sqrt{x}) r_0(x) = 0$ are cel puțin o rădăcină în `SCAN` pe **`67.552 / 102.400` probe (`65,969%`**, medie `0,985215` zerouri/shot; și pe **`8 / 14`** cazuri istorice; rezolvitorul cubic verificat prin forță brută pe `64` probe $\times$ `4.026` puncte);
  - $r_0(x) = 0$ în `SCAN` pe **`100.648 / 102.400` (`98,289%`**, `14/14` istorice); $q_0(x) = 0$ pe **`100.623 / 102.400` (`98,265%`**, `13/14` istorice).

---

## 3. Cofactorul $D' W \equiv P_X^4 \pmod D$ cu reducere și rectificarea rezultatelor din Runda 1

Pe cohorta completă `#76` (`../tmp/dn.npy`, SHA-256 `f352f4f26d1b82c49438c100bf9c4b74104b05f5d1c324a6a6cc96edaed50530`, **`102.400` probe $w_k^2$ + `14` cazuri istorice = `102.414` intrări în scară originală nenormalizată**), `check.py` a verificat cu **0 erori**:

1. **Regularitate și identități polinomiale (`VERIFIED`, `102.414 / 102.414`):**
   - `D[35] != 0` în toate cele `102.414` cazuri (`zero_D35_count = 0`, confirmând rectificarea coordonatorului din `../../RESULTS.md`).
   - $D'(X) W(X) \equiv P_X(X)^4 \pmod{D(X)}$ ($\deg W \le 33$) și $K_4(X) := N(X) W(X) \bmod D(X) = P_X(X)^2 K(X) \bmod D(X)$ trec în **`102.414 / 102.414`** cazuri.
   - Verificare explicită pe toate cele `4.026` puncte din `SCAN` pe toate cele **`14` cazuri istorice (`432` rădăcini)** și primele **`2.048` probe ponderate (`50.212` rădăcini, felia de greutăți joase `19–26`)**: `0` erori de identitate la rădăcină, `0` cazuri cu $W(r) = 0$ și `0` cazuri cu $B_e(r) + \sqrt{r} A_0(r) \ne 0$.
2. **Ne-localitatea reducerii modulo $P_X$ (`VERIFIED`, `102.414 / 102.414`):**
   - Produsul local de dinaintea `final_cells` satisface identitatea exactă $K_{\text{loc}}(X) = D(X)(\Xi_0(X)^2 + X\Xi_1(X)^2) \equiv 0 \pmod{D(X)}$ pe toate cele `102.414` intrări, în timp ce $K(X) \not\equiv 0 \pmod{D(X)}$. Întreaga informație de fază provine din câtul reducerii modulo $P_X$; renunțarea la reducere anulează faza pe 100% din rădăcini.
3. **Rectificarea exactă a `D4` (materializarea lui $W$ fără reducerea $N W \bmod D$) prin `Circuit A` (`12` CCZ, `VERIFIED`):**
   - Spre deosebire de estimarea supraevaluată de `84` T/pt din Runda 1, pentru $z = [D(x)=0]$ (`11` T) și mască clasică $m_x \ne 0$, forma biliniară $\langle m_x, N(x) W(x)\rangle = N(x)^T M(m_x) W(x)$ se diagonalizează prin CNOT clasice (**0 T**) pe $W(x)$ și necesită **exact `12` CCZ** (`0` auxiliare suplimentare; sau `12` CCX + `1` CZ + `1` HMR cu `1` auxiliar, **0 T** la ștergere), adică **`11 + 12 = 23` T/punct**!
   - **VERIFIED la nivel de porți (`Circuit A`):** `8.192` probe (`16` măști $\times$ `512` probe, inclusiv toate `144` perechile de bază), `0` erori de valoare/fază/HMR în ambele variante (`12` CCZ și `12` CCX+HMR). Verificarea exhaustivă pe toate cele `4.095` măști nenule confirmă $\min \mathrm{symp\_rank}(\langle m_x, u v\rangle) = \mathbf{24}$, demonstrând că `12` T/punct este **exact strâns**.
   - **Obstrucție decisivă pe `D4` (`PROJECTED`):** păstrarea simultană $(D, N, W)$ cere `+34` cuvinte = **+408 qubiți** ($Q = 1.297$, factor $Q^2/889^2 = \mathbf{2,128514\times}$). Chiar cu costul strâns de `23` T/pt (`92.575,39` T în Chien) și numai o deflație dus-întors de locator (`>= 21.612` T, ignorând complet asamblarea matricei $M$), totalul minim este `306.562,51` T și scorul minim **`614,336 B`** (**`+308,104 B`** penalizare față de `#76` `306,232 B`).
   - **Suprascrierea lui $D$ cu $W$ (`V4b`):** pe domeniul algebric complet, fibra $D_u(X) = D(X) + u^2 B_8^2 W(X)$ este **exact 4.096-la-1** (`VERIFIED` pe toate `102.414` intrările), iar $W(r) \ne 0$ pe 100% din rădăcini ($\gcd(D, W) = 1$). Rectificare onestă față de Runda 1 (2C): pe suportul fizic restrâns la greutate 35 ($\binom{4095}{35} \approx 2^{286,6} \ll 2^{408}$), nu pretindem o coliziune între două sindroame fizice, dar $W$ nu testează liniar $[D(x) = 0]$, iar reconstituirea lui $D$ din $(W, A_8)$ cere rezolvarea Bézout de grad 16.
   - **Reducerea în loc (`V4c`, $K_4 = N W \bmod D$ în cele 35 de cuvinte ale lui $N$ la $Q = 889$):** fără cele 34 de cuvinte suplimentare ale lui $W$, aplicarea recursivă a lui $W \bmod D$ prin $M_0 \cdots M_7$ redevine recurența `fwalk` pe 2 rânduri din `#76` și impune în continuare restaurarea lui $D$ înainte de Chien.
4. **Scanarea pre-deflație a câtului (`D1`, 0 T S3):**
   - $F_x = [B_e + \sqrt{x} A = 0] \cdot \langle m_x, N / A^2 \rangle$ are grad exact `24` (`22` T/pt = `88.550,38` T necondiționat; `21 + 12 = 33` T/pt = `132.825,56` T pentru sinteza de fază liniară în $N$, la care `phase17` `#76` real adaugă overhead-ul de inversare până la `70–76` T/pt = `281.751,20–305.901,30` T, regresie **`+148.859,39..+173.009,49` T**). Chiar pe felia de greutăți joase `dn[:2048]` (media `24,52` rădăcini vs `31,05` pe tot lotul), gruparea pe coseturile reale `V6` din `#76` produce coliziuni multi-rădăcină de **`7,178%`** ($B=2$), **`17,578%`** ($B=4$), **`39,600%`** ($B=8$), **`65,283%`** ($B=16$) și **`89,746%`** ($B=32$).

---

## 4. Rigiditatea bazelor liniarizabile alternative de 36 de cuvinte (`V5`)

Orice codificare reversibilă $u = \Psi(D) \in \mathbb{F}_{2^{12}}^{36}$ care admite un test zero liniar **0 T** în Chien ($F_x(u) = 0 \iff D(x) = 0$ pe toate suporturile fizice de greutate 35 din `SCAN`) determină un cod MDS `[4026, 36, 3991]` cu aceleași mulțimi de zerouri ca codul Reed–Solomon, ceea ce forțează (clasificarea GRS / Teorema fundamentală a geometriei proiective):
$$F_x(\Psi(D)) = c_x \cdot \lambda(D) \cdot \sigma\!\left((r x + s)^{35} D\!\left(\tfrac{p x + q}{r x + s}\right)\right).$$
Partea liniară/Möbius/Frobenius este o schimbare publică de bază de **0 T** (`fwalk` operează deja în baza optimă de evaluare $\mathbb{F}_{16}$ prin `transitions63.py`), iar singurul grad de libertate neliniar $\lambda(D) \in \mathbb{F}_{2^{12}}^*$ lasă **100% invarianți** toți coeficienții de deflație $(r_i, q_i)$ (`VERIFIED` pe `1.024` cazuri reale în `check.py`), deci elimină **0 T** din `xform(c)`/`xform(e)` și ar costa suplimentar `2 x 35 x 42 = 2.940` T pentru rescalarea celor 36 de cuvinte.

---

## 5. Reproducere și resurse

Execuția unică sub `guard.py` (`python -I -B ..\guard.py check.py`, CPU-only, 1 nucleu logic, `CUDA_VISIBLE_DEVICES=""`) a produs [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_chien/receipt.json) în **`36,339` s** cu un vârf măsurat **`64.278.528` octeți RSS (`61,3 MB` $\ll$ `400 MB`)**, cu zero erori.

- [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_chien/check.py) — script determinist Apache-2.0 cu cele 5 suite de verificare.
- [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_chien/receipt.json) — recipisa completă a rulării.
- [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/s3_chien_s2_council_01/neon_chien/handoff.json) — rezumatul structurat al pistei.
