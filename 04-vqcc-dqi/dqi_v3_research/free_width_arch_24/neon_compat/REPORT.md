<!-- SPDX-License-Identifier: Apache-2.0 -->
# Conectarea perechii $(X^h F, X^h P)$ și a numărătorului $A$ ($q^{35}$) cu S3 și Chien din `#76` · `neon_compat`

**Verdict (obstrucție exactă la intrarea directă + adaptor reversibil validat la nivel de porți, `3.654` T/sens, vârf `889` Q).** Perechea brută $(X^h F, X^h P)$ din [port.py](../chair/port.py) **nu poate intra direct** în convertorul S3 din `#76`: deși S3 și Chien sunt 100% invariante la o scală comună nenulă arbitrară și măștile de gauge din `#76` sunt compatibile la 0 T pentru $P$ și $A$, convenția de umplere $X^h$ introduce factorul comun $X^{\lfloor h/2\rfloor}\mid\gcd(A_0,B_0)$ și forțează eșecul determinist al lui `#76` S3 pe **100% din cazurile cu $h\ge 2$ ($m\le 33$)** — adică **`90.078 / 102.400` (`87,967%`)** din cohorta ponderată și **`91.260 / 103.733`** per total.

Construim și verificăm la nivel de porți (simulatorul exact pe planuri de biți `ExactGateSim`, toate cele `103.733` intrări × ambele familii $P$ și $A$, **`344.393.560`** perechi semn-bandă HMR, 0 erori) un **adaptor reversibil binar pe 5 straturi liniarizate fără pătrate** $(X^h F, X^h N)\leftrightarrow (H_h F, H_h N)$ care intră în **S3 + Chien `#76` nemodificate cuantic**:
- **Cost adaptor (`VERIFIED`):** **`3.654` T dus + `3.654` T retur = `7.308` T total**, vârf **`889` Q**, **`852` Q** vii la intrarea S3 (`0` biți HMR în așteptare peste S3+Chien, deci S3+Chien rulează la **`876` Q**).
- **Eliminarea inversei terminale cu $A$ din R13/R22 (`VERIFIED`):** folosind $(X^h F, X^h A)$ ($A = q^{35} P + H F$, produs invers pe banda $q$-adică din R13 `first_column`/`odd`, fără `short(f,g)` și fără `divide_q`) și înlocuind în Chien doar constanta clasică publică `x·U(x)·M(x)` cu `x·q(x)^35·M(x)` (**0 T, 0 Q**, set de măști nule $Z$ identic), evităm complet inversa modulară terminală.
- **Bugetul segmentului de citire de la frontiera de 71 cuvinte (`Q <= 889`):** **`140.199,804150` T taxate** (`140.553` T statice), cu **`80.873,196` T** sub [continuous.py](../chair/continuous.py) (`221.073` T, R15 universal) și cu **`27.369,196` T** sub citirea R13 `twisted_dense` (`167.569` T). **Nu formulăm nicio revendicare de scor global** (`build = false`, `net_saving = null`).

**CERTIFIED (exclusiv din arhiva `#76` și [RESULTS.json](../../s3_chien_s2_council_01/RESULTS.json)).** Circuitul `#76` (`cb87bbce...`) are $Q=889$, `325.796` T statice, `325.266,923695` T medii taxate, scor `306,231705418 B`, cu `0/307.200` erori oficiale (`S3_fwd = 41.921`, `Chien = 43.965,040407` taxate / `44.286` statice, `S3_ret = 47.005,763743` taxate / `47.038` statice; subtotal **`132.891,804150` T taxate** / **`133.245` T statice**). Nu s-a accesat sau generat niciun fișier KMB/KMX și nu s-a rulat verificatorul oficial.

---

## 1. Auditul intrării directe în `#76` S3 și Chien (`VERIFIED` pe `103.733` cazuri)

1. **Scală comună arbitrară $\lambda\in\mathbb{F}_{2^{12}}^*$ — COMPATIBILĂ (`0` T).** Sub $(D,N)\mapsto(\lambda D,\lambda N)$, rapoartele $\gamma, H_{\text{top}}, r_i, q_i, h_{i,j}, \tau_j$ din `finish_map` sunt omogene de grad 0, `slots[j][i]` se scalează cu $1/\sqrt{\lambda}$, iar în `final_cells` factorul $\sqrt{\lambda}\cdot\lambda^{-1/2}=1$ se anulează: ieșirea $K$ este identică, mulțimea rădăcinilor lui $\lambda D$ este neschimbată, iar toate cele `259` relații `Tr((\lambda D)^3)` de grad $\le 105$ rămân valide. Verificat pe scara nativă R24/R13 (`102.373/102.400` nemonoice ponderate) și pe scale aleatoare $\lambda$.
2. **Convenția de umplere $X^h$ și reprezentantul spațiului nul — INCOMPATIBILĂ pentru $h\ge 2$.** Scriind $D^*=X^h F = B_e(X^2)^2 + X A_0(X^2)^2$ cu $s=\lfloor h/2\rfloor$, avem $X^s\mid\gcd(A_0,B_0)$ și $\gcd(D^*,(D^*)')=X^{2s}$, deci spațiul nul al ecuației $(D^*)'K\equiv M N^*\pmod{D^*}$ are dimensiune $2s$ (verificat explicit pe `212` cazuri cu $h\ge 2$: perturbarea $E(X) X^{h\bmod 2}F(X)$ păstrează identitatea modulară și valorile în rădăcini). În schimb, `#76` S3 cere $\gcd(A_0,B_0)=1$ (spațiu nul `0`-dimensional); pe $X^h F$ cu $s\ge 1$, primul divizor de grad declarat $s-1$ din `fwalk` — **exact pasul $k=18-s$** (`s3_leaf` la $s=1$, `s3_div2_7` la $s=2$, …, `s3_div1_0` la $s=17$) — este **identic zero**:
   - **Ponderat (`102.400`):** eșec direct pe **`90.078`** (exact toate $h\ge 2$: `s3_leaf=34.811`, `s3_div2_7=32.117`, `s3_div1_7=16.502`, `s3_div2_6=5.325`, `s3_div1_6=1.117`, `s3_div2_5=179`, `s3_div1_5=26`, `s3_div2_4=1`), trec toate **`12.322`** cu $h\in\{0,1\}$.
   - **Istorice (`14`), direcționate (`664`), `missed_draws` (`6`), sintetice (`648`), `m=0` (`1`):** eșec direct pe `13`, `584`, `6`, `578`, `1` (100% din $h\ge 2$, 0% din $h\le 1$).
3. **Măștile de gauge `#76` (`mask_gauge135` + `adaptive_gauge64`/`mode_scan` + `259` `Tr(D^3)`):** gauge-ul acționează pe cele 70 sindroame brute $S_1\dots S_{70}$ și nu depinde de $U(x)$. La scanarea pe `4.026` puncte din `SCAN`, înlocuirea divizorului clasic `x·U(x)·M(x)` cu `x·M(x)` (pentru $P$) ori `x·q(x)^35·M(x)` (pentru $A$) este pur clasică (`0` T, `0` Q) și conservă exact mulțimea măștilor nule $Z$, rangul $\rho=\operatorname{rang}H[:,Z]$ și costul taxat Chien (`43.965,040407` T).
4. **Numărătorul $Q=(qG)^{-1}\bmod F$ (R22/R23/R24) vs $A$ (R13) — OBSTRUCȚIE EXACTĂ PENTRU $Q$.** Deoarece $Q\equiv q^h P\pmod F$, avem $Q(r)/F'(r)=q(r)^h r e(r)$ cu exponent **cuantic** $h=35-m$, care nu poate fi absorbit într-o mască publică fixă Chien și nici într-un factor de umplere de grad $h<2h$. În plus, $Q$ tot necesită inversa modulară `short(f,g)`. Verificat pe toate cele `1.589` benzi Chien: $Q$ coincide cu masca fixă pentru $P$ exclusiv la $h=0$ (sau $m=0$: `128/256` ponderate, `48/664` direcționate, `36/648` sintetice, `0/14` istorice), satisfăcând exact $Q(r)=q(r)^h P(r)$ cu `0` abateri. Prin contrast, **$A$ din R13** elimină complet inversa terminală și poartă factorul public fix $q(r)^{35}\ne 0$.

---

## 2. Adaptorul reversibil binar pe 5 straturi fără pătrate (`VERIFIED`, `ExactGateSim`)

Alegem public, independent de date, 5 clase laterale disjuncte ale lui $\mathbb{F}_{64}\subset\ker\operatorname{Tr}_{12}$ în $\{\operatorname{Tr}_{12}=1\}$, disjuncte de cele 8 locuri `#76` (`S3_PLACES = [3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502]`): $\delta_k\in\{2048, 2052, 2054, 2056, 2058\}$ pentru $k=0\dots 4$, cu subspații $V_k\subset\mathbb{F}_{64}$ de dimensiune $k$ și polinoame liniarizate rare $Q_k(X)=\prod_{v\in V_k}(X^2+X+\delta_k+v)$ de grade $d_k=2^{k+1}\in\{2,4,8,16,32\}$ (doar 2–4 termeni nenuli sub $X^{d_k}$). Definim
$$H_h(X) = X^{h\bmod 2}\prod_{k=0}^{4} Q_k(X)^{s_k}, \qquad s = \lfloor h/2\rfloor = \sum_{k=0}^{4} s_k 2^k \in \{0,\dots,17\}.$$
Deoarece $Q_k$ sunt produse de pătratice ireductibile disjuncte de $F$ și `S3_PLACES`, $H_h F$ este **fără pătrate** ($\gcd(H_h F,(H_h F)')=1$), factorul $H_h(r)$ se simplifică exact în $(H_h N)(r)/(H_h F)'(r)=N(r)/F'(r)$, iar fiecare bit $s_k$ se recuperează unic la ieșire prin testul de 24 biți $[H_h F\bmod(X^2+X+\delta_k)=0]$ (**0 qubiți reținuți peste S3+Chien**).

| Etapă adaptor (`ExactGateSim`, `Q <= 889`) | Dus (T) | Retur (T) | HMR/sens | Note structurale |
|---|---:|---:|---:|---|
| Calcul / dezcalcul $(s_0\dots s_4)$ din zerourile lui $D$ | `767` | `767` | `720` | Lanț prefix-AND `p[1..16]`, cu `p[16]=s4` și `p[8]=s3` pe loc |
| 5 straturi controlate $C\text{-}T_k$ pe $D$ și $N$ ($k=4\dots 0$) | `2.772` | `2.772` | `0` | Minimul exact $\sum_{k=0}^4 12(71-2d_k)=12\times 231$ CCX, 0 ancile |
| Dezcalcul / calcul $(s_0\dots s_4)$ modulo $X^2+X+\delta_k$ | `115` | `115` | `110` | $5\times 23$ T, reducere in-place în `D[0],D[1]` la 0 T |
| **Total adaptor (vârf `889` Q, `852` Q la intrarea S3)** | **`3.654`** | **`3.654`** | **`830`** | **`7.308` T dus-întors**, `0` HMR pendinte la S3, control negativ prins |

**Verificări pe toate cele `103.733` intrări (`receipt.json`):**
- **S3 `#76` pe $(H_h F, H_h P)$ și $(H_h F, H_h A)$:** **`0` eșecuri din `103.733`** (`102.400/102.400` ponderate, `664/664` direcționate, `14/14` istorice, `6/6` `missed_draws`, `648/648` sintetice, `1/1` `m=0`), `0` erori la identitatea modulară $D'K\equiv M N\pmod D$.
- **Incidențe ponderate complete:** **`3.178.965 / 3.178.965`** (`support_sha = 2becac43...`), `0` erori de amplitudine pentru ambele familii $P$ și $A$.
- **Chien `#76` + gauge + `259` `Tr(D^3)`:** `1.589` benzi (`411.551` închideri `Tr(D^3)`), `0` erori de fază pentru $P$ și $A$.
- **Simulare de porți + retur complet la momentele brute:** `207.466` rânduri simulate (`103.733` $P$ + `103.733` $A$), **`344.393.560`** perechi semn-bandă HMR verificate (`0` erori, control negativ prin omiterea unui `pay_cz` prins), `restored_P == restored_A == raw` pe toate `103.733` cazurile și amprente identice cu `port.json` și `R13/odd.json`.

**Diagnostic al singularităților moștenite.** Pe orice $D$ fără pătrate cu $D_{35}\ne 0$ și $M_i\nmid D$, singularitatea de frunză `s3_leaf` ($B_8=0$) este **matematic imposibilă** ($B_8=0\implies A_8\mid\gcd(A_0,B_0)=1\implies \deg A_0=\deg U_{11}\le 16<17$, contradicție). Singurele singularități moștenite ale lui `#76` S3 rămân cele 16 împărțiri în $\mathbb{F}_{2^{24}}$ (`s3_div1_i`, `s3_div2_i`, rată $\approx 16\cdot 2^{-24}=2^{-20}$), ceea ce explică atât cele `0/103.733` eșecuri observate aici, cât și raritatea celor 6 eșecuri istorice S3 anterioare rotației `#76`. Aceste singularități nu sunt eliminate de adaptor și trebuie reținute la compararea cu R24 `continuous.py` (universal R15).

---

## 3. Bugete reale pe porturi la $Q \le 889$ (fără creditarea segmentelor incompatibile)

| Segment / Frontiera de port (`Q <= 889`) | T statice | T taxate (medie) | Vârf Q | Domeniu și limitări |
|---|---:|---:|---:|---|
| Adaptor `neon_compat` (dus + retur) | `7.308` | `7.308,000000` | `889` | Universal ($m=0\dots 35$, scară $\lambda$ arbitrară, $P$ sau $A$) |
| `#76` S3 + Chien + S3_ret (`RESULTS.json`) | `133.245` | `132.891,804150` | `876` (`889` la 865 vii) | Calea regulată `#76` (moștenește 16 pivoți $\mathbb{F}_{2^{24}}$) |
| **Citire de la 71 cuvinte (`adaptor + #76 S3/Chien`)** | **`140.553`** | **`140.199,804150`** | **`889`** | **`-80.873,2` T** vs R24 `continuous` (`221.073` T, R15 universal); **`-27.369,2` T** vs R13 `twisted_dense` (`167.569` T) |
| R13 `first_column` (`29.444+39.236`) + `adaptor + #76` (cu $A$, `0` T inversă terminală) | `209.233` | `208.879,804150` | `889` | Doar benzi $q$-adice simple (fără salturi impare și fără extragerea fizică din momente) |
| Referință `#76` S2 + S3 + Chien + retururi | `197.067` | `196.711,734255` | `889` | De la capetele S1+terminal (`128.555,189` T taxate în `#76`) |

**Consecință bugetară (`PROJECTED`, fără scor global):** pe pista R13 ($A$ fără inversă terminală) + adaptor + `#76` S3/Chien (`208.879,804` T taxate), o extragere fizică completă a benzii $q$-adice din cele 70 momente brute (plus retur și salturi impare) ar trebui să coste sub **`116.387,120` T** taxate la $Q\le 889$ pentru paritate cu `#76` (`325.266,924` T) și sub **`114.369,329` T** pentru pragul `304,332 B`. Nu credităm niciun segment nerealizat și nu revendicăm reducere netă sau scor nou.

---

## 4. Reproducere și livrabile

Execuție unică CPU-only sub `..\guard.py` (`python -I -B ..\guard.py check.py`): `0` erori, RSS maxim **`173.764.608` octeți (`165,7 MB` $\ll$ `400 MB`)**.
- [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_24/neon_compat/check.py) — script determinist Apache-2.0.
- [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_24/neon_compat/receipt.json) — recipisa completă (`VERIFIED` + `PROJECTED`, fără timpi).
- [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_24/neon_compat/handoff.json) — rezumat structurat al transferului (`build = false`, `net_saving = null`).
