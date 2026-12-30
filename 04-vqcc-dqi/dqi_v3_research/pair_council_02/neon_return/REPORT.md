# DQI · Consiliul de extragere 2 · `neon_return` — Blocajul de retur $E_r^{-1}$

**Verdict (decizie cantitativă falsificabilă).** **NO-GO pentru un „scurtcircuit exclusiv de retur” al lui $E_r^{-1}$** sub bugetul `PROJECTED` `< 96.136,39 T` la $Q=877$ (`< 87.649,26 T` la $Q=889$). Demonstrăm prin construcție exactă și contraexemple că blocajul $E_r^{-1}$ se separă net în **două jumătăți asimetrice**:
1. **Partea amortizabilă și rezolvată la nivel de porți (`VERIFIED`):** completarea momentelor / funcției generatoare peste niveluri consecutive **și** ștergerea completă a amplitudinii $h_r$ (inclusiv pentru toate greutățile deficiente $k=0\dots 35$ și familia dirijată cu 34 de minori nuli) admit o **identitate algebrică exactă Ruffini–Forney–Frobenius** pe 70 de cuvinte (`Layout RO`), verificată la nivel de porți la **vârf exact $Q=877$**, cu **`2.312` `mul12` (`97.104 T`, identic cu trecerile triunghiulare din `EXCHANGE.md`) + `34 × 378 = 12.852 T` (`last.py`) = `109.956 T`** și **`42.208.980` de coeficienți HMR verificați cu zero erori** (`10.315` probe).
2. **Partea ireductibilă și prima operație lipsă (`VERIFIED` + `PROJECTED`):** odată ce $h_r$ este șters și starea recurenței este completată, rămâne de șters **un singur cuvânt de 12 biți per nivel, poziția $y_r = [\sigma_r^{(r)}\neq 0]\cdot \min\operatorname{roots}(\widetilde{\sigma}^{(r)})$** ($r\ge 3$; coordonatorul deține $E_2$), iar în `Layout RO` conversia finală $(\sigma^{(35)}, S_{0..34}) \to S_{0..69}$. Ștergerea lui $y_r$ — inclusiv prin `HMR` imediat, intercalat sau amânat (fantome *spooky*) și cu acces la perechile deja emise `reg[2r..69]` — păstrează bariera de grad $12r$ și obstrucția de simetrie $S_r$. **Falsificăm cantitativ** patru scurtcircuite promițătoare (extrapolare locală pe minori, `Layout RO` cu fantome/GCD de urmă, *single-pass Newton shear* `Layout N` + BESPG, și exploatarea `reg[2r..69]`).

**Artefacte în acest subdirector:** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_02/neon_return/check.py) (Apache-2.0, stdlib Python, rulat prin `python -I -B ..\guard.py check.py`, **VERIFIED `GUARD peak_RSS_bytes = 56.172.544`**, `time_s = 123,766`, 0 erori), [evidence.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_02/neon_return/evidence.json) și acest raport.

---

## 1. Contractul $E_r^{-1}$ și anatomia asimetrică a returului

La pasul de retur $r \in \{1,\dots,35\}$ (notând perechile în ordinea absorbției $y_1 > y_2 > \dots > y_k > 0$, $(y_t,h_t)=(0,0)$ pentru $t>k$, unde $h_t = y_t e_t$ peste $\mathbb{F}_{2^{12}}$ mod `0x1053`), `reg[0..2r-3]` conține momentele reziduale $S_0^{(r-1)},\dots,S_{2r-3}^{(r-1)}$ ale primelor $r-1$ perechi, `reg[2r-2..2r-1]` conține perechea selectată $(a,g)=(y_r,h_r)$, iar `reg[2r..69]` conține cele $35-r$ perechi neabsorbite încă (deja emise pe dus). $E_r^{-1}$ trebuie să restaureze $S_{2r-2}^{(r)}, S_{2r-1}^{(r)}$ și să șteargă $(a,g)$ în bugetul de spațiu $Q\le 877$ ($+37$ qubiți peste 840) sau $Q\le 889$ ($+49$ qubiți), fără erori pe întreaga promisiune $k \le 35$.

**VERIFIED (`test6_budget_audit`):** Din [articolul competiției, Sec. III.2, ec. (38)–(43)](https://arxiv.org/pdf/2610.23832#page=12), $R_0 = 1{,}1912604648115832$. Față de subtotalul `VERIFIED` `220.377 T` (`EXCHANGE.md`), bugetul `PROJECTED` exclusiv pentru toate cele 68 de schimburi ($E_2\dots E_{35}$ și $E_2^{-1}\dots E_{35}^{-1}$) pentru scor `< 290B` la zero erori este `< 96.136,386314 T` la $Q=877$ (`< 87.649,263129 T` la $Q=889$).

**Observație structurală imediată (echivalență unitară):** Fără `HMR`, adjunctul oricărui circuit Kickmix pentru $E_r^{-1}$ implementează $E_r$ cu **exact același** $T$ și $Q$. Orice avantaj exclusiv pe retur poate proveni **numai** din: (i) amortizarea stării recurenței peste niveluri consecutive $r=1\dots 35$ și/sau (ii) plata asimetrică a fazelor `HMR`.

---

## 2. Identități algebrice pozitive și planificarea exactă Ruffini–Forney–Frobenius (`Layout RO`)

### 2.1. Starea amortizată pe 70 de cuvinte $(\Omega^{(r)}, \sigma^{(r)})$ fără ramificare pe greutăți deficiente

Definim funcția generatoare $M_r(z) = \sum_{j=0}^\infty S_j^{(r)} z^j = \Omega^{(r)}(z) / \sigma^{(r)}(z)$ cu:
$$\sigma^{(r)}(z) = \prod_{t=1}^{r}(1 + y_t z) = 1 + \sum_{i=1}^{r}\sigma_i^{(r)} z^i, \qquad \Omega^{(r)}(z) = (1 + y_r z)\Omega^{(r-1)}(z) + h_r \sigma^{(r-1)}(z).$$
Pentru orice greutate deficientă $k < r$, perechea de umplere $(y_r,h_r)=(0,0)$ introduce factorul identic $1 + 0\cdot z = 1$, deci $(\sigma^{(r)},\Omega^{(r)}) = (\sigma^{(r-1)},\Omega^{(r-1)})$ **fără niciun test de zero și fără nicio împărțire prin minori Hankel**. Dimensiunea stării este exact $r + r = 2r$ cuvinte — încape în `reg[0..2r-1]` fără a crește lățimea de bază de 840 de qubiți.

### 2.2. Planificarea în loc Ruffini–Forney–Frobenius la $Q = 877$ (`VERIFIED` la nivel de porți)

Fie polinoamele inversate $\widetilde{\sigma}^{(r-1)}(X) = X^{r-1}\sigma^{(r-1)}(X^{-1})$ și $\widetilde{\Omega}^{(r)}(X) = X^{r-1}\Omega^{(r)}(X^{-1}) = (X+y_r)\widetilde{\Omega}^{(r-1)}(X) + h_r\widetilde{\sigma}^{(r-1)}(X)$. La pasul $r=1$, $(\Omega_0^{(1)},\sigma_1^{(1)})=(h_1,y_1)$ costă **`0 T`** (simplă redenumire de fire, economisind `378 T` față de $E_1^{-1}$). Pentru fiecare $r \in \{2,\dots,35\}$, pornind de la `om[0..r-2]` $=\Omega^{(r-1)}$, `sg[0..r-2]` $=\sigma_{1..r-1}^{(r-1)}$, `yr` $=y_r$, `hr` $=h_r$:

1. **Diviziune sintetică Ruffini pe `sg` în $y_r$** ($r-2$ `mul12`, 0 auxiliare): `sg[0] ^= yr`, apoi `sg[idx] ^= yr * sg[idx-1]` pentru `idx = 1..r-2`. La final `sg` conține coeficienții câtului $q_\sigma(X) = (\widetilde{\sigma}^{(r-1)}(X) + D)/(X+y_r)$ și restul $D := \texttt{sg[r-2]} = \widetilde{\sigma}^{(r-1)}(y_r) = \prod_{t=1}^{r-1}(y_r+y_t)$.
2. **Actualizarea câtului în `om`** ($r-2$ `mul12`, 0 auxiliare): `om[0] ^= hr`, apoi `om[idx] ^= hr * sg[idx-1]` (`idx = 1..r-2`), obținând $Q(X) = \widetilde{\Omega}^{(r-1)}(X) + h_r q_\sigma(X)$.
3. **Ștergerea exactă a amplitudinii $h_r$ prin `last.py` (`reverse=True`)** (`378 T`, `108 HMR`, `2.358 CZ_IF_HMR`, **vârf $Q = 877$**): aplicăm $(D, h_r) \mapsto (D, h_r D)$. Deoarece $y_r \neq 0 \implies D \neq 0$ (puncte distincte!) iar $y_r = 0 \implies h_r = 0$, formula $D^{4094}\cdot(D h_r) = h_r$ este **exactă pentru toate $k=0\dots 35$, chiar și când $D=0$** ($k<r-1$)! Noul cuvânt $h_r D = \widetilde{\Omega}^{(r)}(y_r)$ ocupă exact slotul eliberat de $h_r$ (revenind la `840` qubiți).
4. **Reconstrucția în loc a lui $\Omega^{(r)}$** ($r-1$ `mul12`, 0 auxiliare): pentru `j = r-1` descrescător la `1`, `om[j] ^= yr * om[j-1]`.
5. **Fuziunea Frobenius în caracteristică 2** ($r-1$ `mul12`, 1 cuvânt curat `sg_new`, `live = 852 <= 877`): deoarece $S(z) \equiv \sigma^{(r-1)}(z)/(1+y_r z) \pmod{z^r}$ iar $(1+y_r z)^2 = 1 + y_r^2 z^2$, trecem **direct** din `sg` $= (s_1,\dots,s_{r-1})$ în $\sigma^{(r)}$ fără a decompune Pasul 1:
   $$\sigma_r^{(r)} = y_r s_{r-1} + y_r^2 s_{r-2}, \qquad \sigma_j^{(r)} = s_j + y_r^2 s_{j-2}\;\;(j=r-1\dots 3), \qquad \sigma_2^{(r)} = s_2 + y_r^2, \qquad \sigma_1^{(r)} = s_1.$$
   (Pentru $r=2$: $\sigma_2^{(2)} = y_2 s_1 + y_2^2$, $1$ `mul12`; ridicarea la pătrat $y_r \mapsto y_r^2$ intră liniar în formele `rank42` la **`0 T`**, `1.334 CX` vs `1.332 CX`.)

**Bilanț exact (`VERIFIED`, `test1_ruffini_forney_frobenius_RO`):**
- Total per nivel $r\ge 2$: $(4r-6)$ `mul12` + `378 T`. Sumat pe $r=1\dots 35$: **`1.751` `mul12` regulate + `561` `mul12` Frobenius = `2.312` `mul12` (`97.104 T`)** — **identic** cu cele `2.312` `mul12` ale actualizării triunghiulare din `EXCHANGE.md` — plus **`34 × 378 = 12.852 T`** = **`109.956 T`** (doar **`+12.474 T`** peste `97.104 + 378 = 97.482 T` din `EXCHANGE.md`), la **vârf exact $Q=877$**.
- **Domeniu verificat în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_02/neon_return/check.py):** `75` cazuri dirijate/adversariale (toate $k=0\dots 35$, întreaga familie dirijată $e_i=1/(x_i D'(x_i))$ pentru $k=1\dots 35$, suporturi extreme) + `10.240` probe independente din distribuția exactă $w_k^2$ ($\mathbb{E}[k]=31{,}046737$, $p_{35}=0{,}027665924148$, $k$ observat $21\dots 35$). Zero erori de valoare, zero erori de lățime (`peak_Q = 877`), și **`42.208.980` de coeficienți HMR verificați bit cu bit** (`3.672` din `last.py` + `420` pentru ștergerea cu `0 T` a lui $\Omega^{(35)}$ din $(\sigma^{(35)}, S_{0..34})$ per probă). *Notă:* aceasta este o verificare de modul parțial (nu închide ștergerea lui $y_r$ și nu acoperă încă pragul de 100.000 de probe pentru un circuit complet).

### 2.3. Secțiuni pare/impare în caracteristică 2 (`VERIFIED`, `test2_even_odd_sections`)

Aplicând reducerea par/impar Bostan–Mori ([arXiv:2008.08822](https://arxiv.org/abs/2008.08822), Sec. 2.1, Thm. 1) în caracteristică 2, numitorul $Q(z)Q(-z) = \sigma^{(r-1)}(z)^2 = \sum_{i=0}^{r-1}(\sigma_i^{(r-1)})^2 z^{2i}$ decuplează complet cele două momente lipsă:
$$S_{2r-2}^{(r-1)} = \sum_{i=1}^{r-1} \bigl(\sigma_i^{(r-1)}\bigr)^2 S_{2r-2-2i}^{(r-1)}, \qquad S_{2r-1}^{(r-1)} = \sum_{i=1}^{r-1} \bigl(\sigma_i^{(r-1)}\bigr)^2 S_{2r-1-2i}^{(r-1)}.$$
Ambele expresii sunt exacte pentru toate $k=0\dots 35$ și familia dirijată (`18.428` identități verificate pe `271` cazuri, 0 erori), decuplate între ele și **simultan $\mathbb{F}_2$-biliniare** în $(\sigma^{(r-1)}, S_{0..2r-3}^{(r-1)})$ (deoarece pătratul e liniar), permițând ștergerea cu **`0 T` (`HMR + CZ`)** a ambelor momente pe dus dacă $\sigma^{(r-1)}$ este viu.

---

## 3. Harta exactă a corecțiilor `HMR`: unde reușesc și unde se blochează

| Registru șters prin `HMR` | Condiție de context | Cost corecție `HMR` | Statut |
|---|---|---|---|
| $h_r$ (amplitudinea, 12 biți/nivel) | $y_r$ și $D=\widetilde{\sigma}^{(r-1)}(y_r)$ vii (`Layout RO`, Pasul 3) | **`0 T` extra** peste `378 T` din `last.py` (`108 HMR`, `2.358 CZ`/nivel) | **VERIFIED** (`3.672 HMR`/probă, 0 erori) |
| $\Omega^{(35)}$ (420 biți la $r=35$) | $\sigma^{(35)}$ și $S_{0..34}$ vii: $\Omega_j = S_j \oplus \sum_{i=1}^j \sigma_i S_{j-i}$ | **`0 T`** (`420 HMR` + `CZ` biliniare) | **VERIFIED** (`420 HMR`/probă, 0 erori) |
| $(S_{2r-2}^{(r-1)}, S_{2r-1}^{(r-1)})$ (24 biți pe dus) | $\sigma^{(r-1)}$ și $S_{0..2r-3}^{(r-1)}$ vii (secțiuni pare/impare) | **`0 T`** (`24 HMR` + `CZ` cu răsucire Frobenius) | **VERIFIED** (biliniar exact) |
| **$y_r$ (poziția, 12 biți/nivel, $r\ge 2$)** | Doar $(S_0^{(r)}\dots S_{2r-1}^{(r)}, \texttt{reg[2r..69]})$ sau $(\Omega^{(r)},\sigma^{(r)}, \texttt{reg[2r..69]})$ vii | **OBSTRUCȚIE:** $\deg = 12r$ (`420` la $r=35$) pentru **toate** cele `4.095` măști nenule $m_a$; cere $\ge 12r-2$ T post-restaurare sau $\ge 12r-25$ T intercalat | **VERIFIED** (`test5`, + barieră Galois $S_r$ la $r\ge 5$) |
| **$\sigma^{(35)}$ (420 biți la $r=35$)** | Doar $S_{0..69}$ vii (la ieșirea din `Layout RO`/`RS`) | **OBSTRUCȚIE:** neliniar în $S$; echivalent cu solverul ecuației-cheie (`S1+Terminal+S2` $\approx 90\text{k T}$ `PROJECTED`) | **PROJECTED** (din `../RESULTS.md`) |

### Teorema de grad invers cu `HMR` (`VERIFIED`, închide lacuna `"No inverse bound"` din `degree.json`)

Pe familia martor din `degree.py` ($r$ puncte fixate $a_1 < \dots < a_r$, $g_1,\dots,g_r \in \mathbb{F}_{2^{12}}$ liberi), $S^{(r)}$ este liniar în cei $12r$ biți ai lui $(g_1,\dots,g_r)$, iar toate perechile deja emise `reg[2r..69]` sunt **identic nule** (deoarece $k \le r$). Am verificat exhaustiv (`test5`) peste toate cele `4.095` măști nenule $m_a \in \{1\dots 4095\}$ și toate cele `4.095` măști nenule $m_g$ că funcția de fază $\phi_{m_a,m_g} = m_a\cdot a + m_g\cdot g$ are **grad $\mathbb{F}_2$ exact $12r$** pentru **fiecare** $m_a \neq 0$ (probabilitate $4095/4096 = 99{,}976\%$) și **exact $12r-11$** pentru $m_a=0, m_g\neq 0$:

1. **Rambursare `HMR` post-restaurare** (orice schemă care restaurează $S_{2r-2}^{(r)}, S_{2r-1}^{(r)}$ apoi măsoară $(a,g)$): pe **fiecare** ramură internă $\mathbf{m}_{\text{int}}$ de măsurători auxiliare, substituirea înapoi a variabilelor produs arată $\deg(\phi)\le t_1 + 2$ (sau $t_1 + 3 \le t_1 + t_2 + 2$ cu `CCZ`), deci $t_{\text{taxat}} \ge 12r - 2$ pentru $m_a\neq 0$. Media peste $(m_a,m_g)$ impune **`>= 7.479,91 T`** pe $r=2\dots 35$ (`418,00 T` la $r=35$).
2. **Circuite arbitrar intercalate (`HMR` + `CCX`/`CSWAP` necondiționate clasic):** Definind $U_k = \operatorname{span}_{\mathbb{F}_2}(y \cup \text{fire vii la pasul } k)$ și potențialul $\Phi_k = (\text{substituții pătratice înapoi până la } k) + \dim(U_k / \operatorname{span}(y))$, fiecare `X/CX/SWAP/Z/CZ/HMR` păstrează $\Delta\Phi = 0$, iar fiecare `CCX`/`CSWAP` are $\Delta\Phi \le +1$. De la $\dim(U_0/y) \le 24$ la $\dim(U_{\text{end}}/y)=0$ rezultă $\deg_y(a) \le 1 + 24 + t_1 \implies t_{\text{CCX}} + t_{\text{CSWAP}} \ge 12r - 25$ (**`>= 6.699 T`** pe $r=3\dots 35$, `395 T` la $r=35$). Verificarea simbolică în $\mathbb{F}_2[y_1\dots y_9]/(y_i^2-y_i)$ a scărilor `CZ` de `0 T` (`4` fire $\to$ grad `5`, `6` fire $\to$ grad `7` $= q+1$) confirmă că decalajul `-25` nu este un artefact al demonstrației, ci o proprietate reală a lanțurilor `HMR+CZ`.

---

## 4. Falsificarea riguroasă a patru scurtcircuite promițătoare (contraexemple și preț)

1. **Scurtcircuit S1 — Extrapolare locală / pe minori / diagonală $H_{r-1}^{-1}$ în `Layout M` (`FALSIFICAT`, `test3`).**
   - *Identitate nou derivată:* Din factorizarea Vandermonde–Bezoutian ([arXiv:1011.1760](https://arxiv.org/abs/1011.1760), Sec. 3) și simetria în caracteristică 2, $S_{2r-2}^{(r-1)} = \sum_{i=0}^{r-2} (H_{r-1}^{-1})_{ii} (S_{r-1+i}^{(r-1)})^2$, iar diagonala $W_r(X)=\sum (H_r^{-1})_{ii} X^{2i}$ satisface actualizarea Newton $W_r(X) = W_{r-1}(X) + \frac{g^{-1}+W_{r-1}(a)}{\Lambda_{r-1}(a)^2}\Lambda_{r-1}(X)^2$ (`VERIFIED`, 24 pași).
   - *Contraexemple decisive:* (a) Pe familia dirijată $e_i=1/(x_i D'(x_i))$ la $k=35$, nu doar $S^{(35)}$ are `34` minori conducători nuli, ci și secvențele curățate suferă o **cascadă de minori nuli**: intrarea $S^{(34)}$ a lui $E_{35}^{-1}$ are $S_j^{(34)} = h_{35} y_{35}^j$ ($j=0\dots 33$), deci **exact `32` minori conducători consecutivi nuli** ($\det H_2 = \dots = \det H_{33} = 0$, $\det H_{34}\neq 0$); similar $S^{(33)}$ are `30`, $S^{(30)}$ are `24`, $S^{(25)}$ are `14`, $S^{(20)}$ are `10` (`VERIFIED`). Orice schemă cu salt fix eșuează. (b) Pentru greutăți deficiente $k < r-1$ (martor `k=5, r=7`), însăși $\det H_{r-1}(S^{(r-1)}) = 0$ (`VERIFIED`). (c) Berlekamp–Massey ([Massey 1969](https://doi.org/10.1109/TIT.1969.1054260), pp. 122–127) cere $2r$ cuvinte de polinoame ($+816$ qubiți la $r=35 \gg 49$), iar P-fracția pe 70 de cuvinte (`neon_moments`) costă $O(r^3)$ per nivel $\implies O(r^4)$ cumulat.

2. **Scurtcircuit S2 — `Layout RO` complet (cu fantome `HMR` pentru $y_2\dots y_{35}$ sau GCD de urmă per nivel) (`FALSIFICAT PE PREȚ`, `PROJECTED`).**
   - *Varianta S2a (ștergere locală a lui $y_r$ la fiecare $r$ prin căutare binară pe cei 12 biți cu $\gcd(\widetilde{\sigma}^{(r)}, \operatorname{Tr}(\tau_b X))$):* necesită polinoame intermediare de grad $r$ ($+420\dots 840$ qubiți $\implies Q \ge 1.260 \gg 889$) și $\sim 144 r^2$ `mul12`/nivel ($\sim 90\text{M T}$).
   - *Varianta S2b (amânarea fantomelor $m_2,\dots,m_{35}$ până la $r=35$, [arXiv:2110.08973](https://arxiv.org/abs/2110.08973) Sec. 2–4):* Stage 1 (`Layout RO`) costă **`109.956 T`** (`VERIFIED`, $Q=877$); exorcizarea fazei fantomă $(-1)^{\sum_{r=2}^{35} m_r\cdot y_r}$ din $\sigma^{(35)}$ cere un scan Chien + contor de rang pe 6 biți pentru a potrivi $m_r$ cu a $r$-a rădăcină ($\ge 44\text{k} + 40\text{k} \approx 85\text{k T}$ `PROJECTED`), plus conversia $(\sigma^{(35)},\Omega^{(35)}) \to S_{0..69}$ (ștergerea lui $\Omega^{(35)}$ e `0 T` `VERIFIED`, dar ștergerea lui $\sigma^{(35)}$ din $S_{0..69}$ cere un solver de ecuație-cheie $\approx 90\text{k T}$ `PROJECTED`). **Total retur `>= 285k T` `PROJECTED`** — dublu față de jumătatea de retur a bugetului (`97.104 + 48.068 = 145.172 T`).

3. **Scurtcircuit S3 — *Single-Pass Newton Shear* (`Layout N`) + *Generalized Shear* + BESPG (`FALSIFICAT EXACT`, `test4`).**
   - *Idee promițătoare:* Aplicarea unei singure treceri $R_j \leftarrow R_j + y_r R_{j-1}$ (`1.190` `mul12` vs `2.312`!) reduce fiecare schimb de la 2 cuvinte $(a,g)$ la **1 cuvânt $y_r$** ($T_{2r-1}^{(r)} \leftrightarrow y_r$), amânând recuperarea amplitudinilor $(c_0,\dots,c_{34}) \leftrightarrow (h_1,\dots,h_{35})$. Am derivat și verificat (**`71/71` cazuri, 0 erori**) o **treceră triunghiulară generalizată cu multiplicatori neconstanți** $d_m = y_t + y_{36-m}$ (involutivă, 0 auxiliare, 0 inversări!) care realizează conversia în exact `1.122` `mul12`.
   - *Falsificare exactă:* Suma celor două treceri este $1.190 + 1.122 = \mathbf{2.312}$ `mul12` — **identică** cu trecerile din `EXCHANGE.md`! Prin urmare, toate cele 33 de lanțuri de produs $\Pi_t = \prod_{u>t}(y_t+y_u)$ (cost optim BESPG verificat prin Dijkstra pentru $L\le 7$: **`1.567` `mul12`** la $s=3$ / **`1.216` `mul12`** la $s=4$) plus `34` inversări (`12.852 T`) sunt **pierdere netă pură**: **`+78.666 T`/sens (`+157.332 T` dus-întors)** la $s=3$ și **`+63.924 T`/sens (`+127.848 T` dus-întors)** la $s=4$ (în plus, la $Q=877$, păstrarea lui $\Pi_t$ viu în timpul `last.py` deja urcă $Q \ge 889$), lăsând nerezolvat schimbul de 1 cuvânt $y_r$.

4. **Scurtcircuit S4 — Exploatarea perechilor deja emise `reg[2r..69]` (`FALSIFICAT`, `test5`).**
   - Pentru orice intrare cu $k \le r$ (inclusiv întreaga familie martor `degree.py` și familia dirijată la $k=r$), `reg[2r..69]` este **identic nul**, deci nu reduce gradul $12r$ și nu rezolvă rangul deficient. Ca ancile murdare, la vârful $r=35$ există **0 qubiți** în `reg[70..69]` (iar la $r=34$ doar 24 qubiți murdari, care nu admit `HMR` și dublează/cvadruplează produsele biliniare).

---

## 5. Tabel sintetic și condiție de ieșire

| Abordare pentru returul $E_r^{-1}$ ($r=2\dots 35$) | Statut | $Q$ local | Preț retur (fără $y_r$ / complet) | Prima operație lipsă / Mod exact de eșec |
|---|---|---:|---:|---|
| **`Layout RO` Stage 1** (Ruffini–Forney–Frobenius) | **VERIFIED** (parțial) | **`877`** | **`109.956 T`** (înlocuiește `97.482 T` shear+$E_1^{-1}$) | Lipsește ștergerea lui $y_r$ ($r\ge 3$) și conversia finală $\sigma^{(35)} \to S_{35..69}$ |
| `Layout RO` + Fantome `HMR` $y_r$ + Chien/contor + KeyEq | **FALSIFICAT** | `>= 877` | `>= 285k T` (`PROJECTED`) | Depășește dublul bugetului de retur (`145,2k T`) |
| `Layout RO` + GCD binar de urmă $\operatorname{Tr}(\tau_b X)$ | **FALSIFICAT** | `>= 1.260` | `~90M T` (`PROJECTED`) | Explozie de lățime ($+420\dots 840$ q) și cost |
| `Layout N` (1-pass Newton + Gen. Shear + BESPG) | **FALSIFICAT** | `>= 889` | `+127,8k..+157,3k T` (`VERIFIED` pierdere netă dus-întors) | `1.190+1.122=2.312` nu economisește nimic vs `EXCHANGE.md`, iar $\Pi_t$ + 34 inv. pierd masiv; $y_r$ tot lipsă |
| `Layout M` local pe minori / diagonală $H_{r-1}^{-1}$ | **FALSIFICAT** | `>= 1.656` (BM) | $O(r^4)$ pe 70 cuvinte | `32` minori consecutivi nuli pe $S^{(34)}$ dirijat; $H_{r-1}$ singular la $k<r-1$ |

**Decizie falsificabilă și condiție de ieșire:** Nu există un scurtcircuit pur de retur care să ocolească problema extragerii/ștergerii poziției canonice $y_r$ în `EXCHANGE.md`. Singura cale de a valorifica planificarea noastră `VERIFIED` Ruffini–Forney–Frobenius (`+12.474 T` net peste shear+$E_1^{-1}$ pentru a elimina complet Hankel, greutățile deficiente și toate amplitudinile $h_r$ la $Q=877$) ar necesita o **schimbare a ordinii/arhitecturii** în care $y_r$ să nu rupă simetria $S_r$ (eliminând selecția de minim per nivel) **și** să nu plătească solverul de ecuație-cheie la $r=35$ — altfel bugetul `< 96.136 T` pe cele 68 de schimburi rămâne blocat de ștergerea lui $y_r$ (atât pe dus, cât și pe retur).

---

## 6. Surse primare consultate

- Google Quantum AI & colaboratori, *Leveraging verifiable structure in quantum circuits to find more efficient compilations with agentic AI*, [arXiv:2610.23832](https://arxiv.org/pdf/2610.23832#page=12) — Sec. II.1 ec. (1) (modelul Kickmix și `HMR`), Sec. III.2 ec. (38)–(43) (contractul DQI RS, legea $w_k^2$ și scorul $R_0 Q^2 T$).
- A. Bostan & R. Mori, *A Simple and Fast Algorithm for Computing the $N$-th Term of a Linearly Recurrent Sequence*, [arXiv:2008.08822](https://arxiv.org/abs/2008.08822) — Sec. 2.1 și Theorem 1 (descompunerea par/impar $P(z)Q(-z)/(Q(z)Q(-z))$, aplicată în caracteristică 2).
- M. García-Armas, S. R. Ghorpade & S. Ram, *Relatively Prime Polynomials and Nonsingular Hankel Matrices over Finite Fields*, [arXiv:1011.1760](https://arxiv.org/abs/1011.1760) — Sec. 3 (congruența Bezoutian–Hankel) și Sec. 5 (rangul și nesingularitatea matricelor Hankel peste $\mathbb{F}_q$).
- J. L. Massey, *Shift-register synthesis and BCH decoding*, IEEE Trans. Inform. Theory IT-15(1), pp. 122–127 (1969), [doi:10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260) — sinteza LFSR minimală și salturile de discrepanță pentru rang deficient.
- N. Kornerup, J. Sadun & D. Soloveichik, *Tight Bounds on the Spooky Pebble Game: Recycling Qubits with Measurements*, [arXiv:2110.08973](https://arxiv.org/abs/2110.08973) — Sec. 2–4 (secvențe fantomă și amânarea plăților de fază `HMR`), combinat cu extensia biliniară verificată prin Dijkstra în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_02/neon_return/check.py).
