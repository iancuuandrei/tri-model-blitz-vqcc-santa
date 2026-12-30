<!-- SPDX-License-Identifier: Apache-2.0 -->
# `neon_decode` · Recuperarea inversă a deciziilor Berlekamp–Massey pe 70 de momente peste $\mathbb{F}_{4096}$

*Cercetare clean-room Apache-2.0 exclusiv pentru decodarea unică Reed–Solomon $[4095, 4025, 71]$ pe 70 de momente peste $\mathbb{F}_{4096}$ (`0x1053`, orientarea originală fără inversare și fără Frobenius). Fără internet, GPU, subagenți, KMB/KMX sau verificator de competiție.*

---

## 1. Verdict executiv (`build=false`, `net_saving=null`)

- **`CERTIFIED` (exclusiv arhiva `#76`):** `Q = 889`, `325.266,923695 T` taxate/probă (`325.796` statice), scor oficial **`306,231705418 B`** ($R_0 = 1,1912604648115832$, `0/307.200` erori; `Chien = 43.965,04 T`, `S3 + Chien = 133.245 T` static).
- **`VERIFIED` (rezultat pozitiv pe recuperarea ramurilor BM + prototip fizic pe porți cu toate HMR):**
  1. **Recurență inversă exactă fără istoric (`Teoremele 1 și 3`):** deciziile de ramificare ale algoritmului Berlekamp–Massey (BM) pe 70 de momente (`swap`, `no-swap`, $d_k$, $\alpha_k$, $b^{(k)}$, $L^{(k)}$) se recuperează constructiv și exact în sens invers **fără bandă de istoric** (`0` qubiți de istoric față de `910–1.120` în BM convențional reversibil), inclusiv în prezența tuturor scăderilor de grad ($\deg C < L$) și cazurilor de egalitate ($2L = k$). Varianta **`Freeze-at-35`** păstrează $T_{\text{reg}}[1..35]$ deplasat + un contor de înghețare de **6 biți** $f \in \{0..35\}$, eliminând complet barrel-shifter-ul și pierderile de coeficienți pe întreg domeniul $w \le 35$.
  2. **Margine inferioară exactă de 6 biți și contraexemple minimale (`Teorema 2`):** fără $L$, coliziunea minimă apare exact la **$N = 5$** (verificat exhaustiv pe $\mathbb{F}_2$: `0` coliziuni la $N \le 4$, `2` la $N = 5$), iar la $N = 70$ un sindrom RS valid $w = 2$ colidează cu o secvență $L = 3$ cu scădere de grad (pe promisiunea RS validă, $L^{(70)} = \deg C^{(70)}$ este gratuit). Fără eticheta de deplasare ($m$ sau $f$), coliziunea minimă apare la **$N = 4$**, iar la $N = 70$ am construit **35 de sindroame RS valide de pondere maximă $w = 35$** cu identicul $(C^{(70)}, B^{(70)}, b^{(70)}, L^{(70)})$ și 35 de valori distincte $m_{70} \in [2, 36]$ $\implies$ **$\lceil \log_2 35 \rceil = 6$ biți** sunt informațional necesari și suficienți la $k = 70$.
  3. **Verificare completă pe 103.078 probe originale + prototip fizic pe porți (`Sim`, `0` erori, `580.214.812` perechi semn–intrare HMR):** `102.400` ponderate + `14` istorice + `664` dirijate trec integral BM dus–întors cu `0` erori (`664/664` față de `590/664` în `#76` orientare originală; `0` erori de divizibilitate $A_{\text{BM}}(X) \mid D_{76}(X)$ pe toate cele `103.004` probe care trec `#76`). Pasul unitar `Freeze-at-35` cu actualizare **1-produs + HMR-CZ** și circuit invers independent `brbm_step_reverse` a trecut poartă cu poartă la `k = 13, 68, 69` pe toate `102.400` probe ponderate + `14` istorice (`M_cap = 2`, **`peak_Q = 1.795`**, `569.626.668` perechi HMR, 4/4 controale negative prinse) și pe toate `664` dirijate (`universal`, `10.588.144` perechi HMR), cu calibrare analitică `0-diff` pe 9 pași ($k \in \{0,1,2,5,13,34,35,68,69\}$).
- **`PROJECTED` (obstrucție cantitativă dură față de `#76` la scorul $Q^2 \cdot T$, `build=false`, `net_saving=null`):** deși recuperarea ramurilor economisește `886–1.096 Q` (`-55%` până la `-61%` în $Q^2$) față de BM convențional cu bandă de istoric (și coboară sub cei `1.837 Q` din Gu et al. `arXiv:2610.22367`), **orice BM cu $S$ nemodificat** are o podea ireductibilă de date de **`1.680 Q`** ($3,57\times$ penalizare $Q^2$ față de `889 Q`). La `1.680 Q`, plafonul total al întregului decodor este `< 91.080 T` pentru `#76` (`< 89.227 T` pentru `300 B`), depășit deja de singur produsul scalar al discrepanțelor: **`152.880 T` (`514,0 B`)** la `42 T/mul12`, **`120.120 T` (`403,9 B`)** la marginea `33 T/mul12`, sau **`88.036 T` + `43.965 T` Chien = `132.001 T` (`443,8 B`)** la marginea necondiționată Griesmer pentru produse interioare fuzionate. Ciclul complet calibrat `Freeze-at-35 (M_cap = 2)` pe 70 de pași costă **`571.676 T`** (`263.753` dus + `307.923` retur) la **`1.795 Q`** (`2.194,2 B` numai BM).

---

## 2. Demonstrații constructive și contraexemple minimale (`VERIFIED`)

### Teorema 1 (Recurența inversă universală BM fără bandă de istoric)
Lucrăm în BM normalizat cu stare $(C^{(k)}, B^{(k)}, b^{(k)}, L^{(k)}, m_k)$ pornind din $(1, 0, 1, 0, 0)$ ($C^{(k)}(0)=1$, $B^{(k)}(0)=\mathbf{1}_{L^{(k)}>0}$, $\tilde{T}^{(k)} = z^{m_k} B^{(k)}$). Fie $j_0 < j_1$ două swap-uri consecutive (`d != 0` și $2L \le k$) cu salturi $\Delta_0 = L_1 - L_0 \ge 1$ și $\Delta_1 = L_2 - L_1 = j_1 + 1 - 2L_1 \ge 1$.
1. **Identitatea decalajului (invariantă la scăderi de grad):** deoarece $L_1 + L_2 = j_1 + 1$ și $L_0 + L_1 = j_0 + 1$, ordinul de anulare la swap-ul $j_1$ este
   $$g_1 := \operatorname{val}_z\!\big(z^{m_{j_1}} B^{(j_1)}\big) = j_1 - j_0 = L_2 - L_0 = \Delta_1 + \Delta_0 \ge \Delta_1 + 1$$
   (sau $g_1 = +\infty$ la primul swap), independent de orice anulare a coeficienților conducători ai lui $C$ (întrucât $C^{(k)}(0) \equiv 1$ nu se anulează niciodată).
2. **Inversa pas-cu-pas $(k+1 \to k)$ exclusiv din starea vie $(C, B, b, L, m)$:**
   - **$L = 0$:** pas trivial ($d_k = 0$, stare neschimbată).
   - **$m = 1$ (`sw = 1`, swap):** $d_k = b$, $C_{\text{prev}} = B$, $L_{\text{prev}} = k + 1 - L$, $R = C \oplus C_{\text{prev}}$. Dacă $L_{\text{prev}} = 0$ (primul swap): $R = 0$, $B_{\text{prev}} = 0$, $b_{\text{prev}} = 1$, $m_{\text{prev}} = 0$. Altfel, cum $B_{\text{prev}}(0) = 1$, $m_{\text{prev}} = \operatorname{val}_z(R) \ge 2$, $\alpha_k = R_{m_{\text{prev}}} \ne 0$, $b_{\text{prev}} = d_k / \alpha_k$, $B_{\text{prev}} = \alpha_k^{-1} z^{-m_{\text{prev}}} R$.
   - **$m \ge 2$ (`sw = 0`), $2L \le k$:** ramura $0$ forțată $\implies d_k = 0$, $C_{\text{prev}} = C$, $m_{\text{prev}} = m - 1$.
   - **$m \ge 2$ (`sw = 0`), $2L > k$:** cum $m_{\text{prev}} = m - 1 = k - j_1 \le 2L_2 - 1 - j_1 = \Delta_1 < \Delta_1 + \Delta_0 = g_1$ (**strict** inclusiv la egalitatea de frontieră $2L_2 = k + 1$!), termenul $d_{j_1} \tilde{T}^{(j_1)}$ începe la $z^{g_1}$ strict peste $z^{m_{\text{prev}}}$. Rezultă exact în $\mathbb{F}[[z]]/(z^{g_1})$:
     $$\frac{C(z)}{B(z)} \equiv 1 + \sum_{u=1}^{m_{\text{prev}}} \alpha_{j_1+u} z^u \pmod{z^{g_1}} \implies \alpha_k = [z^{m_{\text{prev}}}]\!\left(\frac{C(z)}{B(z)}\right), \quad d_k = b\alpha_k, \quad C_{\text{prev}} = C \oplus \alpha_k z^{m_{\text{prev}}} B.$$
   Aceeași structură se extinde verificat și la BM fără inversări (`iBM-1`, `iBM-2`, cu $b_{\text{prev}} = C_0 / B_0$; verificat pe `140` secvențe reale incl. dirijate și $w=0$). $\square$

### Teorema 2 (Coliziune RS de 35 de căi la $w=35$ și marginea exactă de 6 biți)
- **Necesitatea lui $L$ în afara promisiunii RS:** exhaustiv pe $\mathbb{F}_2$, $N \in \{1,2,3,4\}$ au `0` coliziuni ale lui $(C,B,b,m)$ fără $L$, iar minimul exact este **$N = 5$**: $S_A = (0,0,1,0,1)$ ($L=3$) și $S_B = (1,0,1,0,1)$ ($L=2$) dau același $(1+z^2, 1, 1, 3)$. La $N = 70$, un sindrom RS valid de pondere 2 (`roots=[1,2]`, `amps=[4046,3034]`, $L=2$) colidează în $(C,B,b,m)$ cu o secvență $L=3$ cu scădere de grad. Pe domeniul RS valid ($x_i \ne 0$), $C_w = \prod x_i \ne 0 \implies L^{(70)} = \deg C^{(70)}$ fără etichetă.
- **Necesitatea etichetei de deplasare ($m$ sau $f$):** minimul absolut este **$N = 4$** (`[0,1,0,1]` vs `[1,0,1,0]`, `0` coliziuni pe $\mathbb{F}_2$ la $N \le 3$). La $N = 70$, pentru orice 35 de rădăcini distincte nenule $x_1,\dots,x_{35}$ (ex. $1..35$), cele **35 de sindroame RS valide de pondere 35** cu amplitudini nenule $e_i^{(r)} = x_i^{-(34+r)} / C'(x_i^{-1})$ ($r = 0..34$) au $S_r=\dots=S_{33+r}=0, S_{34+r}=1$, producând identic $(C^{(70)}, B^{(70)}, b^{(70)}, L^{(70)}) = (C_{35}, 1, 1, 35)$ și diferind exclusiv prin $m_{70} = 36 - r \in [2, 36]$. Prin urmare, orice recuperare inversă fără $T$ deplasat necesită cel puțin **$\lceil \log_2 35 \rceil = 6$ biți**. $\square$

### Teorema 3 (`Freeze-at-35` Shifted-$T$ BM: 0 barrel-shift, 6 biți de etichetă)
Stocăm $T_{\text{reg}}[1..35]$ deplasat și un contor de înghețare $f \in \{0..35\}$ (6 biți; $T_{\text{true}} = z^f T_{\text{reg}}$). După actualizarea $C \leftarrow C \oplus \alpha T_{\text{reg}}$ și $T_{\text{reg}} \leftarrow \text{sw} ? C_{\text{old}} : T_{\text{reg}}$, aplicăm deplasarea cu 1 (`do_shift = (f == 0) & (T_reg[35] == 0)`) sau incrementăm $f \leftarrow f + 1$.
1. Pe orice sindrom cu $w \le 35$, dacă $f_k \ge 1$ atunci $\deg T_{\text{true}}^{(k)} \ge 36 > 35 \implies d_k = 0$ identic pentru tot restul pasilor și $2L^{(k)} \le k$.
2. La tranziția $f: 0 \to 1$ cu $2L > k$ (posibilă **exclusiv** la $k = 69, w = 35$, observată pe **2.816** probe ponderate și **45** dirijate!), $C$ este actualizat înainte de înghețare; în retur, $f_{\text{new}} = 1$ indică `T_prev = T_reg` (nedeplasat) și recuperează exact $d_{69} \ne 0$.
3. Predicatul `do_shift` se decompută exact prin `(f_new == 0)` (`5 T`), iar `sw` prin `(f_new == 0) & T_reg[1][0]` (`6 T`), atingând exact marginea de **6 biți** la $k = 70$ pe domeniul RS valid. $\square$

---

## 3. Verificare pe cele 103.078 probe originale vs `#76` și prototip fizic pe porți (`VERIFIED`)

| Cohortă (`tape.npy`, orientare originală) | Rânduri | BM dus+întors OK | `#76` orig OK (`A\|D_76` err) | Scăderi grad netriviale (probe) | Scăderi pe fereastra glisantă (probe) | Egalități $2L=k$ (swap / $d=0$) | Salt maxim $\Delta$ (gap $g_1$) |
|---|---:|---:|---:|---:|---:|---:|---|
| `weighted_102400` | `102.400` | **`102.400`** | `102.400` (`0`) | `1.497` (`754`) | `779` (`775`) | `3.277.816` (`3.177.503` / `100.313`) | `2` (`3`; `731` salturi $\Delta=2$) |
| `historical_14` | `14` | **`14`** | `14` (`0`) | `0` (`0`) | `0` (`0`) | `454` (`440` / `14`) | `1` (`2`) |
| `directed_664` | `664` | **`664`** | `590` (`0`; `74` eșecuri S1) | `1.586` (`252`) | `8.456` (`618`) | `7.564` (`5.956` / `1.608`) | `35` (`35`; incl. $w=0$) |

**Prototip fizic pe porți (`Sim`, toate planurile de biți, toate semnele HMR, scratch exact, `0` erori):**
- **Primitive exhaustive (`4.096/4.096` $\mathbb{F}_{4096}$):** `inv12_lift63` (`63 T`, `+13 Q`), noua decomputare 0-safe **`uncompute_inv12_68`** (`68 T`, `+18 Q`, control negativ prins), `zero_test_12` (`11 T`), `cmp_le_const6` ($\le 5$ T), `sub_from_const6_ctrl` ($\le 5$ T), `inc6_ctrl`/`dec6_ctrl` (`5 T`), toate cu decomputare HMR-CZ în `0 T`.
- **Actualizarea `(C, T)` cu 1 singur `mul12`/cuvânt + HMR-CZ:** `66 T/cuvânt` dus (ștergând `t` și `tmp` prin faze CZ de grad 2) și `90 T/cuvânt` retur (în `brbm_step_reverse` independent, ștergând `p` și `vec` prin CZ de grad 2). Toate cele **4 controale negative HMR** (`fwd_t`, `fwd_tmp`, `rev_p`, `rev_vec`) sunt prinse.

| Prototip `Sim` verificat | Probe | Pas $k$ | `fwd T` | `rev T` | `peak Q` | Perechi semn–intrare HMR | Diff vs formulă |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Freeze-at-35 (M_cap=2)` | `102.400 w + 14 h` | `13` / `68` / `69` | `2.269` / `4.807` / `4.845` | `2.600` / `5.642` / `5.680` | **`1.795`** | **`569.626.668`** | **`0`** (9 pași) |
| `Freeze-at-35 (Universal)` | `664 dir` ($\Delta \le 35$) | `13` / `68` / `69` | `4.209` / `37.286` / `39.578` | `4.540` / `38.121` / `40.413` | `1.913` / `2.615` / **`3.061`** | **`10.588.144`** | **`0`** (9 pași) |

---

## 4. Ciclul complet lățime/T, comparație cu secvențe convenționale și bariere (`PROJECTED`)

| Arhitectură (70 momente, dus + întors) | Statut | Istoric Q | $Q$ | $T$ BM (2 sensuri) | Scor BM doar (`B`) | Scor + Chien (`B`) | Observații cheie |
|---|---|---:|---:|---:|---:|---:|---|
| **`#76` complet (arhivă)** | **`CERTIFIED`** | — | **`889`** | — (`325.267` tot) | — | **`306,232`** | Referință oficială (`S` suprascris in-place) |
| **Podea Griesmer dot-product + Chien** | `PROJECTED` | `0` | `1.680` | `88.036` (doar dot) | `296,0` | **`443,8`** | Margine necondiționată fuzionată ($d \ge 12m$) |
| **Podea `33 T/mul12` dot-product** | `PROJECTED` | `0` | `1.680` | `120.120` (doar dot) | **`403,9`** | `551,7` | Margine `SERVICE_BOUND` fără actualizări/Forney |
| **Podea `42 T/mul12` dot-product** | `PROJECTED` | `0` | `1.680` | `152.880` (doar dot) | **`514,0`** | `661,8` | 3.640 `mul12` ireductibile pe $S$ nemodificat |
| **`Freeze-at-35 BR-BM (M_cap=2)`** | `PROJECTED`* | **`0`** | **`1.795`** | **`571.676`** | **`2.194,2`** | `2.363,0` | Acoperă `102.414/102.414` w+h; `-886..1.096 Q` vs conv. |
| **`Freeze-at-35 Hibrid (+stivă 33 cuv.)`** | `PROJECTED` | `402` | `2.197` | `631.316` | `3.630,1` | `3.882,9` | `100%` universal $\Delta \le 35$ (`-3,8×` T vs universal pur) |
| **`Freeze-at-35 BR-BM (Universal pur)`** | `PROJECTED`* | **`0`** | `3.061` | `2.396.488` | `26.749,1` | `27.239,8` | `13.685` `mul12`/sens pentru $q[1..\lceil k/2\rceil]$ |
| **BM convențional cu bandă de istoric** | `PROJECTED` | `910–1.120` | `2.681–2.891` | $\ge 528.136$ | $\ge 4.522,2$ | $\ge 4.898,6$ | `BR-BM` reduce $Q^2$ la **`0,386–0,448×`** |
| **BM fără inversări (`iBM-2`)** | `PROJECTED` | `0` | `~1.819` | `+151.410` net | $> 2.849$ | $> 3.022$ | Scalarea $b \cdot C$ costă `+155.820 T` pt. `-4.410 T` inv. |
| **RiBM / Polynomial Divsteps** | `PROJECTED` | non-local | $\ge 1.668$ | `+24.990/sens` | — | — | Vârf `139` cuv. la $k=1$; pierde `f[69-k]` (`8.038` în 140 probe) |
| **Bennett Pebbling ($\lceil\log_2 70\rceil=7$)** | `PROJECTED` | `6.048` | $\ge 7.764$ | $\ge 3\times$ | $> 10^5$ | — | 7 checkpoint-uri de `864 Q` |
| **Sliding-Window in-place BM** | `PROJECTED` | — | $\ge 1.260$ | plafon `158.626` | — | — | $2,01\times Q^2$ + eșuează pe `775` probe ponderate ($C_L=0$) |

*\*Calibrat `0-diff` pe 9 pași în `Sim`, dar neasamblat pe toți cei 70 de pași și fără Forney/Chien integrați (`missing_circuit_work`).*

---

## 5. Reproducere și livrabile

Rulare CPU-only deterministă din `neon_decode` via `python -I -B ..\guard.py check.py` (vârf RSS `105.840.640 B < 400 MB`, fără timpi în JSON):
- [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_decode/check.py) (SHA-256 `33803534b2bb7d0c6c69bf4e02759d2f04244bb8cb35986c4ea526f30292069e`)
- [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_decode/receipt.json) (SHA-256 `13e18cfe727027795a19f8608402c01430c6d8cdce02bb05616acd91f04a0e3c`)
- [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_decode/handoff.json) (SHA-256 `fe7cfaff780471036e6c2b1419513f01a2031a46200f7332136369912479a546`)
- [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_decode/REPORT.md)
