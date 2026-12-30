<!-- SPDX-License-Identifier: Apache-2.0 -->
# Selecție coerentă a tăieturii Padé și celulă slack fără permutare de 70 de cuvinte (`neon_cuts`)

## 1. Verdict și rezultat negativ delimitat (`build: false`)

Am rezolvat selecția coerentă a tăieturii $m \in \{17, 18\}$ la divizarea Padé din `../chair/lifting.py` fără control clasic și fără permutarea celor 70 de cuvinte, și demonstrăm trei obstrucții exacte care falsifică pragul `<300 B` pe calea lifting separat din `../chair/price.py`:

1. **Imposibilitate fără slack sau bit viu (Lema 1):** Orice împachetare aliniată pe coordonate a stării de divizare $(N_1, D_1, \text{nxt})$ pentru $m \in \{17, 18\}$ strict în 70 de cuvinte (840 Q, fără bit de control viu și fără celulă slack) este **neinjectivă** (neunitară) pe sindroame RS valide de greutate $\le 35$.
2. **Construcție coerentă cu 1 celulă slack (Teorema 2 + Circuitele 1 și 2):** O singură celulă slack `U` (+12 Q $\Rightarrow 852$ Q date persistente) păstrează registrul `W[36..69]` **complet nepermutat** și decompută local tăietura $c = [m \le 17]$ din `[N1[17]=0 ∧ D1[18]=0]` în **23 T** (0 biți de control vii la graniță), cu scalare $D_1^2$ fără ramificări (**714 T/sens**, 0 ancile extra). Verificat poartă-cu-poartă în `ExactGateSim` pe **103.078** cazuri (**102.400** ponderate + **14** istorice + **631** `direct.special()+0` + **33** martori țintiți de salturi lungi și greutăți mici), ambele sensuri, fază externă și toate cele **265.735.084** semne HMR verificate individual: **0 erori de valoare, 0 erori de fază, 0 erori HMR**.
3. **Zidul de lățime și buget (`>300 B`):** Reținerea cofactorilor `(P1, Q1)` în Circuitul 1 atinge `peak_Q = 1.402` (buget total `128.120,5 T < S3+scan = 132.891,8 T`, deci buget DN negativ `-4.771,3 T`). Chiar presupunând streaming gratuit al lui `(P1, Q1)` și plătind doar o celulă slack la o singură tăietură de vârf, scorul DN minim crește de la `303,32 B` (`Q=889`, deja `>300 B`) la `308,88 B` (`Q=895`, doar Circuit 2) / `309,13 B` (`Q=901`, doar Circuit 2) și `325,48 B` (`Q=901`, Circuit 1 + 2), iar acoperirea completă unitară până la $m=0$ cere $s=18$ celule slack (`Q_date = 1.056`, `screen_DN = 375,09 B`) și are progres zero la $m=0$.

## 2. Lema 1: Coliziuni pe sindroame RS valide în 70 de cuvinte fără slack

La $m=17$ cu salt peste $18$, $\Delta_0 = 0 \Rightarrow \text{nxt}[0]=0$, deci ramura $m=17$ produce 69 de cuvinte nenule și 1 cuvânt zero $p$. Suprapunerea directă peste cele 70 de cuvinte ale ramurii $m=18$ fără bit viu sau celulă slack produce coliziuni exacte:
- În cohorta ponderată (102.400 cazuri, $m=18$), coordonatele individuale se anulează frecvent: `N1[17]=0` de **24** ori, `D1[17]=0` de **27** ori, `D1[18]=0` de **26** ori (`Q1[0]=0` de **30** ori).
- `check.py` verifică două perechi deterministe de erori RS valide (rădăcini distincte nenule în $\mathbb{F}_{4096}^*$, erori nenule, greutate 18 cu $m=18$ vs greutate 19 cu $m=17$) care produc același vector de 70 de cuvinte:
  - `zero_shift` ($p=17$, `u=636`): `S_A` (`66dd5702...`) $\neq$ `S_B` (`bbcef094...`) $\to$ `b6940edf...`
  - `lifting_raw` ($p=34$, `u=1755`): `S_A` (`3d0e3515...`) $\neq$ `S_B` (`adecabe3...`) $\to$ `3e90ffc4...`

## 3. Teorema 2: Ne-anulare Bézout și aliniere 1-slack fără permutare

Pentru orice convergent normal $(N_1, D_1)$ de grad exact $m \ge 1$ cu $N_1 Q_1 + D_1 P_1 = z^{2m-2}$, coeficientul lui $z^{2m-2}$ satisface:
$$N_1[m-1]\,Q_1[m-1] + D_1[m]\,P_1[m-2] = 1 \implies (N_1[m-1], D_1[m]) \neq (0, 0).$$
În cohorta completă de 103.078 cazuri nu există **nicio** violare (`both_N17_D18_zero = 0`). Stocând $(N_1[0..17], D_1[1..18])$ în sloturi fixe și mutând $\Delta_{35} = \text{nxt}[1]$ în celula slack `U`:
- Bitul de tăietură $c = [m \le 17] \equiv [N_1[17]=0 \land D_1[18]=0]$ se calculează și se decompută local în **23 T** (inclusiv pe salturile $17 \to 20..35$ și greutatea $k=17$, unde `U=0`).
- `W[36..69]` nu este permutat niciodată: predicția și scalarea $D_1^2$ pe `(U, W[36..69])` sunt complet fără ramificări ($V' = D_1^2 V \bmod z^{34} \oplus \sum_{k=1}^{17} U \cdot D_1[k]^2 z^{2k-1}$).
- Cofactorii deplasați $(\widehat{P}_1, \widehat{Q}_1) = z^{2(18-m)}(P_1, Q_1)$ unifică $N_1 \widehat{Q}_1 + D_1 \widehat{P}_1 = z^{34}$ și $C(z) = (\widehat{Q}_1 S + \widehat{P}_1)/z^{34}$ cu $C[0]=1$; recuperarea inversă a tuturor celor 70 de momente are **0 erori** pe toate cele 102.414 cazuri + 317 din `special()+0` + 8 martori țintiți cu $m \in \{17, 18\}$.

## 4. Circuite verificate poartă-cu-poartă (`ExactGateSim`, `receipt.json`)

| Circuit verificat (ambele sensuri, ancile curate, faze & HMR) | `base_live_Q` | `aux_Q` | `peak_Q` | `forward_T` | `return_T` | `HMR` (fwd / rev) | Semne HMR verificate | Erori (val / fază / HMR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Circuit 1 (`coherent_cut_boundary`, $16/17 \leftrightarrow 17/18$)** | 1.296 | 106 | **1.402** | **8.447** | **8.459** | 1.245 / 1.245 | 256.664.220 | 0 / 0 / 0 |
| **Circuit 2 (`slack_d1sq_and_cut_probe`, 71 cuvinte)** | 852 | 23 | **875** | **760** | **760** | 44 / 44 | 9.070.864 | 0 / 0 / 0 |

Distribuția ramurilor coerente ale Circuitului 1 (fără control clasic):
- **102.400 ponderate:** `b17_18 = 102.332`, `b16_18 = 30` (toate cazurile `zero_Q0`), `b17_17 = 38` (toate cele 38 de ratări ale lui $m=18$), `ovf = 0`.
- **14 istorice:** `b17_18 = 14`, celelalte `0`.
- **631 `direct.special()+0`:** `b17_18 = 249`, `b16_18 = 15`, `b17_17 = 35`, `ovf = 332` (`314` cu $m_{18} \le 16$ și `18` cu salt $d \ge 3$ aterizând pe $18$).
- **33 martori țintiți (`k=0..18`, salturi $d \in [2, 35]$):** `b17_18 = 1` (`k=18` regulat), `b16_18 = 1` (`16->18`), `b17_17 = 5` (`k=17` cu `U=0`, `17->19` cu `U!=0`, `17->20/25/35` cu `U=0`), `ovf = 26` (toate greutățile `k=0..16`, `k=18` cu salt `13->18`, `0->19/20/35`, `16->19/20`, `15->20`, `10->25`, `1->19`).

## 5. Obstrucția de lățime pe $s$ celule slack și impactul pe `<300 B`

| Celule slack $s$ | $Q_{\text{date}} = 840+12s$ | Tăieturi acoperite | `weighted` salvate | `special` (631) ratate | Martori (33) ratați | Buget DN la $Q_{\text{date}}$ (T) | `screen.csv` DN (B) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 840 | doar 18 (coliziuni la 17) | 102.362 | 349 | 30 | 224.015,9 | — |
| 1 | 852 | `17..18` | **102.400** | 314 | 25 | 214.033,0 | — |
| 2 | 864 | `16..18` | 102.400 | 274 | 22 | 204.463,1 | — |
| 3 | 876 | `15..18` | 102.400 | 259 | 20 | 195.283,8 | — |
| 5 | 900 | `13..18` | 102.400 | 232 | 18 | 178.014,5 | 306,98 B |
| 18 | 1.056 | `0..18` (complet) | 102.400 | 0 | 0 | 92.940,8 | **375,09 B** |

Anvelope față de `../receipts/screen.json` și `../receipts/budget.json` (baza optimistă fără selecție de tăietură la `Q=889`: `front_T = 189.280`, buget DN `185.756,1 T`, scor `303,32 B`):
- **Cu cofactori reținuți (`peak_Q = 1.402`):** buget DN = **`-4.771,3 T`** (imposibil chiar la `front_T = 0`).
- **Streaming gratuit al lui `(P1, Q1)` + 1 celulă slack (`Q=895`, `852+43` leaf):** `+1.520 T` (doar Circuit 2) $\Rightarrow$ **`308,88 B`**; `+18.426 T` (Circuit 1+2 pe 1 tăietură) $\Rightarrow$ **`325,01 B`**.
- **Streaming + 1 slack + 4 cuvinte scratch (`Q=901`):** `+1.520 T` $\Rightarrow$ **`309,13 B`**; `+18.426 T` $\Rightarrow$ **`325,48 B`**.
- **Amortizare recursivă:** Arborele binar pentru $n=35$ are 34 de tăieturi interne (suma gradelor stângi `96`, raport `5,33x` față de tăietura de vârf), iar cohorta ponderată are 731 salturi de grad 2 distribuite pe toate gradele $1..34$.

## 6. Interfețe exacte, costuri disjuncte, lipsuri și credite

- **Circuit 1 (`coherent_cut_boundary`):** `74` cuvinte active `(N[0..17], D[1..18], P[0..16], Q[0..17], U, d0, d1)` (`888 Q`) + `34` cuvinte vii neatinse `W[36..69]` (`408 Q`) $\Rightarrow$ `1.296 Q` bază, `106 Q` ancile temporare (`peak_Q = 1.402`), 0 biți de control vii la ieșire, 0 suprapunere cu `W[36..69]`.
- **Circuit 2 (`slack_d1sq_and_cut_probe`):** cadru persistent `71` cuvinte (`852 Q`). Costuri disjuncte pe sens: sondare Bézout `23 T` (`22 HMR`, `+23 Q` temp) + cuplaj $D_1^2$ `714 T` (`0 HMR`, `0 Q` extra) + decomputare `23 T` (`22 HMR`, `+23 Q` temp) = `760 T/sens`, `peak_Q = 875`.
- **Neconstruit (`missing`):** streaming in-place al cofactorilor `(P1, Q1)` fără 420 Q, rutare coerentă pentru copilul drept ($r=17$ vs $r=18$), merge reversibil `(N1,D1,N2,D2) -> (N,D)` cu decomputarea `(N1, D1)` și $m$ din `(N, D)`, și extinderea recursivă pe toate 34 nodurile / salturile $d \ge 3$ ($m \le 16$).
- **Reproducibilitate & credite (Apache-2.0):** `receipt.json` conține exclusiv câmpuri deterministe (fără timestamp/RSS), generat într-o rulare completă sub `guard.py` (`peak_RSS = 114.364.416 B < 400 MB`, `40,96 s`, SHA-256 UTF-8 LF `1f5255f65a193f8d2534d1edbca0d40e7fa60370b68cc3a6d1639cb8c5a30cc0`, SHA-256 fișier pe disc CRLF `ac033b0e5ed830b79b59d2dde21326b6bc6a7e2593e05828f1a315624edd5f2f`); suportă verificare `--replay` (o a doua rulare concurentă a fost anulată după >7 min de așteptare la mutexul partajat al consiliului). Reutilizează read-only `../chair/*` și `../../s3_chien_s2_council_01/neon_walk/check.py` (Syed Asad Ali, Matt Liston, James Barlow, contribuitori Arena/Council conform `../NOTICE`).
