<!-- SPDX-License-Identifier: Apache-2.0 -->
# Actualizarea exactă Möbius in-place (4..15 cuvinte auxiliare) — `neon_blocks`

*Credite upstream păstrate (Apache-2.0): refolosește doar în citire [core.py](../chair/core.py), [direct.py](../chair/direct.py), [lifting.py](../chair/lifting.py), [pivot.py](../chair/pivot.py), [price.py](../chair/price.py) și biblioteca de porți din [neon_walk/check.py](../../s3_chien_s2_council_01/neon_walk/check.py).*

## 1. Rezumat executiv (rezultat structural pozitiv + falsificare delimitată `< 300B`)

1. **Rezultat structural pozitiv (verificat la nivel de porți exacte, ambele direcții, 0 erori HMR):**
   - **Teorema de conjugare cu $D$** elimină complet seria de puteri $A = z^2 Q / D$ (32..34 cuvinte), seria $C = (QS+P)/z^{2m-2}$ (33..35 cuvinte) și accesul la prefixul șters $S_{<2m}$:
     $$F = \frac{H}{1 + A H} = \frac{D E}{1 + z^2 Q E} = D \cdot M_{z^2 Q}(E), \qquad M_{z^2 Q}(e) := \frac{e}{1 + z^2 Q e}, \qquad E = \frac{H}{D} = D \Delta.$$
   - **Factorizarea telescopică Catalan–Frobenius în 2 etape** (exactă mod $z^{60}$ în caracteristică 2, bazată pe identitatea Artin–Schreier $C(w) = 1 + w C(w)^2$ pentru $w = X^2(1+X^2)$):
     - Etapa 1: $e_1 = e_0 + z^2 Q e_0^2 \pmod{z^L}$ (strict bloc-triunghiulară de sus în jos, doar **3 cuvinte** auxiliare, **63** / **66** înmulțiri $\mathbb{F}_{4096}$ pentru $L=34$ / $L=36$).
     - Etapa 2: $\tilde{F} = e_1 \cdot \big(1 + w + w^3 + w^7\big) \pmod{z^L}$, unde $w = (z^2 Q e_1)^2 = z^4 u(z^2)$ are doar **15** ($L=34$) sau **16** ($L=36$) coeficienți nenuli (puteri pare).
   - **Fără ramuri și fără inversări de câmp:** funcționează identic pentru `Q[0]=0`, `H[0]=0`, `H=0`, `Q=0`, deoarece $D(0) = 1$ și $1 + z^2 Q E$ are întotdeauna termen constant $1$. În plus, $M_{z^2 Q}^2 = \mathrm{id}$, deci inversa $F \mapsto E$ este exact $(\div D)$ urmat de același circuit involutiv $M_{z^2 Q}$.
   - Am compilat și verificat efectiv pe porți (`X, CX, CCX, HMR, Z_IF, CZ_IF`, 0 erori de valoare/fază/HMR, `4,692,380,640` benzi HMR verificate individual pe toate cele **102,400** cazuri ponderate + **14** istorice + **631** direcționate + **128** cazuri sintetice de frontieră) ambele extremități ale intervalului cerut:
     - **`B = 15` cuvinte auxiliare (180 qubiți):** `E <-> F` costă **17,934 T/dir** (427 mul/dir) la $L=34$ și **20,076 T/dir** (478 mul/dir) la $L=36$; `H <-> F` costă **23,856 T/dir** ($L=34$) și **26,376 T/dir** ($L=36$).
     - **`B = 4` cuvinte auxiliare (48 qubiți, $Q=888$ în cadrul $(D,Q,E)$ de 840 qubiți):** variantă Frobenius în 3 etape cu evaluare modulară peste divizori ai lui $4095$, `E <-> F` costă **48,720 T/dir** (1,160 mul/dir) la $L=34$ și **54,600 T/dir** (1,300 mul/dir) la $L=36$.

2. **Rezultat negativ delimitat (falsificarea ipotezei `< 300B` prin lifting Möbius):**
   - **Obstrucția de acces la $A$ și $C$:** $A = z^2 Q / D$ satisface o recurență liniară de ordin $m \in \{17, 18\} > 15$, deci nici măcar starea LFSR a lui $A$ nu încape în 4..15 cuvinte auxiliare; iar $F = E \cdot (D + z^2 Q F)$ necesită simultan $E_{<k}$ și $F_{<k-1}$ (blocând actualizarea directă in-place), în timp ce $C = (D + z^2 Q F)^{-1}$ cere până la 33..35 cuvinte de stare.
   - **Obstrucția de cost T:** chiar și după eliminarea completă a lui $A$ și $C$ prin conjugare + Catalan–Frobenius, costul real in-place `E -> F` este **427..1,160 mul/dir** la $L=34$ (**35,868..97,440 T** ambele direcții), depășind cu **+202..+833 mul/dir** (`+16,968..+69,972 T` ambele direcții) contrafactualul deja nefezabil (`303.32B > 300B`) `C + tri` din [price.py](../chair/price.py) (`225..327 mul/dir`).
   - **Obstrucția de lățime pentru $Q$:** furnizarea lui $Q$ ($m \in \{17, 18\}$ cuvinte) fie adaugă $12m = 204..216$ qubiți (ducând lățimea la $Q = 1092..1236$), fie impune o inversare modulară reversibilă in-place $(N, D) \leftrightarrow (Q, D)$ ($Q_X = N_X^{-1} \bmod D_X$) peste cele $2m$ cuvinte din stânga, al cărei cost T se adaugă integral.
   - Integrat în DP-ul global din [price.py](../chair/price.py) (chiar acordând limite inferioare optimiste pe nivelurile $L < 34$), scorul minim posibil rămâne **308.77 B** la $Q=889$ (`top_m=15`, $+9,320$ T peste plafonul 300B) și **372.23 B** la $Q=900$ când tăietura de vârf este fixată la $m=18$. **Nicio lățime $Q \in [889, 1150]$ nu atinge `< 300B`.**

## 2. Demonstrație algebrică și construcție

La tăietura normalizată $m \in \{17, 18\}$ ($r = 35 - m$, $L = 2r \in \{34, 36\}$) avem $DP + NQ = z^{2m-2}$, $D(0)=1$, $E = (DS+N)/z^{2m} = D\Delta$, $C = (QS+P)/z^{2m-2}$ ($C(0)=1$), $H = D^2\Delta = DE$, $A = z^2 Q / D$. Din $DC + z^2 Q E = 1 \pmod{z^L}$ rezultă $C^{-1} = D + z^2 Q F$ și:
$$F = \frac{E}{C} = \frac{D E}{1 + z^2 Q E} = D \cdot M_{z^2 Q}(E), \qquad M_{z^2 Q}(e) = \frac{e}{1 + z^2 Q e}.$$
Punând $X = z^2 Q e_0$ ($z^2 \mid X$, deci $X^{18} \equiv 0 \pmod{z^{36}}$):
1. $e_1 = e_0 (1 + z^2 Q e_0) = \tilde{F}(1 + X)^2 = \tilde{F}(1 + X^2)$.
2. $y_1 = z^2 Q e_1 = \frac{X}{1+X}(1+X^2) = X + X^2$, deci $w = y_1^2 = X^2 + X^4 = X^2(1 + X^2)$.
3. În $\mathbb{F}_2[[X]]$, seria Catalan $C(w) = \sum_{k \ge 0} w^{2^k-1}$ verifică $1 + w C(w)^2 = C(w)$. Deoarece $1 + w (1+X^2)^{-2} = (1+X^2)^{-1}$, prin unicitate:
   $$(1 + X^2)(1 + w + w^3 + w^7) = 1 + X^{30} \equiv 1 \pmod{z^{60}}.$$
4. **Circuit `B=15` (Catalan–Frobenius în 2 etape):** $w = z^4 u(z^2)$ cu $u = (Q e_1 \bmod z^{d_{\text{full}}})^{(2)}$ ($d_{\text{full}} \in \{15, 16\}$). Se calculează `u[0..11]` (12 cuvinte + 3 scratch = **15 cuvinte**), se transformă in-place în `K_tail[0..11] = u + x^4 u^3` (triunghiular cu shift 4), se aplică pe `E[d_full..L-1]` (lăsând `E[0..d_full-1]` intact), se revine `K_tail -> u`, se aplică termenii reziduali `c[8..d_full-5]`, `u_0^4 c[0..d_full-13]` și `u[12..d_full-1]` pe `E[28..L-1]`, apoi se șterg prin HMR (0 T) blocurile eliberate și se coboară recursiv cu `u[0..5]` deja calculat. Multiplicarea/împărțirea finală cu $D$ folosește `tri_toeplitz_inplace` cu simetrie Tellegen $A \leftrightarrow B$ (doar 3 cuvinte auxiliare, **141** mul la $L=34$, **150** mul la $L=36$).
5. **Circuit `B=4` (Frobenius în 3 etape):** $e_2 = e_1(1 + w_1) = \tilde{F}(1+X^6)$ aplicat pe blocuri disjuncte de 4 cuvinte prin evaluare trilineară cu modul ciclic $M \mid 4095$ (doar 3 cuvinte auxiliare), urmat de $e_3 = e_2(1 + w_2^3 + w_2^4 + w_2^6 + w_2^7)$ pe 2 blocuri (`[24..L)`, `[12..24)`) în exact **4 cuvinte auxiliare** (48 qubiți).

## 3. Registru de costuri verificate (porți exacte) și curba parametrică `B = 4..15`

Toate circuitele de mai jos au fost verificate bit-cu-bit în [check.py](./check.py) (rezultate deterministe în [receipt.json](./receipt.json), SHA-256 pe disc `db6dfb2af60735de78b38222e1ac186c1fa1fa40d7e78344b2b093fc10b4ffaf`): **0 erori de valoare, 0 erori de fază, 0 erori HMR** (`4,692,380,640` benzi HMR verificate).

### 3.1. Circuite compilate și verificate pe porți reale

| Kernel & Interfață | Tăietură ($m, L$) | Cohorte verificate pe porți | Aux. (cuv / q) | $Q$ în cadru $(D,Q,\text{pay})$ | $Q$ cu $N$ separat | Mul / dir | T / dir (fwd = rev) | T ambele dir. | Biți HMR (ambele dir.) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `B15` `E <-> F` | $18, 34$ | 102,362 w + 14 hist + 282 dir + 64 synth | 15 / 180 | 1020 | 1236 | 427 | 17,934 | 35,868 | 8,472 |
| `B15` `H <-> F` | $18, 34$ | 102,362 w + 14 hist + 64 synth | 15 / 180 | 1020 | 1236 | 568 | 23,856 | 47,712 | 11,448 |
| `B15` `E <-> F` | $17, 36$ | 38 w + 35 dir + 64 synth | 15 / 180 | 1020 | 1224 | 478 | 20,076 | 40,152 | 9,240 |
| `B15` `H <-> F` | $17, 36$ | 38 w + 64 synth | 15 / 180 | 1020 | 1224 | 628 | 26,376 | 52,752 | 12,408 |
| `B4` `E <-> F` | $18, 34$ | 102,362 w + 14 hist + 282 dir + 64 synth | 4 / 48 | **888** | 1104 | 1,160 | 48,720 | 97,440 | 25,680 |
| `B4` `H <-> F` | $18, 34$ | 64 synth (incl. `Q[0]=0`, `H[0]=0`, `H=0`) | 4 / 48 | **888** | 1104 | 1,301 | 54,642 | 109,284 | 28,656 |
| `B4` `E <-> F` | $17, 36$ | 38 w + 35 dir + 64 synth | 4 / 48 | **888** | 1092 | 1,300 | 54,600 | 109,200 | 28,440 |
| `B4` `H <-> F` | $17, 36$ | 38 w + 64 synth | 4 / 48 | **888** | 1092 | 1,450 | 60,900 | 121,800 | 31,608 |

Descompunere exactă pe sub-etape (mul/dir, $L=34$):
- **`B15`:** `stage1 = 63`, `s2_u12 = 23`, `s2_ktail_fwd + rev = 32`, `s2_apply_hi = 67`, `s2_c_hi = 28`, `s2_u7 = 19`, `s2_uhi (build+apply) = 27`, `s2_mid (ktail+apply) = 25`, `s2_base = 2` $\implies M_{z^2 Q} = \mathbf{286}$, plus `mul_D = 141` $\implies E \to F = \mathbf{427}$ (plus `div_D = 141` $\implies H \to F = \mathbf{568}$).
- **`B4`:** `stage1 = 63`, `stage2 (3w wrap) = 474`, `stage3_u3 (4w wrap) = 404`, `stage3_small = 78` $\implies M_{z^2 Q} = \mathbf{1,019}$, plus `mul_D = 141` $\implies E \to F = \mathbf{1,160}$.

### 3.2. Curba parametrică `B = 4..15` vs contrafactualul `price.py` ($L=34, m=18$)

| $B$ cuv. | $Q_{(D,Q,E)}$ | Algoritm | $M_{z^2 Q}$ (mul) | `E -> F` (mul/dir) | `E -> F` T (2 dir.) | `price.py` `C+tri` (mul) | Exces `E -> F` (T, 2 dir.) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 888 | `frobenius_3stage_3word_wrap` | 1,019 | 1,160 | 97,440 | 327 | +69,972 |
| 5 | 900 | `frobenius_3stage_panel_p2` | 871 | 1,012 | 85,008 | 293 | +60,396 |
| 7 | 924 | `frobenius_3stage_panel_p4` | 762 | 903 | 75,852 | 259 | +54,096 |
| 10 | 960 | `frobenius_3stage_panel_p7` | 721 | 862 | 72,408 | 242 | +52,080 |
| 13 | 996 | `frobenius_3stage_panel_p10` | 703 | 844 | 70,896 | 225 | +51,996 |
| 14 | 1008 | `catalan_frobenius_2stage_p11` | 297 | 438 | 36,792 | 225 | +17,892 |
| 15 | 1020 | `catalan_frobenius_2stage_p12` | 286 | 427 | 35,868 | 225 | +16,968 |

*(Tranziția bruscă de la `B=13` la `B=14` la $L=34$ și la `B=15` la $L=36$ apare exact când `u[0..10]`/`u[0..11]` încape simultan alături de 3 cuvinte de lucru, permițând fuziunea Catalan–Frobenius în 2 etape.)*

## 4. Impact global și concluzie

Înlocuind contrafactualul `C + tri` din [price.py](../chair/price.py) cu costul real in-place `E -> F` (păstrând neschimbate costurile optimiste `merge`, `E`, `refresh`, `leaf`), scorul proiectat DN rămâne strict peste 300B la orice lățime $Q \in [889, 1150]$:
- **DP neconstrâns (minim optimist):** `308.77 B` la $Q=889$ (`front_T = 195,076`, buget DN `185,756`, exces `+9,320 T`), crescând la `328.53 B` ($Q=924$), `343.46 B` ($Q=960$), `366.71 B` ($Q=1020$).
- **DP cu tăietură de vârf forțată $m=18$ ($L=34$):** minim `372.23 B` la $Q=900$ (`374.89 B` la $Q=889$, `376.81 B` la $Q=1020$).

**Verdict:** Actualizarea Möbius in-place în 4..15 cuvinte auxiliare **este realizabilă exact și fără ramuri** prin conjugare cu $D$ și telescopare Catalan–Frobenius (eliminând $A=z^2 Q/D$ și $C$), dar costul său real (împreună cu necesitatea lui $Q$) **falsifică** obținerea unui scor `< 300B` prin arhitectura de lifting Padé bazată pe actualizare Möbius pe coadă. Nu se recomandă construirea acestui traseu (`build: false`).
