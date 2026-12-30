<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_reverse • Reconstrucție fără fracții, Padé minimal și minori deplasați pentru transferul de lungime trei

**Rezumat executiv (concluzie scoped-negative cu progres algebric exact).**
Am atacat eliminarea celor cel puțin 32 de produse de câmp din cele două intervenții de lungime trei (`m = 18` și `m = 28`) exclusiv prin reconstrucție algebrică la frontiera dreaptă din `(a, b, T)` — acoperind exact toate cele patru direcții cerute: matricea locală inversă de transfer, aproximantul Padé minimal, minorii Hankel/Sylvester deplasați și formularea fără fracții (Plücker/determinanți).

1. **Întrebarea structurală („putem evita atât `d1`, cât și `f2, f3`?”): DA.**
   Inversând matricea locală de doi pași $M_2$ obținem identitatea polinomială exactă $u b + f_2 a = z^4 d_0$, care după înmulțirea cu seria reciprocă normalizată $\hat r = a_0/a$ elimină complet $f_2$:
   $$u(z)\,\hat g(z) + a_0 f_2(z) = z^4\,\hat w(z), \qquad \hat g = b\hat r \bmod z^6,\quad \hat w = d_0/\hat a \bmod z^2.$$
   Ecuațiile în $z^2, z^3$ furnizează un sistem Hankel $2\times 3$ pur pentru $u$, rezolvat fără fracții prin trei minori $2\times 2$ deplasați ($\tilde u_0, \tilde u_1, \tilde u_2$) în **3 produse** (Karatsuba + ridicări la pătrat gratuite în caracteristica 2), cu legea exactă de scalare $\tilde u = \lambda u$, $\lambda = (\tilde u_0 / b_0)^2$. Minorii $3\times 3$ deplasați ($[z^4, z^5](\tilde u\hat g)$) dau direct $\tilde{\hat w} = \lambda d_0/\hat a \bmod z^2$ — **evitând complet `f3`, `d1`, `f2` și chiar `d0`**, și reducând numărul total de inverse de câmp pe ambele site-uri de la **7 tur / 6 retur (13 total)** la doar **4 tur / 4 retur (8 total, 2 inverse per site și sens)**!
   La $m = 18$, scara fixă $d_{0,0} = 1$ implică $\hat w_0 = 1$, deci $\tilde{\hat w}_0 = \lambda$ direct, fără a calcula $(\tilde u_0/b_0)^2$ și fără a inversa $b_0$.

2. **Întrebarea cantitativă („putem elimina 32 de produse pentru a coborî sub 300 B la `q = 889`?”): NU la frontiera dreaptă izolată.**
   - **Cea mai mică numărătoare pură de produse (`monic_direct`)** combină normalizarea monică $\hat a = r_0 a$, seria reciprocă $\hat r = \hat a \hat r^2$, produse de mijloc transpuse pentru $\hat d_1$ (5 în loc de 8) și $d_0$ la $m=28$ (3 în loc de 4), anularea exactă $u_0 = \hat f_{3,0}\hat f_{2,0} = \hat q_1$ (gratuită în Karatsuba: 2 produse pentru $u$ în loc de 3) și transferul combinat $T \leftrightarrow Y$ (3 produse la $m=18$, 6 la $m=28$). Obținem **36 produse** la $m=18$ și **40 produse** la $m=28$ pe fiecare sens — adică **76 produse/sens (152 dus–întors)** față de **90 produse/sens (180 dus–întors)** în `direct3.py`. Eliminăm exact **14 produse/sens (28 dus–întors = 1.176 T)**, dar rămânem cu **18 produse/sens (1.485,95 T)** peste bugetul de `4.898,054259 T` (58,31 produse/sens) chiar dacă acordăm gratuit toate inversele, controalele, faza și memoria auxiliară.
   - **Variantele fără `d1, f2, f3` (`pure_pade` și `monic_pade`)** ating **40+44=84 tur / 40+42=82 retur** produse (`pure_pade`, 166 dus–întors, doar **8 inverse** dus–întors) și **39+45=84 tur / 39+44=83 retur** (`monic_pade`), iar formularea pură fără fracții pe minorii Sylvester $4\times 5$ (`sylvester_ff`) urcă la **50+55=105 tur / 50+53=103 retur** produse (208 dus–întors, 8 inverse dus–întors).
   - **Compromisul T-gate real (cu inverse tarifate la 102 T necontrolate / 114 T controlate):** `monic_direct` costă **7.710 T** (necontrolat) / **7.866 T** (inverse controlate), iar `pure_pade` costă **7.788 T** / **7.884 T** — un platou dur de **~7,7–7,9 kT dus–întors** (proiecție `project4`: **302,65–302,81 B**), cu **~2,8–3,0 kT peste pragul de 300 B** chiar înainte de măști de control, fază și constrângerea de doar 36 biți curați (3 cuvinte) la `q = 889`.
   - **Reoptimizarea arborelui DP (`retree`)** confirmă că, la aceste costuri, eliminarea site-ului `m = 28` în favoarea ramurii drepte `unroll = 3` și păstrarea unei singure intervenții la `m = 18` rămâne tot peste `300 B`, iar pragul necesar pentru o singură intervenție la `m = 18` este `< 1.111 T/sens` (`< 26,5` produse/sens cu inverse gratuite).

Toate cele cinci familii algebrice sunt implementate cu contorizare instrumentată automată (`CounterGF`) și verificate exact în **ambele sensuri** (tur $T \to Y$, retur $Y \to T$, dus–întors și identitate pe ramura inactivă) pe toate cele **103.078** de cazuri (`102.400` ponderate + `14` istorice + `664` dirijate) pentru $m = 18$ și $m = 28$, cu zero erori. Rezultatele de preț sunt exclusiv la nivel de cuvânt (**PROJECTED**, `build = false`, `net_saving = null`, `complete_Q = null`, `HMR = null`, `charged_T = null`).

---

## 1. Identități algebrice exacte: matricea inversă, Padé minimal și minori deplasați

Lucrăm în $\mathbb{F}_{4096}[[z]]$ de caracteristică 2 (adunarea este XOR, $-x = x$, iar ridicarea la pătrat $x \mapsto x^2$ și înmulțirea cu constante fixe sunt aplicații $\mathbb{F}_2$-liniare de cost `0` produse de date). La frontiera dreaptă a unui bloc de trei pași unitari $m \to m+3$ sunt disponibile exclusiv bitul de ramură `active`, $a = d_3 \bmod z^8$, $b = q_3 = d_2 \bmod z^6$ și perechea nemodificată $T = T_0 + T_1 z$.

### 1.1. Matricea locală inversă de transfer și eliminarea lui $d_1, f_3$

Compunerea ultimilor doi pași $d_j = f_j d_{j-1} + z^2 d_{j-2}$ ($j = 2, 3$, $\deg f_j \le 1$) dă:
$$\begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} f_3 & z^2 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} f_2 & z^2 \\ 1 & 0 \end{pmatrix}\begin{pmatrix} d_1 \\ d_0 \end{pmatrix} = \begin{pmatrix} u & z^2 f_3 \\ f_2 & z^2 \end{pmatrix}\begin{pmatrix} d_1 \\ d_0 \end{pmatrix}, \qquad u = f_3 f_2 + z^2.$$
Determinantul în caracteristica 2 este $\det M_2 = z^2 u + z^2 f_3 f_2 = z^4$. Inversarea matricei $M_2$ produce direct din a doua linie identitatea polinomială exactă:
$$u(z)\, b(z) + f_2(z)\, a(z) = z^4 d_0(z). \tag{1}$$
În paralel, eliminarea lui $e_1, e_2$ din recurența reziduurilor $d_j e_{j-1} + 1 = z^2 d_{j-1} e_j$ ($j=1,2,3$) conduce la:
$$d_2 e_0 + f_2 = z^4 d_0 e_2, \qquad a\, e_0 + u = z^6 d_0 e_3. \tag{2}$$
Cu $e_0 = H + z^6 T$ ($\deg H \le 5$) și $e_3 = Y + O(z^2)$, identitatea (2) dă echivalent:
$$H + z^6 \eta = \frac{u}{a} \bmod z^8, \qquad d_0 Y \equiv a(T + \eta) \pmod{z^2}, \qquad T \equiv \frac{d_0}{a} Y + \eta \pmod{z^2}. \tag{3}$$

### 1.2. Aproximantul Padé $[1/2]$ și minorii Hankel deplasați (evitarea completă a `f3, d1, f2, d0`)

Fie $r_0 = a_0^{-1}$, polinomul monic $\hat a = r_0 a = 1 + \hat a_1 z + \dots + \hat a_7 z^7$ și inversa sa de serie $\hat r = \hat a^{-1} = a_0/a \bmod z^8$. Înmulțind (1) cu $\hat r(z)$ obținem:
$$u(z)\,\hat g(z) + a_0 f_2(z) = z^4 \hat w(z), \qquad \hat g(z) := b(z)\hat r(z) \bmod z^6,\quad \hat w(z) := \frac{d_0(z)}{\hat a(z)} \bmod z^2. \tag{4}$$
Deoarece $\deg(f_2) \le 1$, termenul $a_0 f_2$ dispare complet din coeficienții $z^2, z^3, z^4, z^5$:
$$\begin{pmatrix}\hat g_2 & \hat g_1 & \hat g_0 \\ \hat g_3 & \hat g_2 & \hat g_1\end{pmatrix}\begin{pmatrix}u_0\\ u_1\\ u_2\end{pmatrix} = \begin{pmatrix}0\\ 0\end{pmatrix}, \qquad \hat w_0 = [z^4](u\hat g),\quad \hat w_1 = [z^5](u\hat g). \tag{5}$$
Nucleul 1-dimensional al matricei Hankel $2\times 3$ este generat fără fracții de cei trei minori $2\times 2$ deplasați:
$$\tilde u_0 = \hat g_1^2 + \hat g_0 \hat g_2,\qquad \tilde u_1 = \hat g_1 \hat g_2 + \hat g_0 \hat g_3,\qquad \tilde u_2 = \hat g_2^2 + \hat g_1 \hat g_3, \tag{6}$$
calculabili în **doar 3 produse de câmp** prin Karatsuba pe $(\hat g_0 + \hat g_1 z)(\hat g_2 + \hat g_3 z)$ (pătratele $\hat g_1^2, \hat g_2^2$ sunt gratuite).

**Legea exactă de scalare.** Din $f_3 = a/b \bmod z^2 = a_0 / \hat g \bmod z^2$ avem $f_{3,1} = a_0 \hat g_1 / \hat g_0^2$, iar din coeficienții $[z^0, z^1]$ ai (4) avem $a_0 f_{2,1} = \hat g_1 u_0 + \hat g_0 u_1$. Substituind în normalizarea $u_2 + f_{3,1} f_{2,1} = 1$ și înmulțind cu $\lambda$ (unde $\tilde u = \lambda u$) obținem în caracteristica 2 o anulare completă a termenilor încrucișați:
$$\lambda \hat g_0^2 = \hat g_1^2 \tilde u_0 + \hat g_0 \hat g_1 \tilde u_1 + \hat g_0^2 \tilde u_2 = \hat g_1^4 + \hat g_0^2 \hat g_2^2 = (\hat g_1^2 + \hat g_0 \hat g_2)^2 = \tilde u_0^2 \implies \lambda = \left(\frac{\tilde u_0}{b_0}\right)^2, \quad u_0 = \frac{b_0^2}{\tilde u_0}. \tag{7}$$
Mai mult, $\tilde u_0 = b_0^2 / u_0 = b_0^2 d_{1,0} / a_0 \neq 0$ pe orice ramură activă!
Evaluând minorii Hankel $3\times 3$ deplasați $\tilde{\hat w} = [z^4, z^5](\tilde u \hat g) = \lambda \hat w$ și $\tilde{\hat\eta} = [z^6, z^7](\tilde u \hat r) = \lambda a_0 \eta$:
- **La $m = 18$ ($d_{0,0} = 1$):** $\hat w_0 = d_{0,0}/\hat a_0 = 1$, deci $\tilde{\hat w}_0 = \lambda$ direct! Cu o singură a doua inversă $\mu = \tilde{\hat w}_0^{-1}$:
  $$Y_0 = a_0 T_0 + \mu\tilde{\hat\eta}_0,\quad Y_1 = a_0 T_1 + \mu(\tilde{\hat\eta}_1 + \tilde{\hat w}_1 Y_0); \qquad T_0 = r_0(Y_0 + \mu\tilde{\hat\eta}_0),\quad T_1 = r_0(Y_1 + \mu(\tilde{\hat\eta}_1 + \tilde{\hat w}_1 Y_0)).$$
- **La $m = 28$ ($d_{0,0}$ variabil):** $\lambda = (\tilde u_0 / b_0)^2$. La tur inversăm $D_0 = b_0^2 \tilde{\hat w}_0$ ($\delta = D_0^{-1}$, a doua inversă), apoi $\mu = b_0^2 \delta$, $\gamma = a_0 \tilde u_0^2 \delta$, și aplicăm exact aceeași formulă pentru $Y$. La retur inversăm $\tilde u_0$ ($\tau = \tilde u_0^{-1}$, a doua inversă), punem $\alpha = r_0 b_0^2 \tau^2$ și $T = \alpha(\tilde{\hat w} Y + \tilde{\hat\eta}) \bmod z^2$.

### 1.3. Minorii Sylvester $4\times 5$ fără fracții și identitatea Plücker

Sistemul omogen (1) modulo $z^4$ este o matrice Sylvester $4\times 5$ în $(u_0, u_1, u_2, f_{2,0}, f_{2,1})$. Cu determinanții Plücker $\Delta_{i,j} = a_i b_j + a_j b_i$ și $D_{1,k} = b_0 \Delta_{0,k+2} + b_{k+1}\Delta_{0,1} = b_0^2 d_{1,k}$, cei cinci minori maximali $4\times 4$ și cei doi minori $5\times 5$ deplasați satisfac exact:
$$m_{u_0} = a_0 D_{1,0},\quad m_{u_1} = a_1 D_{1,0} + a_0 D_{1,1},\quad m_{u_2} = \Delta_{0,2}^2 + \Delta_{0,1}(\Delta_{0,3} + \Delta_{1,2}),$$
$$m_{f_{2,0}} = b_0 D_{1,0},\quad m_{f_{2,1}} = b_1 D_{1,0} + b_0 D_{1,1},\qquad (m_{d_{0,0}}, m_{d_{0,1}}) = [z^4, z^5](m_u b + m_{f_2} a),$$
cu factorul comun de scară $\Lambda = (D_{1,0}/b_0)^2 = b_0^2 d_{1,0}^2$ (la $m = 18$, $m_{d_{0,0}} = \Lambda$ identic). Formularea elimină inversele intermediare $b_0^{-1}$ și $d_{1,0}^{-1}$, dar construirea directă a minorilor de grad 4–5 cere 24–26 produse înainte de $\hat r$, fiind strict mai scumpă în produse decât atât `monic_direct`, cât și `pure_pade`.

### 1.4. Eliminarea cuplată cu $\hat a$ monic (`monic_direct`) — cel mai mic număr de produse

Factorizarea optimă în număr de produse păstrează structura de eliminare în doi pași, dar o cuplează cu normalizarea $\hat a = r_0 a$ deja necesară pentru $\eta$:
1. **Seria reciprocă $\hat r = \hat a^{-1} \bmod z^8$ în 15 produse (față de 16 în `direct3`):**
   Din $r_0 = a_0^{-1}$, scalăm $\hat a_{1..7} = r_0 a_{1..7}$ (7 produse). Deoarece $\hat a_0 = 1$, în caracteristica 2 identitatea $\hat r = \hat a \hat r^2$ dă gratis $\hat r_0 = 1$, $\hat r_1 = \hat a_1$, $\hat r_2 = \hat a_2 + \hat a_1^2$; apoi $\hat r_3 = \hat a_3 + \hat a_1 s_1$ (1 produs, $s_k = \hat r_k^2$), $\hat r_4 = \hat a_4 + s_2 + \hat a_2 s_1$ (1 produs), $\hat r_6 = \hat a_6 + s_3 + \hat a_4 s_1 + \hat a_2 s_2$ (2 produse), iar $(\hat r_5, \hat r_7)$ folosesc un produs de mijloc $(3\times 2)$ pe $[\hat a_1, \hat a_3, \hat a_5]\times [s_1, s_2]$ (3 produse) plus $\hat a_1 s_3$ (1 produs). Total: **15 produse + 1 inversă**, furnizând gratuit $\hat a_{1..5}$ pentru pașii următori.
2. **$\hat f_3 = r_0 f_3$ în 2 produse (față de 3):** $\hat f_{3,0} = q_0 = b_0^{-1}$ (0 produse!), $\hat f_{3,1} = (\hat a_1 + q_0 b_1) q_0$ (2 produse).
3. **$\hat d_1 = r_0 d_1$ prin produs de mijloc transpus $(5\times 2)$ în 5 produse (față de 8):**
   $\hat d_1[0..3] = \hat a[2..5] + \text{middle}(b[1..5], \hat f_3)$ (principiul transpunerii pe 5 puncte Vandermonde).
4. **$\hat f_2 = a_0 f_2$ în 3 produse + 1 inversă** ($\hat q_1 = \hat d_{1,0}^{-1}$) și **$d_0 = (b + \hat f_2 \hat d_1)/z^2$** (factorii $a_0$ și $r_0$ se anulează exact!): **2 produse** la $m=18$ ($d_{0,0}=1$ fix) și **3 produse** la $m=28$ (produs de mijloc transpus $(3\times 2)$ în loc de 4).
5. **Anularea exactă $u_0 = \hat q_1$ în $u = \hat f_3 \hat f_2 + z^2$ (2 produse față de 3):**
   Deoarece $\hat f_{3,0}\hat f_{2,0} = q_0(b_0 \hat q_1) = \hat q_1$ este deja cunoscut fără înmulțire, Karatsuba pe $(2\times 2)$ necesită doar $p_2 = \hat f_{3,1}\hat f_{2,1}$ și $p_1 = (q_0 + \hat f_{3,1})(\hat f_{2,0} + \hat f_{2,1})$.
6. **Proiecția $\hat\eta = a_0\eta = \text{middle}(\hat r[4..7], u)$ (4 produse)** și **transferul final $T \leftrightarrow Y$:**
   - La $m=18$: $Y_0 = a_0 T_0 + \hat\eta_0$, $Y_1 = a_0 T_1 + \hat\eta_1 + (\hat a_1 + d_{0,1})Y_0$ (**3 produse** la tur; simetric **3 produse** la retur: $W_0 = Y_0 + \hat\eta_0$, $W_1 = Y_1 + \hat\eta_1 + (\hat a_1 + d_{0,1})Y_0$, $T = r_0 W$).
   - La $m=28$: **6 produse** în ambele sensuri (4 inverse la tur cu $\delta_0 = d_{0,0}^{-1}$, doar **3 inverse** la retur fără $\delta_0$).

### 1.5. Hibridul Padé monic (`monic_pade`)

Pentru $m=18$, normalizarea monică $U = \tilde u/\tilde u_0 = 1 + U_1 z + U_2 z^2$ (folosind $\tau = \tilde u_0^{-1}$, a doua inversă) evită calculul lui $\hat g_4, \hat g_5$ (doar 5 produse pentru $\hat g_{1..3}$), reduce produsul de mijloc pentru $\eta^{(U)*}$ de la 4 la **3 produse** (împreună cu $r_{4..7}^* = a_0^2 r_{4..7}$ în 12 produse) și calculează numai $D_{0,1}$ (fără $D_{0,0}$). Atinge **39 produse + 2 inverse** pe sens la $m = 18$, cu 1 produs sub `pure_pade`.

---

## 2. Registru disjunct de costuri și comparație cu bugetul (PROJECTED)

Toate numărătorile de mai jos sunt **certificate programatic** de contorul instrumentat `CounterGF` din `check.py` (fiecare apel `mul` și `inv` este taxat exact o singură dată într-o categorie disjunctă; pătratele `sq`, constantele și XOR nu sunt taxate).

### 2.1. Registru disjunct pe componente (pe sens, tur / retur)

| Algoritm | Evită `f3,d1,f2`? | $m=18$ prod. (tur/ret) | $m=18$ inv. | $m=28$ prod. (tur/ret) | $m=28$ inv. (tur/ret) | Total prod./sens (tur/ret) | Total prod. dus–întors | Total inv. dus–întors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_direct3` | Nu | 43 / 43 | 3 / 3 | 47 / 47 | 4 / 3* | 90 / 90 | 180 | 13 (14*) |
| **`monic_direct`** | Nu | **36 / 36** | 3 / 3 | **40 / 40** | 4 / 3 | **76 / 76** | **152** | 13 |
| **`pure_pade`** | **Da (și `d0`)** | 40 / 40 | **2 / 2** | 44 / 42 | **2 / 2** | 84 / 82 | 166 | **8** |
| **`monic_pade`** | **Da (`f3,d1`)** | 39 / 39 | **2 / 2** | 45 / 44 | 3 / 2 | 84 / 83 | 167 | 9 |
| `sylvester_ff` | Da | 50 / 50 | 2 / 2 | 55 / 53 | 2 / 2 | 105 / 103 | 208 | 8 |

*\*În `direct3.json`, `divide=3` (cu o inversă) a fost contabilizat simetric în ambele sensuri (7+7=14 inverse); în implementarea efectivă returul la `m=28` împarte doar la `a0` (deja inversat), folosind 3 inverse la retur (13 dus–întors).*

Defalcarea disjunctă a lui **`monic_direct`** (`36` la $m=18$, `40` la $m=28$):
- `r_hat` ($\hat a_{1..7}$ și $\hat r_{3..7}$): **15** prod., **1** inv. ($a_0^{-1}$)
- `f3_hat`: **2** prod., **1** inv. ($b_0^{-1}$)
- `d1_hat` (middle $5\times 2$): **5** prod.
- `f2_hat`: **3** prod., **1** inv. ($\hat d_{1,0}^{-1}$)
- `d0`: **2** prod. ($m=18$) / **3** prod. ($m=28$, middle $3\times 2$)
- `u` ($u_0 = \hat q_1$ gratis): **2** prod.
- `eta_hat` (middle $4\times 3$): **4** prod.
- `transfer` ($T \leftrightarrow Y$): **3** prod. ($m=18$) / **6** prod. ($m=28$, +1 inv. doar la tur)

Defalcarea disjunctă a lui **`pure_pade`** (`40` la $m=18$, `44` tur / `42` retur la $m=28$):
- `r_hat`: **15** prod., **1** inv. ($a_0^{-1}$)
- `g_hat` ($b\hat r \bmod z^6$, interpolare 9 puncte): **9** prod.
- `tu` (minori Hankel $2\times 2$, Karatsuba): **3** prod.
- `tw_hat` (minori Hankel $3\times 3$, middle $4\times 3$): **4** prod.
- `teta_hat` (middle $4\times 3$): **4** prod.
- `transfer` ($T \leftrightarrow Y$): **5** prod. + **1** inv. ($m=18$, ambele sensuri) / **9** tur sau **7** retur prod. + **1** inv. ($m=28$)

### 2.2. Proiecție în bugetul global `project4` la `q = 889` (fără economii suprapuse)

Referința `unroll = 2` are `88.022 T` dus–întors, din care `2*(467+563) = 2.060 T` revin celor două intervenții de lungime 3, lăsând baza fixă `85.962 T` și un buget disponibil `room4(889, 300) = 4.898,054259 T` (`2.449,027 T/sens`) pentru ambele transferuri combinate în ambele sensuri. Tarifele calibrate din `astra_gauge` sunt `42 T` per produs necontrolat, `102 T` per inversă necontrolată (`reciprocal()`), `114 T` per inversă controlată (`reciprocal(on=c)`).

| Scenariu (PROJECTED, `q = 889`) | `T_both` (numai prod., 42 T) | `B` (`project4`) | Gap peste 300 B | `T_both` (+ inv. 102 T) | `B` (+ inv. 102 T) | `T_both` (+ inv. 114 T) | `B` (+ inv. 114 T) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buget țintă 300 B (`room4`) | `< 4.898,05` | `< 300,000` | 0 | `< 4.898,05` | `< 300,000` | `< 4.898,05` | `< 300,000` |
| `baseline_direct3` (180 prod., 13 inv.) | 7.560 | 302,506 | +2.661,95 T | 8.886 | 303,755 | 9.042 | 303,901 |
| **`monic_direct` (152 prod., 13 inv.)** | **6.384** | **301,399** | **+1.485,95 T** | **7.710** | **302,647** | **7.866** | **302,794** |
| **`pure_pade` (166 prod., 8 inv.)** | 6.972 | 301,953 | +2.073,95 T | 7.788 | 302,721 | 7.884 | 302,811 |
| `monic_pade` (167 prod., 9 inv.) | 7.014 | 301,992 | +2.115,95 T | 7.932 | 302,856 | 8.040 | 302,958 |
| `sylvester_ff` (208 prod., 8 inv.) | 8.736 | 303,613 | +3.837,95 T | 9.552 | 304,382 | 9.648 | 304,472 |

### 2.3. Reoptimizarea consistentă a întregului arbore DP la `q = 889`

Reoptimizând programarea dinamică din `retree.py` (cu exact aceeași bază de ranguri `serial.json` și `immediate(i, b)` calibrat pe porți, interzicând copiii stângi de lungime 2 și înlocuind tariful ideal pentru nodurile de lungime 3 cu 2 cuvinte de ieșire `k-i=3, b-k=1` prin costul real al site-ului `m=18` și `m>18`, interzicând nodurile `k-i=3, b-k>1` neacoperite):
- În regimul `unroll = 3` (`retree.json`), arborele optim costă **93.030 T (`302,043 B`)** și conține o singură desfășurare de lungime 3 la `[18, 22]` (eliminând site-ul `m = 28` prin descompunerea `18 -> 29 -> 31 -> 33 -> 35`).
- Înlocuind în acel arbore desfășurarea `[18, 22]` (`3.855 T/sens`) cu `[18, 19, 21] + [19, 20, 21]` (`1.659 T/sens`) plus intervenția `m = 18`:
  - `monic_direct` la $m=18$ (numai produse: `1.512 T/sens`): **91.662 T (`300,755 B`)**, încă cu `+801,95 T` peste `300 B`.
  - `monic_direct` la $m=18$ (cu 3 inverse necontrolate: `1.818 T/sens`): **92.274 T (`301,331 B`)**, cu `+1.413,95 T` peste `300 B`.
  - `monic_pade` la $m=18$ (cu 2 inverse necontrolate: `1.842 T/sens`): **92.322 T (`301,376 B`)**; `pure_pade` (`1.884 T/sens`): **92.406 T (`301,455 B`)**; iar pentru `sylvester_ff` (+ inverse 102 T), DP renunță la ambele site-uri și revine la `unroll = 3` (**93.030 T, `302,043 B`**).
- **Concluzie consistentă pe întregul arbore:** Chiar relocând/eliminând complet site-ul `m = 28` prin reoptimizarea DP, o intervenție la frontiera dreaptă pentru `m = 18` ar trebui să coste sub **1.111 T/sens** (`< 26,5` produse/sens cu inverse gratuite) pentru a atinge `300 B` la `q = 889`, înaintea tuturor costurilor omise din restul arborelui.

---

## 3. Analiza obstrucției structurale (Scoped Negative)

De ce nu cedează cele 32 de produse din frontiera dreaptă `(a, b, T)`?

1. **Independență deplină a intrărilor (verificată pe datele reale):**
   Harta $(a_0..a_7, b_0..b_5, T_0, T_1) \mapsto (Y_0, Y_1)$ are parametri afini $(c_0, c_1, \gamma_0, \gamma_1)$ cu $Y = c T + \gamma \bmod z^2$. La $m = 28$, toate cele 14 cuvinte de frontieră $(a_0..a_7, b_0..b_5)$ sunt algebric independente (rang $\mathbb{F}_2$ complet `168/168` și sensibilitate nenulă la fiecare dintre cele 14 cuvinte în `check.py`); la $m = 18$, constrângerea $d_{0,0} = 1$ impune o singură ecuație de codimensiune 1, lăsând 13 cuvinte independente (rang $\mathbb{F}_2$ `156` pe cuvintele libere / `168` pe eșantionul neliniar).
2. **Bariere biliniare disjuncte ale subproblemelor:**
   - **Proiecția $\eta = [z^6, z^7](u/a)$:** Chiar dacă $a_0 = 1$ ar fi gratis, seria $\hat r_{4..7}$ și contracția `middle(r_hat[4..7], u)` consumă 12 produse (16 produse cu scalarea $a_0^{-1}$ pentru $r^*$, sau 19 produse pentru $\hat a_{1..7} + \hat r + \hat\eta$); proiecția pe $(a_4, a_5, a_6, a_7)$ are deja rang biliniar exact 5, iar $a_0^{-7}$ din numitorul lui $\eta_0$ forțează cel puțin o inversă dependentă de $a_0$.
   - **Reconstrucția $(u, d_0)$ (sau $(\tilde u, \tilde{\hat w})$):** Împărțind $\hat a_{1..5}$ cu calculul lui $\hat r$, cel mai ieftin drum direct (`monic_direct`) cere `2 + 5 + 3 + 2 + 2 = 14` produse la $m=18$ (`15` la $m=28$), iar eliminarea completă a lui `f3, d1, f2, d0` prin Padé/Hankel (`pure_pade`) cere `9 + 3 + 4 = 16` produse (economisind 5 inverse dus–întors, dar adăugând +14 produse dus–întors). Eliminarea inverselor prin minori Sylvester fără fracții (`sylvester_ff`) pierde net produse (+22–28 produse/sens) deoarece înmulțirea coeficienților lui $a$ și $b$ cu $b_0^2$ sau $\hat d_{1,0}^2$ costă mai multe produse decât salvează eliminarea inversei.
   - **Aplicația afină finală $T \leftrightarrow Y$:** Are complexitate biliniară exactă $\mu(\mathbb{F}[z]/(z^2)) = 3$ produse (atinsă exact la $m = 18$ în `monic_direct`), și 6 produse la $m = 28$ (unde $d_{0,0}$ este variabil).
3. **Obstrucția de lățime la `q = 889` (doar 36 biți curați = 3 cuvinte):**
   Starea la frontieră ocupă 852 biți de date + 1 bit de control = 853 qubiți, lăsând exact 36 qubiți auxiliari curați. Fiecare apel `reciprocal(on=c)` consumă intern ~24–36 biți, în timp ce evaluarea în linie dreaptă a oricăruia dintre algoritmii de la frontiera dreaptă necesită 5–8 cuvinte intermediare vii simultan (`a_hat`, `r_hat`, `d1_hat`/`g_hat`, `u`/`tu`, `d0`/`tw_hat`). Execuția în 36 biți curați ar impune fie *pebbling* reversibil (recalculări care multiplică T-count-ul), fie împrumut cu mascare XOR în registre ocupate (dublând costul ca în `borrow.py`).
4. **Concluzie de arhitectură:**
   Eliminarea celor 32 de produse **nu** poate veni din simplificări algebrice ale transferului izolat la frontiera dreaptă `(a, b, T) -> Y` — orice metodă în această interfață rămâne în jurul a `76–84` produse/sens (`~7,7–7,9 kT` cu inverse), mult peste pragul de `4.898 T` (`58` produse/sens). Reducerea reală sub `300 B` la `q = 889` cere o schimbare de interfață (relocarea parțială a calculului înainte de distrugerea lui $H$ și $d_0$, modificarea costului `immediate(i, b)` / nucleului de rânduri, sau o reprezentare diferită a stării).

---

## 4. Verificare pe loturile furnizate (`check.py`)

`check.py` rulează exclusiv prin `python -I -B ..\guard.py check.py` pe loturile read-only `site18.npy` și `site28.npy` (`103.078 × 40 uint16`, în ordinea exactă `102.400` ponderate + `14` istorice + `664` dirijate, în loturi de `4.096`) și verifică:
1. Numărătoarea exactă a cazurilor active (`102.293 / 14 / 185` la `m = 18`, total `102.492`; `64.708 / 10 / 145` la `m = 28`, total `64.863`) și amprentele SHA-256 identice cu `free_width_arch_03/receipts/direct3.json`.
2. Corectitudinea exactă în **ambele sensuri** ($T \to Y$, $Y \to T$, dus–întors și identitatea $Y = T$ pe toate cazurile inactive — inclusiv pe cele `425`/`324` rânduri inactive la `m = 18` și `475`/`348` la `m = 28` cu $a_0 = 0$ sau $b_0 = 0$) pentru toți cei 5 algoritmi (`baseline_direct3`, `monic_direct`, `pure_pade`, `monic_pade`, `sylvester_ff`), cu **0 erori** pe toate cele 103.078 de rânduri și amprente SHA-256 deterministe identice pe ieșiri:
   - `m = 18`: `Y_all = f6cb76f646f1583235bee4aace4bed167ff457be23282d6f33612d8b14c4b92f`, `T_rec_all = 34a202da5425cfba6844d93f7be52d61b503a74c90a57db21d1fa5aa0823b8d8`.
   - `m = 28`: `Y_all = 7a81c57b2c8e031fb07e69f6620b72bf9b3b2fe94556b4daefadfb8872c19dc8`, `T_rec_all = d380c955f2813b31952efcdbe9d5a12ee9265049a298364dc3a13bc44f28e43d`.
3. Non-anularea tuturor numitorilor pe ramura activă ($a_0, b_0, d_{1,0}, d_{0,0}, \tilde u_0, \tilde{\hat w}_0, D_{1,0}$), identitățile algebrice exacte (1)–(7) și identitatea Plücker pe toate cazurile active.
4. Auditul de independență/sensibilitate pe câte 256 cazuri active ponderate (`m = 18` și `m = 28`, rang $\mathbb{F}_2$ `168/168` pe frontieră și `48/48` pe parametrii afini $(c_0, c_1, \gamma_0, \gamma_1)$, sensibilitate nenulă la fiecare cuvânt de intrare) și reoptimizarea DP completă a arborelui la `q = 889`.
5. Salvarea deterministă a `receipt.json` (`VERIFIED` + `PROJECTED`, fără timpi sau RSS) și `handoff.json`, ambele cu `"build": false` și `"net_saving": null`.
