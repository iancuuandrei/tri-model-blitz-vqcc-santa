<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Complexitatea algebrică comună a actualizării de rând și reziduu (`neon_tensor`)

**Verdict final.** **Nu emitem build (`"build": false`, `"net_saving": null`). Păstrăm `#76` (306,231705418 B la 889 Q).**

Studiul stabilește o **separare cantitativă exactă** între complexitatea algebrică comună neconstrânsă (out-of-place) și complexitatea fizică în loc la 889 Q pentru transformarea comună `(D, Q, E) -> (A, B, V)` pe instanța structurată Reed–Solomon `[4095, 4025, 71]` peste `GF(4096)` (caracteristica 2, cel mult 35 de erori nenule distincte):

1. **Obstacol universal pentru tranziția pas-cu-pas ($h = 1$, toate cele 17 tranziții $m = 18 \dots 34$).** Prin **Teorema diferențialei secunde alternante în caracteristica 2** (valabilă pentru *orice* program liniar rațional peste `GF(4096)` cu adunări, înmulțiri, împărțiri, constante gratuite și ridicări la pătrat gratuite $u \mapsto u^2$) combinată cu teorema Winograd de substituție pe coloane, demonstrăm o margine inferioară comună verificată exact pe stări DQI valide: **cel puțin 1.102 operații nescalare pe sens** (`92.568 T` dus-întors $\implies$ plafon inferior **301,608 B** chiar fără cele 51 de scalări pack/unpack, respectiv `1.153` produse/sens = `96.852 T` $\implies$ **305,641 B** cu pack/unpack). Prin urmare, *nicio* partajare comună între rândul `A` și reziduul `V` aplicată pas-cu-pas ($h = 1$) nu poate coborî sub 300 B sau 290 B la 889 Q, chiar out-of-place și ignorând toate costurile omise.
2. **Partajare constructivă reală pe blocuri ($t \ge 2$) peste `GF(4096)` — depășește 300 B și 290 B în modelul out-of-place.** Exhibăm explicit produse de câmp reutilizate efectiv între ieșiri, verificate pe cuvinte pe toate cele `102.400 + 14 + 664` cazuri (0 erori dus/întors, amprente SHA-256 identice cu `sweep`):
   - **Partajare pătratică Winograd între `A` și `B`:** produsul $P_k = D(\alpha_k)\cdot(\alpha_k^2 Q(\alpha_k))$ este reutilizat simultan pentru $A(\alpha_k)$ și $B(\alpha_k)$ la $m + t - 1$ puncte nenule (22 produse reutilizate la ancora $m=18, t=5$; în sens invers, $P'_k = A(\alpha_k) B(\alpha_k)$ este reutilizat pentru $D$ și $Q$). Aceasta separă strict **complexitatea pătratică** ($3m + 7t - 4$) de **rangul tensorial biliniar pur** ($4m + 4t - 6$) al produsului $M_t(z)(D, Q)^T$ și elimină complet cele 51 de scalări pack/unpack în harta neescalată ($\det M_k = \alpha_k^{2t-2}$ constant independent de date).
   - **Absorbția transportului de cap $\lfloor A H / z^{2t} \rfloor$ prin produs de mijloc transpus:** întregul numărător $W = \lfloor (A E + u)/z^{2t} \rfloor \bmod z^L$ se calculează exact în $L + \min(m+t, 2r-1) - 1$ produse (46 față de $45 + 23 = 68$ separat la $m=18, t=5$, economisind 22 produse).
   - **Optimizare exhaustivă pe toate cele 65.536 de partiții:** în modelul out-of-place analog cu `frontier.py`, Winograd neescalat + `tri` coboară de la `1.217` produse/sens (`102.228 T`, `310,703 B`) la **930 produse/sens (`78.120 T`, `288,006 B`, economie netă de model `+287` produse/sens)** pe partiția `(22, 27, 31, 35)`, depășind și 300 B (`+12.740 T`) și 290 B (`+2.118 T`). Incluzând transportul de cap complet prin produsul de mijloc transpus, optimul este **988 produse/sens (`82.992 T`, `292,592 B`, economie `+229` produse/sens)** pe `(23, 27, 31, 35)`.
   - **Verificare pe porți a nucleului izolat 2×2 Winograd ($\alpha_1 = 1, \det = 1$):** 126 T dus, 126 T întors (3 `xorprod` față de 4 naiv $\implies$ **42 T economisiți pe punct pe sens**), 24 qubiți auxiliari (`864 Q` vârf local incluzând 840 date, **exclusiv pentru nucleul izolat pe un singur punct**), 0 T pentru ștergerea HMR, **4.947.744** verificări de semn HMR pe toate cele `103.078` cazuri, 0 erori de valoare, fază sau scratch.
3. **Obstacole cuantificate de execuție în loc și lățime (de ce `build: false`).** Reducerea algebrică out-of-place nu se transferă într-un circuit complet la 889 Q din două motive riguroase, demonstrate independent:
   - **Zidul de lățime / rang afin binar:** în orice bloc Vandermonde Winograd, starea simultană `(A, B, T, u, v)` are rang afin binar exact $840 + 24 t$ biți (`864, 888, 912, 936, 960` pentru $t = 1 \dots 5$, verificat pe 2.048 stări valide DQI). Adăugând cei 24 qubiți scratch ai nucleului, $q \ge 840 + 24 t_{\max} + 24$; penalizarea $q^2$ în `whole3` prăbușește optimul tuturor celor 65.536 de partiții la **321,280 B** (`q = 936, t_max = 3`), iar pe ancora `(23, 27, 30, 32, 34, 35)` la **353,429 B** (`q = 984`).
   - **Obstacolul forfecărilor în loc fără cascadare:** pentru înmulțirea triunghiulară Toeplitz în loc fără memorie auxiliară ($s = 0$), demonstrăm că orice secvență de forfecări biliniare ne-cascadante $I_n + \ell_r(a) u_r v_r^T$ trebuie să conserve flag-ul invariant unic al blocului Jordan $J_n$, forțând tăieturi pe coordonate $\max \mathrm{supp}(v_r) < \min \mathrm{supp}(u_r)$. La $n = 5$ demonstrăm exhaustiv (toate cele 20 de compoziții pentru $R = 7$, 8 supraviețuitoare ale inegalităților de interval, 0 realizabile) că $R_{\mathrm{nc}}(5, 4) = 8 = \mathrm{schedule}(5) > 7 = \mathrm{tri}(5, 4)$ și construim explicit cele 8 forfecări ne-cascadante. Chiar păstrând contrafactual `q = 889`, înlocuirea `tri(n, d)` cu `schedule(n)` împinge optimul Winograd peste toate cele 65.536 de partiții înapoi la **1.093 produse/sens (`91.812 T`, `300,896 B`)**, peste pragul de 300 B chiar înaintea costurilor omise.

---

## 1. Cadru algebric și reperul de cost

Lucrăm exclusiv pe instanța fixată RS `[4095, 4025, 71]` peste $\mathbb{F} = \mathrm{GF}(4096)$ (caracteristica 2), cu cel mult 35 de erori nenule distincte. La tăietura $m \in \{18, \dots, 34\}$ (cu $r = 35 - m$ și coada rămasă de lungime $2r = 70 - 2m$), starea vie ocupă exact 70 de cuvinte (`840` qubiți): $D_1, \dots, D_m$ (cu $D_0 = 1$), $Q_0, \dots, Q_{m-1}$ și $E_0, \dots, E_{2r-1}$. În harta scalată a rândului anterior ($g = 1 + \mathrm{ord}_z Q$, $\lambda = Q_{g-1}$), păstrăm $R = Q / (z^{g-1}\lambda)$ cu $R_0 = 1$ și scalarul $\lambda$.

Pentru un pas ordinar $h = 1$ ($\rho = E_0 \neq 0$, $\sigma = E_1 / \rho$, $b = D_1 + \sigma$, $L = 2r - 2 = 68 - 2m$):

$$A(z) = (1 + b z) D(z) + \rho z^2 Q(z), \qquad B(z) = \frac{D(z)}{\rho}, \qquad V(z) = \frac{A(z) E(z) + \rho}{z^2 D(z)} \bmod z^L.$$

Pentru un bloc ordinar care avansează cu $t \ge 1$ pași unitari de la $m$ la $m + t$ ($L = 70 - 2m - 2t$, $E = H + z^{2t} T$ cu $\deg H < 2t$), cele $t$ tranziții se compun într-o matrice polinomială $2 \times 2$:

$$\begin{pmatrix} A(z) \\ B(z) \end{pmatrix} = M_t(z) \begin{pmatrix} D(z) \\ Q(z) \end{pmatrix}, \qquad M_t(z) = \begin{pmatrix} v(z) & z^2 u(z) \\ q(z) & z^2 p(z) \end{pmatrix}, \qquad v(0) = 1, \quad \deg(v, u, q, p) \le (t, t-1, t-1, t-2),$$

cu identitatea Bézout exactă $v(z) p(z) + u(z) q(z) = z^{2t - 2}$ (deci $\det M_t(z) = z^{2t}$), ecuațiile de anulare de ordin jos $A H \equiv u \pmod{z^{2t}}$ și $B H \equiv p \pmod{z^{2t - 2}}$, și actualizarea reziduului:

$$V(z) = \frac{A(z) T(z) + \lfloor A(z) H(z) / z^{2t} \rfloor}{D(z)} \bmod z^L = \frac{A(z) E(z) + u(z)}{z^{2t} D(z)} \bmod z^L.$$

**Reperul financiar (`PROJECTED`, din `BRIEF.md` și `joint.py`).** `#76` rămâne `CERTIFIED` la `306,231705418 B`, `889 Q`, `325.266,923695 T`. La `q = 889`, costurile fixe exterioare părții înlocuite sunt `62.220 + 28.392 + 4.284 = 94.896 T` plus `132.891,804150 T` (`S3` și scanare), lăsând buget strict `< 90.860,054259 T` pentru 300 B (`1.081` produse/sens la `84 T` dus-întors) și `< 80.238,458979 T` pentru 290 B (`955` produse/sens), acordând gratuit $Q \to N$. Ecranul anterior pe traseul normal (`frontier.py`) taxează `867` produse de rând + `51` scalări (`17` pack + `34` unpack) + `299` produse triunghiulare = `1.217` produse/sens (`102.228 T`, `310,702673 B`), necesitând un câștig minim de `136` respectiv `262` produse/sens înaintea costurilor omise (controale, transport de cap, acces, normalizare, $Q \to N$).

---

## 2. Complexitatea algebrică comună: margini inferioare universale și non-aditivitatea rangurilor separate

### 2.1. Teorema diferențialei secunde alternante în caracteristica 2

> **Teorema 1 (Marginea inferioară pătratică universală în caracteristica 2).** Fie $\mathbb{F}$ un corp de caracteristica 2 și $\Phi = (f_1, \dots, f_s): \mathbb{F}^N \dashrightarrow \mathbb{F}^s$ un tuplu de funcții raționale regulat într-un punct $x^{(0)} \in \mathbb{F}^N$. Pentru fiecare $k = 1, \dots, s$, definim matricea alternantă a derivatelor parțiale secunde mixte (polarizarea părții pătratice Taylor în $x^{(0)}$):
>
> $$\big(H_k(x^{(0)})\big)_{i, j} := \frac{\partial^2 f_k}{\partial x_i \partial x_j}(x^{(0)}) \quad (i \neq j), \qquad \big(H_k(x^{(0)})\big)_{i, i} := 0,$$
>
> și subspațiul $\mathcal{H}(x^{(0)}) := \mathrm{span}_{\mathbb{F}}\{H_1(x^{(0)}), \dots, H_s(x^{(0)})\} \subseteq \Lambda^2(\mathbb{F}^N)$.
>
> Dacă *orice* program liniar rațional (straight-line program) peste $\mathbb{F}$ care permite adunări, înmulțiri cu constante din $\mathbb{F}$, **ridicări la pătrat gratuite** ($u \mapsto u^2$), înmulțiri nescalare ($\times$) și împărțiri nescalare ($\div$) calculează $\Phi$ și este definit în $x^{(0)}$ folosind $R$ operații nescalare ($\times, \div$), atunci:
> 1. Există $R$ matrice alternante $A_1, \dots, A_R \in \Lambda^2(\mathbb{F}^N)$, fiecare de **rang cel mult 2** (de forma $a_r b_r^T + b_r a_r^T$), astfel încât $\mathcal{H}(x^{(0)}) \subseteq \mathrm{span}_{\mathbb{F}}\{A_1, \dots, A_R\}$.
> 2. Pentru orice subspațiu $\mathcal{H}_0 \subsetneq \mathcal{H}(x^{(0)})$ și orice element $H^* \in \mathcal{H}(x^{(0)}) \setminus \mathcal{H}_0$, dacă fiecare matrice $M \in H^* + \mathcal{H}_0$ are rang cel puțin $2 r^*$, atunci
>
> $$R \ge \dim_{\mathbb{F}} \mathcal{H}_0 + r^*.$$

**Demonstrație.** Translatăm $x = x^{(0)} + y$ și dezvoltăm fiecare poartă $g(x^{(0)} + y) = g^{[0]} + g^{[1]}(y) + g^{[2]}(y) + O(y^3)$ ca serie formală în $y$. Asociem fiecărei forme pătratice $q(y)$ polarizarea ei alternantă $B_q(y, y') := q(y + y') + q(y) + q(y')$:
- Operațiile liniare ($u + v$, $c u$) păstrează acoperirea liniară a matricelor $B_{g^{[2]}}$.
- În caracteristica 2, ridicarea la pătrat $(u^{[0]} + u^{[1]} + u^{[2]} + \dots)^2 = (u^{[0]})^2 + (u^{[1]})^2 + O(y^3)$ are partea de grad 2 egală cu $(u^{[1]})^2$, a cărei polarizare alternantă este identic nulă: $B_{(u^{[1]})^2} \equiv 0$.
- O înmulțire nescalară $g = u \cdot v$ are $g^{[2]} = u^{[0]} v^{[2]} + v^{[0]} u^{[2]} + u^{[1]} v^{[1]}$, deci adaugă la acoperirea liniară cel mult o singură matrice alternantă de rang $\le 2$: $B_{u^{[1]} v^{[1]}} = u^{[1]} (v^{[1]})^T + v^{[1]} (u^{[1]})^T$.
- O împărțire nescalară $g = u / v$ ($v^{[0]} \neq 0$, scriind $\tilde{v} = v / v^{[0]} = 1 + \tilde{v}^{[1]} + \tilde{v}^{[2]} + \dots$) are
  $$g^{[2]} = \frac{1}{v^{[0]}} u^{[2]} + \frac{u^{[0]}}{v^{[0]}} \tilde{v}^{[2]} + \frac{u^{[0]}}{v^{[0]}} (\tilde{v}^{[1]})^2 + \frac{1}{v^{[0]}} u^{[1]} \tilde{v}^{[1]}.$$
  Deoarece $B_{(\tilde{v}^{[1]})^2} \equiv 0$ în caracteristica 2, împărțirea adaugă de asemenea cel mult **o** matrice alternantă de rang $\le 2$: $(v^{[0]})^{-2} (u^{[1]} (v^{[1]})^T + v^{[1]} (u^{[1]})^T)$.
Prin inducție rezultă (1). Pentru (2), exprimând $H^*$ și o bază a lui $\mathcal{H}_0$ în funcție de $A_1, \dots, A_R$, cele $d_0 = \dim \mathcal{H}_0$ linii ale lui $\mathcal{H}_0$ au rang $d_0$, deci posedă $d_0$ coloane liniar independente. Adăugând la $H^*$ combinația unică din $\mathcal{H}_0$ care anulează acele $d_0$ coloane, obținem o matrice $M \in H^* + \mathcal{H}_0$ scrisă ca sumă de cel mult $R - d_0$ matrice de rang $\le 2$, deci $2 r^* \le \mathrm{rank}(M) \le 2(R - d_0)$, adică $R \ge d_0 + r^*$. $\square$

### 2.2. Dependența după substituție și structura exactă a lui $(A, V)$ pentru $h = 1$

Substituind $A(z) = (1 + b z) D(z) + \gamma z^2 R(z)$ (în harta scalată, cu $\gamma = \rho \lambda$, $b = D_1 + E_1/\rho$, $E = \rho + E_1 z + z^2 \tilde{E}$) în $z^2 D V = A E + \rho \bmod z^{2r}$, termenii $z^0$ și $z^1$ se anulează exact și obținem identitatea redusă exactă:

$$V(z) = b E_1 + (1 + b z)\tilde{E}(z) + \frac{\rho C(z) + \gamma R(z) E(z)}{D(z)} \bmod z^L, \qquad C(z) := \frac{(1 + D_1 z) D(z) + 1}{z^2}.$$

Observăm două proprietăți algebrice esențiale ale substituției:
1. **Anularea părții pătratice a lui $C(z)/D(z)$ în jurul lui $D = 1$ în caracteristica 2:** scriind $D(z) = 1 + \delta(z)$, avem $C(z)/D(z) = (1 + D_1 z + 1/D(z))/z^2$, iar termenul de grad 2 al lui $1/(1 + \delta)$ este $\delta(z)^2$, care este **pur liniar (o ridicare la pătrat)** în caracteristica 2! De aceea o simplă expandare în jurul originii ($D = 1$) ar pierde complet contribuția împărțirii la $D$; este obligatoriu să evaluăm diferențiala secundă alternantă într-o stare DQI validă generică $x^{(0)}$ (în `check.py`, proba ponderată `#99600`, unde toate cele 17 tranziții sunt ordinare $h=1$ și $Q_0 \neq 0$).
2. **Independența algebrică completă a lui $G(z) = A(z)/D(z) \bmod z^L$ după substituție:** grupând cele 70 de variabile în $X = (D_1 \dots D_m, R_1 \dots R_{m-1}, \lambda, \rho, E_1)$ ($2m + 2$ variabile) și $Y = \tilde{E} = (E_2 \dots E_{2r-1})$ ($L = 68 - 2m$ variabile), avem $V(z) = V^{(0)}(X) + G(z) \tilde{E}(z) \bmod z^L$, unde $G(z) = 1 + b z + \gamma z^2 R(z)/D(z) \bmod z^L$. Deoarece $R/D$ are $2m - 1$ coeficienți Taylor independenți, plus $b$ și $\gamma$, toți cei $L - 1 = 67 - 2m$ coeficienți $G_1, \dots, G_{L-1}$ rămân algebric independenți pentru fiecare $m \ge 17$ (verificat exact în `check.py` prin rangul jacobianului $\mathrm{rank}(\partial G_{1..L-1}/\partial X) = L - 1$ pe toate gradele $m = 18 \dots 33$). În plus, $H_{A_1}, \dots, H_{A_{m+1}}$ și $H_{V_0}$ au blocul $X \times Y$ identic nul, în timp ce proiecția $\pi_{XY}(H_{V_k})$ ($k = 1 \dots L-1$) formează sistemul Hankel al algebrei $\mathbb{F}[z]/(z^{L-1})$, deci fiecare matrice din cosetul $H_{V_{L-1}} + \mathrm{span}\{H_{A_1..A_{m+1}}, H_{V_0..V_{L-2}}\}$ are blocul $X \times Y$ de rang $L - 1$, adică rang alternant $\ge 2(L - 1)$.

### 2.3. Obstacolul universal pas-cu-pas ($h = 1$) pe toate cele 17 tranziții ($m = 18 \dots 34$)

Combinând **Teorema 1** cu **teorema Winograd de rang pe coloane prin substituție** aplicată lui $A_2, \dots, A_{m+1}$ după schimbarea inversabilă de variabile $E_1 = \rho(b + D_1)$ (toate cele $2m - 1$ coloane ale lui $(D_1 \dots D_m, R_1 \dots R_{m-1})$ sunt $\mathbb{F}$-liniar independente modulo $\mathbb{F}^m$, deci $L_{\mathrm{ns}}(\Phi_m^{(1)}) \ge 2m - 1$ pentru orice circuit rațional), obținem marginea inferioară universală verificată prin diferențiere automată exactă `Jet2` peste `GF(4096)` (cruce-verificată cu polarizarea finită directă):

| $m$ | $L$ | Ieșiri $A, V$ | $\dim \mathcal{H}_m^{(1)}$ | $\dim(\ker \pi_{XY})$ | $\mathrm{rank}(J_G)$ | Margine rând $2m-1$ | Margine $\mathcal{H}$ ($2L+m-1$) | **Margine comună univ.** | Tarif separat `frontier` ($h=1$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 32 | 51 | 51 | 20 | 31 | 35 | 81 | **81** | 132 |
| 19 | 30 | 50 | 50 | 21 | 29 | 37 | 78 | **78** | 132 |
| 20 | 28 | 49 | 49 | 22 | 27 | 39 | 75 | **75** | 132 |
| 21 | 26 | 48 | 48 | 23 | 25 | 41 | 72 | **72** | 132 |
| 22 | 24 | 47 | 47 | 24 | 23 | 43 | 69 | **69** | 132 |
| 23 | 22 | 46 | 46 | 25 | 21 | 45 | 66 | **66** | 127 |
| 24 | 20 | 45 | 45 | 26 | 19 | 47 | 63 | **63** | 121 |
| 25 | 18 | 44 | 44 | 27 | 17 | 49 | 60 | **60** | 115 |
| 26 | 16 | 43 | 43 | 28 | 15 | 51 | 57 | **57** | 109 |
| 27 | 14 | 42 | 42 | 29 | 13 | 53 | 54 | **54** | 103 |
| 28 | 12 | 41 | 41 | 30 | 11 | 55 | 51 | **55** | 97 |
| 29 | 10 | 40 | 40 | 31 | 9 | 57 | 48 | **57** | 91 |
| 30 | 8 | 39 | 39 | 32 | 7 | 59 | 45 | **59** | 85 |
| 31 | 6 | 38 | 38 | 33 | 5 | 61 | 42 | **61** | 79 |
| 32 | 4 | 37 | 37 | 34 | 3 | 63 | 39 | **63** | 73 |
| 33 | 2 | 36 | 36 | 35 | 1 | 65 | 36 | **65** | 67 |
| 34 | 0 | 35 | 35 | 35 | 0 | 67 | 35 | **67** | 67 |
| **Total** | — | — | — | — | — | **867** | **971** | **1.102** | **1.794** |

**Consecință riguroasă (`VERIFIED` + `PROJECTED`).** Orice schemă care materializează succesiv stările $(A^{(m+1)}, V^{(m+1)})$ pas-cu-pas ($h = 1$) de la $m = 18$ la $35$ necesită **cel puțin 1.102 operații nescalare pe sens** peste `GF(4096)`. La `84 T` dus-întors (fără nicio penalizare de control, cap, acces sau în loc):
- fără cele 51 de scalări pack/unpack: `92.568 T` $\implies$ **301,607994 B** (`> 300 B`, deficit `-1.707,95 T` față de 300 B și `-12.329,54 T` față de 290 B);
- cu cele 51 de scalări pack/unpack (`1.153` produse/sens): `96.852 T` $\implies$ **305,641286 B**.

**Domeniu de valabilitate.** Această margine nu exclude **gruparea pe blocuri ($t \ge 2$)**! Aplicând aceeași Teoremă 1 pe blocuri $\Phi_{m, t}: (D, Q, E) \mapsto (A, B, V)$, obținem `dim_H = 70` și $\mathrm{rank}(J_G) = L - 1$ pentru toate blocurile testate, cu margini inferioare universale per bloc:
- `(18, 5), L=24`: **92**; `(23, 4), L=16`: **84**; `(27, 4), L=8`: **76**; `(31, 4), L=0`: **70** (sumă `322` pe partiția `(23, 27, 31, 35)`);
- `(27, 3), L=10`: **78**; `(30, 2), L=6`: **74**; `(32, 2), L=2`: **70**.
Aceasta explică precis de ce **gruparea pe blocuri ($t \ge 2$) care comprimă și actualizarea de rând $(A, B)$** — nu doar coada triunghiulară — este singura cale algebrică de a sparge zidul `1.102`.

### 2.4. De ce rangurile generice separate nu constituie o margine comună (contraexemplu de „product folding”) și analiza peste `GF(2)`

1. **Contraexemplu constructiv verificat (`d = 1, L = 3`):** pentru $V(z) = \frac{(1 + a_1 z)(e_0 + e_1 z + e_2 z^2)}{1 + d_1 z} \bmod z^3$, coeficienții $G_1 = a_1 + d_1$ și $G_2 = d_1(a_1 + d_1)$ sunt algebric independenți (deci multiplicarea $G \cdot E \bmod z^3$ cere singură $\ge 3$ produse, iar calculul lui $G_2$ singur cere $1$ produs). Totuși, cu $c_1 = a_1 + d_1$, cele **3 produse** $p_1 = c_1 e_0$, $p_2 = c_1 e_1$, $p_3 = d_1 p_1$ calculează exact $(V_0, V_1, V_2) = (e_0, e_1 + p_1, e_2 + p_2 + p_3)$, bătând atât suma separată `tri(3,1) + tri(3,1) = 4`, cât și suma naivă `3 + 1 = 4`, prin împăturirea produsului $d_1 c_1$ în $d_1 \cdot p_1$. În general, folosind $A_0 = D_0 = 1$ și $\Delta(z) = (A(z) + D(z))/z$, identitatea $(A T)/D = T + z (\Delta T_{<L-1})/D \bmod z^L$ (verificată în `check.py` pe toate blocurile) reduce `tri(L, m+t) + tri(L, m)` la `tri(L, m+t) + tri(L-1, m)` (economisind 1–2 produse pe bloc).
2. **Analiza peste `GF(2)`:** tensorul de multiplicare `GF(4096)` din `pivot.py` (`mulTerms[12]`) este verificat exact ca o descompunere biliniară peste `GF(2)` de rang **42** (schema turn $\mathrm{GF}(2^3) \subset \mathrm{GF}(2^{12})$, $6 \times 7 = 42$). Pentru formele $b D_1, \dots, b D_m$ și $\gamma R_1, \dots, \gamma R_{m-1}$, toate cele $12(2m - 1)$ coloane sunt $\mathbb{F}_2$-liniar independente modulo constante, impunând o margine inferioară Winograd peste `GF(2)` de `12 * 867 = 10.404` porți AND (fără a depinde de tensorul de rang 42). Mai mult, în descompunerea de rang 42, combinarea $b D_k + \gamma R_{k-1} = \sum_{r=1}^{42} c_r (\ell_r(b) m_r(D_k) + \ell_r(\gamma) m_r(R_{k-1}))$ partajează doar matricea liniară de reconstrucție $c_r$ (CNOT-uri, 0 T), nu și porți AND (fiecare termen $r$ rămâne de rang biliniar 2 peste `GF(2)`). În schimb, fiecare produs `GF(4096)` economisit prin partajarea Winograd de mai jos economisește direct **42 porți AND (`42 T` pe sens, `84 T` dus-întors)**.

---

## 3. Identități constructive cu produse reutilizate efectiv peste `GF(4096)`

### 3.1. Partajare pătratică Winograd între `A` și `B` pe blocuri ($t \ge 2$)

Fie un bloc ordinar $m \to m + t$ ($t \ge 2$) în harta **neescalată**, unde $\det M_t(\alpha_k) = \alpha_k^{2t - 2} \in \mathrm{GF}(4096)^\times$ este o **constantă fixată, independentă de date** (și elimină complet cele `17 + 34 = 51` scalări pack/unpack!).
1. **Prefixul local și matricea de tranziție $M_t = (v, u, q, p)$:** rulăm recurența pas-cu-pas exclusiv pe prefixul trunchiat de lungime $2t$ ($D[:2t], Q[:2t-2], H[:2t]$), fără a construi niciun coeficient din $F_r$. Folosind harta scalată *doar intern* pentru sub-pașii $k = 1 \dots t - 2$ (unde $R^{(k)} = A^{(k-1)}$ are deja termenul constant $1$, deci 0 scalări!), costul exact numărat este:
   - actualizările prefixului $A^{(1)} \dots A^{(t-1)}$: $2t^2 - 3t + 2$ produse (`37` la $t=5$, `22` la $t=4$);
   - acumularea $(v, u)$: $2(t-1)^2$ produse (`32` la $t=5$, `18` la $t=4$);
   - scalarea finală $q = v^{(t-1)}/\rho_{t-1}, p = u^{(t-1)}/\rho_{t-1}$: $2t - 2$ produse (`8` la $t=5$, `6` la $t=4$).
   Total prefix + matrice: $4t^2 - 5t + 2$ (`77` la $t=5$, `46` la $t=4$, `23` la $t=3$, `8` la $t=2$).
2. **Evaluare–interpolare Winograd cu produse partajate între `A` și `B`:** folosind $A(0) = 1$ și $B(0) = q_0$ gratuit, alegem $N_B = m + t - 1$ puncte nenule distincte $\alpha_1, \dots, \alpha_{m+t-1} \in \mathrm{GF}(4096)^\times$ (cu $\alpha_1 = 1$) plus un punct $\alpha_{m+t}$ doar pentru $A$. Precalculăm o singură dată polinoamele de grad mic $v(z) u(z)$ ($2t - 1$ produse, deoarece $v_0 = 1$) și $q(z) p(z)$ ($2t - 2$ produse), apoi evaluăm liniar (0 T) la toate punctele. La **fiecare** dintre cele $m + t - 1$ puncte comune $\alpha_k$, produsul de câmp

$$P_k := D(\alpha_k) \cdot \big(\alpha_k^2 Q(\alpha_k)\big)$$

este calculat **o singură dată** și reutilizat explicit în **ambele ieșiri**:

$$A(\alpha_k) = \big(v(\alpha_k) + \alpha_k^2 Q(\alpha_k)\big)\big(u(\alpha_k) + D(\alpha_k)\big) + (v u)(\alpha_k) + P_k,$$
$$B(\alpha_k) = \big(q(\alpha_k) + \alpha_k^2 Q(\alpha_k)\big)\big(p(\alpha_k) + D(\alpha_k)\big) + (q p)(\alpha_k) + P_k.$$

Costul exact al aplicării lui $M_t$ pe $(D, Q)$ este:
- **Sens direct $(D, Q) \to (A, B)$:** $(2t - 1) + (2t - 2) + 3(m + t - 1) + 2 = \mathbf{3m + 7t - 4}$ produse (față de rangul biliniar pur $4(m + t) - 6$, economisind $m - 3t - 2$ produse prin partajarea pătratică!). Totalul de rând neescalat pe bloc: $\mathbf{3m + 4t^2 + 2t - 2}$.
- **Sens invers $(A, B) \to (D, Q)$:** folosind $M_t(\alpha_k)^{-1} = \alpha_k^{-(2t-2)} \begin{pmatrix} p & u \\ q & v \end{pmatrix}$ și produsele precalculate $p u, q v$ ($4t - 3$ produse), produsul $P'_k = A(\alpha_k) B(\alpha_k)$ este reutilizat explicit pentru $D(\alpha_k)$ și $Q(\alpha_k)$ în doar $\mathbf{3m + 4t - 3}$ produse (`71` față de `85` la $m=18, t=5$).

### 3.2. Absorbția transportului de cap $\lfloor A H / z^{2t} \rfloor$ și anulările de ordin jos

1. **Produs de mijloc transpus pentru $W = \lfloor (A E + u)/z^{2t} \rfloor \bmod z^L$:** scriind $K = \min(m+t, 2r-1)$, $N = L + K - 1$, $a_{\mathrm{rev}} = (A_K, \dots, A_1)$ și vectorul deplasat $\tilde{e}_s = E_{2t - K + s}$ (0 în afara $[0, 2r-2]$), transpunerea Tellegen a multiplicării Vandermonde dă:

$$W = T + V_L^T \Big( (V_K a_{\mathrm{rev}}) \odot \big((V_N^{-1})^T \tilde{e}\big) \Big)$$

în **exact $L + \min(m+t, 2r-1) - 1$** înmulțiri de câmp peste `GF(4096)` (46 produse la ancora $m=18, t=5$ pentru întregul $A T + \lfloor A H / z^{10} \rfloor$, față de $45 + 23 = 68$ separat — o economie reală de **22 produse**; și 38 față de $29 + 23 = 52$ la $23 \to 27$ — economie **14 produse**). Această margine coincide exact cu rangul biliniar minim al operatorului Toeplitz $L \times K$.
2. **Anulări de ordin jos și inversare Newton cu ridicare la pătrat gratuită:** deoarece $A H \equiv u \pmod{z^{2t}}$ și $B H \equiv p \pmod{z^{2t-2}}$, am putea reduce punctele Winograd de la $m + t$ la $m - t + 2$ dacă am cunoaște $A_{\mathrm{low}} = u/H \bmod z^{2t}$ și $B_{\mathrm{low}} = p/H \bmod z^{2t-2}$. În caracteristica 2, iterația Newton $g \leftarrow H g^2 \bmod z^{2k}$ are ridicarea la pătrat $g^2$ gratuită și conține doar puteri pare ale lui $z$; în `check.py` am verificat calculul lui $H^{-1} \bmod z^{10}$ în exact **15 produse** (`newton_inv_H_mod_z10_muls = 15`), plus produsele $u H^{-1} \bmod z^{10}$ și $p H^{-1} \bmod z^8$ ($\approx 21$ produse), ceea ce însumează $\approx 36$ produse și anulează reducerea celor $2t$ puncte Winograd ($61 + 36 = 97 > 85$ la $m=18, t=5$). Astfel, Winograd complet fără $H^{-1}$ este strict superior.

### 3.3. Verificare constructivă pe cuvinte (ancora $18 \to 23 \to 27$ și parcurgerea completă $18 \to 35$)

Toate identitățile de mai sus au fost rulate dus-întors pe întregul set local (`102.400` ponderate + `14` istorice = `102.414`) și pe toate cele `664` cazuri dirijate, atât pe partiția ancoră `(23, 27, 30, 32, 34, 35)`, cât și pe partiția optimă Winograd `(22, 27, 31, 35)` (cu revenire exactă la `push`/`pop_step` pentru excepțiile neordinare — tăietură $m \neq \text{cut}$, salt $h > 1$, sau terminare timpurie):
- **Erori dus / întors:** `0` / `0` pe ambele partiții și pe ambele cohorte (`102.414` + `664`).
- **Amprente canonice verificate (identice cu `sweep.json`):**
  - `source_sha256`: `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`
  - `extras_sha256`: `13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b`
  - Local (`102.414`): `frame_sha = dcb2b5fad77ec69803894c5bcca27f83be273d53ed5655215f064db58b671ee7`, `final_DQ_sha = 4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174`
  - Dirijat (`664`): `frame_sha = c4c067eca8154ff60b2732725ba8c82a06f52b2275581db625991b6738129129`, `final_DQ_sha = eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852`
- **Acoperirea ramurii ordinare și excepții pe ancora `18->23`:** `102.193` din `102.414` probe locale (`102.179` ponderate + `14` istorice; `138` din `664` dirijate) execută exact 5 pași unitari consecutivi $h = 1$ pe `18->23`. Diferența de 64 de probe față de cele `102.257` activări ale lui `bridge.py` o reprezintă cazurile care au $E_0 \neq 0$ și ajung la tăietura 23, dar conțin un salt intern $h = 2$ în interiorul blocului `18->23`; acestea, împreună cu cele 38 de probe cu $m = 17$, 19 cu $E_0 = 0$ și 100 cu avans $< 5$, sunt tratate explicit pe ramura de excepții.

| Bloc verificat (plan ancoră / optim) | $m, t, L$ | Prefix + $M_t$ | Winograd dus (partajate $P_k$) | Winograd întors | Total rând neescalat | Vechi pas-cu-pas | Produs mijloc $W$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `18 -> 23` (ancoră) | 18, 5, 24 | 77 | 85 (22 $P_k$) | 71 | **162** | 195 | **46** |
| `23 -> 27` (ancoră) | 23, 4, 16 | 46 | 93 (26 $P_k$) | 82 | **139** | 192 | **38** |
| `27 -> 30` (ancoră) | 27, 3, 10 | 23 | 98 (29 $P_k$) | 90 | **121** | 165 | **24** |
| `30 -> 32` (ancoră) | 30, 2, 6 | 8 | 100 (31 $P_k$) | 95 | **108** | 120 | **14** |
| `32 -> 34` (ancoră) | 32, 2, 2 | 8 | 106 (33 $P_k$) | 101 | **114** | 128 | **6** |
| `18 -> 22` (optim) | 18, 4, 26 | 46 | 78 (21 $P_k$) | 67 | **124** | 152 | **47** |
| `22 -> 27` (optim) | 22, 5, 16 | 77 | 97 (26 $P_k$) | 83 | **174** | 235 | **40** |
| `27 -> 31` (optim) | 27, 4, 8 | 46 | 105 (30 $P_k$) | 94 | **151** | 224 | **22** |
| `31 -> 35` (optim) | 31, 4, 0 | 46 | 117 (34 $P_k$) | 106 | **163** | 256 | **0** |

### 3.4. Verificarea pe porți a nucleului izolat Winograd 2×2 ($\alpha_1 = 1, \det = 1$)

Pentru a dovedi că produsul partajat $P_1 = D(1) Q(1)$ funcționează și la nivel fizic reversibil cu ștergere HMR fără porți T, am implementat în `ExactGateSim` (`pivot.py`) nucleul 2×2 nesimetric cu determinant constant $\det M_1 = 1^{2t-2} = 1$ la punctul $\alpha_1 = 1$:
- **Circuitul (identic în structură dus și întors):** alocă 2 cuvinte auxiliare `(ox, oy)` (`24` qubiți); calculează o singură dată `xorprod(x, y, ox)` (`42 T`) și îl copiază prin CNOT în `oy`; calculează `(v + y)(u + x) + vu` în `ox` (`42 T`) și `(q + y)(p + x) + qp` în `oy` (`42 T`); efectuează `swap(x+y, ox+oy)` (`0 T`); apoi șterge vechiul `(x, y)` din `(ox, oy)` prin `hmr` + `payprod` cu $M_1^{-1} = \begin{pmatrix} p & u \\ q & v \end{pmatrix}$ (`0 T`!). În sens invers folosește `(p, u, q, v, pu, qv)` și șterge cu `M_1`.
- **Rezultate `VERIFIED` pe toate cele `103.078` cazuri (`102.400 + 14 + 664`):**
  - Cost exact: **`126 T` dus, `126 T` întors** (`3 × 42 T`, față de `168 T` pentru 4 înmulțiri naive $\implies$ **42 T economisiți pe punct pe sens**); `CX = 22.936`, `SWAP = 24`, `HMR = 24`, `CZ_IF = 1.024` pe sens.
  - Vârf local: **`864 Q`** (`840` qubiți date vii + `24` scratch). **Delimitare strictă:** acest număr presupune porturile scalare precalculate `(v(1), u(1), q(1), p(1), vu(1), qp(1), pu(1), qv(1))` deja disponibile și **nu** reprezintă un circuit complet de bloc pe 70 de cuvinte!
  - Verificări de semn HMR: **`4.947.744`** (`4.915.200` ponderat + `672` istoric + `31.872` dirijat); pe toate cele `102.179 + 14 + 138` cazuri active se obține exact `(A(1), B(1))`, iar pe cele `221 + 0 + 526` cazuri dezactivate circuitul necondiționat ($M_1 = I_2$) realizează identitatea exactă; **0 erori de valoare, 0 erori de fază externă, 0 qubiți murdari**.

---

## 4. Scalarea pe toate cele 17 tranziții (65.536 de partiții) și obstacolele în loc / lățime

### 4.1. Enumerarea exhaustivă a celor 65.536 de partiții fixe ($18 \to 35$)

| Model (`PROJECTED`, enumerare completă 65.536 partiții) | Partiție optimă | $t_{\max}$ | $q$ | Produse/sens | T dus-întors | Scor ipotetic (B) | Diferență vs 1.217 |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_frontier` (rând pas-cu-pas + 51 + `tri`) | `23,27,30,33,35` | 5 | 889 | 1.217 | 102.228 | 310,703 B | 0 |
| `naive_block_unscaled` (bloc 4-mult + `tri`, 0 pack) | `22,27,31,35` | 5 | 889 | 969 | 81.396 | 291,090 B | +248 |
| `winograd_scaled_tri` (bloc Winograd + 51 + `tri`) | `22,27,31,35` | 5 | 889 | 947 | 79.548 | 289,350 B | +270 |
| `winograd_unscaled_tri` (bloc Winograd + `tri`, 0 pack) | `22,27,31,35` | 5 | 889 | **930** | **78.120** | **288,006 B** | **+287** |
| `winograd_unscaled_with_head_carry` (+ produs mijloc $W$) | `23,27,31,35` | 5 | 889 | **988** | **82.992** | **292,592 B** | **+229** |
| `inplace_schedule_with_winograd` (Winograd + `schedule(n)`) | `23,28,32,35` | 5 | 889 | **1.093** | **91.812** | **300,896 B** | +124 |
| `width_coupled_winograd_unscaled` (cu $q = 840+24t_{\max}+24$) | `21,24,27,30,33,35` | 3 | **936** | 1.014 | 85.176 | **321,280 B** | +203 (anulat de $q^2$) |
| `inplace_schedule_with_baseline_rows` (pas-cu-pas + `schedule(n)`) | `24,29,32,34,35` | 6 | 889 | 1.366 | 114.744 | 322,486 B | −149 |

Pe partiția ancoră fixată `(23, 27, 30, 32, 34, 35)`: `baseline_frontier` = `1.217` (`310,703 B`), `naive_block_unscaled` = `1.117` (`302,794 B`), `winograd_unscaled_tri` = `1.045` (`297,100 B`), `winograd_scaled_tri` = `1.029` (`295,835 B`), `winograd_unscaled_with_head_carry` = `1.105` (`301,845 B`), `inplace_schedule_with_winograd` = `1.214` (`310,465 B`), iar cu lățimea fizică $q = 984$: **`353,429 B`**.

**Concluzie de scalare:** partajarea pătratică Winograd contribuie cu **+39 produse/sens** strict peste blocul neescalat naiv (`969 -> 930`), împingând modelul out-of-place sub 290 B (`288,006 B`), iar produsul de mijloc transpus păstrează modelul cu transport de cap complet sub 300 B (`292,592 B`). Totuși, **ambele** restricții fizice în loc distrug acest câștig:

### 4.2. Obstacolul A: Zidul de lățime / rang afin binar (`VERIFIED` pe 2.048 stări DQI)

Pentru a aplica transformata liniară Vandermonde și nucleul 2×2 Winograd pe blocul $m \to m + t$, registrele trebuie să păstreze simultan `(A, B, T, u, v)` înainte de a putea șterge `(u, v)` din `(A, B)` (cu toate că `(A, B)` determină *neliniar* pe `(u, v)` prin `oldhead`). Pe 2.048 de stări valide DQI extrase din `source()[96000:100096]` la $m = 18$, am verificat rangul afin binar exact peste `GF(2)`:

| $t$ | Cuvinte `(A, B, T, u, v)` | Rang afin `VERIFIED` (biți) | Lățime minimă cu 24 scratch | SHA-256 matrice martor (2.048 linii) |
|---:|---:|---:|---:|---|
| 1 | 72 | **864** | 888 Q | `2ddb0a0ded1e2cf6924e25e54088f24e834d731187936cebbc164c0e6470ccc3` |
| 2 | 74 | **888** | **912 Q** | `91792a2c801e762113e8b29c62be040763358dc07f0342ef22c9b9b3a2873522` |
| 3 | 76 | **912** | **936 Q** | `78b5cdd44f7334d43498fd4971685fe93ddffa277856c98e9666cd2c51ffa79d` |
| 4 | 78 | **936** | **960 Q** | `da25b619236f5b8bcca75cb7d5beb67ecf013bfc0f00ea12d9053355030f9b8b` |
| 5 | 80 | **960** | **984 Q** | `56864f5e3a282b40bd361321b4f1e258d92bcd4ff0342417fad092b0e80f3f5c` |

(În plus, la $t = 5$, `(A, B, T, D, H)` are rang afin **1.176 biți**, `sha256 = dc8d50473e51f0081bfc0dc0f2328b9aef54b7661359c94788337e6c66116807`, reproducând obstacolul din `blocks.py`.) Deoarece scorul `whole3` scalează ca $q^2 \cdot T$, creșterea la `936 Q` ($t_{\max} = 3$) taie bugetul de 300 B de la `90.860 T` la `64.787 T`, transformând o economie de 203 produse/sens într-un scor de **321,280 B**. Iar dacă se evită lărgirea prin harta neliniară de 70 de cuvinte (`exchange.py` / `bridge.py`), transformata liniară Vandermonde nu se mai aplică pe `(D, Q)`, iar doar primele 8 cuvinte ale lui `V` costă deja `11.850 T` pe sens (`bridge.py`).

### 4.3. Obstacolul B: Teorema forfecărilor biliniare în loc fără cascadare (`schedule(n)` vs `tri(n, d)`)

> **Teorema 2 (Obstacolul forfecărilor ne-cascadante în loc pentru matrice Toeplitz triunghiulare).** Fie $T_n(a) = I_n + \sum_{k=1}^{n-1} a_k J_n^k$ matricea Toeplitz inferior triunghiulară unitară de dimensiune $n \times n$ peste $\mathbb{F}$. Presupunem că $T_n(a)$ este implementată **în loc** pe $n$ registre (fără memorie auxiliară, $s = 0$, permițând CNOT-uri $\mathbb{F}$-liniare arbitrare) printr-o secvență de $R$ forfecări biliniare ne-cascadante $S_r(a) = I_n + \ell_r(a) u_r v_r^T$ (unde $\prod_{r=1}^R S_r(a) = I_n + \sum_{r=1}^R \ell_r(a) u_r v_r^T$ cu $v_r^T u_{r'} = 0$ pentru toți $1 \le r' \le r \le R$). Atunci:
> 1. Pentru fiecare prefix $k \in \{0, \dots, R\}$, subspațiul de scriere $U_k = \mathrm{span}\{u_1, \dots, u_k\}$ este invariant la $T_n(a) - I_n$ pentru orice $a$, deci invariant la blocul Jordan unic $J_n$. Întrucât $J_n$ are un **unic** subspațiu invariant de fiecare dimensiune $p$, anume $U^{(p)} = \mathrm{span}\{e_{n-p}, \dots, e_{n-1}\}$, fiecare forfecare $r$ trebuie să respecte o tăietură strictă pe coordonate: $\max \mathrm{supp}(v_r) < \min \mathrm{supp}(u_r)$.
> 2. Pentru orice subinterval $[p, q] \subseteq \{0, \dots, n-1\}$ de lungime $m = q - p + 1$, suma numerelor de forfecări $c_j$ cu tăietura $j \in \{p+1, \dots, q\}$ satisface $\sum_{j=p+1}^q c_j \ge \mathrm{tri}(m, m-1) = 2m - 3$.
> 3. **Separare strictă la $n = 5$:** $R_{\mathrm{nc}}(5, 4) = 8 = \mathrm{schedule}(5) > 7 = \mathrm{tri}(5, 4)$.

**Demonstrație pentru (3) (verificată exhaustiv în `check.py`).** Pentru $R = 7$ la $n = 5$ există exact 20 de compoziții pozitive $(c_1, c_2, c_3, c_4)$ cu $c_1 + c_2 + c_3 + c_4 = 7$. Inegalitățile de interval din (2) ($c_1+c_2 \ge 3$, $c_2+c_3 \ge 3$, $c_3+c_4 \ge 3$, $c_1+c_2+c_3 \ge 5$, $c_2+c_3+c_4 \ge 5$) elimină 12 compoziții și lasă exact 8 cazuri (4 perechi anti-transpuse):
- **$(1, 2, 3, 1)$ și $(1, 3, 2, 1)$:** $c_4 = 1$ trebuie să producă $(4, 3) = a_1$, deci unica forfecare din $c_4$ are $\ell = a_1$ (fără $a_4$); pentru a nu polua rândurile $1, 2, 3$ (care nu conțin $a_4$), nicio forfecare din $c_1, c_2, c_3$ nu poate livra un $a_4$ net pe rândul 4 fără anulare, ceea ce în $(1, 3, 2, 1)$ și $(1, 2, 3, 1)$ (prin simetrie la $c_1 = 1$, care are $\ell = a_1$) lasă imposibilă generarea lui $(4, 0) = a_4$ împreună cu $(4, 2) = a_2, (4, 3) = a_1$.
- **$(1, 2, 2, 2)$ și $(2, 2, 2, 1)$:** în $(1, 2, 2, 2)$, $c_1 = 1$ are $\ell = a_1$; pe rândul 2 ($[a_2, a_1]$), cele 2 forfecări din $c_2$ trebuie să acopere direcțiile independente $(1, 0)$ și $(0, 1)$, deci $\ell \in \mathrm{span}(a_1, a_2)$ (fără $a_3, a_4$); analog, pe rândul 3, $c_3 = 2$ are cel mult o forfecare cu $a_3$ (pe coloana 0) și zero $a_4$; pe rândul 4, o forfecare din $c_4$ trebuie să dea $(4, 3) = a_1$, lăsând o singură forfecare din $c_4$ să producă simultan $(4, 0) = a_4$ și $(4, 1) = a_3$ (rang 2 dintr-o forfecare de rang 1 — contradicție).
- **$(1, 3, 1, 2)$ și $(2, 1, 3, 1)$:** în $(1, 3, 1, 2)$, $c_1 = 1$ și $c_3 = 1$ au ambele $\ell = a_1$; în $c_2 = 3$, nucleul comun al celor 3 vectori $v_r \in \mathbb{F}^2$ are dimensiune 1, forțând absența lui $a_4$ (altfel apare pe rândul 3 unde $K_{\text{rând } 3} \neq 0$ trebuie să livreze $a_3$). Astfel, pe rândul 4, $c_4 = 2$ trebuie să producă simultan $(4, 3) = a_1$, $(4, 2) = a_2$ (singura altă tăietură pe col 2 este $c_3 = 1$ care are doar $a_1$) și $(4, 0) = a_4$ — rang 3 din 2 forfecări (contradicție).
- **$(2, 1, 2, 2)$ și $(2, 2, 1, 2)$:** în $(2, 1, 2, 2)$, $c_2 = 1$ are $\ell = a_1$, deci pe rândurile 1 și 2 cele 2 forfecări ale lui $c_1$ (toate pe col 0) au $\mathrm{span}\{\ell_{1,1}, \ell_{1,2}\} = \mathrm{span}\{a_1, a_2\}$ (fără $a_3, a_4$); reducerea la $c_3 = 2, c_4 = 2$ dă exact aceeași contradicție ca la $(1, 2, 2, 2)$.

Constructiv, în `check.py` am construit explicit cele **8 forfecări ne-cascadante** ale lui `schedule(5) = 8`, am verificat toate cele $\binom{8}{2} + 8 = 36$ condiții stricte $v_r^T u_{r'} = 0$ ($r' \le r$) și egalitatea $\prod_{r=1}^8 S_r(a) = T_5(a)$ pe 64 de vectori aleatori peste `GF(4096)`. Raportul `schedule(n) / tri(n, d)` crește de la `1,00` ($n=4$) și `1,143` ($n=5$) la `1,308` ($n=8$), `1,690` ($n=16$), `1,978–2,225` ($n=24$) și **`2,633–2,688`** ($n=32$: `129` vs `48–49`), motiv pentru care chiar la `889 Q` contrafactual optimul Winograd urcă la `1.093` produse/sens (`300,896 B`).

---

## 5. Dependențe de produse, omisiuni și concluzie pentru runda următoare

- **Dependențe cauzale de produse (DAG intra-bloc):** (1) prefixul $(D[:2t], Q[:2t-2], H)$ trebuie să finalizeze $(v, u, q, p)$ înainte de aplicarea lui $M_t$; (2) $A = Dv + z^2 Qu$ trebuie să fie disponibil pentru produsul de mijloc $W = \lfloor (A E + u)/z^{2t} \rfloor \bmod z^L$ în timp ce $D$ vechi încă există pentru $V = W / D$; (3) în interiorul lui $V = W / D \bmod z^L$, partea înaltă depinde cauzal de partea joasă (forțând recursivitatea în loc).
- **Costuri încă omise din modelele `PROJECTED`:** selecția coerentă de ramură și ramurile de excepție ($m \neq 18$, $E_0 = 0$, $h > 1$, oprire timpurie), scalarii de cap (17 inversiuni $\rho_k^{-1}$ + 33 înmulțiri scalare de cap pe 17 pași), de-calculul lui $(v, u, q, p)$ din $(A, B)$ la granița blocurilor, conversia finală $Q \to N$ și orice rutare de qubiți.
- **Reproducere:** rulați din `neon_tensor` comanda `python -I -B ..\guard.py check.py` cu prefixul de mediu din `BRIEF.md` (în Windows PowerShell 5.1 este necesară setarea Win32 `SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', '')` deoarece `$env:X=''` șterge variabila în PS 5.1). Scriptul scrie determinist `receipt.json` și `handoff.json` fără câmpuri de performanță în JSON (`peak_RSS_bytes = 114.417.664` la rularea de verificare).
- **Verdict final (`build: false`, `net_saving: null`).** Păstrăm `#76`. Am demonstrat riguros că: (i) actualizarea pas-cu-pas ($h=1$) este blocată algebric de zidul universal `1.102` produse/sens (`> 300 B`); (ii) blocarea cu partajare pătratică Winograd (`P_k`) și produs de mijloc transpus (`W`) rezolvă *complet* bugetul algebric out-of-place (`288,006 B` fără cap / `292,592 B` cu cap); (iii) obstacolul decisiv pentru un câștig net real sub 300 B la ~889 Q este **îmbinarea fizică în loc a celor două reduceri** fără a plăti nici `+24 t + 24` qubiți de lățime, nici penalizarea `O(L log L)` (`schedule(L)`) a forfecărilor ne-cascadante pe coada triunghiulară.
