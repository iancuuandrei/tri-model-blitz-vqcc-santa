<!-- SPDX-License-Identifier: Apache-2.0 -->
# Factorizarea globală a transformării Bézout pe interfața duală

**Rezultat.** La tăietura internă din [porțile exterioare duale](../../free_width_arch_09/chair/dual_frame35.py) (852 Q date active, 37 Q disponibili până la plafonul de 889 Q), nucleul comun al celor două sisteme de rang cel mult 17 este inversarea pseudoinversei pe bloc a unei singure matrice Bézout simetrice $H = \operatorname{Bez}(B, A) = \operatorname{diag}(0_s, \operatorname{Bez}(\tilde{B}, \tilde{A}))$, fără reducere prealabilă $A \bmod B$.

Livrăm două rezultate complementare, ambele fără date ascunse, metadate în afara căii sau ridicări neprețuite:

1. **Transformare globală ne-euclidiană (Frobenius–Hankel–Toeplitz, verificată pe cuvinte).** Exploatând dependența Reed–Solomon $D_{\text{true}}(X) \mid (X^{4095} + 1)$ dintre $A$ și $B$, obținem rezolvarea completă fără pași euclidieni, pivoți sau salturi pe toate cele **103.078 de rânduri** ale benchmark-ului (14 istorice, 664 dirijate cu $s = 0\dots 17$ și salturi până la 15, 102.400 ponderate), cu retur exact prin identitatea globală Toeplitz–Bézout și amprente identice cu [dual35](../../free_width_arch_09/receipts/dual35.json).
2. **Circuit fizic verificat la nivel de porți ($\le 889$ Q) și obstacole riguroase.** Implementăm și verificăm exact în `ExactGateSim` **shear-ul global reversibil Toeplitz–Bézout** $(A, B, X, Y, T) \mapsto (A, B, X \oplus \operatorname{Bez}(B, A) Y, Y, T)$ pe toate cele 103.078 de rânduri pentru ambele părți drepte $U$ și $V$ plus 180 de cazuri sintetice: **877 Q vârf** (12 Q sub limită), **15.358 T pe sens / 30.716 T dus-întors**, **944 HMR pe sens**, **389.562.368 perechi semn–intrare** cu zero erori. Demonstrăm apoi cinci obstacole stricte, cu martori expliciți în [receipt.json](receipt.json), care arată de ce niciuna dintre factorizările globale ne-euclidiene (shear-uri bloc, Hankel pur, Frobenius pe loc sau cu pebbling, Half-GCD pe matrice de transfer, Cauchy/Loewner/ciclic) nu produce inversarea $H^+$ pe loc în cei 37 Q disponibili.

Nu revendicăm scor nou sau economie netă (`build=false`, `net_saving=null`).

## 1. Formularea globală Bézout și dependențele intrărilor

La interfața internă a `dual_frame35`, registrele conțin $A, B \in \mathbb{F}_{4096}[X]$ ($\deg A \le 17$, $\deg B = 17$, $B_{17} \neq 0$), $U, V$ de grad $< 17$ și scalarul $T = u_{17}/B_{17}$, provenind din $D = A^2 + X B^2 = X^h D_{\text{true}}$ și $P = (U + T B)^2 + X V^2 = X^h P_{\text{true}}$ cu $s = \lfloor h/2 \rfloor \in \{0,\dots,17\}$. Pentru $C = A \bmod B$, identitatea în caracteristica 2

$$\mathcal{B}(B, A)(X, T) = \frac{B(X) A(T) + A(X) B(T)}{X + T} = \mathcal{B}(B, C)(X, T) = X^s T^s \mathcal{B}(\tilde{B}, \tilde{A})(X, T)$$

arată că matricea $H = \operatorname{Bez}(B, A) \in \mathbb{F}_{4096}^{17 \times 17}$ este simetrică, nu necesită calculul prealabil al lui $C = A \bmod B$, are forma de bloc $\operatorname{diag}(0_s, \operatorname{Bez}(\tilde{B}, \tilde{A}))$ de rang $17 - s$, nucleu $\operatorname{span}\{e_0, \dots, e_{s-1}\}$ și imagine $\{0\}^s \times \mathbb{F}_{4096}^{17-s}$. Ieșirile duale din [DUAL.md](../../free_width_arch_09/chair/DUAL.md) verifică exact

$$H Y_U = U, \qquad H Y_V = V, \qquad Y_U[:s] = Y_V[:s] = 0, \qquad H^+ = \operatorname{diag}\!\big(0_s, \mathcal{H}(\tilde{E}/\tilde{B})\big),$$

unde $\tilde{E} = \tilde{C}^{-1} \bmod \tilde{B}$ și $\mathcal{H}(\tilde{E}/\tilde{B})$ este matricea Hankel a dezvoltării Laurent la $\infty$.

**Factorizarea globală Toeplitz–Bézout.** Cu $J$ matricea de inversare a ordinii ($J_{i,16-i}=1$), $T_{\text{lo}}(f)_{i,j} = f_{i-j}$ ($i \ge j$) și $T_{\text{hi}}(f)_{i,j} = f_{17+i-j}$ ($i \le j$), are loc identitatea exactă pentru orice pereche $(A, B)$ și orice $s = 0\dots 17$:

$$H J = T_{\text{lo}}(A) T_{\text{hi}}(B) + T_{\text{lo}}(B) T_{\text{hi}}(A) = T_{\text{lo}}(\tilde{A}) T_{\text{hi}}(B) + T_{\text{lo}}(B) T_{\text{hi}}(\tilde{A}),$$

unde ridicarea pe un singur qubit $\tilde{A} = A + [A_{17}=0]\, B$ garantează $\tilde{A}_{17} \neq 0$ și $B_{17} \neq 0$, deci ambele factorizări $T_{\text{hi}}(B)$ și $T_{\text{hi}}(\tilde{A})$ sunt mereu triunghiular-Toeplitz inversabile. În datele de benchmark, $A_{17}=0$ apare pe **195 de rânduri reale** (175 dirijate, 20 ponderate).

**Dependențele reale și granița de coeficienți.**
- La $h = 2s + 1$ impar ($s < 17$), $u_s = 0$ impune identitatea exactă de graniță $U_s = T B_s$, verificată pe **51.958 / 51.958** cazuri reale (51.635 ponderate, 317 dirijate, 6 istorice). La $h = 2s$ par, $(U, V, T)$ acoperă toate cele $35 - 2s = m$ grade de libertate ale lui $P_{\text{true}}$, fără o dependență algebrică suplimentară între $U$ și $V$.
- Dependența structurală reală dintre $(A, B)$ este descompunerea completă Reed–Solomon $D_{\text{true}}(X) \mid (X^{4095} + 1)$, verificată fără excepție pe **103.078 / 103.078** rânduri.
- În schimb, $\tilde{B}(X)$ **nu** este întotdeauna fără factori pătratici: **30 de rânduri ponderate** au $\gcd(\tilde{B}, \tilde{B}') \neq 1$ (martor: cazul ponderat `4938`, $s=4$, $\deg\gcd(\tilde{B}, \tilde{B}') = 2$), excluzând metodele care presupun algebra étale $\mathbb{F}_{4096}[X]/(\tilde{B})$.

## 2. Noua transformare globală Frobenius–Hankel–Toeplitz

Deoarece $D_{\text{true}}(X) \mid (X^{4095} + 1)$ și $h \le 35 < 2048$, polinomul $S(X) = X^{2048} \bmod D(X)$ (calculat în exact **6 ridicări la pătrat** mod $D$ pornind de la $X^{32}$, fără nicio ramură sau pivotare) satisface $S(X)^2 \equiv X \pmod{D_{\text{true}}(X)}$ și $X^h \mid S(X)$. Fie dezvoltarea Laurent la $\infty$:

$$\frac{S(X)}{D(X)} = \sum_{k=0}^{\infty} \sigma_k X^{-(k+1)}, \qquad \sigma(z) = \frac{\operatorname{rev}_{34}(S)(z)}{\operatorname{rev}_{35}(D)(z)} \bmod z^{33},$$

care este o singură rezolvare triunghiular-Toeplitz de ordin 33 cu diagonală $D_{35} = B_{17}^2 \neq 0$. Atunci, pentru orice $h \in \{0, \dots, 35\}$ și $s = \lfloor h/2 \rfloor$:

$$\operatorname{Bez}(B, A)^+ = P_s \cdot \mathcal{H}(\sigma) \cdot P_s, \qquad P_s = \operatorname{diag}(0_s, I_{17-s}),$$

unde $\mathcal{H}(\sigma)_{i,j} = \sigma_{i+j}$. La $s = 0$, $\operatorname{Bez}(B, A)^{-1} = \mathcal{H}(\sigma)$ exact. Returul complet $(Y_U, Y_V) \mapsto (U, V)$ se execută fără $s$ și fără pași Euclid prin formula globală Toeplitz–Bézout.

**Legătura cu operatorul Frobenius $\Phi_D(f) = f(X)^2 \bmod D(X)$.** Pe subspațiul admisibil $\mathcal{A}_D = \{f : \deg f < 35,\; X^h \mid f\}$, $\Phi_D$ este o bijecție exactă de ordin 12 ($\Phi_D^{12} = \operatorname{Id}$). În baza $(c_{\text{lo}}, c_{\text{hi}}) \to (r_{\text{par}}, r_{\text{impar}})$, operatorul se factorizează în bloc superior-triunghiular:

$$\Phi_D = \Pi_{\text{eo}} \begin{pmatrix} I_{18} & M_{\text{even}} \\ 0 & \operatorname{Bez}(B, A)^{(2)} (L_D^{(2)})^{-1} J \end{pmatrix} \operatorname{sq}.$$

Ambele identități (rezolvarea + returul complet pe toate cele 103.078 de rânduri, plus $\Phi_D^{12} = \operatorname{Id}$ și blocul $\operatorname{Bez}(B, A)^{(2)}$ pe eșantioane din toate cele trei loturi) trec cu **0 erori** în [check.py](check.py). Un martor sintetic nedescompus ($D = X^{35} + X^2 + 1$) confirmă că rezolvarea Frobenius depinde strict de descompunerea Reed–Solomon, în timp ce factorizarea Toeplitz–Bézout rămâne universală.

## 3. Verificarea fizică la nivel de porți (`ExactGateSim`, $\le 889$ Q)

Am compilat shear-ul global auto-invers $\mathcal{S}_{\text{Bez}}: (A, B, X, Y, T) \mapsto (A, B, X \oplus \operatorname{Bez}(B, A) Y, Y, T)$ pe cele 71 de cuvinte active (852 Q) și bugetul de 37 Q. Cele două produse trunchiate $T_{\text{lo}}(\tilde{A}) W$ și $T_{\text{lo}}(B) W$ folosesc interpolare Winograd/Vandermonde optimă în $2\cdot 17 - 1 = 33$ produse (`low_prod_gate`), iar cele patru factori $T_{\text{hi}}$ folosesc `triangle(17)` (`plan(17, 1) = 54`, plus 17 scalări diagonale).

| Componentă `bezout_shear_gate` (pe sens) | Produse câmp | Cost T |
|---|---:|---:|
| Ridicare $A_{17}=0$ (`zero` + 18×12 CCX) + anulare | — | 454 |
| Inversări $B_{17}^{-1}$ și $\tilde{A}_{17}^{-1}$ (`make` + `clear`) | — | 204 |
| $4 \times$ `triangle(17)` ($T_{\text{hi}}(B)^{\pm 1}$, $T_{\text{hi}}(\tilde{A})^{\pm 1}$) | $4 \times 71 = 284$ | 11.928 |
| $2 \times$ `low_prod_gate(17)` ($T_{\text{lo}}(\tilde{A})$, $T_{\text{lo}}(B)$) | $2 \times 33 = 66$ | 2.772 |
| **Total verificat (un sens / dus-întors)** | **350 / 700** | **15.358 / 30.716** |

| Test fizic `ExactGateSim` | Rânduri | Vârf Q | Dus T | Retur T | HMR/sens | Perechi semn–intrare | Erori |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sistemul $U$: $(U, Y_U) \to (0, Y_U)$ | 103.078 | 877 | 15.358 | 15.358 | 944 | 194.611.264 | 0 |
| Sistemul $V$: $(V, Y_V) \to (0, Y_V)$ | 103.078 | 877 | 15.358 | 15.358 | 944 | 194.611.264 | 0 |
| Lot sintetic ($A_{17}=0$, $B_0=0$, $s=0..17$, nedescompus) | 180 | 877 | 15.358 | 15.358 | 944 | 339.840 | 0 |

Fiecare rulare aplică sonda externă de fază pe cei 852 Q la mijloc, verifică individual toate semnele HMR și curățarea completă a auxiliarelor (`failed_values = failed_phases = unclean_scratch = 0`).

## 4. Obstacole riguroase în bugetul de 889 Q (37 Q liberi)

Rezultatele din [receipt.json](receipt.json) și demonstrațiile de mai jos închid sistematic familiile globale ne-euclidiene în constrângerea de 37 Q:

1. **Obstacolul de determinant peste $R = \mathbb{F}_{4096}[H, H^{-1}]$ pentru shear-uri bloc pe $(U, V)$.** Orice secvență de shear-uri bloc superioare/inferioare $\begin{pmatrix} I & p(H,H^{-1}) \\ 0 & I \end{pmatrix}, \begin{pmatrix} I & 0 \\ q(H,H^{-1}) & I \end{pmatrix}$ pe cele două registre active $(U, V)$ are $\det_R = 1$, în timp ce ținta $\operatorname{diag}(H^{-1}, H^{-1})$ are $\det_R = H^{-2} \neq 1$ (iar peste corp, $(\det H)^{-2} \neq 1$; martor ponderat `90078`, $s=0$, $\det H = 2869$, $(\det H)^{-2} = 1393 \neq 1$). Chiar cu oracole gratuite pentru $H$ și $H^{-1}$, dezcalcularea black-box $(U, 0) \to (U, H^{-1} U) \to (0, H^{-1} U)$ cere **$\ge 17$ cuvinte = 204 Q auxiliari** (depășind bugetul de 37 Q cu 167 Q).
2. **Obstacolul non-Hankel al interfeței duale ($1 \le s \le 15$).** Pentru orice intrare cu $1 \le s \le 15$ și $\deg \tilde{C} \ge 1$, fiecare poziție $(s, j)$ din prima linie activă ($s \le j \le 15$) împarte antidiagonala $s+j$ cu poziția interzisă $(s-1, j+1)$ din bordura nulă. O matrice Hankel care anulează primele $s$ ieșiri pe $\{0\}^s \times \mathbb{F}_{4096}^{17-s}$ ar forța $H_{\text{reg}}^{-1}$ să fie anti-triunghiulară ($\deg \tilde{E} = 0 \implies \deg \tilde{C} = 0$), contradicție. Obstacolul lovește **90.078 / 90.078 (100%)** din cazurile ponderate cu $s > 0$ și **90.561 / 103.078** total (martor ponderat `55267`, $s=1$, antidiagonala $k=2$, $\sigma_2 = 2568$, ieșiri brute $y_{U,0}=2788$, $y_{V,0}=3706 \neq 0$). Proiecția explicită $P_s$ (dependentă de $s$) este inevitabilă.
3. **Obstacolul de lățime și circularitate al transformării Frobenius.** Calculul reversibil out-of-place al lanțului de 6 pătrate $X^{32} \to \dots \to X^{2048} \bmod D$ (unde fiecare stare are 35 cuvinte = 420 Q, iar $D$ nu poate fi suprascris) necesită prin pebbling Bennett cel puțin **3 registre = 1.260 Q** doar pentru a atinge $S$ (și 4 registre = 1.680 Q pentru curățare fără reziduuri), iar parcurgerea ciclului $\Phi_D^{11}(P)$ cu păstrarea lui $P$ cere **$\ge 4$ registre = 1.680 Q** (de $34\times$–$45\times$ peste 37 Q). In-place, identitatea de bloc pentru $\Phi_D$ arată circularitate: implementarea pe loc a unui singur pas $\Phi_D$ conține deja blocul $\operatorname{Bez}(B, A)^{(2)}$ (al cărui invers direct rezolvă într-un singur apel, nu 11) și devine singulară pentru $s > 0$.
4. **Obstacolul de spațiu pentru Half-GCD pe matrice de transfer.** O reducere de $k$ grade eliberează $2k$ cuvinte din cele 35 ale locatorului, dar matricea unimodulară $M_k(X)$ are $4k$ coeficienți (7 cuvinte neconstante la $k=2$, $4k$ la $k \ge 3$). Cu 3 cuvinte disponibile în cei 37 Q (respectiv 1 cuvânt liber în timpul celor 24 Q ai inversării), $M_k$ depășește strict capacitatea pentru $k \ge 3$ (și chiar de la $k = 2$ cu inversare activă). Orice fuziune pe loc trebuie să lucreze direct pe banda de câturi de $2k$ cuvinte, nu prin $M_k$.
5. **Obstacolele structurilor ciclice, Cauchy/Loewner și Toeplitz global.** Polinomul $X^{17} + \varphi$ nu se descompune peste $\mathbb{F}_{4096}$ ($2^{12} \equiv -1 \pmod{17}$: un factor liniar și 8 pătratice ireductibile; diagonalizarea cere $\mathbb{F}_{2^{24}}$). În congruența simetrică Loewner $V_\alpha H V_\alpha^T$, ecuația de deplasare $D_\alpha \widehat{H} + \widehat{H} D_\alpha$ are diagonală identic nulă în car. 2, deci generatorii nu determină pivoții; atât Loewner cât și Cauchy disjunct $V_\alpha H V_\beta^T$ amestecă nucleul $X^s$, lovesc pivoți nuli chiar la $s=0$ (martori ponderati `102315` și `91597`), iar eliminarea GKO pas cu pas păstrează exact pragul de 544 produse pe sens (**45.696 T dus-întors**) al coborârii euclidiene. Reducerea globală Toeplitz $H J = T_{\text{lo}}(B)\operatorname{Toep}(\phi,\theta)T_{\text{hi}}(B)$ cere $B_0 \neq 0$, eșuând pe **90.675 / 103.078** rânduri reale și chiar la $s=0$ (martor sintetic descompus cu $D_1 = 0$).

## 5. Contabilitate proiectată și predare

**PROJECTED.** Din subtotalul verificat al `arch_09` (`idle35` 100.899 T + `dual_frame35` 18.048 T = 118.947 T), bugetul rămas pentru 285 B (cu scanarea Chien nemodificată) este `< 139.803,425 T` pentru pregătirea benzii, salturile lungi și nucleul dual. Shear-ul global Toeplitz–Bézout verificat aici costă 15.358 T/sens (30.716 T dus-întors, 877 Q), dar este un operator direct, nu inversul pe loc. Concluzia operațională pentru arhitectura la 889 Q este netă: în absența unor auxiliare de ordinul sutelor de qubiți, nicio metodă globală ne-euclidiană din clasele analizate nu înlocuiește descompunerea pe loc a lui $H$; calea viabilă sub 889 Q rămâne fuziunea multi-grad direct pe banda de câturi de $2k$ cuvinte (sau creșterea lățimii peste 889 Q).

**Reproducere.** Din directorul `neon_factor`, cu prefixul CPU convenit: `python -I -B ..\guard.py check.py` (vârf RSS măsurat de gardă: 158 MB). Fișiere livrate: [check.py](check.py), [receipt.json](receipt.json), [handoff.json](handoff.json), [REPORT.md](REPORT.md).
