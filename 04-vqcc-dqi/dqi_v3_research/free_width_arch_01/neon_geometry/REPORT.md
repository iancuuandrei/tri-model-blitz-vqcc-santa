<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport `neon_geometry`: Geometria celor 70 de momente, aplicația pătrat, companionul auto-adjunct și baza duală pentru $S \to (D, K)$

## 1. Rezumat executiv (Verdict: rezultat negativ structural + 2 primitive de porți verificate exact)

Am investigat o cale radical distinctă $S \to (D, K)$ peste $\mathrm{GF}(4096)$ (codul $[4095, 4025, 71]$, caracteristică 2), fără a repeta turnurile anterioare sau harta triunghiulară din [chart.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/chart.py), încercând să obținem **o singură factorizare comună** pentru locatorul $D$ și valorile $K$.

**Verdict (`build = false`, `net_saving = null`):**
1. **Ce reușește cu O SINGURĂ factorizare a formei Hankel $H(S)$:** factorizarea comună produce *gratuit* (fără a doua eliminare) nu doar $D_{\text{phys}}$, $N_{\text{phys}}$ și companionul tridiagonal auto-adjunct $T = T^T$, ci și polinomul exact de **invers-rădăcină a valorilor** $q(x) \equiv K_{\text{phys}}(x)^{-1/2} \pmod{D_{\text{phys}}(x)}$ (și $K_{\text{phys}}^{-1} \equiv q^2 \equiv P_{s-1} P'_s \pmod{D_{\text{phys}}}$), valabil pe **toate** ponderile $0 \le t \le 35$ și toate salturile nenormale $d_k \ge 1$. Pivotul dual $2 \times 2$ în caracteristică 2 costă doar **286 T/dir** și **56 qubiți auxiliari** ($Q = 896$), verificat pe porți reale cu **48.666.528 coeficienți HMR** (0 erori).
2. **Obstrucția rațională (Teorema divizorului polar):** nicio funcție rațională de ieșirile primei eliminări (care inversează doar pivoti / minori ai lui $H(S)$) **nu poate calcula $K(x)$**, deoarece $\det H_t(S) = \operatorname{Res}(N_{\text{phys}}, D_{\text{phys}})$ este algebric **coprim** cu polul lui $K$, anume discriminantul $\Delta(D_{\text{phys}}) = \operatorname{Res}(D'_{\text{phys}}, D_{\text{phys}}) = \operatorname{Res}(A, B)^4$. Am construit **34 de contraexemple explicite** (câte unul pentru fiecare rang $t \in \{2, \dots, 35\}$) unde toți minorii principali $\det H_k(S) \ne 0$ (zero salturi, $T$ neted, $q$ finit), dar $\Delta(D) = 0$ și $K$ nu există.
3. **Obstrucția cantitativă a evadărilor din câmp finit și aplicația pătrat:** deși am descoperit o formulă complet **fără ramificări și fără inversiuni** $K \equiv \mathcal{T}_D^{11}(\mathrm{Sq}_D(N)) \equiv N (D')^{4094} \pmod{D}$ (verificată bit-cu-bit față de [direct.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/direct.py) pe toate 102.400 + 14 + 631 cazurile) și bijecția Frobenius de perioadă 12 $\mathcal{F}_D(U) = \sqrt{U_0} A + \sqrt{U_1} B$, în circuite cuantice reversibile acestea lovesc **peretele de lățime $Q = 1260 > 1150$** (verificat pe porți reale pentru un singur pas $\mathcal{F}_D$ la **2.856 T/dir**, 0 HMR, $+420$ qubiți) și o margine inferioară de **$\ge 323.652$ T** pentru $\mathcal{T}_D^{11}$ înainte de pebbling ($Q \ge 2520$).

Toate verificările sunt în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/check.py), cu rezumat determinist în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/receipt.json) și interfață în [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/handoff.json).

---

## 2. Factorizarea comună a lui $H(S)$: bază duală și companion auto-adjunct

Fie $S_j = \sum_{r=1}^t w_r x_r^j$ ($j = 0, \dots, 69$, $w_r = x_r e_r \ne 0$) și forma biliniară simetrică $\langle f, g \rangle_S = \sum_{r=1}^t w_r f(x_r) g(x_r)$ pe $R = \mathbb{F}[x]/(D_{\text{phys}}(x))$ ($\dim R = t$). În caracteristică 2, pentru **orice** bază $\{b_i\}$ cu matrice Gram $G_S$, termenii extradiagonali din $\sum_{i,j} (G_S^{-1})_{ij} b_i(x) b_j(x) \equiv K_{\text{phys}}(x)^{-1}$ se anulează în perechi:

$$q(x) := \sum_{i=0}^{t-1} \sqrt{(G_S^{-1})_{ii}}\, b_i(x) = \sum_{k=0}^{s-1} \sqrt{q'_k(x)}\, P_k(x), \qquad \deg q < t,$$

unde $P_k$ sunt continuantele euclidiene și $q_k$ câturile parțiale ale **aceleiași** eliminări care produce $D_{\text{phys}}$. Am verificat fără nicio eroare pe **102.400 cazuri ponderate + 14 martori istorici + 631 cazuri speciale dirijate** ($t = 0..35$, toate salturile $d = 1..t$):
- **Identitatea Riesz:** $H_t(S)\,\mathbf{q} = (\sqrt{S_0}, \sqrt{S_2}, \dots, \sqrt{S_{2t-2}})^T$ (membrul drept este pur Clifford din $S$).
- **Identitatea Wronskian / invers-valoare:** $q(x)^2 \equiv P_{s-1}(x) P'_s(x) \equiv K_{\text{phys}}(x)^{-1} \pmod{D_{\text{phys}}(x)}$ și $q(x)^2 K(x) \equiv 1 \pmod{D_{\text{phys}}(x)}$.
- **Companionul auto-adjunct $T$:** pe toate cele $101.669$ cazuri ponderate normale + $14/14$ istorice + $13$ dirijate normale, baza ortonormată $\hat{P}_k = \sqrt{q_{k,1}} P_k$ face matricea înmulțirii cu $x$ simetrică tridiagonală $T = T^T$ ($\alpha_k = q_{k,0}/q_{k,1}$, $\sigma_k = (q_{k-1,1} q_{k,1})^{-1/2}$), cu $\det(xI + T) = D_{\text{phys}}(x)$, $q(T)(\sqrt{S_0}\mathbf{e}_0) = \mathbf{1}$, și matricea Gram a urmei verificată intrare-cu-intrare $G_{\mathrm{Tr}} = q(T)^2$ pe toți cei $14$ martori istorici.

**Primitivă de porți `dual_pivot` (verificată exact pe `TestSim`):** pentru un bloc Hankel simetric $2 \times 2$ $M = \binom{a\ b}{b\ c}$ în caracteristică 2, $\sqrt{\operatorname{diag}(M^{-1})} = (\sqrt{c}/s, \sqrt{a}/s)$ cu $s = \sqrt{a}\sqrt{c} + b$, plus fallback $1 \times 1$ când $s = 0, a \ne 0$ și bypass când $a = b = 0$.
- Cost măsurat pe porți reale: **286 T înainte + 286 T retur = 572 T**, **56 qubiți auxiliari** ($Q_{\text{peak}} = 896$ în cadrul de 840 qubiți), **108 HMR înainte / 216 total**, **48.666.528 coeficienți HMR** verificați individual pe `key_H012` (102.414), `trace_h123` (102.414) și `directed_20480` (20.480), **0 erori de valoare, 0 erori de fază**.

---

## 3. Teorema obstrucției prin divizorul polar și contraexemplele explicite ($t = 2..35$)

Pentru orice funcție rațională $S(x) = N_{\text{phys}}(x)/D_{\text{phys}}(x)$ cu $\deg D_{\text{phys}} = t$:
$$\det H_t(S) = \operatorname{Res}(N_{\text{phys}}, D_{\text{phys}}), \qquad \det H_t(\mathrm{Tr}) = \Delta(D_{\text{phys}}) = \operatorname{Res}(D'_{\text{phys}}, D_{\text{phys}}).$$
Factorul $\Delta(D_{\text{phys}})$ se **simplifică complet** din $\det H_t(S) = (\prod w_r)\Delta(D_{\text{phys}})$. Pe stratul normal $\mathcal{N}_t = \{\det H_k(S) \ne 0\ \forall k \le t\}$, toate obiectele primei eliminări ($D, N, P_{s-1}, T, q, K^{-1}$) sunt funcții regulate, în timp ce $K(x)$ are pol pe hipersuprafața ireductibilă $\{\Delta(D) = 0\}$, care intersectează transversal $\mathcal{N}_t$ (poli dubli $a/(x+r) + b/(x+r)^2$, $b \ne 0$).

Am construit și verificat în [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/check.py) **34 de contraexemple explicite** ($t = 2, 3, \dots, 35$). Eșantioane din [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/receipt.json):

| Rang $t$ | Rădăcină dublă $r$ | $\det H_1(S)$ | $\det H_t(S) = \operatorname{Res}(N, D)$ | Toți minorii $\det H_k \ne 0$ | $\Delta(D) = \det H_t(\mathrm{Tr})$ | $\det M$ | $D'(r)$ | $N(r)$ | $q(r)$ |
|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|
| 2 | 739 | 4053 | 2890 | Da | 0 | 0 | 0 | 3519 | 0 |
| 18 | 935 | 1336 | 2250 | Da | 0 | 0 | 0 | 66 | 0 |
| 35 | 3477 | 672 | 3042 | Da | 0 | 0 | 0 | 1208 | 0 |

Consecință: **nicio eliminare rațională unică a lui $H(S)$ nu poate evita o a doua inversiune divizibilă cu $\operatorname{Res}(A, B)$**. În plus, inversarea ulterioară a lui $q \bmod D_{\text{phys}}$ are grad plin $t \le 35$ (dublu față de gradul 17 din $(A, B)$) și poli la rădăcinile de padding, iar inversarea lui $q(x_r)$ în scanarea Chien costă $4095 \times 132 = \mathbf{540.540\text{ T}}$ ambele sensuri.

---

## 4. Aplicația pătrat, decimația Frobenius $\mathcal{F}_D$ și formula fără ramificări $\mathcal{T}_D^{11}$

Scriind $D(x) = B_0(x^2) + x A_0(x^2)$ ($A = \sqrt{A_0}$ monic grad 17, $B = \sqrt{B_0}$ grad $\le 17$) și $K(x) = K_0(x^2) + x K_1(x^2)$, am demonstrat și verificat integral (0 erori pe 102.400 + 14 + 631 cazuri):
1. **Factorizarea exactă a lui $S_3^{-1}$ prin aplicația pătrat:** $S_3^{-1} = \Phi \circ \Psi_D$, cu $\Psi_D(K) = K_0 A_0 + K_1 B_0$ ($\det = \operatorname{Res}(A, B)^2$) și $\Phi(W) = W(x^2) \bmod D(x)$ ($\det = \operatorname{Res}(A, B)^2$). Aceasta explică geometric de ce metodele raționale ([chart.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/chair/chart.py), `euclid17.py`) rezolvă *două* sisteme de grad 17 pe $(A, B)$.
2. **Matricea pătrat directă pe momente $M_{j,i} = S_{2j+i} = (\Phi^T H_t(S))_{j,i}$:** are $\det M = \operatorname{Res}(A, B)^2 \operatorname{Res}(N, D)$ și satisface $M \mathbf{K} = \mathbf{S}^{(2)}$. Însă din cele 70 de momente $S_0..S_{69}$ sunt observabile direct doar **18 linii din 35** ($j = 0..17$, toate 18 verificate cu 0 erori); liniile $j = 18..34$ cer momentele lipsă $S_{70}..S_{102}$ (33 cuvinte), deci necesită deja cunoașterea lui $D$.
3. **Bijecția Frobenius de perioadă 12 $\mathcal{F}_D(U) = \sqrt{U_0} A + \sqrt{U_1} B$:** mapează reziduul $c_\xi \mapsto \sqrt{c_\xi}$ ($0 \mapsto 0$ la padding), cu $\mathcal{F}_D^{12}(N) = N$ și $\mathcal{F}_D^{11}(N) = \mathcal{F}_D^{-1}(N) = U$ (reziduu $w_r^2$, obținut printr-un **singur** Bézout de grad 17: $\tilde{U}_1 B \equiv N \pmod{A}$). Totuși, trecerea $U \to K$ cere cofactorul $P_{s-1}$ ($+420$ qubiți $\Rightarrow Q \ge 1260$) și eșuează modulo $D$ pe **99.582 / 102.400 ($97{,}25\%$)** cazuri ponderate și **14 / 14 ($100\%$)** istorice, unde $t < 35 \Rightarrow \gcd(D, N) = \text{pad}(t) \ne 1$.
4. **Formula fără ramificări și fără inversiuni (evadare $\mathrm{GF}(4096)$):** cu $\mathcal{T}_D(f) := (f \cdot D')^2 \bmod D$,
   $$K(x) \equiv \mathcal{T}_D^{11}\big(\mathrm{Sq}_D(N)\big) \equiv N(x) D'(x)^{4094} \pmod{D(x)}$$
   reproduce exact digest-urile `monic_D_K_sha256 = 6ab14120...` și `restored_K76_sha256 = 7087d4bc...` pe toate 102.414 + 631 cazuri, inclusiv toate cele 409 salturi de urmă și 731 salturi de locator.

**Primitivă de porți `F_D` (verificată exact pe `TestSim`):** evaluare-interpolare Vandermonde în 34 puncte pentru $\text{out} \oplus= \sqrt{U_0} A + \sqrt{U_1} B$:
- Cost exact: **68 produse $\times$ 42 = 2.856 T/dir** (5.712 T ambele sensuri), **0 HMR**, **0 qubiți auxiliari** peste ținta de 35 cuvinte, verificat pe toate 102.414 cazuri (0 erori).
- **Peretele de lățime măsurat direct:** $Q_{\text{peak}} = 840 + 420 = \mathbf{1260}$ qubiți — depășește cu **+110 qubiți** plafonul maxim $Q = 1150$ din `width.csv` chiar și pentru un singur pas out-of-place!

---

## 5. Tabel de costuri disjuncte, suprapunere de registre și falsificatori

Referințe de control ([budget.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/receipts/budget.json), [screen.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/receipts/screen.json)): `#76` are $Q = 889$, $S \to (D, K) = 281.301{,}88$ T (Front $192.375{,}12$ + S3 $88.926{,}76$), Chien $= 43.965{,}04$ T, scor **306,23 B**; bugetul $S \to (D, K)$ pentru $< 300$ B la $Q = 889$ este **274.682,82 T**.

| Cale / Primitivă analizată | Tip rezultat | T (ambele sensuri) | $Q_{\text{peak}}$ / Suprapunere registre | Obstacol decisiv / Interfață |
|---|---|---:|---:|---|
| Control `#76` (certificat) | Complet $S \to (D, K)$ | 281.301,88 T | 889 (840 persistent + 49) | Scor 306,23 B (+6,6k T peste prag la Q889) |
| Control `lifting + chart` (`screen.json`) | Tarif separat | 314.440 T | 889 | 337,43 B; două eliminări separate |
| **Primitivă porți `dual_pivot`** (verificat) | Izolat $2 \times 2$ $\sqrt{\operatorname{diag}(M^{-1})}$ | **572 T** (286/dir) | **896** (840 + 56 aux, 216 HMR) | Dă $q = K_{\text{phys}}^{-1/2}$, nu $K$; obstrucție $\operatorname{Res}(A,B)$ |
| **Primitivă porți `F_D`** (verificat) | Izolat 1 pas $\mathcal{F}_D$ (35 cuv.) | **5.712 T** (2856/dir) | **1260** (840 + 420 țintă, 0 HMR) | $+110$ qubiți peste $Q_{\max} = 1150$ la un singur pas |
| Cale A: $q = K_{\text{phys}}^{-1/2} \to$ inversiune în Chien | Falsificator | $\ge \mathbf{540.540\text{ T}}$ | $\ge 889$ | Depășește întregul buget DK de 274,7k T |
| Cale A': Lanczos cu $S$ nemodificat ($S \to D$) | Falsificator | $\ge \mathbf{197.064\text{ T}}$ | $\ge \mathbf{1668}$ (+828q) | $+828$ qubiți peste 840; încă lipsește S3 |
| Cale B: Matricea pătrat $M_{j,i} = S_{2j+i}$ | Falsificator | — | — | Doar 18/35 linii în $S_0..S_{69}$; lipsesc $S_{70..102}$ |
| Cale C: Fuziune 1-RHS $\mathcal{F}_D^{-1}(N) \cdot P_{s-1}$ | Falsificator | — | $\ge \mathbf{1260}$ (+420q $P_{s-1}$) | $Q > 1150$ și $\gcd(D,N) \ne 1$ pe $97{,}25\%$ cazuri |
| Cale D: Fără ramificări $K = \mathcal{T}_D^{11}(\mathrm{Sq}_D(N))$ | Falsificator | $\ge \mathbf{323.652\text{ T}}$ (1-pass lb) | $\ge \mathbf{2520}$ (pebbling) | $3{,}64\times$ S3 din `#76` fără pebbling; $Q^2$ crește $8\times$ |

## 6. Limitări explicite și reproducere

- **Limitări:** nu există niciun circuit cuantic complet $S \to (D, K)$ în acest director; testele de porți acoperă doar cele două primitive izolate (`F_D` și `dual_pivot`). Marginile inferioare pentru căile A', C, D sunt margini conservatoare pe modelul de tarif $42\text{ T}/\text{produs}$ și registru de $12\text{ qubiți}/\text{cuvânt}$ (nu presupun nicio comprimare nerealistă a stărilor de 35 cuvinte).
- **Reproducere deterministă:** `python -I -B ..\guard.py check.py` (generare [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_01/neon_geometry/receipt.json), RSS vârf `263.577.600 B < 400 MB`, 1 CPU) și `python -I -B ..\guard.py check.py --replay` (verificare identică a tuturor câmpurilor deterministe). Credite upstream: module read-only Apache-2.0 din `../chair` și `../../s3_chien_s2_council_01`.
