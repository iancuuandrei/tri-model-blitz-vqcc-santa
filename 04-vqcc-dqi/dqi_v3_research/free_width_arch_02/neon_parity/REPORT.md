<!-- SPDX-License-Identifier: Apache-2.0 -->
# Secțiuni Cartier, reciprocă Graeffe și recurență Bostan-Mori închisă în paritate în caracteristică 2 (`neon_parity`)

*Cercetare originală Apache-2.0 pentru reperul fix RS $[4095, 4025, 71]$ peste $\mathbb{F}_{4096}$, în cadrul `free_width_arch_02/neon_parity`. Reutilizează exclusiv în regim de citire utilitarele consiliului din [../shared.py](../shared.py), [../../free_width_arch_01/chair](../../free_width_arch_01/chair), biblioteca de blocuri Toeplitz/Frobenius din [../../free_width_arch_01/neon_blocks/check.py](../../free_width_arch_01/neon_blocks/check.py) și simulatorul de porți din [../../s3_chien_s2_council_01/neon_walk/check.py](../../s3_chien_s2_council_01/neon_walk/check.py) (credite upstream păstrate: Syed Asad Ali / Matt Liston / Arena / consiliul Neon).*

## 1. Rezumat executiv și statut

- **CERTIFIED.** Referința certificată rămâne arhiva `#76`: **889 Q**, **325.266,92369466147 T**, scor **306,231705418 B**. Nu există niciun scor nou calificat și nicio economie netă (`net_saving: null`, `build: false`).
- **VERIFIED (algebră, cuvinte și porți exacte).** Am investigat exploatarea caracteristicii 2 prin operatori de secțiune Cartier $\mathcal{C}_0, \mathcal{C}_1$, reciprocă Graeffe și recurență Bostan-Mori direct pe ecuația copilului drept $(D v + z^2 Q u) E \equiv u \pmod{z^{2r}}$ fără a reconstrui seria completă $F_r = DE/(1 + z^2 Q E) \bmod z^{2r}$:
  1. **Teorema 1 & 1B (Eigen-numitor Cartier și obstrucția de închidere a gradului):** În caracteristică 2, operatorii Cartier $\mathcal{C}_0, \mathcal{C}_1$ (cu rădăcină pătrată pe coeficienți, **0 porți T** — Clifford pur) lasă invarianți simultan atât numitorul Möbius $B(z) = 1 + z^2 Q E$, cât și numitorul Padé $v(z)$, iar raportul Cartier $\mathcal{C}_1(D e_1)/\mathcal{C}_0(D e_1) \bmod z^r$ **anulează complet** numitorul $B(z)$ fără nicio diviziune Möbius. Totuși, demonstrăm că pentru **orice** $v$ liber de pătrate ($\gcd(v, v')=1$, $u \ne 0$) avem $\gcd(\mathcal{C}_0(uv), v) = \gcd(\mathcal{C}_1(uv), v) = 1$, deci gradul numitorului **nu se înjumătățește** în secțiunile Cartier, în timp ce precizia scade de la $z^{2r}$ la $z^r$. Sistemul liniar pe o singură secțiune sau pe raportul Cartier (matrice $r \times 2r$ de rang exact $r$) are nulitate exact $r$; unicitatea revine doar prin invariantul **pătratic** $P_0(z)^2 + z P_1(z)^2 = u(z) v(z)$. Verificat fără erori pe toate cele **102.400** probe ponderate + **14** istorice + **631** dirijate (potrivire exactă 1-la-1: `26 == 26` pe local și `1 == 1` pe dirijat pentru cazurile cu $v$ neliber de pătrate).
  2. **Teorema 2 (Nucleu nou fără diviziune, închis în paritate, $\mathcal{K}_{\text{BM}}(\Omega(t), W(z); r)$):** Am construit o recurență exactă la jumătate de dimensiune pe familia închisă în paritate $\Omega(z^2) u(z) + W(z) v(z) \equiv 0 \pmod{z^{2r}}$ cu $\Omega(t) \in \mathbb{F}_{4096}[t]/(t^r)$ pur par, $\Omega(0) = 1$, și intrare la rădăcină fără diviziuni și fără singularități:
     $$\Omega(t) = 1 + t^2 Q^{(2)}(t) E^{(2)}(t) \bmod t^r, \qquad W(z) = D(z)\big(E(z) + z^2 Q(z) E^{(2)}(z^2)\big) \bmod z^{2r}.$$
     La orice tăietură internă normală $r = d_1 + r_2$, reziduul $R_2$ verifică necondiționat $R_2(0) = 1$ (verificat pe **1.396.979** tranziții interne: `1.392.815` ponderate + `195` istorice + `3.969` dirijate, **0 violări**), iar ridicarea la pătrat Bostan-Mori $(\Omega_2 = R_2^{(2)}, W_2 = R_1 R_2)$ închide recursiv problema la dimensiunea $r_2$ fără nicio diviziune prin $1+z^2 QE$, $\Omega$ sau $R_2$ și fără reconstruirea seriei complete $F_r$ (**0 cuvinte** ale seriei complete $F_r$; la frunze $r=1$, $\Omega(z^2) \equiv 1 \pmod{z^2}$ dispare identic, apărând doar 2 cuvinte scalare). Verificat complet pe cuvinte (dus, fuziune $(N, A)$ cu amprentă SHA-256 identică cu `lifting.json`: `817bec172c630f38...`, și inversă fără istoric $E = u/(Dv+z^2Qu) \bmod z^{2r}$ + restaurarea celor 70 de momente $S$) pe toate cele **102.400 + 14 + 631** instanțe (toate cele 19 tăieturi $m = 0 \dots 18$), cu **0 erori**.
  3. **Prototipuri reversibile exacte la nivel de porți (`G1` și `G2` în `ExactGateSim`):** Am compilat și verificat bit-cu-bit în ambele sensuri, cu scratch curat, fază liniară externă arbitrară și **612.697.908** verificări individuale de semne HMR (0 erori):
     - **`G1` (încorporarea Cartier–Bostan-Mori la rădăcină $(D, Q, E) \leftrightarrow (D, Q, W, \Omega)$, cu ștergere HMR la 0 T a lui $\Omega$ la retur):** pentru $m=18$ (`102.722` instanțe: toate `102.376` locale + `282` dirijate + `64` sintetice de frontieră) costă **11.088 T** dus + **8.568 T** întors = **19.656 T** ambele sensuri, vârf **1.056 Q** (`840` live + `180` pentru $\Omega$ + `36` scratch); pentru $m=17$ (`137` instanțe) costă **11.802 T** + **9.072 T** = **20.874 T**, vârf **1.068 Q**.
     - **`G2` (tranziția internă de închidere Bostan-Mori la jumătate de dimensiune $(R_1, R_2) \leftrightarrow (\mathcal{C}(W_2), \Omega_2, R_{2,\text{hi}})$):** pentru $r_2 = 8$ (`99.389` instanțe reale + sintetice) costă **2.058 T** pe sens (**4.116 T** ambele sensuri, `49` înmulțiri/sens = `tri(16)`), vârf **876 Q** ($\le 889$); pentru $r_2 = 9$ (`114` instanțe) costă **2.478 T** pe sens (**4.956 T** ambele sensuri, `59` înmulțiri/sens = `tri(18)`), vârf **876 Q**.
- **PROJECTED (rezultat negativ delimitat pe această familie, `Q = 889..1150`).** Deși `G1` elimină complet inversiunea Möbius și reduce prețul pregătirii la rădăcină de la `60.324 T` (`twin + align`) la `19.656 T` (3,07× mai ieftin), stocarea simultană a $(D_1[1..18], Q_1, W, \Omega)$ are **rang afin binar exact `1.020 / 1.020`** (`+131` qubiți peste Q889), ridicând lățimea de vârf a `G1` la **1.056 Q**. La `Q = 1.056`, întregul buget de 300 B pentru `tail + right_child` este de numai **3.252,82 T**, deja depășit de `G1` singur cu **+16.403,18 T** înaintea oricărei porți a copilului drept. În plus, `G2` demonstrează la nivel exact de porți că închiderea Bostan-Mori prin înmulțire (`tri(2 r_2)`) are exact același preț T ca diviziunea standard $R_1 / R_2$, dar blochează suplimentar $r_2 - 1$ cuvinte pentru $\Omega_2$ și dublează produsele de mijloc la nivelurile inferioare. Pe toate cele **262** lățimi $Q \in [889, 1150]$, DP-ul reversibil al $\mathcal{K}_{\text{BM}}$ cu stocare a lui $\Omega$ atinge minimul **468,256 B** la $Q = 1.099$ (`build: false`). Rezultatul închide strict familia analizată (secțiuni Cartier singulare, $\mathcal{K}_{\text{BM}}$ cu $\Omega$ stocat și reciproca Graeffe) și **nu** reprezintă o excludere universală a altor arhitecturi.

---

## 2. Teoria Cartier în caracteristică 2, obstrucția de închidere a gradului și auditul Graeffe

Fie $F = \mathbb{F}_{4096}$ ($\operatorname{char} F = 2$). La tăietura normală $m \le 18$, $r = 35 - m$, $L = 2r$, intrarea vie este $(D, Q, E)$ cu $\deg D \le m$, $D(0) = 1$, $\deg Q < m$, $E \in F[z]/(z^{2r})$ (70 cuvinte = 840 qubiți). Căutăm perechea normalizată $(u, v)$ cu $\deg u < r$, $\deg v \le r$, $v(0) = 1$, de numitor minimal, satisfăcând:
$$(D v + z^2 Q u) E \equiv u \pmod{z^{2r}} \iff B(z) u(z) + D(z) E(z) v(z) \equiv 0 \pmod{z^{2r}}, \qquad B(z) := 1 + z^2 Q(z) E(z).$$

### 2.1. Operatorii Cartier $\mathcal{C}_0, \mathcal{C}_1$ și Teorema 1 (Eigen-numitor și anulare Möbius)

**Definiție.** Pentru orice serie $f(z) = \sum_{k \ge 0} f_k z^k \in F[[z]]$, definim operatorii Cartier exacti din caracteristică 2:
$$\mathcal{C}_0(f)(z) := \sum_{k \ge 0} f_{2k}^{1/2} z^k, \qquad \mathcal{C}_1(f)(z) := \sum_{k \ge 0} f_{2k+1}^{1/2} z^k, \qquad \text{astfel încât } f(z) = \mathcal{C}_0(f)(z)^2 + z\,\mathcal{C}_1(f)(z)^2.$$
Peste $\mathbb{F}_{4096}$, aplicațiile $x \mapsto x^2$ și $x \mapsto x^{1/2}$ sunt izomorfisme $\mathbb{F}_2$-liniare (rețele CNOT cu **0 porți T**). Pentru orice $f, g \in F[[z]]$ avem $\mathcal{C}_a(g^2 f) = g\,\mathcal{C}_a(f)$ ($a \in \{0, 1\}$).

**Teorema 1 (Eigen-numitor Cartier și anulare exactă a lui $B(z)$).** *Ipoteză:* Orice $(D, Q, E)$ peste $F$ ($\operatorname{char} F = 2$) cu $D(0) = 1$, $m \in \{0, \dots, 18\}$, $r = 35 - m$, și soluția $(u, v)$ a lui $F_r = DE/B \equiv u/v \pmod{z^{2r}}$. Punem $e_1(z) := E(z) + z^2 Q(z) E^{(2)}(z^2)$ și $W(z) := D(z) e_1(z) = D(z) E(z) B(z)$.
1. *Invarianța simultană a ambilor numitori:* Deoarece $F_r = W / B^2 \equiv (uv) / v^2 \pmod{z^{2r}}$, aplicarea lui $\mathcal{C}_a$ ($a \in \{0, 1\}$) și inducția pe orice cuvânt binar $\alpha \in \{0, 1\}^k$ dau, **fără nicio singularitate**:
   $$\mathcal{C}_a(F_r)(z) \equiv \frac{\mathcal{C}_a(W)(z)}{B(z)} \equiv \frac{\mathcal{C}_a(u v)(z)}{v(z)} \pmod{z^r}, \qquad \mathcal{C}_\alpha(F_r)(z) \equiv \frac{N_\alpha(z)}{B(z)} \equiv \frac{P_\alpha(z)}{v(z)} \pmod{z^{\lceil 2r/2^k \rceil}},$$
   unde $N_a = \mathcal{C}_a(W)$, $P_a = \mathcal{C}_a(uv)$, $N_{a\alpha} = \mathcal{C}_a(N_\alpha B)$ și $P_{a\alpha} = \mathcal{C}_a(P_\alpha v)$, cu $\deg P_\alpha < r$ la fiecare nivel $k$.
2. *Anularea completă a numitorului Möbius pe raportul Cartier:* Eliminând $B(z)$ și $v(z)$ între cele două secțiuni obținem congruența liberă de $B(z)$:
   $$\mathcal{C}_1(W)(z) P_0(z) + \mathcal{C}_0(W)(z) P_1(z) \equiv 0 \pmod{z^r}.$$
3. *Invariantul pătratic exact:* $P_0(z)^2 + z P_1(z)^2 = u(z) v(z)$ ca identitate polinomială exactă în $F[z]$.

*Scop de testare VERIFIED:* Identitățile 1 (nivel 1 pe toate instanțele, nivel 2 pe dirijat și primul lot ponderat), 2 și 3 au fost verificate cu **0 erori** pe toate cele `102.400` probe ponderate, `14` martori istorici și `631` cazuri dirijate (inclusiv toate cazurile cu $E=0$, $E_0=0$, $Q_0=0$, $D_m=0$ și toate cele 19 tăieturi).

### 2.2. Teorema 1B (Păstrarea exactă a polilor și obstrucția de închidere a gradului)

**Teorema 1B (Non-reducerea gradului în secțiuni Cartier).** *Ipoteză:* Fie $u, v \in F[z]$ cu $\operatorname{char} F = 2$, $u \ne 0$, $\gcd(u, v) = 1$, $v(0) = 1$, $P_0 = \mathcal{C}_0(uv)$, $P_1 = \mathcal{C}_1(uv)$, și factorizarea în ireductibili $v = \prod_i p_i^{e_i}$ (cu $p_i \ne z$ deoarece $v(0)=1$).
1. Pentru fiecare factor ireductibil $p_i \mid v$, $\min\big(v_{p_i}(P_0), v_{p_i}(P_1)\big) = \lfloor e_i / 2 \rfloor$.
   *Demonstrație:* Din $p_i^{2\lfloor e_i/2 \rfloor} \mid v \mid uv$ rezultă $p_i^{\lfloor e_i/2 \rfloor} \mid P_0, P_1$. Reciproc, dacă $p_i^s \mid P_0, P_1$, atunci $p_i^{2s} \mid P_0^2 + z P_1^2 = uv$; cum $\gcd(u, v) = 1$, rezultă $2s \le e_i$. $\square$
2. Pentru orice factor **simplu** ($e_i = 1$), $p_i \nmid P_0$ **și** $p_i \nmid P_1$.
   *Demonstrație:* Fie $\zeta \in \overline{F} \setminus \{0\}$ o rădăcină a lui $p_i$. Din $P_0(\zeta)^2 + \zeta P_1(\zeta)^2 = u(\zeta) v(\zeta) = 0$ și $\zeta \ne 0$ rezultă $P_0(\zeta) = 0 \iff P_1(\zeta) = 0$. Astfel $p_i \mid P_0 \iff p_i \mid P_1$, ceea ce ar implica $p_i^2 \mid uv$, contradicție cu $e_i = 1$ și $\gcd(u,v)=1$. $\square$
3. *Consecință (închidere negativă pe o singură secțiune):* Pentru **orice** $v$ liber de pătrate ($\gcd(v, v') = 1$, $u \ne 0$), fracțiile $\mathcal{C}_0(u/v) = P_0/v$ și $\mathcal{C}_1(u/v) = P_1/v$ sunt **ireductibile**, păstrând gradul complet $\deg v$ (nicio înjumătățire de grad!), deși modulul de trunchiere s-a înjumătățit de la $z^{2r}$ la $z^r$. Prin urmare:
   - problema Padé liniară pe o singură secțiune $v \mathcal{C}_a(F_r) \equiv P_a \pmod{z^r}$ ($\deg P_a < r, \deg v \le r$) nu impune nicio ecuație pe $v$ (nucleu de dimensiune $r$);
   - sistemul liniar liber de Möbius $\mathcal{C}_1(W) P_0 + \mathcal{C}_0(W) P_1 \equiv 0 \pmod{z^r}$ este o matrice $r \times 2r$ peste $\mathbb{F}_{4096}$ de rang cel mult $r$, având nulitate $\ge r$. Unicitatea revine numai prin constrângerea neliniară $v \mid (P_0^2 + z P_1^2)$, a cărei liniarizare reconstituie sistemul cuplat $2 \times 4$, $\mathcal{J}$-simetric, peste $F[[z]]/(z^r)$.

*Verificare VERIFIED:* Pe toate cele **102.400** probe ponderate s-au observat exact **26** cazuri cu $v$ neliber de pătrate ($\approx 102400/4096 = 25,0$) și exact **26** cazuri cu reducere de poli ($\gcd(P_0, v) \ne 1$ sau $\gcd(P_1, v) \ne 1$); pe `14` istorice `0 == 0`; pe `631` dirijate `1 == 1`. Pe toate cele **102.388** cazuri locale libere de pătrate (și **458** dirijate nenule libere de pătrate), $\gcd(P_0, v) = \gcd(P_1, v) = 1$ fără excepție. Rangul exact al matricei raportului Cartier pe martorii ponderați nenuli este **`17 / 34` (nulitate `17`)** la $m=18, r=17$ și **`18 / 36` (nulitate `18`)** la $m=17, r=18$.

### 2.3. Lema 1C (Obstrucție de rang afin binar) și Lema 1D (Auditul reciprocei Graeffe)

- **Lema 1C (Rang afin binar `1.020 / 1.020` pentru $(D, Q, W, \Omega)$).** *Ipoteză și test:* Pe primele `2.048` rânduri ponderate cu $m = 18$ (amprenta eșantionului `77eaef0e502545c0...`), matricea diferențelor peste $\mathbb{F}_2$ a celor `85` cuvinte $(D_1[1..18], Q_1[0..17], W[0..33], \Omega[2..16])$ are rang exact **`1.020` din `1.020`** (`+131` qubiți peste Q889, `+60` peste Q960). Nicio stare cuantică de $< 1.020$ qubiți nu poate expune simultan $(D_1, Q_1, W, \Omega)$ prin citiri afine fixe.
- **Lema 1D (Auditul reciprocei Graeffe $E \mapsto E^{-1} + z^2 Q$).** Înmulțind ecuația inițială cu $E(z)$ în caracteristică 2 obținem $E^{(2)}(z^2) D(z) v(z) + e_1(z) u(z) \equiv 0 \pmod{z^{2r}}$. Când $E_0 \ne 0$, împărțirea prin $E^{(2)}(z^2)$ dă $D(z) v(z) + (E(z)^{-1} + z^2 Q(z)) u(z) \equiv 0 \pmod{z^{2r}}$, eliminând toate produsele $Q \cdot E$. Totuși: (i) este **singulară exact când $E_0 = 0$**, ceea ce apare pe **57** cazuri locale (toate cele `38` tăieturi $m=17$ + `19` cazuri $m=18$) și **386** cazuri dirijate; (ii) pentru a ajunge la Padé standard necesită împărțirea prin $D$, care reconstituie seria completă de 34 cuvinte $F_r^{-1} = (E^{-1} + z^2 Q)/D$ (încălcând obiectivul de a nu materializa seria completă de tip $F$, cu un cost `div_D` de `11.844 T` ambele sensuri plus inversiunea $E^{-1}$ de cel puțin `6.348 T` chiar out-of-place și fără rutarea singularităților $E_0 = 0$). Verificat pe toate cele `102.343 + 14 + 245` instanțe cu $E_0 \ne 0$ (0 erori).

---

## 3. Recurența nouă Bostan-Mori fără diviziune, închisă în paritate: $\mathcal{K}_{\text{BM}}(\Omega(t), W(z); r)$

### 3.1. Definirea familiei închise și Teorema 2 (Închidere și absența singularităților)

Definim familia de probleme de aproximare **închise în paritate** peste $\mathbb{F}_{4096}$:
$$\mathcal{P}(\Omega, W; r): \qquad \Omega(z^2) u(z) + W(z) v(z) \equiv 0 \pmod{z^{2r}}, \qquad \Omega(0) = 1,\ \deg u < r,\ \deg v \le r,\ v(0) = 1,$$
cu $\Omega(t) \in F[t]/(t^r)$ **pur par** ($r - 1$ cuvinte neconstante; la rădăcină, $\omega_1 = 0$, deci doar $r - 2$ cuvinte!).

**Teorema 2 (Închiderea recursivă fără diviziune și invariantul unitar $R_2(0)=1$).**
1. *Încorporarea la rădăcină (0 singularități, toate cele 19 tăieturi $m = 0 \dots 18$):* Înmulțind $(1 + z^2 Q E) u + D E v \equiv 0 \pmod{z^{2r}}$ cu unitatea $B(z) = 1 + z^2 Q E$, în caracteristică 2 $B(z)^2 = \Omega(z^2)$ cu $\Omega(t) = 1 + t^2 Q^{(2)}(t) E^{(2)}(t) \bmod t^r$, $\Omega(0) = 1$, și $W(z) = D(z)(E(z) + z^2 Q(z) E^{(2)}(z^2)) \bmod z^{2r}$. La $m = 0$, $\Omega = 1, W = E$.
2. *Pasul la jumătate de dimensiune ($k = \lceil r/2 \rceil$, $r_2 = r - d_1$):* Fie $(u_1, v_1, p_1, q_1)$ ultimul convergent normal de grad $1 \le d_1 \le k$ al prefixului $\mathcal{P}(\Omega \bmod t^k, W \bmod z^{2k}; k)$, satisfăcând identitatea Bézout $u_1 q_1 + v_1 p_1 = z^{2d_1 - 2}$. Definim reziduurile fără diviziune de lungime $2 r_2$:
   $$R_1(z) := \frac{\Omega(z^2) u_1 + W v_1}{z^{2d_1}} \bmod z^{2r_2}, \qquad R_2(z) := \frac{\Omega(z^2) p_1 + W q_1}{z^{2d_1 - 2}} \bmod z^{2r_2}.$$
   Înmulțind prima relație cu $q_1$, a doua cu $v_1$ și adunând în caracteristică 2, termenii cu $W$ se anulează:
   $$v_1 R_2 + z^2 q_1 R_1 \equiv \Omega(z^2) \pmod{z^{2r_2}} \implies R_2(0) = \frac{\Omega(0)}{v_1(0)} = 1 \quad \textbf{necondiționat!}$$
   Ecuația copilului drept $R_2(z) u_2(z) + R_1(z) v_2(z) \equiv 0 \pmod{z^{2r_2}}$ se înmulțește cu unitatea $R_2(z)$ (pasul Bostan-Mori în caracteristică 2):
   $$\Omega_2(t) := R_2^{(2)}(t) \bmod t^{r_2} \quad (\text{0 porți T},\ \Omega_2(0)=1), \qquad W_2(z) := R_1(z) R_2(z) \bmod z^{2r_2},$$
   închizând problema exact în $\mathcal{P}(\Omega_2, W_2; r_2)$ **fără nicio diviziune**. Fuziunea completă este $(U, V) = (u_1 v_2 + z^2 p_1 u_2, v_1 v_2 + z^2 q_1 u_2)$ și $(P, Q_{\text{out}}) = (u_1 q_2 + z^2 p_1 p_2, v_1 q_2 + z^2 q_1 p_2)$ (păstrând $U Q_{\text{out}} + V P = z^{2(d_1+d_2)-2}$).
3. *Comportamentul la singularități și salturi ($d_1 = 0$):* Când $W \equiv 0 \pmod{z^{2r}}$, soluția este imediat $(0, 1)$. Când $d_1 = 0$ dar $W \not\equiv 0$, fie $\ell = v_z(W) \ge k$: dacă $\ell \ge r$, nu există convergent normal $\le r$ ($d = 0$); dacă $k \le \ell < r$, primul convergent normal are grad $d_0 = \ell + 1$, cu $u_0 = W_\ell z^\ell$, $q_0 = W_\ell^{-1} z^\ell$, $p_0 = 0$ și $v_0 = \Omega(z^2) / (\hat{W}/W_\ell) \bmod z^{d_0+1}$ (unde $W = z^\ell \hat{W}$), care dă $R_2 = \hat{W}/W_\ell$ cu $R_2(0) = 1$ și se ridică identic.
4. *Baza $r = 1$ și contabilizarea cantităților de tip $F$:* La $r = 1$, $\Omega(z^2) \equiv 1 \pmod{z^2}$ dispare complet. Nu se calculează și nu se stochează **0 cuvinte** din seria completă $F_r$; singurele cantități de tip $F$ sunt cele 2 cuvinte scalare $(W_0, W_1)$ la fiecare frunză $r = 1$.
5. *Inversa fără istoric:* Din ieșirea normalizată $(u, v)$ și $(D, Q)$ se reface exact $E = u / (D v + z^2 Q u) \bmod z^{2r}$ (deoarece $(Dv + z^2 Qu)(0) = 1$), iar din perechea fuzionată $(N, A)$ se refac exact toate cele 70 de momente $S = N / A \bmod z^{70}$ fără istoric de intrare.

### 3.2. Verificare completă pe cuvinte (VERIFIED, 0 erori)

| Cohortă | Rânduri | Tăieturi acoperite | $E_0=0$ / $E=0$ | $v$ neliber de pătrate / drop Cartier | Verificări $R_2(0)=1$ | Salturi $d_1=0$ | Cuvinte $F_r$ complet | Erori $(u,v)$ / $E$ / $S_{70}$ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Ponderat ($w_k^2$) | 102.400 | $m \in \{17, 18\}$ (`38` / `102.362`) | 57 / 0 | 26 / 26 | 1.392.815 | 302 (`r=2, \ell=1`) | **0** | **0 / 0 / 0** |
| Martori istorici | 14 | $m = 18$ (`14`) | 0 / 0 | 0 / 0 | 195 | 0 | **0** | **0 / 0 / 0** |
| Dirijat | 631 | Toate $m = 0 \dots 18$ (`154` la $m=0$) | 386 / 172 | 1 / 1 | 3.969 | 56 tipuri ($\ell \le 34$) | **0** | **0 / 0 / 0** |
| **Total** | **103.045** | **Toate cele 19 tăieturi** | **443 / 172** | **27 / 27** | **1.396.979** | — | **0** | **0 / 0 / 0** |

Amprenta combinată a perechii fuzionate $(N, A)$ pe cele `102.414` instanțe locale (`817bec172c630f385c0192d63c34753dfb8e1d8702eba9dfbc7135d1aff4dbd1`) coincide bit-cu-bit cu referința de aur din `free_width_arch_01/receipts/lifting.json`.

---

## 4. Prototipuri reversibile verificate la nivel de porți exacte (`G1` și `G2`)

Pentru a măsura fără estimări aproximative cele mai grele două primitive ale familiei `neon_parity`, le-am compilat integral în `ExactGateSim` (`X, CX, CCX, HMR, Z_IF, CZ_IF`), incluzând întregul mediu viu de **840 qubiți** (70 de cuvinte). Fiecare prototip a fost rulat în ambele sensuri, cu injecție de fază liniară externă arbitrară între sensuri, curățare verificată a tuturor qubiților auxiliari (`check_clean()`) și verificarea separată a fiecărui semn HMR pe fiecare instanță.

### 4.1. `G1` — Încorporarea Cartier–Bostan-Mori la rădăcină $(D, Q, E, 0^{r-2}) \leftrightarrow (D, Q, W, \Omega)$

- **Construcție (fără inversiune Möbius, fără singularități):**
  1. *Dus:* Construim $\Omega[2..r-1] = (Q E \bmod z^{r-2})^{(2)}$ în $r-2$ cuvinte noi printr-o partiție DP optimă a convoluției triunghiulare inferioare (`lower_conv_xor`, `frob_out=1`, `60` înmulțiri la $m=18$ / `65` la $m=17$, `3` cuvinte scratch Tellegen); transformăm $E \mapsto e_1 = E + z^2 Q E^{(2)}$ în loc (`stage1_shear`, `63` / `66` înmulțiri); înmulțim în loc cu $D$ (`tri_toeplitz_inplace`, `141` / `150` înmulțiri).
  2. *Întors:* Inversăm $W \mapsto e_1$ (`141` / `150` înmulțiri) și $e_1 \mapsto E$ (`63` / `66` înmulțiri), apoi **ștergem toate cele $r-2$ cuvinte ale lui $\Omega$ la exact 0 T** prin măsurare HMR și plată biliniară (`lower_conv_pay_hmr` contra $Q$ și $E$ restaurate).

### 4.2. `G2` — Tranziția internă de închidere Bostan-Mori $(R_1, R_2) \leftrightarrow (\mathcal{C}(W_2), \Omega_2, R_{2,\text{hi}})$

- **Construcție (la vârf `876 Q <= 889 Q`):** Primește reziduurile reale $(R_1, R_2)$ extrase din prima tăietură normală la rădăcină ($r_2 = 8, L_2 = 16, 31$ cuvinte active; respectiv $r_2 = 9, L_2 = 18, 35$ cuvinte active) încorporate în cadrul de `840 Q`, cu doar `3` cuvinte scratch (`36 Q`). Aplică $R_1 \leftarrow R_1 R_2 \bmod z^{L_2}$ în loc (`tri_toeplitz_inplace`, `49` / `59` înmulțiri = exact `tri(L_2)`), ridicare la pătrat Frobenius `0 T` pe $R_2[1..r_2-1] \mapsto \Omega_2$ și secțiuni Cartier `0 T` ($x \mapsto x^{1/2}$) pe $W_2$. La întors execută exact inversul (`tri_toeplitz_inplace(..., inverse=True)`).

### 4.3. Registru verificat al porților (VERIFIED, 0 erori de valoare / fază / scratch / HMR)

| Prototip | Domeniu acoperit (rânduri) | Excluderi explicite | $Q$ mediu viu / vârf | Dus (T / mul) | Întors (T / mul) | Total ambele sensuri (T) | HMR (ambele) | Benzi HMR verificate |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `G1` ($m=18$) | **102.722** (`102.376` loc + `282` dir + `64` synth) | $m \le 16$ (`314` dir, cuvinte) | 840 / **1.056** | 11.088 / 264 | 8.568 / 204 | **19.656** | 5.004 | 514.020.888 |
| `G1` ($m=17$) | **137** (`38` loc + `35` dir + `64` synth) | $m \le 16$ (`314` dir, cuvinte) | 840 / **1.068** | 11.802 / 281 | 9.072 / 216 | **20.874** | 5.412 | 741.444 |
| `G2` ($r_2=8$) | **99.389** (`99.325` reale $r=17, d_1=9$ + `64` synth) | Tăieturi $d_1 < 9$ (cuvinte) | 840 / **876** | 2.058 / 49 | 2.058 / 49 | **4.116** | 984 | 97.798.776 |
| `G2` ($r_2=9$) | **114** (`50` reale $r=18, d_1=9$ + `64` synth) | Tăieturi $d_1 < 9$ (cuvinte) | 840 / **876** | 2.478 / 59 | 2.478 / 59 | **4.956** | 1.200 | 136.800 |
| **Total verificat** | — | Fără control coerent al salturilor | — | — | — | — | — | **612.697.908** |

**Concluzie structurală directă din `G2`:** La nivelul exact al porților, tranziția Bostan-Mori fără diviziune (`W_2 = R_1 R_2`, `2.058 T/sens` pentru $r_2=8$, `2.478 T/sens` pentru $r_2=9$) are **exact același preț T** ca diviziunea triunghiulară standard $F_2 = R_1 / R_2$ (exact același circuit rulat cu `inverse=True`), dar spre deosebire de diviziune — care permite ștergerea întregului $R_2$ și produce un copil cu $\Omega_2 = 1$ — închiderea Bostan-Mori blochează permanent $r_2 - 1$ cuvinte pentru $\Omega_2$ și păstrează $R_{2,\text{hi}}$ de ne-calculat/șters.

---

## 5. Analiză de preț pe toate cele 262 lățimi (`Q = 889..1150`) — PROJECTED

Folosim modelul de scor al rundei $R_0 = 1,1912604648115832$, cu `132.891,804150 T` în afara frontului (S3 + scanare neschimbate) și `sh.entry_budget(Q, goal)` pentru comparație cu țintele **300 B** și **290 B** (cu ipotezele explicite ale modelului: copilul stâng M1 și restul rădăcinii `44.016 T` fixe, înlocuind simultan $E \leftrightarrow F_r$ și copilul drept).

| $Q$ | Cuv. libere | Plafon DN 300B (T) | Plafon `tail+R` 300B (T) | Plafon `tail+R` 290B (T) | Exces `G1` singur peste `tail+R` 300B (T) | `K_BM` cu $\Omega$ stocat `tail+R` (T) | Scor complet `K_BM` (B) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 889 | 4 | 185.756,05 | 79.520,05 | 68.898,46 | *nu încape ($Q < 1056$)* | *nefezabil* | *nefezabil* |
| 924 | 7 | 162.073,26 | 59.785,26 | 49.953,09 | *nu încape ($Q < 1056$)* | *nefezabil* | *nefezabil* |
| 960 | 10 | 140.365,68 | 42.781,68 | 33.673,09 | *nu încape ($Q < 1056$)* | *nefezabil* | *nefezabil* |
| 1020 | 15 | 109.163,27 | 17.459,27 | 9.390,76 | *nu încape ($Q < 1056$)* | *nefezabil* | *nefezabil* |
| **1056** | **18** | **92.940,82** | **3.252,82** | **-4.274,93** | **+16.403,18** | *nefezabil* | *nefezabil* |
| 1080 | 20 | 83.015,34 | -5.748,66 | -12.945,56 | +25.404,66 | 143.944 | 507,996 |
| **1099** | **21** | **75.605,74** | **-12.393,52** | **-19.338,14** | **+32.049,52** | **104.548** | **468,256** |
| 1104 | 22 | 73.730,11 | -14.109,89 | -20.997,29 | +33.765,89 | 102.532 | 469,356 |
| 1150 | 25 | 57.530,95 | -30.309,05 | -36.656,47 | +49.965,05 | 89.596 | 488,903 |

### De ce se închide această familie (rezultat negativ delimitat)

1. **Bariera de lățime la rădăcină:** Lema 1C (rang afin `1.020 / 1.020`) și `G1` (`peak = 1.056 Q`) arată că menținerea perechii $(W, \Omega)$ alături de $(D, Q)$ obligă $Q \ge 1.056$ (minim `1.063 Q` pentru a rula și copilul drept cu stocarea $\Omega_2$). Deja la $Q = 1.056$, **numai `G1` (`19.656 T`) depășește întregul buget `tail + right_child` de 300 B (`3.252,82 T`) cu `+16.403,18 T`**, înainte de o singură poartă a copilului drept.
2. **Bariera DP globală:** Pe toate cele 262 lățimi $Q \in [889, 1150]$, scorul minim al $\mathcal{K}_{\text{BM}}$ cu stocare cinstită a lui $\Omega$ este **468,256 B** (la $Q = 1.099$, exces `+116.941,52 T` peste plafonul 300 B). Chiar și în **limita inferioară ne-fizică** pe cuvinte la $Q = 889$ (care ignoră complet stocarea de 15 cuvinte a lui $\Omega$, stocarea $\Omega_2$, ne-calcularea și controlul salturilor — imposibilă sub $Q = 1.063$), $\mathcal{K}_{\text{BM}}$ cere `608` înmulțiri/sens + `G1` + `2.992 T` frunze = **`73.720 T`** (`294,539 B` ne-fizic, deja `+4.821,54 T` peste pragul de 290 B).
3. **Echivalența internă (`G2`):** La nodurile interne, închiderea Bostan-Mori nu economisește niciun T față de diviziunea triunghiulară $R_1 / R_2$, în timp ce amplifică atât lățimea ($\Omega_2$), cât și numărul de produse de mijloc.
4. **Ne-recomputabilitatea $\Omega$ pe panouri la Q889:** Odată ce $W = D e_1$ suprascrie $E$, $\Omega = 1 + t^2 Q^{(2)} E^{(2)}$ nu mai poate fi recalculat din $(D, Q, W)$ fără inversarea prealabilă a lui $D$ și $T_Q$.
5. **Delimitarea concluziei:** Acest rezultat negativ închide precis familia de algoritmi de paritate în caracteristică 2 (descindere Cartier pe o secțiune, recurență Bostan-Mori fără diviziune cu $\Omega$ stocat și conversie prin reciprocă Graeffe). Nu exclude alte familii care evită stocarea lui $\Omega$ sau schimbă reprezentarea întregului front.

---

## 6. Reproducere și fișiere livrate

Comanda deterministă de reproducere în PowerShell (cu mediul CPU din mandat; notă tehnică Windows PowerShell 5.1: atribuirea `$env:CUDA_VISIBLE_DEVICES=''` elimină variabila din blocul de mediu al PS 5.1, de aceea invocarea copilului `python` prin `ProcessStartInfo` setează explicit valoarea șir vid `""` cerută de `guard.py`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_02\neon_parity'; $env:TMP=$env:TEMP=$PWD.Path; $psi = New-Object System.Diagnostics.ProcessStartInfo; $psi.FileName = 'python'; $psi.Arguments = '-I -B ..\guard.py check.py'; $psi.WorkingDirectory = $PWD.Path; $psi.UseShellExecute = $false; $psi.Environment['CUDA_VISIBLE_DEVICES'] = ''; $p = [System.Diagnostics.Process]::Start($psi); $p.WaitForExit(); exit $p.ExitCode
```

- [check.py](check.py) — SHA-256: `49696e3be0fef23327016fd050d8f8165aefba90bd02adbc53bf82c332453118` (peak RSS măsurat de `guard.py`: `134.950.912` octeți $< 295$ MB, timp `76,896 s`).
- [receipt.json](receipt.json) — SHA-256: `f2453434fa280fc27658421f6d648b4457d5083c1ac8bdf7847fb86c688a1401`.
- [handoff.json](handoff.json) — SHA-256: `b443f4361980a3ef7c243338b570fd2221afca9d392e64e47cc77af7282c3ff9`.
- [REPORT.md](REPORT.md) — prezentul raport. Nu s-au efectuat build-uri KMB, apeluri la verificatorul competiției sau acțiuni externe.
