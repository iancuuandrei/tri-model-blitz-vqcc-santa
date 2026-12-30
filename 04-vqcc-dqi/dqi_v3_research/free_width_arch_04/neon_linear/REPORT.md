<!-- SPDX-License-Identifier: Apache-2.0 -->
# Factorizare globală, interpolare partajată și obstacol scopat pentru cele două transferuri de lungime trei

[Contractul rundei](../BRIEF.md) · [Programul de verificare](check.py) · [Recipisă](receipt.json) · [Predare](handoff.json)

## 1. Rezumat executiv și verdict final

Atacăm eliminarea celor cel puțin 32 de înmulțiri de câmp din cele 90 pe sens ale candidatului `direct3` ($43$ la $m=18$ și $47$ la $m=28$) pentru cele două transferuri de lungime trei ($18 \to 21 \to 22$ și $28 \to 31 \to 32$) ale benchmark-ului fix DQI Reed–Solomon $[4095, 4025, 71]$ peste $\mathrm{GF}(4096)$, având la frontiera dreaptă doar bitul de activare, $a = d_3[:8]$, $b = d_2[:6]$ și $T = e_0[6:8]$.

**Câștig concret verificat (cel mai bun CSE / factorizare globală explicită, Metoda A).** Combinând cinci reduceri algebrice exacte — (i) seria inversă scalată $R(z) = a_0^2 / a(z) \equiv a(z)(1 + h_1 z^2 + h_2 z^4 + h_3 z^6) \pmod{z^8}$ care evită complet normalizarea lui $a_4, \dots, a_7$, (ii) eliminarea lui $\alpha_3 = r_0 a_3$ prin $H_3 = a_3^2 + (a_1 h_1)^2$, (iii) interpolarea transpusă de 5 puncte pentru $d_1 = \lfloor(a + f_3 b)/z^2\rfloor$ și de 3 puncte pentru $d_0$ la $m=28$, (iv) identitatea de congruență $u(z) \equiv a(z)/d_1(z) \pmod{z^2}$ împreună cu factorizarea $f_2(z) = f_{2,0}(1 + \phi_2 z)$ și partajarea datelor $r_0, \alpha_1, t_1, w_1, \bar{u}_0$, și (v) fuziunea ieșirii $\tilde{a}/d_0 \equiv 1 + (\alpha_1 + d_{0,1}) z \pmod{z^2}$ la $m=18$ (respectiv retur fără inversă suplimentară la $m=28$) — obținem:

- **$m = 18$**: **33 produse** și **3 inverse** pe sens (dus și întors), față de 43 produse și 3 inverse în `direct3` (**$-10$ produse**, $-23{,}3\%$).
- **$m = 28$**: **38 produse** pe sens, **4 inverse** la dus și **3 inverse** la întors, față de 47 produse și 4 inverse în `direct3` (**$-9$ produse**, $-19{,}1\%$).
- **Total combinat**: **71 produse pe sens** față de 90 (**19 produse eliminate pe sens**, 38 dus–întors, $-21{,}1\%$).

**Verdict final: NICIO VICTORIE UNICĂ (NO SINGLE WIN) la 889 Q sub pragul de 300 B.** Chiar acordând gratuit toate inversele de câmp, accesul, controalele și fazele, cele 71 de produse pe sens costă $71 \times 84 = 5.964$ T dus–întors față de marja rămasă `room4()` $= 4.898{,}054259$ T la 889 Q (deficit de $1.065{,}946$ T $\approx 13$ produse pe sens; proiecție optimistă $\approx 301{,}00$ B). Cu tariful măsurat de 102 T pe inversă de 12 biți necontrolată ($7$ dus + $6$ întors $= 13$ inverse $= 1.326$ T), costul ajunge la $7.290$ T dus–întors (deficit $2.391{,}946$ T, proiecție $\approx 302{,}25$ B), înainte de porțile de control, acces și fază. Toate cele patru arhitecturi globale studiate (Metoda A: 71 produse, Metoda B: 76 produse, Metoda C cu 2 inverse/sit via minori Hankel ai seriei $w=b/a$: 83/84 produse, Metoda D Sylvester cu 2 inverse/sit: 92/93 produse) rămân substanțial peste prag.

---

## 2. Identități globale și comparația celor cinci arhitecturi

Din recurența $a = f_3 b + z^2 d_1$ și $b = f_2 d_1 + z^2 d_0$, eliminarea matricială furnizează trei identități fundamentale peste $\mathrm{GF}(4096)$ (caracteristică 2):

1. **Identitatea de eliminare și congruența lui $u$**:
   $$a(z) = u(z)\, d_1(z) + z^2 f_3(z)\, d_0(z), \qquad u(z) = f_3(z) f_2(z) + z^2 \equiv \frac{a(z)}{d_1(z)} \pmod{z^2}.$$
   Astfel $\bar{u}(z) := r_0 u(z)$ are $\bar{u}_0 = 1/d_{1,0}$ (gratuit din inversa deja necesară pentru $f_2$) și $\bar{u}_1 = \bar{u}_0(\alpha_1 + \bar{u}_0 d_{1,1})$ independent de $b_0, b_1$.
2. **Syzygia Padé / Sylvester și invarianța de scară**:
   $$f_2(z)\, a(z) + u(z)\, b(z) = z^4 d_0(z).$$
   Pentru orice scalar nenul $\lambda$, transformarea $(f_3, d_1, f_2) \mapsto (\lambda f_3, \lambda d_1, \lambda^{-1} f_2)$ lasă neschimbate atât $d_0$, cât și $u$. Împărțind syzygia prin $a(z)$ rezultă $f_2(z) + u(z) w(z) = z^4 d_0(z)/a(z)$ cu $w(z) = b(z)/a(z)$, care determină proiectiv $(U_0, U_1, U_2)$ ca minori $2\times 2$ ai lui $w_0..w_3$ cu factor de scară pătrat perfect $c = (U_0/w_0)^2$.
3. **Inversiunea de serie în caracteristică 2 cu Frobenius gratuit**:
   Pentru $r(z) = 1/a(z)$, identitatea $r = a r^2$ și scalarea $R(z) := a_0^2 r(z)$ dau:
   $$R(z) \equiv a(z)\big(1 + h_1 z^2 + h_2 z^4 + h_3 z^6\big) \pmod{z^8},$$
   unde $h_1 = \alpha_1^2$, $h_2 = \alpha_2^2 + \alpha_1^4$, $H_3 := a_0^2 h_3 = a_3^2 + (a_1 h_1)^2$. Alegerea puterii $a_0^2$ este unicul punct optim dintre toate puterile $a_0^k r(z)$: termenul constant al factorului par este $1$ (deci $a_4, a_5, a_6, a_7$ intră fără nicio înmulțire cu $r_0$), iar factorul $a_0^2$ din $R$ se anulează exact cu $r_0$ din $\bar{u} = r_0 u$, livrând direct $\tilde{\eta} = a_0 \eta = [z^6, z^7](\bar{u} R)$.

| Arhitectură (word-level, PROJECTED) | $m=18$ prod (inv D/Î) | $m=28$ prod (inv D/Î) | Total prod/sens (D/Î) | Total inv D+Î | T produse dus–întors (42 T/prod) | T cu inv (102 T/inv) |
|---|---:|---:|---:|---:|---:|---:|
| Referință `direct3` | 43 (3/3) | 47 (4/3) | 90 / 90 | 13 | 7.560 | 8.886 |
| **Metoda A (Champion: $R=a_0^2 r$, $H_3$, $\bar{u}$, $f_2$ factorizat)** | **33 (3/3)** | **38 (4/3)** | **71 / 71** | **13** | **5.964** | **7.290** |
| Metoda B (normalizare completă $\tilde{a} = r_0 a$) | 36 (3/3) | 40 (4/3) | 76 / 76 | 13 | 6.384 | 7.710 |
| Metoda C1 (serie unică $w=b/a$, minori Hankel, 3 inv $m=28$ D) | 40 (2/2) | 43/42 (3/2) | 83 / 82 | 9 | 6.930 | 7.848 |
| Metoda C2 (serie unică $w=b/a$, doar 2 inv/sit) | 40 (2/2) | 44/42 (2/2) | 84 / 82 | 8 | 6.972 | 7.788 |
| Metoda D (Sylvester neîmpărțit, doar 2 inv/sit) | 43 (2/2) | 49/50 (2/2) | 92 / 93 | 8 | 7.770 | 8.586 |

*Notă de cost pentru inverse*: în circuitul măsurat `astra_gauge`, o inversă de 12 biți necontrolată (`reciprocal` + eliberare HMR) costă 102 T, iar o înmulțire costă 42 T. Prin urmare, eliminarea inverselor prin omogenizare (Metodele C2 și D) sau prin trucul Montgomery ($+3$ produse $= 126$ T pentru a economisi 102 T) este net defavorabilă în T-count față de Metoda A.

---

## 3. Lista explicită a produselor acționabile în Metoda A (33 la $m=18$, 38 la $m=28$)

Toate operațiile $x \mapsto x^2$, XOR și înmulțirile cu constante fixe din $\mathrm{GF}(4096)$ sunt $\mathbb{F}_2$-liniare (0 produse).

### Etapa S1 — Seria inversă scalată $R_4..R_7 = a_0^2(r_4..r_7)$ și $\alpha_1$ (11 produse, 1 inversă: $r_0 = a_0^{-1}$)
Față de 16 produse în `direct3`, eliminăm **5 produse** (fără $\alpha_3, \alpha_4, \alpha_5, \alpha_6, \alpha_7$):
1. $\alpha_1 = r_0 a_1$ (partajat în S1, S2, S4, S6)
2. $\alpha_2 = r_0 a_2$; gratuit: $h_1 = \alpha_1^2$, $h_2 = \alpha_2^2 + h_1^2$
3. $d_3 = a_1 h_1$; gratuit: $H_3 = a_3^2 + d_3^2 = a_0^2 h_3$
4. $e_1 = (h_1 + h_2) a_2$
5. $e_2 = h_2 (a_0 + a_2) \implies R_4 = a_4 + e_1 + e_2$
6. $e_3 = h_1 (a_4 + a_2)$
7. $e_4 = r_0 H_3 = a_0 h_3 \implies R_6 = a_6 + e_1 + e_3 + e_4$
8. $o_1 = (h_1 + h_2) a_3$
9. $o_2 = h_2 (a_1 + a_3) \implies R_5 = a_5 + o_1 + o_2$
10. $o_3 = h_1 (a_5 + a_3)$
11. $o_4 = \alpha_1 e_4 = a_1 h_3 \implies R_7 = a_7 + o_1 + o_3 + o_4$

### Etapa S2 — Raportul $f_3 = a/b \bmod z^2$ și $t_1$ partajat (3 produse, 1 inversă: $s_0 = b_0^{-1}$)
12. $f_{3,0} = a_0 s_0$
13. $t_1 = s_0 b_1$ (partajat cu $f_2$ și $\bar{u}_2$)
14. $f_{3,1} = f_{3,0} (\alpha_1 + t_1)$

### Etapa S3 — Reconstrucția lui $d_1[0..3]$ prin interpolare transpusă (5 produse)
Față de 8 produse în `direct3`, eliminăm **3 produse**:
15–19. Produsul de mijloc $[z^1..z^4]((f_{3,0} + f_{3,1} z)(b_1 + \dots + b_5 z^4))$ prin matricea Vandermonde `vdm(5)` pe 5 puncte $p \in \{0,1,2,3,4\}$: $v_p = (\sum_{j=0}^4 V^{-1}_{p,j} b_{1+j}) \cdot (p f_{3,0} + f_{3,1})$, urmat de $d_{1,k} = a_{k+2} + \sum_{p=0}^4 p^k v_p$ pentru $k = 0..3$.

### Etapa S4 — $f_2$, $d_0$ și $\bar{u} = r_0 u$ (7 produse la $m=18$, 9 la $m=28$, 1 inversă: $\bar{u}_0 = d_{1,0}^{-1}$)
Față de $3 + 2 + 3 = 8$ produse la $m=18$ (respectiv $3 + 4 + 3 = 10$ la $m=28$) în `direct3`, eliminăm **1 produs** la ambele situri (eliminând $f_{2,1}$ complet la $m=18$ și folosind produsul de mijloc de 3 produse pentru $d_0$ la $m=28$):
20. $f_{2,0} = b_0 \bar{u}_0$
21. $w_1 = \bar{u}_0 d_{1,1}$; gratuit: $\phi_2 = t_1 + w_1$ (partajat între $d_0$ și $\bar{u}_2$)
- **La $m=18$** ($d_{0,0} = 1$ cunoscut; $f_{2,1}$ nu este materializat):
  22. $p_2 = \phi_2 d_{1,2}$
  23. $d_{0,1} = b_3 + f_{2,0} (d_{1,3} + p_2)$
  24. $\bar{u}_1 = \bar{u}_0 (\alpha_1 + w_1)$
  25. $q_1 = \bar{u}_0 (\alpha_1 + t_1)$
  26. $\bar{u}_2 = r_0 + q_1 \phi_2$
- **La $m=28$**:
  22. $f_{2,1} = f_{2,0} \phi_2$
  23–25. Produs de mijloc în 3 produse pentru $(d_{0,0}, d_{0,1})$: $m_1 = (f_{2,0} + f_{2,1}) d_{1,2}$, $m_2 = f_{2,1}(d_{1,1} + d_{1,2})$, $m_3 = f_{2,0}(d_{1,3} + d_{1,2})$, apoi $d_{0,0} = b_2 + m_1 + m_2$, $d_{0,1} = b_3 + m_1 + m_3$.
  26. $\bar{u}_1 = \bar{u}_0 (\alpha_1 + w_1)$
  27. $q_1 = \bar{u}_0 (\alpha_1 + t_1)$
  28. $\bar{u}_2 = r_0 + q_1 \phi_2$

### Etapa S5 — Proiecția finală $\tilde{\eta} = a_0 \eta = [z^6, z^7](\bar{u} R)$ (4 produse)
27–30 ($m=18$) / 29–32 ($m=28$). Produsul de mijloc `vdm(4)` între $\bar{u}[0..2]$ și $R[4..7]$ (**4 produse**).

### Etapa S6 — Transferul de ieșire cu $a$ partajat (3 produse la $m=18$, 6 la $m=28$)
Față de $3+1=4$ produse la $m=18$ în `direct3`, fuziunea $(1+\alpha_1 z)/(1+d_{0,1} z) \equiv 1 + (\alpha_1 + d_{0,1}) z \pmod{z^2}$ elimină **1 produs** și păstrează 3 produse simetric în ambele sensuri:
- **$m=18$ (0 inverse suplimentare)**:
  - Dus (31–33): $Y_0 = a_0 T_0 + \tilde{\eta}_0$, $Y_1 = a_0 T_1 + \tilde{\eta}_1 + (\alpha_1 + d_{0,1}) Y_0$.
  - Întors (31–33): $T_0 = r_0 (Y_0 + \tilde{\eta}_0)$, $T_1 = r_0 (Y_1 + \tilde{\eta}_1 + (\alpha_1 + d_{0,1}) Y_0)$.
- **$m=28$ (1 inversă la dus: $t_0 = d_{0,0}^{-1}$; 0 inverse suplimentare la întors)**:
  - Dus (33–38): $Z_0 = a_0 T_0 + \tilde{\eta}_0$, $Y_0 = t_0 Z_0$, $Z_1 = a_0 T_1 + \tilde{\eta}_1$, $q_{\text{out}} = t_0 Z_1$, $\delta_1 = t_0 d_{0,1}$, $Y_1 = q_{\text{out}} + (\alpha_1 + \delta_1) Y_0$.
  - Întors (33–38): $W_0 = d_{0,0} Y_0$, $T_0 = r_0 (W_0 + \tilde{\eta}_0)$, $W_1 = d_{0,0} Y_1 + d_{0,1} Y_0 + \alpha_1 W_0$, $T_1 = r_0 (W_1 + \tilde{\eta}_1)$.

De asemenea, compararea celor patru parantezări ale produsului triplu $[z^6, z^7](\bar{u} \cdot a \cdot h(z^2))$ după calculul lui $\alpha_1$ arată că ordinea $\bar{u} \cdot (a \cdot h(z^2))$ din Metoda A costă **14 produse**, față de **18** pentru $(\bar{u} \cdot h(z^2)) \cdot a$, **18** pentru $(\bar{u} \cdot a) \cdot h(z^2)$ și **19** pentru descompunerea $a = a_L + z^4 a_H$.

---

## 4. Obstacol precis și scopat (fără limite universale necalificate prin derivate formale)

### 4.1 De ce limitele universale prin derivate formale și grad sunt invalide fără calificare

Peste $\mathrm{GF}(4096)$ (caracteristică 2), ridicarea la pătrat Frobenius $x \mapsto x^{2^k}$ este o transformare $\mathbb{F}_2$-liniară gratuită:
1. Derivatele formale anulează pătratele ($\partial(x^2)/\partial x = 0$), invalidând aplicarea directă a teoremei Baur–Strassen sau a rangului Jacobianului formal pentru limite inferioare universale.
2. Limita clasică de grad Strassen ($\ge \log_2 \deg$) colapsează la zero deoarece Frobenius dublează gradul algebric cu 0 înmulțiri.
3. Într-un SLP arbitrar cu Frobenius gratuit, o singură înmulțire $(L_0(x) + L_1(x^2))(R_0(x) + R_1(x^2))$ produce simultan bigrade $(1,1)$ și $(2,2)$ (recuperabil ca $(1,1)$ prin $\sqrt{\cdot}$), însoțite însă de termeni încrucișați $(1,2)$ și $(2,1)$.

Prin urmare, evităm orice afirmație universală necalificată și formulăm obstacolul pe **două straturi matematice riguroase și exact scopate**.

### 4.2 Stratul 1 — Limită necondiționată invariantă la Frobenius (substituție pe codimensiune $\mathbb{F}_2$)

**Teoremă (Substituție pe codimensiune $\mathbb{F}_2$).** În orice SLP peste $\mathrm{GF}(4096)$ cu porți $\mathbb{F}_2$-liniare arbitrare gratuite (inclusiv Frobenius $x \mapsto x^{2^k}$), înmulțiri binare ne-biliniare și inverse arbitrare, fixarea unui operand al unei porți neliniare la o constantă impune cel mult 12 ecuații $\mathbb{F}_2$-liniare și face poarta $\mathbb{F}_2$-afină pe felia rezultată. Astfel, dacă pentru orice subspațiu afin $V \subseteq \mathbb{F}_2^{12k}$ de codimensiune $\le 12 r$ (evitând polii) restricția ieșirii $(Y_0, Y_1)|_V$ rămâne ne-afină, atunci programul necesită cel puțin $r + 1$ porți neliniare dependente de acele $k$ variabile.

- **Aplicare pe blocul variabilelor înalte $Z = (a_4, a_5, a_6, a_7, b_4, b_5, T_0, T_1)$** (8 cuvinte, 96 biți, la $L = (a_0..a_3, b_0..b_3)$ generic fixat la $m=28$): nicio codimensiune $\le 12$ nu poate fixa simultan $d_{0,0}$ și $Y_0$; dacă $d_{0,0}$ este constant (12 constrângeri), termenul biliniar $b_5 T_0$ din $Y_1$ rămâne liber; dacă $d_{0,0}$ variază, $T_1 / d_{0,0}$ rămâne ne-afin. Rezultă necondiționat $\ge 2$ porți neliniare dependente de $Z$.
- **Limita de saturație a metodei de substituție**: fixând $L$ (8 cuvinte), $d_{0,0} = c_0$ (1 cuvânt) și $Y_0 = c_1$ (1 cuvânt), pe subspațiul afin rămas de **6 cuvinte (72 biți)**, $(Y_0, Y_1)$ este identic $\mathbb{F}_{4096}$-afin (verificat numeric în `check.py`). Deci nicio metodă bazată pur pe colaps afin global nu poate depăși $16 - 6 = 10$ porți neliniare; acesta este un motiv structural pentru care limitele necondiționate generale sunt slabe, iar obstacolul real este cel biliniar/etapizat de mai jos.

### 4.3 Stratul 2 — Ranguri biliniare și de fascicule Kronecker exacte (obstacol scopat)

În modelul $\mathbb{F}_{4096}$-biliniar pe sub-blocurile și interfețele algebrice ale transferului (fără restricții artificiale de interpolare, permițând orice descompunere tensorială peste $\mathrm{GF}(4096)$), fiecare sub-problemă majoră a Metodei A atinge rangul exact (dovedit prin rang de coloane și forma canonică Kronecker / teorema Ja'Ja'–Grigoriev, și verificat matricial în `check.py`):

1. **Reconstrucția $d_1$ ($4 \times 5$ fascicul $L_4$)**: chiar având gratuit produsul $p_0 = f_{3,0} b_1$, adăugarea unor multipli arbitrari $(c_1 \lambda, c_2 \lambda, c_3 \lambda, c_4 \lambda)^T$ la coloana $b_1$ a matricii $M(\lambda, \mu)$ lasă coeficienții lui $\mu$ identitate pe primele 4 coloane ($w_1 = w_2 = w_3 = w_4 = 0$) și $\lambda w_5 = 0$ în rândul 4; nu există vector constant nenul în nucleu, deci cele 5 coloane sunt $\mathbb{F}_{4096}$-liniar independente $\implies$ **rang exact 5** (Metoda A: **5**).
2. **$d_0$ și $(u_1, u_2)$ la $m=28$ ($L_2 \oplus J_2$ modulo $u_0$)**: $d_0$ singur ($L_2$) are **rang exact 3**; fuzionat cu $(u_1, u_2)$ chiar cu $u_0 = \hat{f}_{2,0} \hat{f}_{3,0}$ gratuit, adăugarea $(c_1 \lambda, \dots, c_4 \lambda)^T$ la coloana $\hat{f}_{3,0}$ impune în rândurile 1–2 $w_1 = 0$, $w_2 = c_1 w_4 = 0$, $w_3 = c_2 w_4$ și în rândul 3 $\mu w_4 + \lambda(c_3 w_4 + w_5) = 0 \implies w_4 = w_5 = w_3 = 0$, deci cele 5 coloane $(\hat{d}_{1,1}, \hat{d}_{1,2}, \hat{d}_{1,3}, \hat{f}_{3,0}, \hat{f}_{3,1})$ sunt liniar independente $\implies$ **rang exact 5** (Metoda A atinge exact $3 + 2 = 5$ pentru această cuplare; analog **rang exact 4** la $m=18$).
3. **Proiecția $\tilde{\eta} = [z^6, z^7](\bar{u} R)$**: cele 4 variabile $(R_4, R_5, R_6, R_7)$ dau 4 coloane liniar independente $\implies$ **rang exact 4** (Metoda A: **4**).
4. **Cuplajul $J_3(0) \oplus L_2$ în calculul lui $R$ ($5 \times 6$)**: orice completare pătratică $6\times 6$ $N(h_1, h_2)$ are primele 3 rânduri nule pe ultimele 3 coloane, deci prin expansiune Laplace $h_1^3 \mid \det N$; diagonalizabilitatea ar impune $\mathrm{rank}(N(0,1)) \le 3$, contrazicând $\mathrm{rank}(M(0,1)) = 4$. Astfel **rang exact 7** (nu 6).
5. **Tensorul $6 \times 3$ al lui $q(z) = u(z) h(z^2)$**: o descompunere de rang 6 ar impune ca fiecare rând cu $\alpha_k \ne 0$ să fie vector propriu stâng al blocului Jordan $J_3$ (dimensiune 1), contrazicând rangul 3 $\implies$ **rang exact 7**.
6. **Blocul de ieșire pe $(T_0, T_1)$ și $(T_0, T_1, a_6, a_7)$**:
   - Pe $(T_0, T_1)$: matricea Toeplitz $2 \times 2$ $\mu_0 I_2 + \mu_1 J_2$ (cu $\mu_0, \mu_1$ independente) are **rang exact 3** (inclusiv pentru SLP-uri ne-biliniare de adâncime arbitrară fără Frobenius, prin $\det(\alpha Q_0 + \beta Q_1) = \beta^4$); Metoda A atinge exact **3** la $m=18$.
   - Pe $(T_0, T_1, a_6, a_7)$ (48 biți): în orice descompunere biliniară peste $\mathbb{F}_2$ (chiar cu Frobenius gratuit), 3 produse au nucleu de dimensiune $\ge 48 - 36 = 12$ biți, în timp ce nucleul comun al hărții $(T_0, T_1, a_6, a_7) \mapsto (\mu_0 T_0 + \rho_0 a_6, \mu_0 T_1 + \mu_1 T_0 + \rho_0 a_7 + \rho_1 a_6)$ peste toate valorile active este $\{0\}$ $\implies$ **$\ge 4$ produse** (la $m=28$, partea principală pe $(T_0, T_1, \tilde{\eta}_0, \tilde{\eta}_1)$ are 4 coloane independente $\implies \ge 4$, plus 2 produse pentru corecția $(\alpha_1 + t_0 d_{0,1}) Y_0$).

### 4.4 Ipoteze, registru condiționat de buget și decalajul structural la 889 Q

Contabilizăm întregul buget pe baza schemei fixe cu desfășurare forțată 2 (`forced-unroll-2`) la $Q = 889$, fără a dubla economiile și fără a ascunde costuri omise:

| Linie în registrul condiționat (PROJECTED la $Q = 889$) | T dus–întors | Scor global (B) | Observații / Ipoteze |
|---|---:|---:|---|
| Referință `retree` (unroll 2, `separate_H_D`) cu tarife ideale la $m=18, 28$ | 88.022 | 297,328 | Include $2(467 + 563) = 2.060$ T pentru cele 2 intervenții |
| Bază fără cele 2 intervenții (`88.022 - 2.060`) | 85.962 | — | Acordă gratuit nodurile lungi rămase, controalele, rutarea și S3 |
| Marja rămasă până la 300 B (`room4(889, 300)`) | **< 4.898,054** | **< 300,000** | Maxim 58 produse/sens la 42 T/produs cu toate resturile gratuite |
| `direct3` (90 prod/sens, 42 T/prod, **inverse gratuite**) | +7.560 (= 93.522) | 302,506 | Depășire $+2.661{,}946$ T ($+32$ produse/sens) |
| **Metoda A (71 prod/sens, 42 T/prod, inverse gratuite)** | **+5.964 (= 91.926)** | **~301,004** | **Elimină 19 prod/sens; deficit rămas $+1.065{,}946$ T ($\approx 13$ prod/sens)** |
| **Metoda A + 13 inverse necontrolate (`7+6` $\times$ 102 T)** | **+7.290 (= 93.252)** | **~302,252** | **Deficit $+2.391{,}946$ T; lipsesc încă control, acces, fază, Q** |
| Metoda B (76 prod/sens, inverse gratuite / +13 inv) | +6.384 / +7.710 | ~301,40 / ~302,65 | Deficit $+1.485{,}95$ T / $+2.811{,}95$ T |
| Metoda C1 ($w=b/a$, 83/82 prod, inverse gratuite / +9 inv) | +6.930 / +7.848 | ~301,91 / ~302,78 | Deficit $+2.031{,}95$ T / $+2.949{,}95$ T |
| Metoda C2 ($w=b/a$, 84/82 prod, 2+2 inv: gratuite / +8 inv) | +6.972 / +7.788 | ~301,95 / ~302,72 | Deficit $+2.073{,}95$ T / $+2.889{,}95$ T |
| Metoda D (Sylvester 2+2 inv, 92/93 prod: gratuite / +8 inv) | +7.770 / +8.586 | ~302,70 / ~303,47 | Deficit $+2.871{,}95$ T / $+3.687{,}95$ T |

**Ipoteze explicite și componente lipsă (neincluse în tarifele de cuvinte de mai sus):**
1. Tariful de 42 T/produs și 102 T/inversă necontrolată provine din primitivele măsurate (`xorprod`, `reciprocal` din `astra_gauge`) și NU include porțile de mascare/control pe bitul de ramură activă (`+12` T/produs controlat sau mascări dedicate), nici costul de generare/ștergere a bitului de control.
2. Nu este inclusă planificarea reversibilă în loc (in-place) și dezcalcularea valorilor intermediare ($R_4..R_7$, $f_3$, $d_1$, $f_2$, $d_0$, $\bar{u}$, $\tilde{\eta}$) în limita celor 36 de biți auxiliari curați disponibili la $Q = 889$ (852 biți date + 1 control + 36 auxiliari).
3. Nu sunt incluse corecțiile de fază HMR, verificarea pe semne HMR și rutarea salturilor neordinare ($h > 1$) sau a celorlalte noduri neimplementate ale arborelui.
4. Prin urmare, toate numerele T și B din prezentul raport sunt strict **PROJECTED** (`build: false`, `net_saving: null`, `complete_Q: null`, `HMR: null`, `charged_T: null`).

**Concluzia obstacolului scopat.** În familia algoritmilor algebrici direcți la frontiera dreaptă (fără materializarea lui $H$ și fără relocarea calculului în alte noduri), Metoda A elimină 19 produse pe sens (71 vs 90), atingând rangul biliniar exact pe fiecare sub-bloc principal ($L_4$: 5, $L_2 \oplus J_2 \bmod u_0$: 5/4, proiecția $\tilde{\eta}$: 4, $J_3 \oplus L_2$: 7, ieșirea $m=18$: 3), iar toate alternativele fără $d_1$ ($w=b/a$, $q=a/b$, Sylvester) cresc numărul de produse la 83–93/sens. Rămâne un decalaj structural de 13 produse/sens chiar înainte de inverse, control, acces și faze — deci o reducere pur algebrică la nivel de cuvinte pe această interfață nu poate închide singură ținta de 300 B la 889 Q.

---

## 5. Verificare pe fixture-uri și contabilitate

Programul [check.py](check.py) verifică exact toate cele **103.078** de cazuri ($102.400$ ponderate + $14$ istorice + $664$ dirijate, în această ordine) pentru ambele situri $m \in \{18, 28\}$ prin `four.batches4(m, cohort='all', size=4096)`, testând:
- valorile exacte dus și întors pe toate rândurile active ($102.293 / 14 / 185$ la $m=18$ și $64.708 / 10 / 145$ la $m=28$) și identitatea exactă $Y = T$ pe toate rândurile inactive (cu cuvinte arbitrare ocupate), fără a citi niciun câmp de referință în algoritmi;
- coincidența exactă a amprentelor SHA-256 pe cohorte cu cele fixate anterior în `direct3.json`:
  - $m=18$: ponderate `62fa18b5...3d6200d5`, istorice `4091e098...e39fee7e`, dirijate `81f96eae...dddb40a`;
  - $m=28$: ponderate `f6ddcf5c...065b266`, istorice `ffc91adc...eea0ae390`, dirijate `2cd2d838...db615160`;
- numărarea instrumentată la runtime (`FieldCounter`) a fiecărei înmulțiri de date și a fiecărei inverse pentru toate cele 5 metode (Metodele A, B, C1, C2, D);
- verificarea empirică a dimensiunilor algebrice ($15$ cuvinte libere la $m=18$ din constrângerea neliniară $d_{0,0}=1$, $16$ cuvinte la $m=28$), a anvelopei $\mathbb{F}_2$-afine de 192 biți pe datele active, a perturbației afine exacte $2 \times 4$ în $(T_0, T_1, a_6, a_7)$, a subspațiului afin de colaps de 72 biți (16 cvadruple cu diferența a doua identic 0, contrastată cu ne-afinitatea la eliberarea lui $Y_0$) și a martorilor de rang Kronecker/biliniar.

Valorile numerice exacte ale amprentelor și proiecțiilor `project4` sunt consemnate determinist în [receipt.json](receipt.json) și [handoff.json](handoff.json), cu `build: false`, `net_saving: null` și câmpurile de circuit complet (`forward_T`, `return_T`, `peak_Q`, `HMR`, `complete_Q`) marcate `null` (cercetare strict la nivel de cuvinte).
