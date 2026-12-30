<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reducerea produselor de câmp prin secțiuni Cartier–Frobenius, proiectivitate și obstrucția de buget la transferurile de lungime trei

## 1. Rezumat executiv

Studiem cele două transferuri de lungime trei ($t = 3$, două cuvinte noi de reziduu) de la frontiera dreaptă pentru codul fix structurat Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F}_{4096}$ (caracteristică $2$, cel mult $35$ erori distincte nenule), în punctele de intervenție $m = 18$ ($d_{0,0} = 1$) și $m = 28$ ($d_{0,0}$ variabil), folosind exclusiv intrările disponibile la frontiera dreaptă: bitul de activare, $a = d_3[0..7]$, $b = d_2[0..5]$ și cele două cuvinte nemodificate $T = e_0[6..7]$.

**Rezultatul pozitiv (îmbunătățire reală, verificată mecanic pe toate cele $103.078$ cazuri × $2$ poziții × ambele sensuri):**
1. **Calculul lui $\eta = [z^6, z^7](u/a)$ fără $6 + 10 + 4 = 20$ produse.** Prin identitatea Frobenius $r = a r^2 \pmod{z^8}$ combinată cu normalizarea parțială a capului $c_k = a_k / a_0$ ($k = 1, 2, 3$), scalarea cu $a_0^2$ a celor două secțiuni Cartier (pară și impară) și contracția Toeplitz $2 \times 2$ a blocurilor de ordin superior, reducem calculul lui $a_0^2 \eta$ de la **$6 + 10 + 4 = 20$** produse la **$4 + 8 + 4 = 16$** produse (cu un singur invers $r_0 = a_0^{-1}$). Dacă coeficienții normalizați $c_1 \dots c_7$ sunt deja disponibili, $\tilde{\eta} = a_0 \eta$ necesită doar **$1 + 3 + 4 + 4 = 12$** produse (iar cu $u_0 = 1$, doar **$1 + 3 + 4 + 3 = 11$** produse).
2. **Partajare completă cu $f_3, d_1, f_2, d_0, u$ și scalarea finală (Algoritmul 1, `S1-plus`).** Refolosind $c_1 = a_1 r_0$, $\beta_1 = b_1 b_0^{-1}$, $\delta_1 = d_{1,1} d_{1,0}^{-1}$, evaluarea transpusă Vandermonde pentru $d_1[0..3]$ ($5$ produse în loc de $8$) și $d_0[0..1]$ la $m = 28$ ($3$ produse în loc de $4$), eliminarea explicită a lui $f_2$ la $m = 18$, precum și definirea $\hat{u} = r_0 u$ (cu $\hat{u}_0 = d_{1,0}^{-1}$ gratuit!), produsul $\tilde{\eta} = a_0 \eta = \operatorname{middle}(v_{4..7}, \hat{u})$ se absoarbe direct în $Z = a_0 T + \tilde{\eta}$, reducând scalarea finală la **$3$** produse la $m = 18$ și **$6$** la $m = 28$.
   - **$m = 18$:** **$34$ produse de câmp** și $3$ inverse ($a_0^{-1}, b_0^{-1}, d_{1,0}^{-1}$) pe sens — reducere de la $43$ (**$-9$ produse**).
   - **$m = 28$:** **$39$ produse de câmp** și $4$ inverse la dus ($3$ inverse la retur, fără $d_{0,0}^{-1}$ pe cuvinte) — reducere de la $47$ (**$-8$ produse**).
   - **Total combinat:** **$73$ produse pe sens** față de $90$ în `direct3.py` (**$-17$ produse pe sens**, **$-34$ produse dus–întors**, economisind $1.428$ T în tariful pur de produse).
3. **Eliminarea completă a lui $f_3, d_1, f_2, d_0, u$ și reducerea inverselor de la $7$ la $4$ (Algoritmul 2, proiectiv $w = b/a$).** Din identitatea matriceală exactă $u b + f_2 a = z^4 d_0$ obținem sistemul Hankel $2 \times 3$ pe $w = b/a$, rezolvat în **$3$** produse prin Karatsuba ($\hat{u}_0 = w_1^2 + w_0 w_2$, $\hat{u}_1 = w_1 w_2 + w_0 w_3$, $\hat{u}_2 = w_2^2 + w_1 w_3$) cu factorul de scară exact $\lambda = (\hat{u}_0 / w_0)^2$. Aceasta reduce numărul de inverse pe sens de la $3 + 4 = 7$ la **$2 + 2 = 4$** ($41 + 45 = 86$ produse la dus).
4. **Dubla secțiune Cartier fără inversul lui $a_0$ (Algoritmul 3).** În caracteristică $2$, $a(z)^4 \equiv a_0^4 + a_1^4 z^4 \pmod{z^8}$ și $a(z)^8 \equiv a_0^8 \pmod{z^8}$, deci $a_0^8 / a(z) \equiv a(z) \cdot (s_0^2 + s_1^2 z^2 + s_2^2 z^4 + s_3^2 z^6) \pmod{z^8}$ fără niciun invers de câmp ($6 + 10 + 4 = 20$ produse, $0$ inverse; dar în T-gates, $16 \cdot 42 + 102 = 774\text{ T} < 20 \cdot 42 = 840\text{ T}$, deci păstrarea lui $r_0 = a_0^{-1}$ este strict mai ieftină cu $66$ T/sens).

**Rezultatul negativ / obstrucția ascuțită (de ce ținta de $-32$ produse / $< 300$ B la $889$ Q nu este atinsă la frontiera dreaptă):**
- Rezerva totală de buget `j.room4(889, 300)` pentru **ambele** intervenții în **ambele** sensuri este strict sub **$4.898,054259$ T** ($< 2.449,027$ T/sens, adică cel mult $58$ produse la $42$ T cu toate inversele, controalele și accesul gratuite).
- Chiar **Algoritmul 1** ($73$ produse/sens) cu toate cele $7$ inverse, controalele și uncomputarea acordate gratuit costă $2 \times 73 \times 42 = \mathbf{6.132\text{ T}}$ (`PROJECTED` $301,162\text{ B}$ la $889$ Q), depășind pragul de $300$ B cu **$1.233,946\text{ T}$** ($14,69$ produse/sens). Cu cele $7$ inverse tarifate la prețul măsurat ($102$ T/invers necontrolat), costul urcă la **$7.560\text{ T}$** ($302,506\text{ B}$, deficit $2.661,946\text{ T}$).
- Demonstrăm riguros **patru obstrucții complementare**:
  1. **Genericitate completă peste $\mathbb{F}_{4096}$** (verificată pe toate cele $102.492$ cazuri active la $m=18$ și $64.863$ la $m=28$): toate cele $16$ cuvinte de intrare au rang binar complet $12$, nicio proiecție de urmă netrivială nu este constantă și niciun subcorp propriu nu constrânge operanzii (cu excepția cunoscutului $d_{0,0} = 1$ la $m=18$).
  2. **Limitele exacte de rang biliniar pe blocuri și pe fasciculul de ieșire:**
     - Blocul liniar $(T_0, T_1, a_6, a_7) \mapsto (Y_0, Y_1)$ are coeficienții $(\gamma, \gamma\delta, \psi_0, \psi_1)$ algebric independenți și matricea-fascicul $(I_4, J_2(0) \oplus J_2(0))$, al cărei rang tensorial exact (teorema Ja'Ja') este **$6$** ($3 + 3$).
     - Fiecare secțiune Cartier $2 \times 3$ superior-nulă are rang biliniar exact **$4$** (spațiul $3$-dimensional al feliilor conține o singură dreaptă de rang $1$); împreună, blocul $4 \times 2$ are rang biliniar exact **$6$** (minorul $2 \times 2$ forțează $\alpha_2^2 = 0$), deci $6 + 2 = 8$ este exact pentru $(v_4 \dots v_7)$.
     - Contracțiile `d1` (rang $5$), `d0` la $m=28$ (rang $3$) și proiecția finală `eta` (rang $4$) ating exact pragul Winograd $a + b - 1$; convoluția aditivă (FFT Cantor/Gao–Mateer) reduce doar adunările (deja $0$ T) și necesită $2^k \ge a + b - 1$ produse (deci $\ge 8 > 5$ pentru `d1`, $\ge 4 > 3$ pentru `d0`).
     - Reasocierile $(u \cdot a) \cdot R(z^2)$ și $(u \cdot R(z^2)) \cdot a$ (Bostan–Mori direct) costă ambele $20$ produse, strict mai mult decât $16$ pentru $(a \cdot R(z^2)) \cdot u$, din cauza dimensiunilor intermediare ($8$ față de $4$).
  3. **Obstrucția de reoptimizare globală a arborelui (`retree`):** reoptimizarea tuturor celor $1.810.011$ forme cu `unroll=2` arată că pragul de trecere sub $300$ B cere o suprataxă de cel mult $709$ T/intervenție/sens; Algoritmul 1 induce suprataxe de $+961$ T ($m=18$) și $+1.075$ T ($m=28$) chiar fără inverse, deci nici schimbarea formei arborelui nu poate recupera deficitul fără a reduce costul celorlalte noduri.
  4. **Obstrucția de lățime cuantică la $q = 889$ ($36$ biți curați):** un singur invers controlat `ag.reciprocal` ocupă integral toți cei $36$ biți curați ($6 + 12 + 6 + 12 = 36$), lăsând $0$ biți liberi pentru păstrarea valorilor intermediare ($d_1[0]$, $d_0[0]$, $v_{4..7}$, $\hat{u}$, $\tilde{\eta}$). Extinderea lățimii cu chiar un singur cuvânt ($q = 889 \to 901$) costă peste $8$ B prin factorul $q^2$, eliminând orice câștig local.

---

## 2. Anatomia algebrică exactă și cele patru algoritme

### 2.1. Recurența pe trei pași și identitățile de eliminare

În harta reciprocă peste $\mathbb{F}_{4096}[[z]]$ (caracteristică $2$, unde $+ \equiv -$), pentru trei avansuri unitare succesive:
$$d_3 = a, \qquad d_2 = b, \qquad a = f_3 b + z^2 d_1, \qquad b = f_2 d_1 + z^2 d_0, \qquad u = f_3 f_2 + z^2.$$
Eliminând $d_1$ între cele două recurențe rezultă identitatea exactă:
$$f_2 a = f_2(f_3 b + z^2 d_1) = f_3 f_2 b + z^2(b + z^2 d_0) = u b + z^4 d_0 \implies u b + f_2 a = z^4 d_0.$$
Din relațiile de reziduu $d_j e_{j-1} = 1 + z^2 d_{j-1} e_j$ ($j = 1, 2, 3$), prin compunere succesivă obținem:
$$e_0 = \frac{u}{a} + z^6 \frac{d_0}{a} e_3, \qquad H = \frac{u}{a} \bmod z^6, \qquad \eta = [z^6, z^7]\left(\frac{u}{a}\right),$$
$$d_0 Y \equiv a(T + \eta) \pmod{z^2} \quad \Longleftrightarrow \quad T \equiv \frac{d_0 Y}{a} + \eta \pmod{z^2}.$$

### 2.2. Algoritmul 1 (`S1-plus`): Secțiuni Cartier–Frobenius scalate cu $a_0^2$ și partajare completă (`34 + 39 = 73` produse)

Fie $r_0 = a_0^{-1}$ (invers #1) și $c_k = a_k r_0$ pentru $k = 1, 2, 3$ ($3$ produse). Polinomul parțial normalizat $\tilde{a}(z) = r_0 a(z) = 1 + c_1 z + c_2 z^2 + c_3 z^3 + \dots$ are inversul trunchiat $\tilde{r}(z) = a_0 / a(z) \pmod{z^4}$ dat în caracteristică $2$ de:
$$\tilde{r}_0 = 1, \qquad \tilde{r}_1 = c_1, \qquad \tilde{r}_2 = c_2 + c_1^2 \;\; (0\text{ produse}), \qquad \tilde{r}_3 = c_3 + c_1 \cdot c_1^2 \;\; (1\text{ produs}).$$
Folosind identitatea Frobenius $r(z) = a(z) r(z)^2 \pmod{z^8}$ și înmulțind cu $a_0^2$, obținem $v_k = a_0^2 r_k$ ($k = 4, 5, 6, 7$) cu $s_j = \tilde{r}_j^2$ ($j = 1, 2, 3$, toate gratuite prin ridicare la pătrat $\mathbb{F}_2$-liniară):
$$\begin{pmatrix} v_4 \\ v_6 \end{pmatrix} = \begin{pmatrix} a_4 \\ a_6 \end{pmatrix} + \begin{pmatrix} a_2 & a_0 & 0 \\ a_4 & a_2 & a_0 \end{pmatrix} \begin{pmatrix} s_1 \\ s_2 \\ s_3 \end{pmatrix}, \qquad \begin{pmatrix} v_5 \\ v_7 \end{pmatrix} = \begin{pmatrix} a_5 \\ a_7 \end{pmatrix} + \begin{pmatrix} a_3 & a_1 & 0 \\ a_5 & a_3 & a_1 \end{pmatrix} \begin{pmatrix} s_1 \\ s_2 \\ s_3 \end{pmatrix}.$$
Eliminarea coloanei $r_0^2$ transformă ambele secțiuni Cartier din blocuri $2 \times 4$ (rang $5$ fiecare în `direct3.py`) în blocuri $2 \times 3$ cu colțul superior-drept nul, calculate fiecare în exact **$4$ produse** ($3$ produse pentru subblocul Toeplitz $2 \times 2$ plus $a_0 s_3$, respectiv $a_1 s_3$):
- Secțiunea pară ($4$ produse): $m_1 = a_2(s_1 + s_2)$, $m_2 = (a_0 + a_2) s_2$, $m_3 = (a_4 + a_2) s_1$, $m_4 = a_0 s_3$, cu $v_4 = a_4 + m_1 + m_2$ și $v_6 = a_6 + m_1 + m_3 + m_4$.
- Secțiunea impară ($4$ produse): $n_1 = a_3(s_1 + s_2)$, $n_2 = (a_1 + a_3) s_2$, $n_3 = (a_5 + a_3) s_1$, $n_4 = a_1 s_3$, cu $v_5 = a_5 + n_1 + n_2$ și $v_7 = a_7 + n_1 + n_3 + n_4$.

**Partajarea cu $f_3, d_1, f_2, d_0, \hat{u}$ și scalarea finală:**
1. Fie $i_b = b_0^{-1}$ (invers #2). Calculăm $\beta_1 = b_1 i_b$, $\sigma = c_1 + \beta_1$, $f_{3,0} = a_0 i_b$, $f_{3,1} = f_{3,0} \sigma$ (**$3$ produse**, refolosind $c_1$).
2. $d_1[0..3] = a[2..5] + \operatorname{toeplitz}(b[1..5], [f_{3,0}, f_{3,1}])$ prin evaluare transpusă Vandermonde în $5$ puncte (**$5$ produse** în loc de $8$).
3. Fie $i_1 = d_{1,0}^{-1}$ (invers #3). Calculăm $\delta_1 = d_{1,1} i_1$, $\tau = \beta_1 + \delta_1$, $p = \tau i_1$ (**$2$ produse**).
4. Definim $\hat{u} = r_0 u$: deoarece $r_0 f_{3,0} f_{2,0} = i_1$, avem exact:
   $$\hat{u}_0 = i_1 \;\; (0\text{ produse!}), \qquad \hat{u}_1 = (c_1 + \delta_1) i_1 \;\; (1\text{ produs}), \qquad \hat{u}_2 = r_0 + \sigma p \;\; (1\text{ produs}).$$
5. Pentru $d_0$:
   - La **$m = 18$** ($d_{0,0} = 1$ cunoscut): nu materializăm $f_2$; calculăm direct $d_{0,1} = b_3 + b_0(i_1 d_{1,3} + p d_{1,2})$ (**$3$ produse**).
   - La **$m = 28$**: $f_{2,0} = b_0 i_1$, $f_{2,1} = b_0 p$ ($2$ produse) și $d_0[0..1] = b[2..3] + \operatorname{toeplitz}(d_1[1..3], [f_{2,0}, f_{2,1}])$ ($3$ produse, în loc de $4$). Total **$5$ produse**.
6. Proiecția Cartier–middle: $\tilde{\eta} = a_0 \eta = \operatorname{middle}(v_{4..7}, \hat{u})$ (**$4$ produse**).
7. Transferul final cu absorbția directă a lui $a_0$ (fără înmulțirea lui $\tilde{\eta}$ cu $r_0$ sau $r_0^2$):
   - La **$m = 18$** (**$3$ produse** în ambele sensuri):
     - Dus: $Z = a_0 T + \tilde{\eta}$ ($2$ produse), $Y_0 = Z_0$, $Y_1 = Z_1 + (c_1 + d_{0,1}) Z_0$ ($1$ produs).
     - Retur: $Z_0 = Y_0$, $Z_1 = Y_1 + (c_1 + d_{0,1}) Y_0$ ($1$ produs), $T = r_0 (Z + \tilde{\eta})$ ($2$ produse).
   - La **$m = 28$** (**$6$ produse** în ambele sensuri):
     - Dus ($i_0 = d_{0,0}^{-1}$, invers #4): $Z = a_0 T + \tilde{\eta}$ ($2$), $\delta = c_1 + d_{0,1} i_0$ ($1$), $Z_1 \mathrel{\oplus}= \delta Z_0$ ($1$), $Y = i_0 Z$ ($2$).
     - Retur (pe cuvinte, fără $i_0$, deci doar $3$ inverse): $Z_0 = d_{0,0} Y_0$ ($1$), $Z_1 = d_{0,0} Y_1 + d_{0,1} Y_0 + c_1 Z_0$ ($3$), $T = r_0 (Z + \tilde{\eta})$ ($2$).

| Componentă | `direct3` ($m=18$) | **Alg. 1 ($m=18$)** | `direct3` ($m=28$) | **Alg. 1 ($m=28$)** | Economie/sens |
|---|---:|---:|---:|---:|---:|
| Cap reciproc $a$ (`initial`) | 6 | **4** | 6 | **4** | **$-4$** |
| Secțiuni Cartier (`parities`) | 10 | **8** | 10 | **8** | **$-4$** |
| Proiecție $\eta$ (`final_proj`) | 4 | **4** | 4 | **4** | $0$ |
| `f3` + `d1[0..3]` | $3 + 8 = 11$ | **$3 + 5 = 8$** | $3 + 8 = 11$ | **$3 + 5 = 8$** | **$-6$** |
| `f2` + `d0` + `u`/`u_hat` | $3 + 2 + 3 = 8$ | **$2 + 3 + 2 = 7$** | $3 + 4 + 3 = 10$ | **$2 + 5 + 2 = 9$** | **$-2$** |
| Scalare + împărțire finală $Y$ | $3 + 1 = 4$ | **3** | $3 + 3 = 6$ | **6** | **$-1$** |
| **Total produse / sens** | **43** | **34** | **47** | **39** | **$-17$** |
| **Inverse / sens (dus / retur)** | 3 / 3 | **3 / 3** | 4 / 3 | **4 / 3** | $0$ |

### 2.3. Algoritmul 2: Formularea proiectivă $w = b/a$ (elimină $f_3, d_1, f_2, d_0, u$ și $3$ inverse)

Împărțind identitatea exactă $u b + f_2 a = z^4 d_0$ la $a$ și notând $\tilde{w}(z) = b(z) \tilde{r}(z) \bmod z^6 = a_0 b / a \bmod z^6$, ecuațiile de ordin $z^2, z^3$ dau sistemul Hankel $2 \times 3$:
$$\tilde{u}_0 \tilde{w}_2 + \tilde{u}_1 \tilde{w}_1 + \tilde{u}_2 \tilde{w}_0 = 0, \qquad \tilde{u}_0 \tilde{w}_3 + \tilde{u}_1 \tilde{w}_2 + \tilde{u}_2 \tilde{w}_1 = 0.$$
Soluția sa canonică se calculează prin Karatsuba pe $(b_0 + \tilde{w}_1 z)(\tilde{w}_2 + \tilde{w}_3 z)$ în exact **$3$ produse** (pătratele $\tilde{w}_1^2, \tilde{w}_2^2$ sunt gratuite):
$$\tilde{u}_0 = \tilde{w}_1^2 + b_0 \tilde{w}_2, \qquad \tilde{u}_1 = \tilde{w}_1 \tilde{w}_2 + b_0 \tilde{w}_3, \qquad \tilde{u}_2 = \tilde{w}_2^2 + \tilde{w}_1 \tilde{w}_3.$$
Factorul proiectiv $\tilde{\lambda}$ (definit de $\tilde{u} = \tilde{\lambda} u$) satisface identitatea Frobenius remarcabilă:
$$\tilde{\lambda} = \left(\frac{\tilde{u}_0}{b_0}\right)^2 \implies b_0^2 \tilde{\lambda} = \tilde{u}_0^2,$$
ceea ce elimină complet inversarea lui $b_0$ și a lui $d_{1,0}$! Definind $\tilde{D} = [z^4, z^5](\tilde{u} \tilde{w})$ și $\tilde{E} = [z^6, z^7](\tilde{u} \tilde{r})$, ecuația transferului devine:
$$(b_0^2 \tilde{D}) \cdot Y \equiv (a_0 \tilde{u}_0^2) T + (b_0^2 \tilde{E}) \pmod{z^2}.$$
Cu $\tilde{r}_0 \dots \tilde{r}_7$ în $15$ produse ($7 + 1 + 3 + 4$) și $\tilde{w}_1 \dots \tilde{w}_5$ în $9$ produse (produs trunchiat $\bmod z^5$), Algoritmul 2 folosește **$41$ produse și $2$ inverse** la $m=18$, respectiv **$45$ produse și $2$ inverse** la dus ($42$ la retur) la $m=28$ — reducând totalul de inverse de la **$7$ la $4$** ($86$ produse, $4$ inverse). Deși are cu $3$ inverse mai puțin ($-306$ T/sens), cele $+13$ produse suplimentare ($+546$ T/sens) îl fac cu $240$ T/sens mai scump decât Algoritmul 1.

### 2.4. Algoritmul 3 (dublă secțiune Cartier fără $a_0^{-1}$) și Algoritmul 4 (blocul $\eta$ pe $a$ normalizat)

- **Algoritmul 3 ($0$ inverse pentru $a_0$):** Deoarece $a(z)^4 \equiv a_0^4 + a_1^4 z^4 \pmod{z^8}$ în caracteristică $2$, avem $a_0^8 / a(z) \equiv a(z) \cdot \sum_{k=0}^3 s_k^2 z^{2k} \pmod{z^8}$ cu $s_0 = a_0^3$, $s_1 = a_1 a_0^2$, $s_2 = a_2 a_0^2 + a_0 a_1^2$, $s_3 = a_3 a_0^2 + a_1^3$ ($6$ produse, $0$ inverse), urmat de $10$ produse pentru $a_0^8 r_{4..7}$ și $4$ pentru $a_0^8 \eta$: total **$20$ produse și $0$ inverse** (față de $16$ produse + $1$ invers în Algoritmul 1).
- **Algoritmul 4 (nucleu Cartier pe $\tilde{a}$ normalizat):** Dat fiind $c_1 \dots c_7$, calculul lui $\tilde{\eta} = [z^6, z^7](u / \tilde{a})$ costă exact **$1 + 3 + 4 + 4 = 12$ produse** (iar cu $u_0 = 1$ prin $\bar{u} = [1, c_1 + \delta_1, d_{1,0} r_0 + \sigma \tau]$, doar **$1 + 3 + 4 + 3 = 11$ produse**).

---

## 3. Obstrucția ascuțită și analiza tehnicilor cerute

### 3.1. De ce proiecțiile de urmă, convoluția aditivă și reasocierile Cartier nu pot elimina 32 de produse

1. **Proiecții de urmă și subcorpuri:** Pe toate cazurile active din ambele eșantioane (`102.492` la $m=18$, `64.863` la $m=28$), fiecare dintre cele $16$ cuvinte de intrare ($a_0 \dots a_7, b_0 \dots b_5, T_0, T_1$) și ieșirile ($Y_0, Y_1, \eta_0, \eta_1$) au rang $\mathbb{F}_2$ complet ($12/12$ biți) și nicio urmă $\operatorname{Tr}(c x)$ nu este constantă (singura constantă din toată instanța este $d_{0,0} = 1$ la $m=18$). Orice descompunere pe bază de urmă a unui produs peste $\mathbb{F}_{4096}$ este o descompunere $\mathbb{F}_2$-biliniară a aceleiași înmulțiri, deja optimizată la $42$ T în primitiva de referință `tensor_gf4096_42`.
2. **Convoluție aditivă (FFT Cantor / Gao–Mateer):** Peste $\mathbb{F}_{4096}$ ($|\mathbb{F}_{4096}| = 4096 \gg 8$), evaluarea–interpolarea Vandermonde atinge deja minimul exact Winograd $a + b - 1$ pentru toate produsele intermediare ($5$ pentru `d1`, $3$ pentru `d0`, $4$ pentru `eta`, $3$ pentru blocurile Toeplitz $2 \times 2$). FFT-ul aditiv operează pe subspații de dimensiune $2^k$, reducând doar adunările (care au cost $0$ T în modelul de porți) și crescând numărul de produse de câmp la $2^k \ge a + b - 1$.
3. **Reasocieri ale produsului trilinear $[z^6, z^7](u \cdot a \cdot R(z^2))$:**
   - $(a \cdot R(z^2)) \cdot u$ (Algoritmul 1): $4 + 8 + 4 = \mathbf{16}$ produse (intermediar de lungime $4$).
   - $(u \cdot a) \cdot R(z^2)$ (Bostan–Mori direct): $10 + 4 + 6 = 20$ produse (intermediar de lungime $8$).
   - $(u \cdot R(z^2)) \cdot a$: $4 + 7 + 9 = 20$ produse (sau $19$ cu $a_0 = 1$, intermediar de lungime $8$).
4. **Limitele exacte de rang biliniar:**
   - **Fasciculul liniar de ieșire $(T_0, T_1, a_6, a_7) \mapsto (Y_0, Y_1)$:** La $(a_0 \dots a_5, b_0 \dots b_5)$ generice, dependența de $(T_0, T_1, a_6, a_7)$ este exact
     $$\begin{pmatrix} Y_0 \\ Y_1 \end{pmatrix} = \begin{pmatrix} \gamma & 0 & \psi_0 & 0 \\ \gamma\delta & \gamma & \psi_1 & \psi_0 \end{pmatrix} \begin{pmatrix} T_0 \\ T_1 \\ a_6 \\ a_7 \end{pmatrix} + R(a_0 \dots a_5, b_0 \dots b_5),$$
     cu $\gamma = a_0/d_{0,0}$, $\gamma\delta = a_0(c_1 + d_{0,1}/d_{0,0})/d_{0,0}$, $\psi_0 = 1/(d_{1,0} d_{0,0})$, $\psi_1 = (\delta_1 + d_{0,1}/d_{0,0})/(d_{1,0} d_{0,0})$ algebric independenți (verificat numeric prin Jacobian nesingular peste $\mathbb{F}_{4096}$). Tensorul $4 \times 4 \times 2$ corespunzător are fasciculul regulat $(I_4, J_2(0) \oplus J_2(0))$ cu doi factori invarianți $(t^2, t^2)$ nepătratici-liberi; prin teorema exactă a lui Ja'Ja' (și verificat prin minorii $3 \times 3$ ai oricărei compresii $5 \times 5$), rangul său biliniar exact este **$4 + 2 = 6$**.
   - **Tensorii Cartier:** Fiecare bloc $2 \times 3$ superior-nul $\begin{pmatrix} x_2 & x_1 & 0 \\ x_3 & x_2 & x_1 \end{pmatrix}$ are spațiul $3$-dimensional de felii $\begin{pmatrix} \beta & \alpha & 0 \\ \gamma & \beta & \alpha \end{pmatrix}$ care conține o singură dreaptă de rang $1$ ($\alpha = \beta = 0$), deci rangul său exact este **$4$**. Blocul comun $4 \times 2$ pe $(c_1 \dots c_5) \times (s_1, s_2)$ are toate matricele de rang $1$ din span cu $\alpha_2^2 = 0 \implies \alpha_2 = 0$, deci rangul său exact este **$6$** ($+2$ pentru $s_3$ dă exact **$8$**).

### 3.2. Obstrucția de buget disjunct și obstrucția de lățime la $q = 889$

Conform contractului, eliminarea celor două intervenții din planul de referință `unroll = 2` ($88.022$ T) lasă baza fixă $85.962$ T și un buget maxim strict sub **`j.room4(889, 300) = 4.898,054259 T`** pentru **ambele** intervenții în **ambele** sensuri.

| Scenariu la $q = 889$ (`PROJECTED`, buget fix $85.962$ T + ambele intervenții) | $T_{\text{both}}$ intervenții | $T$ total înlocuire | Scor global | Marjă vs $300$ B |
|---|---:|---:|---:|---:|
| Referință `direct3` ($90$ produse, inverse gratuite) | $7.560$ | $93.522$ | $302,506164\text{ B}$ | $-2.661,946\text{ T}$ |
| Referință `direct3` ($90$ produse + $7$ inverse @ $102$ T) | $8.988$ | $94.950$ | $303,850595\text{ B}$ | $-4.089,946\text{ T}$ |
| **Algoritmul 1** ($73$ produse, inverse gratuite) | **$6.132$** | **$92.094$** | **$301,161733\text{ B}$** | **$-1.233,946\text{ T}$** |
| **Algoritmul 1** ($73$ produse + $7$ inverse @ $102$ T simetric) | $7.560$ | $93.522$ | $302,506164\text{ B}$ | $-2.661,946\text{ T}$ |
| **Algoritmul 1** (cuvinte: $73$ produse, $7$ inv. dus + $6$ inv. retur @ $102$ T) | $7.458$ | $93.420$ | $302,410133\text{ B}$ | $-2.559,946\text{ T}$ |
| **Algoritmul 1** ($73$ produse + $7$ inverse controlate @ $114$ T) | $7.728$ | $93.690$ | $302,664332\text{ B}$ | $-2.829,946\text{ T}$ |
| **Algoritmul 2** (proiectiv $w=b/a$, $86$ produse + $4$ inverse @ $102$ T) | $8.040$ | $94.002$ | $302,958073\text{ B}$ | $-3.141,946\text{ T}$ |
| **Algoritmul 3** (dublu Cartier fără $a_0^{-1}$ în Alg. 1: $81$ produse + $5$ inv.) | $7.824$ | $93.786$ | $302,754714\text{ B}$ | $-2.925,946\text{ T}$ |
| **Ținta `j.room4(889, 300)` (ambele intervenții, ambele sensuri)** | **$< 4.898,054$** | **$< 90.860,054$** | **$< 300,000000\text{ B}$** | **$0$** |

- **Reoptimizare asimetrică a întregului arbore (`unroll = 2`, $1.810.011$ forme):** înlocuind exact costurile pe sens ale nodurilor $k - i = 3$ cu Algoritmul 1 ($1.428$ T la $m = 18$, $1.638$ T la $m > 18$ fără inverse; $1.734$ T / $2.046$ T cu $102$ T/invers; $1.770$ T / $2.094$ T cu $114$ T/invers controlat), programarea dinamică elimină complet nodul mai scump $m = 28$ și păstrează **un singur** nod $t = 3$, exact $(18, 21, 22)$, dar rămâne strict peste $300$ B în toate variantele:
  - Doar produse (inverse gratuite): **$91.494$ T** ($300,596846\text{ B}$, deficit **$-633,946\text{ T}$**).
  - Produse + inverse necontrolate ($102$ T): **$92.106$ T** ($301,173031\text{ B}$, deficit **$-1.245,946\text{ T}$**).
  - Produse + inverse controlate ($114$ T): **$92.178$ T** ($301,240817\text{ B}$, deficit **$-1.317,946\text{ T}$**).
  - Pragul exact pentru a coborî sub $300$ B cu acest singur nod $(18, 21, 22)$ este cel mult **$1.111$ T/sens** (adică $\le 26$ produse cu inverse gratuite, sau $\le 19$ produse cu $3$ inverse @ $102$ T), față de $1.428$ T / $1.734$ T în Algoritmul 1.
- **Obstrucția de lățime la $q = 889$ ($36$ biți curați):** la frontiera dreaptă starea ocupă $852 + 1 = 853$ biți, lăsând exact $36$ biți curați ($3$ cuvinte). Un singur `ag.reciprocal` controlat utilizează toți cei $36$ biți ($6 + 12 + 6 + 12$), deci nici măcar un cuvânt intermediar ($d_1[0]$ sau $d_0[0]$) nu poate supraviețui peste o inversare fără împrumut din registre ocupate (precum în `borrow.py`) sau recomputare. Extinderea lățimii la $q = 901$ ($+1$ cuvânt) ridică scorul Algoritmului 1 (chiar fără inverse) de la $301,162\text{ B}$ la $308,778\text{ B}$ (rezerva `room4(901, 300)` devine negativă: $-2.945,268\text{ T}$), la $q = 913$ la $315,390\text{ B}$, iar la $q = 925$ la $322,023\text{ B}$.

---

## 4. Verificări exacte și amprente deterministe

Toate identitățile algebrice, numărătorile mecanice de produse/inverse (`FieldCounter`), inversibilitatea dus–întors, identitatea pe ramura dezactivată (`Y = T` inclusiv pentru cazurile $a_0 = 0$ sau $b_0 = 0$: $425/324$ la $m=18$ și $475/348$ la $m=28$), concordanța bit-cu-bit cu amprentele din `direct3.json`, genericitatea de rang binar ($12/12$ pe toate cele $16$ cuvinte, cu numărul de biți LSB nenuli $\approx 50\%$ pe toate cuvintele active), Jacobianul secant $4 \times 4$ nesingular ($\det = 1524$ la $m=18$ și $\det = 3014$ la $m=28$ în $\mathbb{F}_{4096}$) și reoptimizarea arborelui sunt verificate integral de [`check.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_project/check.py) pe toate cele $103.078$ de cazuri (`102.400 weighted + 14 historical + 664 directed`) din `site18.npy` și `site28.npy`:

| Poziție | Active (`weighted / hist / dir`) | Inactive | `alg1` (dus / retur) | `alg2` (dus / retur) | SHA-256 ieșire completă `Y` (toate $103.078$) |
|---|---:|---:|---|---|---|
| **$m = 18$** | $102.492$ (`102293 / 14 / 185`) | $586$ | `34 muls, 3 invs` / `34, 3` | `41, 2` / `41, 2` | `f6cb76f646f1583235bee4aace4bed167ff457be23282d6f33612d8b14c4b92f` |
| **$m = 28$** | $64.863$ (`64708 / 10 / 145`) | $38.215$ | `39 muls, 4 invs` / `39, 3` | `45, 2` / `42, 2` | `7a81c57b2c8e031fb07e69f6620b72bf9b3b2fe94556b4daefadfb8872c19dc8` |

Amprentele active compatibile cu `direct3.json` coincid exact pe toate cele $6$ perechi (poziție × cohortă):
- **$m = 18$**: `weighted = 62fa18b5c8ba6925f096931c8284b142fc26a543925f7733348d44ce3d6200d5`, `historical = 4091e09820425d785fc33544d8fa746a213f6f6c3681bb45bd84ce90e39fee7e`, `directed = 81f96eae5065163126c5c645878a85275eecf6731a39c54e99ba0da27dddb40a`.
- **$m = 28$**: `weighted = f6ddcf5c609868bf1b911d42f4113e70fcfdabdb1dab22f517ba7f23f065b266`, `historical = ffc91adce0784082106d976bd07d90cd1226db5e972371f80c91777eea0ae390`, `directed = 2cd2d8381e5467f084938bde8d295444991b0bfa8a6da6b3d32b7b50db615160`.

Rezultatele complete sunt consemnate determinist în [`receipt.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_project/receipt.json) și [`handoff.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_04/neon_project/handoff.json).

*(Notă: rezultatele sunt exclusiv la nivel de cuvinte, fără circuit de porți cuantic pentru transferul $t=3$; în consecință `complete_Q`, `HMR`, `charged_T`, `forward_T`, `return_T`, `peak_Q` și `net_saving` sunt `null`, iar `build` este `false`.)*
