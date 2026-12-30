# Raport de cercetare clean-sheet — Momente, matrice structurate, Padé look-ahead și reconstrucție Prony pentru DQI `<290B`

**Autor / Rol:** `neon_moments` (Consiliul clean-sheet DQI / 290B)  
**Instanță țintă:** Decodare de sindrom Reed–Solomon `[4095, 4025, 71]` peste $\mathbb{F}_{2^{12}} \cong \mathbb{F}_2[\alpha]/(\alpha^{12}+\alpha^6+\alpha^4+\alpha+1)$ (modul `0x1053`, $\alpha=2$), $n=70$ sindroame ($840$ qubiți), $\ell=35$ erori, $m=4095$ măști clasice $M_j \in \{0,1\}^{12}$, obiectiv strict sub `290,000,000,000` la zero erori de valoare și fază.  
**Artefacte în acest subdirector:** [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/REPORT.md), [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/SOURCES.json), [verify_moments_conjectures.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/verify_moments_conjectures.py) (Apache-2.0, stdlib Python, single-thread, `<50 MB` RSS).

> **Convenție de audit:** Separăm explicit **[LITERATURĂ]** (afirmații din cele 12 articole primare deschise integral în [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/SOURCES.json)), **[DERIVAT / VERIFIED]** (identități demonstrate algebric și testate exact), **[CONJECTURĂ]** (ipoteze speculative clean-sheet) și **[TEST NEGATIV / FALSIFICARE]**. Toate valorile numerice sunt etichetate `CERTIFIED`, `VERIFIED` sau `PROJECTED`. Nu s-a rulat verificatorul oficial, nu s-a citit/emis `.kmb` și nu s-a modificat niciun fișier din afara `neon_moments/`.

---

## Rezumat executiv

1. **Reformularea ca problemă de momente și cuadratură discretă.** Prin baza duală la urmă $(d_0,\dots,d_{11})$ a lui $\mathbb{F}_{2^{12}}/\mathbb{F}_2$, faza DQI se rescrie exact ca $\Phi(S) = \operatorname{Tr}_{\mathbb{F}_{2^{12}}/\mathbb{F}_2}(\mu(g))$ pentru funcționala $w$-atomică necunoscută $\mu = \sum_{r=1}^w (e_{j_r}x_r)\delta_{x_r}$ cu momente cunoscute $m_i = \mu(x^i) = S_i$ ($i=0,\dots,69$) și funcția clasică cunoscută $g(x_j) = x_j^{-1} f_j$ (`VERIFIED`).
2. **Ținta de buget și constrângerea entropică.** Față de reperul `CERTIFIED` `#76` ($Q=889$, $T=325{,}266.92$, scor `306.23B`, $R_0 = 1.1912604648115832$), sub `290B` cere `PROJECTED` $T < 308{,}026.26$ la $Q=889$ (sau $T < 326{,}109.75$ la $Q=864$, respectiv $T < 335{,}360.63$ la $Q=852$). Subspațiul valid de greutate $35$ are entropie ireductibilă $\log_2(\binom{4095}{35} 4095^{35}) \approx 707.0$ biți (`VERIFIED`), iar orice reprezentare nestructurată de tip $(\Lambda,\Omega)$ sau $(\Lambda, m_{0..34})$ umple toți cei $840$ de qubiți de intrare, lăsând $\le 48$ qubiți de lucru la $Q \le 889$.
3. **Cinci conjecturi clean-sheet (C1–C5) din 12 articole primare full-text.** Formulăm 5 rute complet distincte:
   - **C1 (aleasă pentru derivare și falsificare completă):** *P-fracție Kronecker–Magnus ne-normalizată in-place cu factorizare elementară în caracteristică 2* — o actualizare reversibilă exactă pe exact $70$ regiștri de câmp care elimină complet stocarea de cap normalizat și rezistă la orice pivot zero.
   - **C2:** *Flux birațional anti-diagonal Discrete-Time Toda / Rutishauser QD* pe frontiera de $70$ regiștri.
   - **C3:** *Eliminare Schur de rang de deplasare 2 pe matricea Hankel $35 \times 35$* ($\nabla_{Z,Z^T}$, $\nabla_{Z,Z_c^T}$, $\Delta_{Z,Z}$).
   - **C4:** *Evaluare directă a fazei în algebra cât Gorenstein $\mathcal{A}_\mu = \mathbb{F}[x]/(\Lambda)$: $\operatorname{Tr}(\mu(g \bmod \Lambda))$* fără căutare Chien și fără inversări Forney.
   - **C5 (țintă deschisă pentru runda 2):** *Actualizare ne-normalizată cu simetrie de retur / involuție și look-ahead complet ($d_t \ge 3$)* — dedusă din Trilema Spațiu–Timp–Pivot.
4. **Verdictul verificărilor și falsificărilor (`VERIFIED`).**
   - **C1** este **VERIFIED exact algebric** (0 eșecuri pe toate probele DQI $w_k^2$ testate și pe toate cazurile adversariale cu salturi $d_1 \in \{4,8\}$ și $w \in \{0,1,35\}$; restaurare bit-exactă fără bandă de istoric), **dar FALSIFICATĂ pentru `<290B`** din două motive independente: (i) cost $O(w^3)$ (`58,380` înmulțiri oblivious pe direcție $\implies \ge 4.90\text{M}$ T dus-întors, de $15\times$ peste buget) și (ii) coliziune de reversibilitate locală demonstrată explicit pe automatul oblivious `(zcount, mode)`.
   - **C2** este **FALSIFICATĂ decisiv**: pe `10,000` probe DQI $w_k^2$, triunghiul QD/Toda lovește un numitor zero în **`24.94%` dintre shot-uri (`2,494 / 10,000`)** (în acord cu legea exactă $1/4096$ per minor Hankel din `arXiv:1011.1760` Thm. `Hnr`), pe lângă taxa de $1{,}190$ împărțiri.
   - **C3** este **FALSIFICATĂ pe lățime**: demonstrăm algebric și verificăm exact că pentru $H \in \mathbb{F}^{35 \times 35}$, $\nabla_{Z,Z^T}$ păstrează rangul 2 sub complemente Schur dar are nucleu de dimensiune $35-k$ (cerând al treilea vector de frontieră $u^{(k)}$), iar operatorii inversabili $A+ZAZ$ și $ZA+AZ_c^T$ sar la rang 3 de la pasul 1; în toate cele trei variante, starea activă de la $k=2$ necesită $\ge 3 \times 33 = 99$ regiștri ($1{,}188$ qubiți $\gg 889$).
   - **C4** este **VERIFIED exact algebric** (`200/200` shot-uri DQI cu 0 erori de fază fără Chien și fără Forney), **dar FALSIFICATĂ pe produsul $Q^2 T$** în forma Paterson–Stockmeyer (necesită $\ge +420$ qubiți $\implies Q \ge 1{,}260$, penalizare $2.01\times$ la $Q^2$; iar varianta streaming $C_\Lambda$ la $Q \approx 852$ costă $140{,}875$ înmulțiri $\implies \ge 5.9\text{M}$ T).
   - **Avertisment cantitativ major de pivot-zero (`VERIFIED` + `arXiv:1011.1760`):** Minorii principali conducători $\Delta_k^{(0)}$ se anulează în **`0.80%` dintre shot-uri (`80 / 10,000`)** (predicție `1011.1760`: `0.755%`, adică $\sim 773$ shot-uri din $102{,}400$), iar salturile $d_t \ge 3$ ($\Delta_k = \Delta_{k+1} = 0$) apar cu probabilitate $\approx 31.05 / 4096^2 \approx 1.85 \times 10^{-6}$/shot, adică **$\approx 17.3\%$ șansă de cel puțin un shot cu $d_t \ge 3$ într-o rulare oficială de $102{,}400$ shot-uri** (și **$43.4\%$ în 3 rulări**). Orice schemă look-ahead limitată la $d_t \le 2$ fără fallback este structural vulnerabilă la zero-error verification.

---

## 1. Reformularea clean-sheet a problemei celor 70 de momente

**[LITERATURĂ]** Din secțiunea III.2 a `arXiv:2610.23832` (ec. 38–43) și contractul DQI (`verify_submission_dqi.py`, liniile 1–28):
- Câmpul este $\mathbb{F} = \mathbb{F}_{2^{12}}$ cu polinom primitiv $x^{12}+x^6+x^4+x+1$ (`0x1053`), generator $\alpha = 2$, $m = 4095$ puncte nenule $x_j = \alpha^j$.
- Intrarea cuantică sunt cele $n = 70$ sindroame ($840$ qubiți):
  $$S_i = \sum_{j=0}^{4094} e_j x_j^{i+1}, \qquad i = 0, \dots, 69, \qquad w = \operatorname{wt}(e) \le \ell = 35.$$
- Intrarea clasică sunt $4095$ măști independente $M_j \in \{0,1\}^{12}$. Trebuie restaurat $S$, resetat tot spațiul auxiliar la $\ket{0}$ și aplicată faza $(-1)^{\sum_j \operatorname{popcount}(e_j \land M_j)}$.
- Distribuția greutății $w$ este $v_w^2$ (vectorul propriu principal al matricei tridiagonale DQI $A$ cu $r = 2016$), având `VERIFIED` $\mathbb{E}[w] = 31.046737$, $\Pr[w=35] = 0.027666$, $\Pr[w < 19] = 3.47 \times 10^{-6}$.

**[DERIVAT / VERIFIED]** Fie $(d_0,\dots,d_{11})$ baza duală la urmă $\operatorname{Tr}_{\mathbb{F}_{2^{12}}/\mathbb{F}_2}(d_a \alpha^b) = \delta_{a,b}$. Asociem fiecărei măști clasice $M_j$ elementul $f_j = \sum_{a=0}^{11} (M_j)_a d_a \in \mathbb{F}$ și definim măsura discretă $w$-atomică și funcția clasică de test:
$$\mu := \sum_{r=1}^{w} (e_{j_r} x_r)\,\delta_{x_r}, \qquad m_i := \mu(x^i) = S_i \;\;(i=0,\dots,69), \qquad g(x_j) := x_j^{-1} f_j.$$
Atunci faza DQI exactă este o **evaluare de funcțională liniară (cuadratură)** pe funcția clasică $g$:
$$\Phi(S) = \sum_{r=1}^{w} \operatorname{popcount}(e_{j_r} \land M_{j_r}) \bmod 2 = \operatorname{Tr}_{\mathbb{F}_{2^{12}}/\mathbb{F}_2}\!\bigl(\mu(g)\bigr).$$
Funcția generatoare a momentelor $M(z) = \sum_{i=0}^{\infty} m_i z^i \in \mathbb{F}[[z]]$ este o fracție rațională exactă de ordin $w \le 35$:
$$M(z) = \sum_{r=1}^{w} \frac{e_{j_r} x_r}{1 - x_r z} = \frac{\Omega(z)}{\sigma(z)}, \qquad x^{-1} M(x^{-1}) = \sum_{i=0}^{\infty} m_i x^{-(i+1)} = \frac{\widetilde{\Omega}(x)}{\Lambda(x)},$$
unde $\Lambda(x) = \prod_{r=1}^w (x - x_r)$ este locatorul monic de grad $w$ și $\widetilde{\Omega}(x)$ are grad $< w$, cu reziduuri Forney $\widetilde{\Omega}(x_r) / \Lambda'(x_r) = e_{j_r} x_r$.

**Pragul entropic și bugetul `<290B`:**
- `CERTIFIED`: `#76` are $Q = 889$, $T = 325{,}266.923695$, scor `306,231,705,417.759`.
- `VERIFIED`: $R_0 = 1.1912604648115832$. Numărul de erori valide de greutate $35$ este $\binom{4095}{35} 4095^{35}$, cu entropie $\log_2 \approx 707.0$ biți. Orice pereche necompresată $(\Lambda, \Omega)$ sau $(\Lambda, m_{0..34})$ consumă $2 \times 35 \times 12 = 840$ qubiți — adică **100% din intrarea de 840 de qubiți**.
- `PROJECTED`: Sub `290B`, bugetul total $T$ (dus + retur + cleanup) este:
  - $Q=852$ ($+1$ registru de câmp): $T < 335{,}360.63$ ($\approx 3{,}990$ `mul12` pe direcție la $42$ T/`mul12`, fără overhead de control);
  - $Q=864$ ($+2$ regiștri): $T < 326{,}109.75$;
  - $Q=876$ ($+3$ regiștri): $T < 317{,}236$;
  - $Q=889$ ($+49$ qubiți): $T < 308{,}026.26$ ($\approx 3{,}666$ `mul12` pe direcție la $42$ T/`mul12`).

---

## 2. Sinteză din cele 12 surse primare full-text

Toate cele 12 surse din [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/SOURCES.json) au fost deschise la nivel de text integral LaTeX (arXiv `/e-print/`), nu doar rezumat.

| Sursă (full-text) | Secțiune / Teoremă / Ecuație inspectată | Pasul matematic transferabil în analiza noastră |
|---|---|---|
| `arXiv:2610.23832v2` | Sec. III.2, ec. (38)–(43) (`eq:dqi_weight_matrix`, `eq:dqi_score`) | Fixează contractul MBUC, distribuția $w_k^2$ și penalizarea $Q^2 T$. |
| Pozza–Pranić `1903.11395v3` | Sec. 3 (`thm:exist:wop`), Sec. 4–5 (`eq:mtx:form`), Sec. 7 (`algo:look:Lanczos`) | FOP ne-quasi-definite, salturi Kronecker pe $\Delta_k=0$ și cuadratura Gauss $\mu(g) = \nu_0 e_1^T g(T_w) e_{\nu(1)}$. |
| Bostan et al. `1703.03734v1` | Sec. 4.2 (`prop:redHank`), Sec. 6.2 (Fig. 1 `largestrec`, `lem:largest_rec`) | Operatori de deplasare Hankel $\nabla_{Z,Z^T}$ + vector de frontieră $u^T=e_m^T A$ în complementele Schur $\to$ bariera de lățime C3. |
| Craciun–Sarkar `2611.41755v1` | Sec. 4.1 (`lem:hankel-displacement`), Sec. 5.1 (`lem:levinson-residual-invertibility`, `thm:generalized-levinson-algorithm`) | Deplasarea $A - ZAZ$ de rang $\le 2$ peste inele comutative și condițiile de inversabilitate ale submatricelor conducătoare. |
| Beckermann–Derevyagin–Zhedanov `0908.3381v2` | Sec. 2.1 (`PadeInt`, `CF`, `Weyl1`), Sec. 4.1 (`LU`, `Chr`) | Fracții continue ne-normalizate și Padé multipunct; clarifică obstrucția dintre date mod $z^{70}$ și interpolare în puncte distincte. |
| Mourrain `1609.05720v3` | Sec. 2.1.3 (`eq:dualiny`), Sec. 4.2 (`eq:HankelMult`, `prop:geneigen`), Sec. 5.2 (`algo:orthobasis`) | Dualitatea Z-transform în caracteristică pozitivă și algebra Gorenstein $\mathcal{A}_\mu = \mathbb{F}[x]/(\Lambda) \to$ Conjectura C4. |
| Stampfer–Plonka `1901.08778v2` | Sec. 3 (`GPM`, `2stern`, `th_spectral_mapping`, `GOProM`) | Prony bazat pe operatori generali $A$ și aplicații spectrale $\varphi(A) \to$ condiția de ieșire pentru C4. |
| Garcia Armas–Ghorpade–Ram `1011.1760v1` | Sec. 3 (`bez`, `barnett`), Sec. 5 (`Hnr` ec. `Nnrq`, `lem2_1`) | Congruența Bezoutian–Hankel și legea exactă $\Pr[\det H_k = 0] = 1/q$ peste $\mathbb{F}_q \to$ ratele exacte de pivot-zero din C1/C2/C5. |
| Casacuberta–Kyng `2106.09830v2` | Sec. 4 (`eq:blockh`), Sec. 5 (`thm:kkm79`, `def:operator`, `3.4`) | Inversarea matricelor cu rang mic de deplasare peste câmpuri finite și dependența de profilul generic de rang. |
| Brunie–Saux Picart `cs/0612119v2` | Sec. 2.1 (`relbezout`), Sec. 3.1 (`transitmat1`–`transitmat2`), Sec. 4.1 (`linkssrtop`) | Subrezultanți simetrici fraction-free și matrici de tranziție peste blocuri $(\alpha,\beta)$-defective (fără normalizare monică). |
| Spicer–Nijhoff–van der Kamp `1005.0482v2` | Sec. 2 (`eq:genLP`–`eq:standh`), Sec. 2.1 (`slax`, `eq:QDa`–`eq:QDb`) | Identitatea biliniară Toda Hankel (cu pătratul gratis în char 2!) și perechea Lax birațională QD $\to$ Conjectura C2. |
| Giorgi–Grenet–Roche `2002.10304v3` | Sec. 2.2 (`lem:inplace-inv`, `alg:inplace-inversion`, `thm:inplace-inversion`) | Inversarea in-place de serii cu $O(1)$ spațiu extra (dar cu intrare read-only $= 2L$) vs factorizarea noastră pe un singur tablou ($= L$). |

---

## 3. Cinci conjecturi clean-sheet falsificabile (C1–C5)

Distinguem clar: **baza publicată** provine din tabelul de mai sus; **construcțiile de stare reversibilă, reducerile în caracteristică 2 și analizele de obstrucție** sunt derivările și conjecturile noastre speculative.

1. **[CONJECTURĂ C1 — Aleasă pentru derivare/falsificare completă] Fluxul in-place ne-normalizat P-fracție Kronecker–Magnus în caracteristică 2.**  
   Înlocuim starea de $140$ regiștri din EEA/BM cu o bijecție exactă pe exact **$70$ regiștri** $R[0..69]$: seria $F_0(z) = \sum_{i=0}^{69} m_i z^i$ este transformată in-place în blocurile concatenate $[0^{d_1-1}, P_1(z), \dots, 0^{d_s-1}, P_s(z), 0^{70-2w}]$, unde fiecare cât $P_t(z) = z^{d_t} q_t(z^{-1})$ păstrează coeficientul conducător nenul ne-normalizat $P_t(0) \neq 0$, iar cei $d_t-1$ zerouri din față delimitează singuri gradul $d_t$. Fiecare inversare $F_t \mapsto F_t^{-1} \pmod{z^{L_t}}$ se face **pe un singur tablou** printr-o involuție nou derivată de factorizare elementară în char 2. *Predicție falsificabilă:* atinge lățime aproape minimă și $0\%$ erori pe pivoți zero, dar costul $O(w^3)$ și controlul oblivious vor bloca ținta `<290B`.

2. **[CONJECTURĂ C2] Fluxul birațional anti-diagonal Discrete-Time Toda / Rutishauser QD.**  
   Din perechea Lax birațională `1005.0482` (`eq:QDa`–`eq:QDb`), măturăm tabelul QD de-a lungul anti-diagonalei de lungime $70$ cu $O(1)$ scalari auxiliari, ajungând la matricea Jacobi izospectrală $J_w^{(69-w)}$ (asociată măsurii translatate $x^{69-w}\mu$, care are **exact același** polinom caracteristic $\Lambda(x)$ deoarece $x_r \neq 0$). În char 2, termenul pătratic din ecuația Toda `eq:standh` costă `0` T (CNOT-uri pure). *Predicție falsificabilă:* lățime $Q \approx 864$–$876$ și doar $1{,}190$ celule rombice, dar va fi falsificată de (a) rata catastrofală de anulare a minorilor Hankel în întreg triunghiul QD ($\approx 25\%$) și (b) cele $1{,}190$ de împărțiri de câmp.

3. **[CONJECTURĂ C3] Eliminare Schur de rang de deplasare 2 pe matricea Hankel $35 \times 35$.**  
   Din `1703.03734`, `2611.41755` și `2106.09830`, matricea $H = (m_{i+j})_{0\le i,j<35}$ are rang de deplasare $2$ (generatori de lungime $2 \times 35 = 70$). Dacă rangul $2$ ar rămâne invariant și inversabil sub complementele Schur, eliminarea $LDL^T$ ar rula în $O(w^2)$ pe $70$ regiștri. *Predicție falsificabilă:* pentru operatorii inversabili ($A+ZAZ$ și $ZA+AZ_c^T$), rangul sare la $3$ la pasul $1$, iar pentru operatorul cu rang invariant ($ZA+AZ^T$), nucleul de dimensiune $35-k$ forțează vectorul de frontieră $u^{(k)}$ (`1703.03734` Alg. `largestrec`), ridicând lățimea activă la $\ge 3(35-k) = 99$ regiștri ($1{,}188$ qubiți) încă de la $k=2$.

4. **[CONJECTURĂ C4] Evaluarea directă a fazei $\operatorname{Tr}(\mu(g \bmod \Lambda))$ în algebra Gorenstein $\mathcal{A}_\mu$ (fără Chien și fără Forney).**  
   Din Mourrain `1609.05720` (Sec. 2.1.3 & 4.2) și Pozza–Pranić `1903.11395` (`eq:mtx:form`), faza DQI se obține direct ca $\operatorname{Tr}(\sum_{i=0}^{w-1} r_i m_i)$ cu $r(x) = g(x) \bmod \Lambda(x)$, unde $g(x) = \sum_{k=0}^{4094} c_k x^k$ este calculat pur clasic prin DFT peste $\mathbb{F}_{2^{12}}^\times$. Combinând ridicări la pătrat Frobenius de cost `0` T ($x^{64}, x^{128}, x^{256}, x^{512} \bmod \Lambda$) cu Paterson–Stockmeyer ($8 \times 8$) și produse polinomiale de grad $35$ prin evaluare în $70$ puncte clasice (`70` `mul12` per produs, `0` T pentru evaluare/interpolare), faza ar costa doar $\sim 2{,}200$–$3{,}300$ `mul12` fără căutare Chien. *Predicție falsificabilă:* blocată de obstrucția entropică — stocarea chiar și a unui singur polinom intermediar $Q(x) = x^{64} \bmod \Lambda$ peste cei $840$ qubiți ocupați de $(\Lambda, m_{0..34})$ urcă $Q \ge 1{,}260$ (factor $2.01\times$ la $Q^2$), iar streaming-ul fără spațiu extra cu matricea companion $C_\Lambda$ costă $140{,}875$ `mul12`.

5. **[CONJECTURĂ C5 — Speculativă / Deschisă pentru Runda 2] Principiul involuției ne-normalizate și al simetriei de retur.**  
   Din `../RESULTS.md`, reperul `#76` plătește `+18,949.88 T/shot` exclusiv ca asimetrie de retur (`retur - dus`), iar eliminarea acestei asimetrii la $Q=889$ ar coborî $T$ la `306,317 < 308,026` (sub `290B`); similar, coborârea $Q$ la $865$ ar trece sub `290B` chiar la $T$ curent. Conjectura C5 propune că singura fereastră clean-sheet sub `290B` necesită o actualizare de stare pe $70 + O(1)$ regiștri care combină simultan: (i) complexitate $O(w^2)$ ($\le 1{,}500$–$2{,}000$ `mul12`/direcție), (ii) lipsa capetelor normalizate (reducând asimetria de retur prin operatori auto-inversi sau cu cost simetric) și (iii) tratare exactă obligatorie a salturilor $d_t \ge 3$ (nu doar $d_t \le 2$).

---

## 4. Derivarea și falsificarea completă a Conjecturii C1: Actualizarea reversibilă exactă fără stocare de cap normalizat

### 4.1. Construcția exactă a stării pe 70 regiștri `[DERIVAT / VERIFIED]`

Pornim de la $F_0(z) = \sum_{i=0}^{69} m_i z^i \in \mathbb{F}[[z]]/(z^{70})$ în regiștrii $R[0..69]$. Pentru un sindrom valid cu $w \le 35$, $x^{-1} M(x^{-1}) = \widetilde{\Omega}(x)/\Lambda(x)$ are dezvoltarea unică în fracție continuă de polinoame (Magnus P-fracție / algoritmul lui Euclid ne-normalizat):
$$\frac{\widetilde{\Omega}(x)}{\Lambda(x)} = \cfrac{1}{q_1(x) + \cfrac{1}{q_2(x) + \ddots + \cfrac{1}{q_s(x)}}}, \qquad \deg q_t = d_t \ge 1, \quad \sum_{t=1}^{s} d_t = w \le 35,$$
unde **niciun $q_t(x)$ nu este normalizat la monic** ($\operatorname{lc}(q_t) \neq 0$ poartă direct pivotul).

**Pasul $t$ al actualizării reversibile in-place:**
Fie cursorul curent $\text{pos}_t = 2\sum_{r=1}^{t-1} d_r$, iar $R[\text{pos}_t..69]$ conține coada curentă $F_{t-1}(z) \pmod{z^{70-\text{pos}_t}}$.
1. Dacă $F_{t-1} \equiv 0$, stop; toți cei $70 - 2w$ regiștri finali sunt deja `0`.
2. Altfel, fie $z_t = \operatorname{val}(F_{t-1}) \ge 0$ numărul de zerouri de la începutul lui $F_{t-1}$, și definim gradul de salt $d_t := z_t + 1 \ge 1$. Atunci $R[\text{pos}_t \dots \text{pos}_t + d_t - 2] = 0$, iar $R[\text{pos}_t + d_t - 1] \neq 0$.
3. Aplicăm **in-place** involuția de inversare de serii de puteri $G_t(z) = \widetilde{F}_{t-1}(z)^{-1} \pmod{z^{L_t}}$ pe felia $R[\text{pos}_t + d_t - 1 \dots 69]$ de lungime $L_t = 70 - \text{pos}_t - d_t + 1$:
   $$G_t(z) = \underbrace{g_{t,0} + g_{t,1} z + \dots + g_{t,d_t} z^{d_t}}_{P_t(z) = z^{d_t} q_t(z^{-1}),\; g_{t,0} \neq 0} + z^{d_t+1}\, F_t(z).$$
4. Avansăm cursorul la $\text{pos}_{t+1} = \text{pos}_t + 2 d_t$.

**Teoremă 1 (`VERIFIED` algebric și numeric):**
1. *Conservarea exactă a lățimii:* $(d_t - 1) + (d_t + 1) + (70 - \text{pos}_t - 2 d_t) = 70 - \text{pos}_t$. Nu se alocă niciun registru pentru polinoame auxiliare și niciun registru pentru capete normalizate.
2. *Bijecție exactă fără istoric extern:* Deoarece $g_{t,0} = (F_{t-1}[d_t-1])^{-1} \neq 0$, starea finală $R[0..69]$ are forma unică $[0^{d_1-1}, P_1, 0^{d_2-1}, P_2, \dots, 0^{d_s-1}, P_s, 0^{70-2w}]$. Citind de la stânga la dreapta doar $R[0..69]$, primul element nenul din fiecare bloc determină univoc $d_t$ și poziția de start $\text{pos}_t + d_t - 1$; aplicarea acelorași involuții în ordine inversă restaurează $S_0,\dots,S_{69}$ bit cu bit.
3. *Imunitate completă la pivoți zero:* Orice secvență de minori Hankel nuli $\Delta_k = \dots = \Delta_{k+d-2} = 0$ produce pur și simplu $d_t = d$ (un bloc de $d-1$ zerouri urmat de un polinom ne-normalizat $P_t$ de grad $d$), fără nicio împărțire prin zero.

### 4.2. Involuția in-place de inversare de serii pe un singur tablou în caracteristică 2 `[DERIVAT / VERIFIED]`

Spre deosebire de `arXiv:2002.10304` (Alg. `alg:inplace-inversion`), care menține intrarea $F$ read-only și scrie $G = F^{-1}$ într-un al doilea tablou ($2L$ regiștri), derivăm o **inversare reversibilă pe un singur tablou** de lungime $L$ cu doar $O(1)$ scalari auxiliari, specifică caracteristicii 2:
Fie $F(z) = f_0 + f_1 z + \dots + f_{L-1} z^{L-1}$ ($f_0 \neq 0$) stocat în $A[0..L-1]$:
1. $A[0] \leftarrow f_0^{-1}$ (involuție pe $1$ registru); pentru $i = 1 \dots L-1$: $A[i] \leftarrow f_0^{-1} A[i]$. Acum $A[1..L-1]$ reprezintă $a(z)$ cu $F/f_0 = 1 + a(z)$.
2. **Factorizare elementară înainte** ($k = 1, \dots, \lfloor (L-1)/2 \rfloor$): la pasul $k$, $A[1..k-1]$ au fost eliminați logic (păstrând factorii $c_1, \dots, c_{k-1}$), iar $c_k := A[k]$. Înmulțind cu $(1 + c_k z^k)$:
   - Pentru $i = L-1$ descrescător la $2k+1$: $A[i] \leftarrow A[i] \oplus c_k \cdot A[i-k]$ ($1$ `mul12`).
   - Pentru $i = 2k$: $A[2k] \leftarrow A[2k] \oplus c_k^2$ (**`0` Toffoli în $\mathbb{F}_{2^{12}}$ — CNOT-uri pure!**).  
   După această trecere, $A[1..L-1]$ stochează factorizarea exactă $(F/f_0)^{-1} \equiv \prod_{k=1}^{L-1} (1 + c_k z^k) \pmod{z^L}$.
3. **Expandare in-place înapoi** ($k = \lfloor (L-1)/2 \rfloor$ descrescător la $1$): pentru $i = L-1$ descrescător la $2k+1$, $A[i] \leftarrow A[i] \oplus c_k \cdot A[i-k]$ (termenul $2k$ nu apare deoarece $p_k$ din produsul factorilor $j > k$ este $0$).
4. Scalare finală: pentru $i = 1 \dots L-1$, $A[i] \leftarrow f_0^{-1} A[i]$.

**Bilanț aritmetic exact al unei inversări de lungime $L$ (`VERIFIED`):**
$$M(L) = 2(L-1) + 2\sum_{k=1}^{\lfloor (L-1)/2 \rfloor} (L - 1 - 2k) = \frac{L^2}{2} + O(L) \text{ `mul12`}, \quad \left\lfloor \frac{L-1}{2} \right\rfloor \text{ pătrate gratis}, \quad 1 \text{ inversare}.$$

### 4.3. Auditul complet al riscurilor (Lățime, Pivot-Zero, Cleanup, Cost) și Falsificarea C1 pentru `<290B`

1. **Lățime ($Q$):**
   - *Ne-oblivious (control clasic al salturilor — ilegal cuantic fără ramificare!):* $840$ (registru $R$) $+$ $12$–$24$ (scratch scalari pentru `mul12`/`inv12`) $= \mathbf{852\text{–}864}$ qubiți.
   - *Oblivious (fără ramificare cuantică liberă, contract `BRIEF.md`):* necesită biți de declanșare sau contor de salt. Dacă se stochează câte $1$ bit de declanșare per poziție $p \in \{0..68\}$, lățimea urcă la $840 + 69 + 24 = \mathbf{933 > 889}$ qubiți (penalizare $+10\%$ la $Q^2$).
2. **Risc de pivot-zero:** **ZERO erori** (`VERIFIED` pe toate cele `579/579` shot-uri DQI testate de scriptul salvat — incluzând toate cele `80/80` shot-uri cu minor principal conducător nul din `10,000` probe — și pe `5/5` cazuri adversariale, inclusiv $d_1=4$ și $d_1=8$).
3. **Risc de cleanup și obstrucție de reversibilitate locală (`VERIFIED` cu martor explicit):**
   Un automat oblivious minimal `(zcount, mode)` de $7$ qubiți (care numără zerourile de început în `mode=0`, declanșează inversarea la $R[p] \neq 0$ trecând în `mode=1`, apoi decrementează `zcount` de-a lungul celor $d_t$ coeficienți ai lui $P_t$) **NU este local reversibil**. [verify_moments_conjectures.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/verify_moments_conjectures.py) construiește martorul explicit de coliziune:
   - Starea B înainte de pasul $p$: `(mode=0, zcount=1, R[p]=0x123)` $\to$ inversează `R[p]`, ajunge la `(mode=1, zcount=2, R'[p]=0x94a)`.
   - Starea C înainte de pasul $p$: `(mode=1, zcount=3, R[p]=0x94a)` $\to$ lasă `R[p]` neschimbat, ajunge la **exact aceeași** stare `(mode=1, zcount=2, R'[p]=0x94a)`.
   Prin urmare, curățarea lui `(zcount, mode)` fără a păstra cei $69$ de biți de declanșare impune fie citiri cuantice adresate înapoi pe $R[0..p-1]$, fie recalculare costisitoare. În plus, orice produs temporar din `inplace_inv_char2` șters prin HMR ar acumula semne de fază ce trebuie rambursate la fiecare din cele $58{,}380$ de înmulțiri.
4. **Falsificare cantitativă pe porți (`VERIFIED` + `PROJECTED`):**
   - Într-un circuit oblivious fără ramificare pe $d_t$, inversarea controlată trebuie rulată la toate cele $69$ poziții $p = 0,\dots,68$ ($L = 70,\dots,2$):
     $$M_{\text{obliv}}^{\text{dus}} = \mathbf{58{,}380\text{ `mul12`}}, \quad 1{,}190\text{ pătrate gratis}, \quad 69\text{ inversări}.$$
   - Chiar la limita inferioară biliniară demonstrată de `42 T / mul12` (`F-DQI-05`) și ignorând complet costul controlului și al inversărilor, doar trecerea înainte costă $\ge 58{,}380 \times 42 = \mathbf{2{,}451{,}960\text{ T}}$ ($\ge \mathbf{4{,}903{,}920\text{ T}}$ dus-întors) — de **$15.9\times$ peste** limita `<308,026 T` la $Q=889$ (și de $14.6\times$ peste `<335,361 T` la $Q=852$).
   - Chiar și varianta ne-sigură care rulează doar pozițiile pare ($d_t = 1$ generic, $L = 70, 68, \dots, 2$) costă `29,820` `mul12` pe direcție ($\ge \mathbf{2{,}504{,}880\text{ T}}$ dus-întors, de $7.5\times$ peste buget) și eșuează pe `0.80%` dintre shot-uri (`80 / 10,000`).

**Concluzie C1:** Derivarea demonstrează constructiv că o stare reversibilă pe $70$ regiștri fără capete normalizate și cu imunitate totală la pivoți zero **există**, dar varianta pură bazată pe inversarea completă a cozii de serie $F_t(z)^{-1} \pmod{z^{L_t}}$ este **falsificată decisiv** pentru `<290B` de complexitatea cubică $O(w^3)$ și coliziunea automatului local.

---

## 5. Rezultate experimentale `VERIFIED` și tabel de falsificare (C1–C5)

Rezultatele din rularea [verify_moments_conjectures.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/clean_sheet_290/neon_moments/verify_moments_conjectures.py) peste distribuția exactă DQI $w_k^2$ ($\mathbb{E}[w]=31.046737$, $\Pr[w=35]=0.027666$, `0x1053`, $\alpha=2$):

- **C1 (P-fracție in-place, `VERIFIED`):** `579 / 579` shot-uri DQI trecute exact (primele `500` de shot-uri $+$ toate cele `80 / 80` shot-uri cu minor principal conducător nul întâlnite în `10,000` de probe; histogramă salturi `{1: 17786, 2: 80}`) $+$ `5 / 5` cazuri adversariale (`w=0`, `w=1`, `w=35`, `forced_jump_d1=4`, `forced_jump_d1=8`). Restaurare bit-exactă $R \to S$ cu `0` erori și `0` biți de istoric extern. Medie activă pe primele `500` shot-uri: `29,712.70` `mul12` dus (`586.54` pătrate gratis, `30.95` inversări); worst-case oblivious `58,380` `mul12` dus (`>= 4.90M T` dus-întors, `PROJECTED`).
- **C2 (QD / Toda anti-diagonal, `VERIFIED`):** Pe `10,000` shot-uri DQI $w_k^2$:
  - Rată anulare minor principal conducător $\Delta_k^{(0)}=0$: **`80 / 10,000 = 0.80%`** (predicția `1011.1760` Thm. `Hnr`: $1 - (1 - 1/4096)^{31.05} = 0.755\%$).
  - Rată blocare în triunghiul QD/Toda complet: **`2,494 / 10,000 = 24.94%`** (predicție teoretică pe $1{,}190$ celule: $1 - (1 - 1/4096)^{1190} = 25.2\%$).
- **C3 (Rang de deplasare Hankel $35 \times 35$ sub complemente Schur, `VERIFIED`):**
  - Pasul $k=0$ ($35 \times 35$): $\operatorname{rank}(H+ZHZ)=2$, $\operatorname{rank}(ZH+HZ^T)=2$, $\operatorname{rank}(ZH+HZ_c^T)=2$.
  - Pașii $k=1,2,3,4$: $\operatorname{rank}(S^{(k)}+ZS^{(k)}Z)=3$, $\operatorname{rank}(ZS^{(k)}+S^{(k)}Z^T)=2$ (dar nucleu $(35-k)$-dim $\implies$ necesită vectorul de frontieră $u^{(k)}$), $\operatorname{rank}(ZS^{(k)}+S^{(k)}Z_c^T)=3$ (deoarece $Z_c^T - Z^T = e_{n-1}e_0^T$ are rang $1$). Lățime activă $\ge 3(35-k) = 99$ regiștri ($1{,}188$ qubiți la $k=2$).
- **C4 (Evaluare directă de fază $\operatorname{Tr}(\mu(g \bmod \Lambda))$, `VERIFIED`):** `200 / 200` shot-uri DQI cu măști aleatoare de $4095$ simboluri au reprodus bitul exact de fază fără căutare Chien și fără Forney.

| Conjectură | Statut | Lățime ($Q$) | Cost (`PROJECTED`) | Pivot-zero (`VERIFIED`) | Primul mod exact de eșec (First Failure Mode) | Pas lipsă / Condiție de ieșire (Exit Condition) |
|---|---|---|---|---|---|---|
| **C1** P-fracție in-place char-2 | **VERIFIED** algebric, **FALSIFICATĂ** `<290B` | `852–864` (ne-obliv.) / `>=933` (obliv. 69 biți) | `>=4.90M T` dus-întors (`58,380` mul/sens) | `0 / 584` (`80/80` singulare + `5/5` advers.) | Complexitate $O(w^3)$ din inversarea completă a cozii la fiecare pas + coliziune locală `(zcount, mode)`. | Închisă pe baza de serii de puteri; se redeschide doar dacă există o actualizare $O(L)$ a cozii pe un singur tablou de $70$ regiștri. |
| **C2** Toda / QD anti-diagonal | **FALSIFICATĂ** | `864–876` (fără look-ahead) | `~140k–600k T` (`1,190` divizări/sens) | **`24.94%`** (`2,494/10,000`) | Aproape 1 din 4 shot-uri anulează un minor deplasat $\Delta_k^{(m)}=0$ în triunghiul QD; $1{,}190$ divizări. | Închisă definitiv fără bloc-look-ahead 2D (care ar sparge lățimea $Q \le 889$). |
| **C3** Hankel Schur rang deplasare 2 | **FALSIFICATĂ** | **`>=1,188`** ($99$ regiștri la $k=2$) | $O(w^2)$ (irelevant la $Q^2$ dublat) | `0.80%` pe minori conducători (`80/10,000`) | Operatorii inversabili ($A+ZAZ$, $ZA+AZ_c^T$) sar la rang $3$; $ZA+AZ^T$ cere vectorul $u^{(k)} \implies \ge 3(35-k)$ regiștri. | Închisă pentru eliminarea Schur pe matricea $35 \times 35$; necesită comprimare sub $70$ regiștri fără vector de frontieră. |
| **C4** Fază directă $\operatorname{Tr}(\mu(g \bmod \Lambda))$ | **VERIFIED** exact, **FALSIFICATĂ** pe $Q^2 T$ | **`>=1,260`** (Paterson-Stockmeyer) sau `~852` (streaming) | `~180k–280k T` (PS) sau `>=5.9M T` (streaming) | `0 / 200` (după $\Lambda$) | Bariera entropică de $707$ biți: $(\Lambda, m_{0..34})$ umple $840$ qubiți; un singur polinom $x^V \bmod \Lambda$ adaugă $+420$ qubiți ($2.01\times$ la $Q^2$). | Doar dacă se descoperă un operator spectral rar $\varphi(C_\Lambda)$ (`1901.08778`) evaluabil cu $\le 2$ regiștri auxiliari în $\le 1{,}000$ `mul12`. |
| **C5** Bloc ne-normalizat cu involuție / simetrie retur | **CONJECTURĂ** deschisă | Țintă `864–876` (sau `<=889` cu retur simetric) | Țintă `<308k–326k T` total | Obligatoriu `0` la $d_t \ge 3$ (`17.3%` în 102.4k!) | Nicio construcție $O(w^2)$ pe $70+O(1)$ regiștri cu involuție și $d_t \ge 3$ exact nu a fost încă derivată. | Condiție de intrare Runda 2: derivare explicită a unei tranziții $O(w^2)$ fără cap normalizat, exactă pentru $d_t \ge 3$, cu audit de `<=876` qubiți. |

---

## 6. Comparație explicită cu barierele vechi (`../RESULTS.md` și `05_BIBLIORAFT_ESECURI_SI_TEORII.md` Partea II)

Compararea ideilor noastre clean-sheet cu arhivele istorice (inspectate abia după derivarea conjecturilor C1–C5) arată o complementaritate clară și zero suprapunere cu direcțiile deja blocate:

1. **Ortogonalitate față de căutările locale epuizate (`F-DQI-01..06`):** Nu atingem permutările Chien (`F-DQI-01`), căutarea `inv6`/`mul16`/`mul12`/`aligned166` (`F-DQI-02..05`) sau caching-ul pe șasiul fix `#47/#55` (`F-DQI-06`). Conjectura C4 înlocuiește structural întreaga fază Chien+Forney, iar bariera sa este o teoremă de entropie/lățime ($+420$ qubiți), nu o barieră Griesmer pe permutări.
2. **Distincție clară față de `F-DQI-08` (`BM`, `riBM`, `Half-GCD`, `d=1` Thiele, `Residue`):**
   - `C1` nu este `d=1` Thiele (care folosește diferențe reciproce în puncte distincte sau împărțiri scalare per celulă) și nu este EEA/BM de $140$ regiștri; `C1` dovedește că reprezentarea în $70$ regiștri fără capete normalizate există exact pentru serii mod $z^{70}$, dar plătește $O(w^3)$ tocmai pentru că evită al doilea registru de polinom.
   - `C2` (QD/Toda) și `C3` (Hankel displacement Schur) nu au fost analizate în `F-DQI-08`; ambele primesc acum dovezi cantitative independente de eșec (`24.94%` blocare QD și `1,188` qubiți rang-3 Schur).
3. **Lumină algebrică nouă asupra `F-DQI-10`, `F-DQI-11` și `../RESULTS.md` Pista 3–4:**
   - Din `arXiv:1011.1760` (Thm. `Hnr` & Lemma `lem2_1`), probabilitatea exactă de $d_t \ge 3$ ($\Delta_k = \Delta_{k+1} = 0$) este $\approx 31.05 / 4096^2 \approx 1.85 \times 10^{-6}$/shot — adică `~1 din 540,000` shot-uri (`17.3%` probabilitate într-un test de $102{,}400$ shot-uri și `43.4%` în $307{,}200$ shot-uri!). Aceasta explică din principii prime de ce orice decoder cu ramură rară singulară la ordinul `1-in-512k` (`F-DQI-11`) trebuie să trateze explicit salturi de ordin $d_t \ge 3$, nu doar $d_t \in \{1,2\}$.
   - În `../RESULTS.md` Pista 3 (`S2`), scara proiectivă fără tratarea normei zero a eșuat pe $74{,}291 / 102{,}400$ shot-uri, iar materializarea scării a costat $\ge 48{,}510$ T; în plus, asimetria totală de retur în `#76` este `+18,949.88 T/shot`, iar lățimea persistentă este `865` qubiți (`+25` qubiți peste `840`, Pista 4). Principiul nostru din **C1 + C5** (păstrarea coeficientului conducător ne-normalizat în starea de `70` regiștri și structură de involuție $U^2 = I$) atacă direct atât acei `+25` qubiți de capete/normă cât și asimetria de retur de `+18,950 T`, cu singura piesă lipsă bine delimitată: comprimarea trecerii de la $O(w^3)$ la $O(w^2)$ fără a reintroduce al doilea tablou de lungime $70$.
