<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Consiliul 3 · `neon_inverse` — Auditul cantitativ al returului comun $E_{35}^{-1}+E_{34}^{-1}$

**Verdict (`PROJECTED`, decizie falsificabilă).** **NO-GO pentru un retur comun sub pragul `< 290B` pornind direct din starea inversă `[S'_0..S'_65, b, v, a, u]`** (barieră dublă: extrapolare Hankel de rang $\le 33$ cu până la 32 de minori conducători nuli **și** curățare de fază/valoare a ambelor poziții $(a,b)$) **și NO-GO pentru frontiera rațională completă `Layout RO` repricată integral** (costurile de conversie și lățimea de coexistență depășesc bugetul chiar înainte de ecuația-cheie și selecția celor 34 de poziții). Nu este aprobat niciun circuit de build (`submission_eligible = false`).

**Artefacte în acest subdirector:** [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_03/neon_inverse/check.py) (Apache-2.0, executat exclusiv prin `python -I -B ..\guard.py check.py`, **VERIFIED `GUARD peak_RSS_bytes = 86.286.336`**, `time_s = 160,892`, 0 erori) și [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_03/neon_inverse/receipt.json).

---

## 1. Starea inversă reală, coliziuni de momente și cascada minorilor Hankel

Pornim din starea inversă reală de 840 de qubiți `[S'_0..S'_65, b, v, a, u]` peste $\mathbb{F}_{2^{12}}$ mod `0x1053` (cu doar 36 de fire curate la $Q=876$, respectiv 49 la $Q=889$). Scopul este reconstrucția bijectivă a `[S_0..S_69]`, unde $S_j = S'_j + u a^j + v b^j$ pentru $j=0\dots 69$, cu resetarea tuturor auxiliarelor și rambursarea tuturor fazelor `HMR` pe factori vii.

### 1.1. Obstrucția informațională de ordine: toate cele 4 momente suprascrise sunt obligatorii înaintea ștergerii (`VERIFIED`, `test2`)

Prin împărțirea unor suporturi Lagrange de mărime $n\in\{67,68,70\}$ cu ponderi $g_j = 1/\prod_{\ell\neq j}(z_j+z_\ell)$ obținem perechi explicite de intrări valide și disjuncte care coincid pe prefixe lungi de momente, dar diferă pe $(b,v,a,u)$:

| Martor de coliziune (`VERIFIED`) | $k_1$ vs $k_2$ | Momente identice | Prima diferență (XOR) | `[b, v, a, u]` pe $U_1$ vs $U_2$ |
|---|---|---:|---:|---|
| 66 de momente (`n=67`) | 35 vs 32 | $S_0\dots S_{65}$ | $S_{66}$ (`1`) | `[2, 3661, 1, 3855]` vs `[0, 0, 0, 0]` |
| 67 de momente (`n=68`, nivel $r=34$) | 34 vs 34 | $S_0\dots S_{66}$ | $S_{67}$ (`1`) | `[1, 3016, 0, 0]` vs `[35, 1863, 0, 0]` |
| 69 de momente (`n=70`) | 35 vs 35 | $S_0\dots S_{68}$ | $S_{69}$ (`1`) | `[2, 2134, 1, 1117]` vs `[37, 929, 36, 1283]` |

**Consecință structurală:**
- Nu se poate măsura/șterge niciun bit din $(b,v)$ din `[S_0..S_65]` sau `[S^{(34)}_0..S^{(34)}_66]` înainte de restaurarea lui $S^{(34)}_{66}, S^{(34)}_{67}$.
- Nu se poate măsura/șterge niciun bit din $(a,u)$ nici măcar după restaurarea a 3 din cele 4 momente ($S_{66..68}$); toate cele 4 momente $S_{66..69}$ sunt necesare informațional.
- Păstrarea simultană a `[S'_0..S'_65, b, v, a, u]` și a celor 4 momente restaurate $S_{66..69}$ cere $840+48=\mathbf{888 > 876}$ qubiți (lăsând 1 singur qubit liber la $Q=889$).

### 1.2. Cascada minorilor Hankel nuli pe reziduul de 66 de momente și prețul extrapolării directe (`VERIFIED`, `test1`)

Pe familia oficială Lagrange $x=1\dots k$, $e_i=1/(x_i D'(x_i))$, reziduul $S'_0\dots S'_{65}$ de cel mult 33 de puncte moștenește salturi masive de minori nuli, iar un nou martor adversarial la $k=35$ forțează **toți cei 32 de minori conducători nuli** chiar când ambele perechi extrase sunt nenule:

| Caz de margine (`VERIFIED`) | `[a, u, b, v]` | Minori nenuli ai $H_{33}(S')$ | Salturi BM | `mul12` BM ireversibil |
|---|---|---|---:|---:|
| Lagrange $k=33$ | `[0, 0, 0, 0]` | doar `[33]` (32 nuli consecutivi) | `[33]` | 1.119 |
| Lagrange $k=34$ | `[0, 0, 1, 740]` | `[1, 33]` (31 nuli consecutivi) | `[1, 32]` | 1.191 |
| Lagrange $k=35$ | `[1, 1915, 2, 3830]` | `[1, 2, 33]` (30 nuli consecutivi) | `[1, 1, 31]` | 1.214 |
| **Nou martor $k=35$** ($a=1,b=2$, $R=\{3..35\}$ Lagrange) | `[1, 291, 2, 1110]` | **doar `[33]` (`det=1`, toți 32 nuli)** | `[33]` | 1.153 |
| Generic aleator $k=35$ (100 probe) | nenul | toți 33 | 33 | **2.213–2.245** (medie **2.244,23**) |

Chiar **ireversibil** (fără stocarea istoriei de ramificare și fără decompunere), un singur apel Berlekamp–Massey pe $S'_0\dots S'_{65}$ consumă în medie `2.244,23 mul12` (**`94.258 T` `PROJECTED`** la `42 T/mul12`), depășind de **14,7×** cota egală de retur (`6.402,48 T`) și necesitând $O(33)$ cuvinte de stare auxiliară ($\gg 36$ sau $49$ qubiți).

---

## 2. Curățarea comună de fază `HMR` în coordonate de momente $S_{0..69}$ (`VERIFIED`, `test3`)

Am analizat ștergerea comună prin `HMR` a tuturor celor 48 de biți `(b, v, a, u)` — cu rezultate clasice `(m_b, m_v, m_a, m_u)` — din starea restaurată $S_{0..69}$ și eventual $h$ biți laterali $c$:

1. **Teorema de paritate pe suport fix (0 biți laterali, post-restaurare):** Pe un suport fix de $r$ puncte $x_1<\dots<x_r$ (unde $S$ este strict liniar în amplitudinile $g_1,\dots,g_r$), am verificat exhaustiv prin inversare Möbius pentru $r=3,4,5,6$ și demonstrat pentru $r=35$ (impar, deci $r-1=34$ par) că termenul de grad maxim din $b$ și $v$ se anulează prin paritate ($34 \equiv 0 \pmod 2$), dar **nu** și în $a, u, s=a+b, p=ab$:
   - La $r=35$: $\deg_g(a)=\mathbf{420}$, $\deg_g(b)=\mathbf{408}$, $\deg_g(u)=\mathbf{409}$, $\deg_g(v)=\mathbf{397}$; iar pentru recodificarea simetrică $(s, p, c_0, c_1)=(a+b, ab, u+v, ua+vb)$: $\deg_g(s)=\deg_g(p)=\mathbf{420}$, $\deg_g(c_0)=\deg_g(c_1)=\mathbf{409}$.
   - Prin urmare, pe **$4.095/4.096 = 99{,}976\%$** dintre rezultatele `HMR` ($m_a\neq 0$), niciun termen din $b, u, v$ nu anulează monomul de grad **420** al lui $a$, iar trecerea la $(s,p)$ nu reduce gradul la $r=35$.
2. **Corecție `HMR` de `0 T` cu $h$ biți laterali exclusiv de suport $c(U)$ (extindere comună a `BOUNDS.md`):** Pentru orice combinație nenulă $\langle m_u, u\rangle + \langle m_v, v\rangle$, acoperirea prin polinoame de grad $\le 69$ peste $\binom{4095}{35}$ suporturi impune exact cu întregi:
   - $m_u\neq 0, m_v=0$ (sau invers): **$h \ge 216$ biți**;
   - $m_u = m_v \neq 0$: **$h \ge 211$ biți**;
   - $m_u \neq m_v$, ambele nenule: **$h \ge 210$ biți**.
3. **Corecție `HMR` de `0 T` cu $h$ biți laterali ARBITRARI $c(S)$ (amestecând poziții și amplitudini):** Folosind cota Walsh–Fourier exactă cu întregi pe coada de 33 de puncte din $\{M+1\dots 4095\}$ ($P=\binom{M}{2}\cdot 4095^2$, $P \le 2^h(1 + P\cdot 2^{r_{\max}}\lambda)$):
   - Pentru curățare afină în $S$ (`Z_IF` pe $S$, `CZ_IF` între $c$ și $S$, arbitrar în $c$): **$h \ge \mathbf{47}$ biți** (verificat exact la $M\in\{3072, 3584, 3840\}$), ceea ce depășește cei 36 de qubiți disponibili la $Q=876$ cu `+11` biți (și la $Q=889$ blochează $\ge 47$ din cei 48 de biți ai lui $(a,u,b,v)$ ca stare murdară).
   - Chiar permițând `CZ_IF` direct între perechi de biți din $S$ până la **rang simplectic $2 r_{\max} \le \mathbf{338}$** ($r_{\max}=169$ la $M=256$, $\log_2\lambda = -205{,}70$), rămâne necesar **$h \ge 37$** (imposibil la $Q=876$).

---

## 3. Închiderea lacunei din `RETURN.md`: obstrucții pe suport variabil în coordonate raționale $(\sigma, \Omega)$ (`VERIFIED`, `test4`)

În [auditul precedent](../pair_council_02/chair/RETURN.md), s-a arătat corect că martorul pe suport fix nu transferă limita de grad la $(\sigma,\Omega)$, deoarece $\sigma_r$ are deja grad $12r$ în $g$ pe suport fix. **Aici eliminăm complet ipoteza de suport fix și ipoteza locatorului gratuit.**

### 3.1. Scufundarea afină exactă în caracteristică 2

Fixăm un suport $T$ de $35-m$ puncte cu amplitudini nenule arbitrare și alegem $e_r = 1$ (deci $g_r = r$) pe orice submulțime variabilă $R$ de cel mult $m$ puncte disjuncte de $T$, cu $Q(z)=\prod_{r\in R}(1+rz)$. Atunci $\sum_{r\in R} \frac{r}{1+rz} = Q'(z)/Q(z)$, deci:
$$\sigma(z) = Q(z)\,\sigma_T(z), \qquad \Omega(z) = Q(z)\,\Omega_T(z) + Q'(z)\,\sigma_T(z).$$
Ambii vectori $(\sigma, \Omega)$ (toți cei 840 de biți!) depind **strict afin** de coeficienții lui $Q$, inclusiv pentru toate greutățile deficiente $|R|\le m$ (verificat pe 20/20 de cazuri pentru $m\in\{1,2,3,5,35\}$).

### 3.2. Grade exacte $\mathbb{F}_2$ pe felii afine de 12 biți în $(\sigma,\Omega)$ (toate cele $16.777.215$ măști comune!)

Prin reducere gaussiană exactă peste $\mathbb{F}_2$ pe baza tuturor monoamelor de grad $\le d$ în 12 variabile:

| Felie afină de 12 biți în $(\sigma,\Omega)$ | Puncte valide | Rezultat exact (`VERIFIED`, `test4`) |
|---|---:|---|
| $m=1$, $T=\{2\dots 35\}$ (`contig`) | 4.062 | $\deg(\text{bit}_0(a)) = \mathbf{8}$ |
| $m=1$, cap-set $T$ ($2\in T, 1\notin T$) | 4.062 | $\deg(\text{bit}_0(a))=\deg(\text{bit}_1(a))=\deg(\text{bit}_0(b))=\deg(\text{bit}_0(s))=\deg(\text{bit}_1(p)) = \mathbf{10}$ |
| $m=2$, $p=1$, $T_{33}=\{2048\dots 2080\}$ | 2.014 | Toți 12 biții lui $a$ și toți 12 biții lui $b$ au grad exact **6**; câștig de rang simultan **`12/12` mod $\deg\le 5$** pentru $a$ și **`12/12`** pentru $b$; câștig comun **`23/24` mod $\deg\le 4$** (nucleu unic $\text{bit}_{11}(a)\oplus\text{bit}_{11}(b)=\text{bit}_{11}(s)$) |
| $m=2$, $p=1$, $T_{33}^{\text{mix}}=\{1024\}\cup\{2048\dots 2079\}$ | 2.014 | Închide masca unică rămasă: $\deg(\text{bit}_{11}(a)\oplus\text{bit}_{11}(b)) = \mathbf{6}$ |
| **$m=3$ fără umplere cu zero ($k=35$ peste tot!)**, $d_0=2048$ | 666 | Câștig de rang comun $(a,b)$ = **`23/24` mod $\deg\le 2$** (nucleu unic $\text{bit}_{11}(a)\oplus\text{bit}_{11}(b)=0$; pe $(s,p)$ câștigul e `11/24` deoarece $p=1+d_0 s+s^2$ e afin în $s$) |
| **$m=3$ fără umplere cu zero ($k=35$ peste tot!)**, $d_0=0$ | 662 | Închide masca 24: $\deg(\text{bit}_{11}(a)\oplus\text{bit}_{11}(b)) = \mathbf{3} > 2$ |
| **Ordine relaxată pe 16 grupe** (permutare liberă în grupă) | — | $m=1$ cu 34 de impari în grupa 0 dă $\deg\ge \mathbf{5}$ (Reed–Muller) pe toți cei 8 biți inferiori; $m=2$ verifică exact $\deg(\text{bit}_{11}(a)) = \mathbf{6}$ (invariant la reordonarea în interiorul grupelor) |

**Concluzie exhaustivă în coordonate raționale (`VERIFIED`):** **Fiecare** dintre cele $2^{24}-1 = 16.777.215$ măști comune nenule $(m_a, m_b)$ are $\deg_{(\sigma,\Omega)}(\langle m_a,a\rangle+\langle m_b,b\rangle) \ge \mathbf{5}$ (și $\ge \mathbf{3}$ chiar pe locusul fără umplere $k=35$). Prin urmare, nici în $(\sigma,\Omega)$ — și nici sub relaxarea ordinii în interiorul celor 16 grupe — nu există o curățare `HMR` de `0 T` (pătratică) a celor două poziții extrase.

---

## 4. Identități algebrice pozitive verificate (102.477 cazuri) și obstrucția conversiei în loc (`VERIFIED`, `test1` + `test5`)

Am verificat vectorizat pe **întregul lot oficial comun** de `102.400` intrări din distribuția $w_k^2$ + `40` dirijate (`pair_sha256 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`) + `36` cazuri Lagrange ($k=0\dots 35$) + noul martor $k=35$ cu 32 de minori nuli = **`102.477` cazuri cu 0 erori** (`90.261` cu $k\le 33$, `9.353` cu $k=34$, `2.863` cu $k=35$):

1. **Restaurare comună în 4 cuvinte din $(\sigma', S'_{0..65})$:** $S'_{66}, S'_{67}$ sunt simultan biliniare în $((\sigma')^2, S'_{0..65})$ și decuplate, urmate de $S'_{68}, S'_{69}$ (`132 mul12 = 5.544 T` `PROJECTED` dacă $\sigma'$ ar fi viu).
2. **Recuperare comună a amplitudinilor $(u,v)$ din doi scalari Forney:** Cu $A=\mathcal{L}_S(\widetilde{\sigma}')$ și $B=\mathcal{L}_S(X\widetilde{\sigma}')$ (`66 mul12` în total, înjumătățit față de 132), formulele $u=(B+bA)/(\widetilde{\sigma}'(a)(a+b))$ și $v=(B+aA)/(\widetilde{\sigma}'(b)(a+b))$ cu $0/0=0$ trec toate cele `90.261` de verificări de precondiție cu numitor nul și toate cele `102.477` de cazuri cu 0 erori.
3. **Ștergerea `HMR` la `0 T` în ordine inversă a lui $S_{69\dots 35}$ din $(\sigma^{(35)}, S_{0..34})$** (pe sensul dus) și **conversia triunghiulară în loc $\Omega^{(35)} \leftrightarrow S_{0..34}$** (`595 mul12 = 24.990 T`, 0 auxiliare, verificată pe toate cele 37 de cazuri de margine).
4. **Scurtătura derivatei formale în caracteristică 2:** $D=\widetilde{\sigma}_{\text{nou}}'(a)=O(a^2)$ folosește doar termenii pari (`17 mul12` în loc de `34` la $r=35$).
5. **Ștergere fără ramificare la $r=2$ direct din $(\sigma_1,\sigma_2)$:** Deoarece $\sigma_1=0 \implies \sigma_2=0$ pe întreaga promisiune $k\le 2$, nu mai este necesar bitul $f=[S_0=0]$ din `E2` (verificat pe `9.096` cazuri, inclusiv $k=0$, toate cele `4.095` cazuri $k=1$ și `5.000` cazuri $k=2$, 0 erori).

**Obstrucția conversiei în loc $(\sigma^{(35)}, S_{0..34}) \to S_{0..69}$ (`VERIFIED`, `test1`):** Două intrări valide opuse la $k=35$ — Martorul L ($S_{0..33}=0, S_{34}=1 \implies S_{35}=\sigma_1$, iar $S_{35..37}$ sunt oarbe la $\sigma_4\dots\sigma_{35}$, $\sigma_{35}$ intrând abia la $S_{69}$) și Martorul R ($g_j=D(0)/(x_j D'(x_j)) \implies S_0=1, S_{1..34}=0, S_{35}=\sigma_{35}$, orb la $\sigma_1\dots\sigma_{34}$) — anulează împreună **toate cele 35 de poziții de pivot $S_{35-i}$**. Nicio suprascriere fixă a unui cuvânt din $\sigma$ de către $S_{35}$ nu este validă pe promisiune.

---

## 5. Repricarea explicită și ne-suprapusă a frontierelor alternative (`VERIFIED` subtotaluri + `PROJECTED` bugete)

Folosim constanta verificată $R_0 = 1{,}1912604648115832$, pragul `< 290B` dat de $T < 290\times 10^9/(R_0 Q^2)$, subtotalul `VERIFIED` pe momente `112.357 T` la $Q=876$ (incluzând actualizările $r=35,34$ de `4.608 T` pe sens) și modulul `VERIFIED` `return_ro` de `101.082 T` pe sens combinat cu împachetarea (`1.722 T`) și faza (`19.215 T`) pe 16 grupe (`223.101 T`).

| Frontieră / Strategie (plătind fiecare bit lateral și coeficient păstrat) | Biți laterali | $Q$ real | Plafon `<290B` (T) | Cost cunoscut / minim obligatoriu (T) | Marjă / Deficit (T) și ce lipsește încă |
|---|---:|---:|---:|---:|---|
| **Momente standard `[S'_0..S'_65, b, v, a, u]`** (`Q=876`) | 0 | 876 | 317.236,43 | `112.357` (`VERIFIED`) | `+204.879,43` pentru 64 schimburi (cotă retur `E35+E34`: `6.402,48`; BM ireversibil singur $\approx 94\text{k}$) |
| **Momente standard** (`Q=889`) | 0 | 889 | 308.026,26 | `112.357` (`VERIFIED`) | `+195.669,26` (+49 qubiți liberi; aceleași bariere BM + curățare $(a,b)$) |
| **Rațională `Layout RO` + 16 grupe** (la $Q=876$ ipotetic) | 0 | 876* | 317.236,43 | `223.101` (`VERIFIED`) + `101.430` conv. naivă (`PROJECTED`) | **`−7.294,57` DEJA DEFICIT** înainte de ecuația-cheie și de toate cele 34 de poziții |
| **Rațională `Layout RO` + 16 grupe** (coexistență $\sigma^{(35)}, S_{0..69}$) | 420 | 1.260 | 153.338,14 | `223.101` (`VERIFIED` core singur) | **`−69.762,86` DEFICIT** chiar fără conversie, ecuație-cheie sau poziții |
| **Păstrarea celor 4 momente $S'_{66..69}$** (peste $r=33..30$, +36 lucru) | 48 | 924 | 285.132,90 | pierde `32.103,54 T` vs $Q=876$ (`22.893,37 T` vs $Q=889$) | **Nu rezolvă** ștergerea $(b,v,a,u)$ și nu scalează la $E_{33}\dots E_4$ |
| **Păstrarea locatorului rezidual $\sigma'$** | 396 | 1.236 | 159.350,83 | `112.357` (`VERIFIED`) | Rămân doar `46.993,83` pentru toate 64 schimburi + calcul/ștergere $\sigma'$ |
| **Păstrarea tuturor celor 34 de poziții în `Layout RO`** | 408 | 1.248 | 156.301,12 | `223.101` (`VERIFIED`) | **`−66.799,88` DEFICIT** înainte de conversia $S\leftrightarrow(\sigma,\Omega)$ |
| **Pereche simetrică `[S'_0..S'_65, s, p, c_0, c_1]`** | 0 | $\ge 876$ | 317.236,43 | `+768 T`/sens dacă recurența $(s,p)$ înlocuiește fuziunea Galois | Grad `420` neschimbat pentru $s,p$; nu elimină coliziunea de 69 momente nici extrapolarea $S'_{66..69}$ |

**Condiție de ieșire:** Rezultatele pozitive (identitățile comune de restaurare/Forney/HMR invers/derivată) confirmă că **doar** manipularea amplitudinilor și a momentelor superioare se amortizează ieftin odată ce locatorul și pozițiile sunt disponibile. În schimb, în ambele frontiere canonice (momente sau `Layout RO`), returul comun $E_{35}^{-1}+E_{34}^{-1}$ este blocat simultan de (i) restaurarea $S'_{66..69}$ cu până la 32 de minori nuli în spațiu $+36/+49$ qubiți și (ii) curățarea celor 24 de biți ai pozițiilor $(a,b)$ (imposibilă la `0 T` prin `HMR` atât din $S_{0..69}$ cât și din $(\sigma,\Omega)$, și neacoperită de $<47$ biți laterali afini). O soluție `< 290B` nu poate veni dintr-un scurtcircuit local de retur la interfața `[S'_0..S'_65, b, v, a, u]`, ci doar dintr-o arhitectură globală care evită complet extragerea/ștergerea iterativă a pozițiilor canonice per nivel.
