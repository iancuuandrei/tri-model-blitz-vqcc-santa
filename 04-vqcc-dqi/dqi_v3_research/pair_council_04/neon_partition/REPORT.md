<!-- SPDX-License-Identifier: Apache-2.0 -->
# Consiliul 4 · `neon_partition` — Subspații aditive, diferențe finite, pliere reversibilă și deflare asimetrică în loc pentru $F_r$ peste $\mathrm{GF}(2^{12})$

**Verdict falsificabil (construcție verificată la nivel de porți pentru jumătatea de deflare/reînmulțire + obstrucții înguste decisive pe pliere și pe $D_{35}$).** Am investigat noi metode algebrice pentru $F_{35}$ și amortizarea lor peste $r=35,33,\dots,3$ peste $\mathbb{F}=\mathrm{GF}(2^{12})$ (modul `0x1053`), atacând direct prețul anterior de 11 plieri (`15.708 T`/sens în `pair_council_03/astra_joint`) și imposibilitatea stocării unui al doilea polinom dens (`Q=1.260`).

1. **Rezultat constructiv `VERIFIED` la nivel fizic de porți (`Q = 876`, `102.560` cazuri, `0` erori, `0` HMR neplătite):** construim și simulăm literal jumătatea obligatorie de deflare și reînmulțire pătratică în loc $D_r \leftrightarrow [s,p,C_0,\dots,C_{r-3}]$ pentru **toate cele 17 etape** $r=35,33,\dots,3$ printr-un motor asimetric **Karatsuba `B=2` (0 auxiliari extra, `0 HMR`) pe dus + Toom-3 cu ștergere Fibonacci-HMR în caracteristică 2 (`1` cuvânt auxiliar, `0 T` ștergere) pe retur**: **`34.986 T` cumulat (`18.564 T` dus + `16.422 T` retur)** față de `48.552 T` (Ruffini în loc), economisind **`13.566 T` (`-27,94%`)** fără nicio suprapunere cu subtotalul anterior `200.774 T` și cu **`111.820.800` coeficienți HMR ponderați verificați**.
2. **Trei rafinări constructive ale plierii (`VERIFIED` algebră):** trunchierea **Hermite-jet** $F_h \bmod M_h$ scade cele 11 plieri la $r=35$ de la `374` la **`305 mul12` (`12.810 T`/sens)**; alinierea pe subcorpul **$\mathbb{F}_{64}$** cu o formulă biliniară explicită verificată de **`15 T/mul6`** o scade la **`10.083 T`/sens (`-35,81%`, `-11.250 T` dus-retur la $r=35$)**; iar **Tangent Graeffe aditiv de scalare** $X \mapsto (1+\varepsilon)X \pmod{\varepsilon^3}$ în caracteristică 2 recuperează direct $x$ pe clase simple ($n_y=1$) și $(s,p)$ pe clase duble ($n_y=2$) cu **0 plieri de desfășurare**, dar eșuează determinist la $n_y\ge 3$.
3. **Obstrucții înguste decisive (`VERIFIED` exact):** (i) din subtotalul deja verificat `200.774 T`, plafonul absolut de lățime `< 290B` este **$Q_{\max} = 1.101$** (chiar cu $H=F_r=0$!), deci un al doilea polinom dens (`Q=1.260`) pleacă deja în deficit de **`-47.435,86 T`**; (ii) **Teorema de imposibilitate a plierii reversibile în loc** (via teorema Kneser liniară) exclude stocarea $F_h + \text{fibră}$ în `456`/`469` biți la $h\in\{2,3,4,5\}$ pentru **orice** steag de subspații din $\mathrm{GL}_{12}(\mathbb{F}_2)$ (și la toți $h=2\dots 10$ în baza numerică `0x1053`); (iii) **pebbling reversibil exact** (Bennett 1989) cere minim **$p=4$ pietre dense (`Q=2.520`, `40` plieri/apel)** atât pentru $L=11$ cât și pentru $L=8$, iar la $Q=876$ nu încap niciodată 4 pietre la niciun $r\in\{3\dots 35\}$; (iv) banca *dirty* $S_{0..34}$ (`420` qubiți) suferă termeni biliniari încrucișați și un multiplicator de **`24×` (`34.272 T`)** doar la citirea lui $F_1$; (v) purtarea lui $F_1\dots F_{11}$ între niveluri **nu amortizează** (`3.718`–`6.710 mul12` vs `3.366` repliere); (vi) direct pe $D_{35}$ (fără momente!), testarea chiar a unui singur bit $\Phi_{11}(D_{35})$ cere grad ponderat $\ge \mathbf{4.094}$ și grad total / ordin determinantal $\ge \mathbf{117}$ peste $\mathbb{F}_{4096}$, respectiv grad boolean `6` pe o felie afină de 11 biți, iar pe creionul monovariabil $X^{35}+t$ ieșirile $(s,p)$ și $C$ au rang `22` respectiv `50/50` modulo funcțiile pătratice.

**Prima operație lipsă și pragul ascuțit:** rămân nesintetizate conversia în loc $H$ și $H^{-1}$ ($S_{35..69}\leftrightarrow D_{35}$) **și** extractorul coerent de perechi $D_r\leftrightarrow (D_r,s,p)$ pentru $r=35,33,\dots,3$ în $\le 36$ qubiți curați. Cu `200.774 + 34.986 = 235.760 T` acum `VERIFIED` la `Q = 876` (zero suprapuneri), bugetul `PROJECTED` rămas pentru $H+H^{-1}$ **și** toate cele 34 de extrageri/ștergeri coerente ale lui $(s,p)$ coboară la strict **`< 81.476,432078 T` la `Q = 876`** (`< 72.266,263129 T` la `Q = 889`) — sub `2.396,37 T`/extragere chiar alocând ipotetic zero lui $H$ (ceea ce **nu** facem). **Niciun circuit complet nu este aprobat pentru build (`submission_eligible = false`).**

**Statutul cifrelor:** **CERTIFIED** exclusiv arhiva oficială `#76` (`Q=889`, `306,231705418B`, `0` erori din `307.200` probe). **VERIFIED** în acest subdirector: toate cele 5 suite din [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/check.py) și [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/receipt.json), rulate prin `python -I -B ..\guard.py check.py` (PowerShell 7.7.1), cod 0, `GUARD peak_RSS_bytes = 107.896.832` (`~102,9 MiB < 400 MB`), `time_s = 304,778`. **PROJECTED**: bugetele `< 290B` calculate cu $R_0 = 1{,}1912604648115832$.

---

## 1. Taxonomia plierii pe subspații aditive și bariera absolută de spațiu (`VERIFIED`, Suita 1)

Pentru orice steag de subspații $\mathbb{F}_2$-liniare $V_0\subset V_1\subset\dots\subset V_{12}=\mathbb{F}_{2^{12}}$ cu polinoame de anulare $s_h(X)=\prod_{v\in V_h}(X+v)$, $w_h=s_h(v_h)$ și imagini $W_{12-h}=\mathrm{Im}(s_h)$ ($\dim W_{12-h}=12-h$), plierea aditivă $F_h(Y)=\prod_{i=1}^r(Y+s_h(x_i))$ satisface $F_{h+1}(Z)=P(Z)^2+w_h P(Z)Q(Z)+ZQ(Z)^2$ ($Z=Y^2+w_h Y$).

1. **Plafonul global absolut de lățime.** Cum componentele `VERIFIED` anterioare costă deja `200.774 T`, pragul `< 290B` impune $Q\le\lfloor\sqrt{290\times 10^9/(R_0\cdot 200.774)}\rfloor = \mathbf{1.101}$ (cel mult `261` qubiți suplimentari la $F_{35}$ chiar la cost nul pentru $H$ și $F_r$). Un singur polinom dens suplimentar (`Q = 840 + 420 = 1.260`) prăbușește bugetul total la `153.338,14 T`, rezultând un deficit imediat de **`-47.435,86 T`** înaintea oricărei porți din $H$ sau $F_r$.
2. **Teorema de imposibilitate a plierii reversibile în loc (toate steagurile din $\mathrm{GL}_{12}(\mathbb{F}_2)$).** Orice transformare reversibilă $(D_{35}, 0^c) \mapsto (F_h, G_h)$ trebuie să stocheze coeficienții lui $F_h$ plus o etichetă de fibră de cel puțin $\lceil\log_2\max|\mathrm{fold}_h^{-1}(F_h)|\rceil$ biți (calculată exact cu `math.comb` pe $k=35$ rădăcini nenule distincte). Prin teorema Kneser liniară (Hou–Leung–Xiang 2002; Bachoc–Serra–Zémor 2015, Thm. 1 — verificată pe 200 de subspații aleatoare de dimensiuni $7\dots 11$, toate cu $\dim(W\cdot W)=12$, și pe 100 de subspații 6D ne-subcorp, toate cu $\dim(W\cdot W)=12$, față de exact `6` pe toate cele `65` de 1D-subspații $c\cdot\mathbb{F}_{64}$):
   - La **$h\in\{2,3,4,5\}$**, $\dim(W_{12-h}\cdot W_{12-h})=12$ necondiționat pentru **orice** steag din $\mathrm{GL}_{12}(\mathbb{F}_2)$, deci $F_h$ ocupă `418, 417, 416, 415` biți în baza monomială, iar suma `monomial + fibră` este **`488, 522, 556, 590` biți** — depășind strict atât `456` (`Q=876`) cât și `469` (`Q=889`).
   - În baza numerică fixă (`0x1053`), imposibilitatea se extinde neîntrerupt pe **toate cele 9 niveluri $h=2\dots 10$** (`488` până la `668` biți). La $h=1$ (`419+35=454\le 456`), inversarea lui $(F_1, 35\text{ biți})\to D_{35}$ echivalează cu calculul nucleului Berlekamp Artin–Schreier $\ker(f\mapsto f^2+w_0 f\bmod F_1)$ ($420\times 420$ peste $\mathbb{F}_2$) și reconstrucție rațională de grad 35.
   - **Unica excepție intermediară** este steagul aliniat la subcorpul $\mathbb{F}_{64}$ ($s_6(X)=X^{64}+X$, `0 T` schimbare de bază compatibilă `GROUP16`), unde $F_6\in\mathbb{F}_{64}[V]$ ocupă `210` biți (`210+210=420\le 456`), iar $h=7$ ocupă `209+242=451\le 456`. Totuși, atingerea lui $F_6$ prin plieri succesive trece obligatoriu prin $h=2\dots 5$ (`488..590`), iar saltul direct $F_0\to F_6$ fără polinoame intermediare cere $35\times 63 = \mathbf{2.205\text{ mul12}}$ (`92.610 T` pe un singur sens).

| Nivel $h$ | $\dim W_{12-h}$ | Numeric `0x1053`: $\dim(W^2)$ / biți $F_h$ + fibră | Subcorp $\mathbb{F}_{64}$: $\dim(W^2)$ / biți $F_h$ + fibră | Încape în `456` (`Q=876`)? |
|---:|---:|---:|---:|---|
| 1 | 11 | `12` / `419 + 35 = 454` | `12` / `419 + 35 = 454` | Da (dar retur = Berlekamp $420\times 420$) |
| 2..5 | 10..7 | `12` / `488, 522, 556, 590` | `12` / `488, 522, 556, 590` | **NU** (universal pe tot $\mathrm{GL}_{12}(\mathbb{F}_2)$) |
| **6** | **6** | `12` / `414 + 210 = 624` | **`6` / `210 + 210 = 420`** | Numeric: **NU** · $\mathbb{F}_{64}$: **Da** |
| 7 | 5 | `12` / `413 + 242 = 655` | `6` / `209 + 242 = 451` | Numeric: **NU** · $\mathbb{F}_{64}$: Da |
| 8..10 | 4..2 | `10,6,3` / `668, 660, 592` | `6,5,3` / `468, 471, 450` | Numeric: **NU** |
| 11 | 1 | `1` / `23 + 284 = 307` | `1` / `25 + 284 = 309` | Da (2 puncte: doar $n_0$) |

3. **Creșterea ancilelor curate pe gradele mici ($r=35,33,\dots,3$).** La `Q=876`, numărul de biți curați $c(r)$ ($36$ pentru $r\ge 31$, apoi $126-3r$) permite `0` pietre dense de dimensiune $12r$ pentru toți $r\ge 9$, `1` piatră la $r\in\{7,5\}$ și `3` pietre la $r=3$ (la `Q=889`: `0` pentru $r\ge 11$, `1` la $r=9,7$, `2` la $r=5$, `3` la $r=3$). **Niciodată nu încap 4 pietre dense la niciun grad impar $r\in\{3\dots 35\}$.**

---

## 2. Pebbling reversibil exact, banca *dirty* $S_{0..34}$ și teorema de anti-amortizare (`VERIFIED`, Suita 2)

1. **Programare dinamică exactă pentru jocul reversibil de pietre (Bennett 1989; Knill 1995).** Pentru a extrage biții $b_{11},\dots,b_0$ de sus în jos (citind $F_{11},F_{10},\dots,F_1$ în ordine descrescătoare) și a curăța toate cele $p$ registre auxiliare dense înainte de $F_{33}$:
   - Pentru $p\in\{1,2,3\}$ pietre dense ($Q_{\text{vârf}}\le 2.100$), atât lanțul complet $L=11$ cât și cel trunchiat Hermite-jet $L=8$ sunt **inaccesibile** ($L_{\max}=2^p-1\le 7 < 8$).
   - Minimul fezabil este **$p=4$ pietre dense (`Q = 2.520`)**, care necesită **`40` plieri dense pe apel** (`57.120 T` un sens / `114.240 T` dus-retur doar la $F_{35}$, față de bugetul global `< 290B` de **`38.334,53 T`** la `Q=2.520`), respectiv **`24` plieri** (`34.272 T`/sens) la $L=8$. Chiar la $p=11$ (`Q=5.460`), curățarea ancilelor în interiorul lui $F_{35}$ dublează cele 11 plieri din `astra_joint` la **`22` plieri pe sens (`31.416 T` un sens / `62.832 T` dus-retur)**, de `7,7×` peste întregul buget global `8.165,94 T` la `Q=5.460`.
2. **Obstrucția băncii *dirty* pe momentele $S_{0..34}$ (`420` qubiți, cf. Low–Kliuchnikov–Schaeffer 2024).** Putem aplica $S\leftarrow S\oplus F_1(D_{35})$ cu `0` ancile curate (`1.428 T`), dar aplicarea pasului pătratic $F_1\to F_2$ direct pe $Y=S\oplus F_1$ generează termenul încrucișat biliniar $w_1(P_S Q_{F_1}+P_{F_1}Q_S)$ (verificat exact nenul, de grad 34), imposibil de anulat fără acces simultan curat la $S$ și $F_1$. Extragerea curată prin fereastra de `36` biți curați (`3` cuvinte/tur-retur la `Q=876`, `4` la `Q=889`) impune un multiplicator de **`24×`** (`18×` la `Q=889`) — adică **`34.272 T`** doar pentru a citi $F_1$ către $F_2$, fără a avea spațiu de stocare pentru $F_2$.
3. **Teorema de anti-amortizare a plierilor purtate între etape.** Deși plierea este un omomorfism multiplicativ $(D_1 D_2)^{[h]}=D_1^{[h]}D_2^{[h]}$ (verificat exact pentru toți $h=1\dots 11$), deflarea unui polinom dens purtat $F_h^{(r)}$ prin $(Y+s_h(a))(Y+s_h(b))$ costă cel puțin $r-1$ `mul12` (limita inferioară Winograd 1980), strict mai mult decât replierea din $F_{h-1}^{(r-2)}$ (`r-3` muls). Cumulat pe toate cele 17 etape:
   - Repliere neamortizată (11 plieri/etapă): **`3.366 mul12`** (`141.372 T`/sens);
   - Purtare + deflare $F_1\dots F_{11}$: **`3.718 mul12`** (prag teoretic Winograd), **`5.214 mul12`** (Karatsuba în loc), **`6.710 mul12`** (Ruffini) — **toate strict mai scumpe decât replierea!**
   - Iar pe jeturile trunchiate $J_h(y)=(F_h(y),F'_h(y))$, deflarea la un punct ocupat $y=s_h(a)$ produce forma nedeterminată **`0/0`**: am verificat martori expliciți la $h=8$ unde multiplicitatea `2` și multiplicitatea `35` au jet identic `(0, 0)`.

---

## 3. Trei mecanisme constructive noi care reduc prețul celor 11 plieri (`VERIFIED`, Suita 3)

Fără a repeta construcția din `astra_joint` (`374 mul12 = 15.708 T`/sens la $r=35$), demonstrăm și verificăm algebric trei reduceri noi:

1. **Pliere trunchiată Hermite-jet ($F_h \bmod M_h$, `VERIFIED` pe `200` cazuri, `0` erori).** Pentru $M_h(Y)=\prod_{y\in\mathrm{Im}(s_h)}(Y+y)^2$ ($\deg M_h = 2^{13-h}$), demonstrăm și verificăm identitatea exactă $M_h(Y)\equiv M_{h+1}(Y^2+w_h Y)$ ($h=7,8,9,10$). Plierea coboară exact pe inelul numerelor duale $\mathbb{F}[\varepsilon]/(\varepsilon^2)$:
   $$F_{h+1}(z)=F_h(y)F_h(y+w_h),\qquad w_h F'_{h+1}(z)=F_h(y)F'_h(y+w_h)+F'_h(y)F_h(y+w_h).$$
   Evaluarea jeturilor la $h=8$ este `0 T` (liniară), iar arborele tăiat de interogări de sus în jos necesită doar `{8:15, 9:7, 10:3, 11:1}` noduri — adică $3\times(7+3+1)=\mathbf{33\text{ mul12}}$ pentru nivelurile $h=8,9,10$ în loc de $3\times 34=102$. Costul la $r=35$ scade de la `374` la **`305 mul12` (`12.810 T`/sens, `-2.898 T`/sens)**, iar pe toate cele 17 etape de la `3.366` la **`2.892 mul12`**.
2. **Steag aliniat pe subcorpul $\mathbb{F}_{64}$ + multiplicator explicit verificat de `15 T/mul6` (`VERIFIED` exhaustiv pe `4.096` perechi + `60` cazuri de extracție).** Prin interpolare Lagrange pe 5 puncte $\{0,1,\omega,\omega^2,\infty\}$ peste $\mathbb{F}_4$ ($\mathbb{F}_{64}=\mathbb{F}_4[\alpha_6]$) cu 3 produse Karatsuba/punct, construim și verificăm exhaustiv formula simetrică de **`15 T`** pentru $\mathrm{GF}(64)$ (cf. Barbulescu–Detrey–Estibals–Zimmermann 2012). Schimbarea de bază $\mathrm{GL}_{12}(\mathbb{F}_2)$ de `0 T` (compatibilă `GROUP16`) păstrează $F_6\in\mathbb{F}_{64}[V]$, coborând nivelurile $h=6,7$ (`2×34 mul6 = 1.020 T`) și arborele Hermite-jet $h=8,9,10$ (`33 mul6 = 495 T`) la **`10.083 T`/sens (`20.166 T` dus-retur, `-35,81%`, economie `11.250 T` față de `31.416 T` la $r=35$)** și **`92.952 T`/sens (`185.904 T` dus-retur)** cumulat pe toate cele 17 etape. (Nu rezolvă însă bariera de spațiu de la $h=2\dots 5$.)
3. **Transformarea Tangent Graeffe aditivă de scalare în caracteristică 2 (`VERIFIED` exhaustiv $h=1\dots 11$, `4.096` elemente).** În timp ce translația $X\mapsto X+\varepsilon$ din Grenet–van der Hoeven–Lecerf (2015/2016) eșuează pe polinoame linearizate ($s_h(x+\varepsilon)=s_h(x)+c_{h,0}\varepsilon$ pierde informația despre $x$), deformarea de scalare $X\mapsto(1+\varepsilon)X$ exploatează $(1+\varepsilon)^{2^j}\equiv 1\pmod{\varepsilon^3}$ ($\forall j\ge 2$) pentru a da identitatea exactă:
   $$s_h\bigl((1+\varepsilon)x\bigr)\equiv s_h(x)+c_{h,0}x\varepsilon+c_{h,1}x^2\varepsilon^2\pmod{\varepsilon^3}.$$
   Am verificat recuperarea directă cu **0 plieri de desfășurare** pe **`329/329`** clase simple ($x=\widetilde{F}_h(y)/(c_{h,0}F'_h(y))$) și **`85/85`** clase duble ($s=\widetilde{F}'_h(y)/(c_{h,0}F_h^{(2)}(y))$, $p=\widehat{F}_h(y)/(c_{h,0}^2 F_h^{(2)}(y))$), precum și **modul îngust de eșec la $n_y\ge 3$** (toți coeficienții $F_h^{(2)}(y), \widetilde{F}'_h(y), \widehat{F}_h(y)$ se anulează simultan, iar stocarea se dublează/triplează).

---

## 4. Diferențe finite, baza LCH și obstrucții directe pe locatorul $D_{35}$ fără momente (`VERIFIED`, Suita 4)

1. **Anularea prin diferențe finite și baza LCH (Lin–Chung–Han 2014; Gao–Mateer 2010).** Verificăm identitatea sumelor de puteri Moore $\sum_{v\in V_k}v^m=0$ ($\forall m<2^k-1$) și $\sum_{v\in V_k}v^{2^k-1}=s'_k(0)\neq 0$ pentru $k=1\dots 6$, din care rezultă $\deg(\Delta_{V_k}D_{35})\le 35-(2^k-1)$ (mai exact, prin teorema lui Lucas în caracteristică 2, $\Delta_{V_5}D_{35}$ scade la grad **`0`**, iar $\Delta_{V_6}D_{35}\equiv 0$). Trecerea în baza LCH $\{X_n\}_{n=0}^{35}$ este triunghiulară și inversabilă la `0 T`, dar fiind strict $\mathbb{F}_2$-liniară în $D_{35}$ nu reduce complexitatea neliniară a selecției.
2. **Limită algebrică directă pe $D_r$ (închizând golul lăsat pe locator de `SPECTRUM.md`/`DEGREE.md`).** Pe familia scalată $D_t(X)=\prod_{x\in U}(X+tx)$ cu martor explicit $U\subset H_1=\{2048\dots 4095\}$ de cardinal $r=35$, verificăm că $tU\cap V_{11}\neq\emptyset$ pentru **toate `4.094`** valorile $t\in\mathbb{F}^\times\setminus\{1\}$ în timp ce $1\cdot U\subset H_1$. Prin urmare, orice polinom $P(d_0,\dots,d_{r-1})\in\mathbb{F}_{4096}[d]$ sau determinant de matrice liniară $m\times m$ $M(D_r)$ care se anulează exact când $U_0\cap V_{11}\neq\emptyset$ necesită:
   - la $r=35$: grad ponderat **$\Delta_w \ge 4.094$** și grad total / ordin matricial **$\Delta, m \ge 117$**;
   - la $r=25, 15, 11, 5, 3$: $\Delta_w\ge 4.094, 4.094, 4.093, 3.967, 3.583$, deci $\Delta, m \ge \mathbf{164, 273, 373, 794, 1.195}$.
3. **Grad boolean și rang modulo pătratice direct pe $D_{35}$.**
   - Pe creionul monovariabil $D_t(X)=X^{35}+t$ ($t\in H_{117}$, **un singur cuvânt** $d_0=t$ variază, $d_1=\dots=d_{34}=0$), spațiul funcțiilor binare de grad $\le 2$ în $t$ are rang `67` (rămân `50` dimensiuni): cei `24` de biți ai lui $(s,p)$ adaugă **`22`** dimensiuni independente nepătratice, iar cei `396` de biți ai lui $C$ saturează **toate `50 / 50`** dimensiunile rămase.
   - Pe felia afină de 11 biți $D_s(X)=(X^2+sX+1)\prod_{t=2048}^{2080}(X+t)$ (`1.021` intrări valide, $D_s$ strict afin în $s$), chiar bitul unic MSB $\Phi_{11}(D_{35})$ are grad boolean minim exact **`6`** (în contrast cu felia cu $s=1$ fix și $p$ variabil, unde $\Phi_{11}$ are grad `1` deoarece $u\mapsto u^2+u$ este liniară).
4. **Audit Graeffe multiplicativ ($4095=3^2\cdot 5\cdot 7\cdot 13$).** Chiar pasul minimal $d=3$ pierde $35\log_2 3 = \mathbf{55{,}47}$ biți ($420+55{,}47>469$), iar $16\nmid 4095$ face incompatibilă partiția în 16 grupe egale pentru `pack16`/`phase16`.

---

## 5. Circuit constructiv `VERIFIED` la nivel de porți: motor asimetric de deflare/reînmulțire în loc pentru toate 17 etapele $F_r \leftrightarrow F_r^{-1}$ (Suita 5)

Descompunem interfața exactă a lui $F_r$ din mandat în: (A) extragerea coerentă încă lipsă $|D_r\rangle|0^{24}\rangle\leftrightarrow|D_r\rangle|s,p\rangle$ și (B) **deflarea / reînmulțirea pătratică în loc** $(|D_r\rangle,|s,p\rangle)\leftrightarrow(|s,p,C_0,\dots,C_{r-3}\rangle,|0^{24}\rangle)$, pe care o implementăm complet la nivel de porți la **`Q = 876`**:

- **Sensul dus (deflare $D_r\to[s,p,C]$, Karatsuba bloc `B=2`, `0` ancile extra, `0 HMR`):** fiecare bloc de 2 coeficienți $(C_j, C_{j+1})$ folosește 3 produse `mul12` (distribuite pe ținte multiple prin conjugare de pivot la exact `42 CCX`/produs) în ordine triunghiulară inversă: $3\frac{m-1}{2}+2$ `mul12` pe etapă (total **`442 mul12 = 18.564 T`**, `Q = 864`).
- **Sensul retur (reînmulțire $[s,p,C]\to D_r$, Toom-3 `B=3` + ștergere Fibonacci-HMR la `0 T`, `12` ancile extra):** cu $\alpha\in\mathbb{F}_4\setminus\{0,1\}$ ($\alpha^2+\alpha+1=0$), fiecare bloc de 3 coeficienți $(C_j,C_{j+1},C_{j+2})$ acumulează $w_2=s C_{j+1}+p C_{j+2}$ într-un singur cuvânt curat `tmp` (ceilalți 12 din cei 36 de qubiți curați $\implies$ `Q = 876`) prin doar **4 produse** $(P_0,P_1,P_\alpha,P_\infty)$, depune `tmp` în $W[j+2]$, apoi exploatează faptul că $s\mapsto s^2$ este $\mathbb{F}_2$-liniară în caracteristică 2:
  $$\text{tmp} = s\,W[j+3] + (s^2 + p)\,W[j+4]$$
  este **strict biliniară** în firele vii $(s,p,W[j+3],W[j+4])$, deci `tmp` se șterge complet prin `12 HMR` + `CZ_IF` la exact **`0 T`**. (Blocuri $B\ge 4$ introduc $U_3=s^3$, care nu mai este liniar în $s$ și costă încă 1 `mul12`, făcând `B=3` optim pentru `Q = 876`.) Total retur: **`391 mul12 = 16.422 T`**, `1.092 HMR`/shot, `Q = 876`.

### Rezultate `VERIFIED` pe `102.560` cazuri și contabilitate ne-suprapusă

| Componentă (fără nicio dublă contabilizare) | Statut | Vârf `Q` | Dus (T) | Retur (T) | Total (T) | Economie vs Ruffini |
|---|---|---:|---:|---:|---:|---:|
| Lanțul anterior de amplitudini, `quad`, `pack16`, `phase16` (`locator.py`) | `VERIFIED` | `876` | `89.910` | `89.927` | `200.774` | — |
| **Nou: deflare `B=2` + reînmulțire `B=3`+HMR pe toate 17 $F_r, F_r^{-1}$** | **`VERIFIED`** | **`876`** | **`18.564`** | **`16.422`** | **`34.986`** | **`-13.566 T` (`-27,94%`)** |
| **Subtotal combinat (strict disjunct)** | **`VERIFIED`** | **`876`** | — | — | **`235.760`** | — |
| Rămas pentru $H + H^{-1}$ **și** toate 34 de extrageri $D_r\leftrightarrow (D_r,s,p)$ | `PROJECTED` | `876` / `889` | — | — | **`< 81.476,43`** / **`< 72.266,26`** | — |

**Domeniu `VERIFIED` în [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/receipt.json):** simulare fizică literală (`CX, CCX, SWAP, HMR, CZ_IF`) pe toate cele **`102.400`** probe ponderate $w_k^2$ + **`40`** dirijate comune (`pair_sha256 = 2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c`) + **`120`** cazuri dirijate suplimentare ($D_r=X^r$, $k=r-1$, adrese înalte `4061..4095`, toate $k=0\dots 35$, toate cele 12 poziții MSB ale lui $s$), pe toate cele 17 etape $r=35,33,\dots,3$: **`0` erori de valoare, `0` erori de restaurare și `0` coeficienți HMR neplătiți** din **`111.820.800`** coeficienți ponderați (`111.995.520` total). Nu sunt incluse $H$, $H^{-1}$, extragerea coerentă $D_r\leftrightarrow(D_r,s,p)$, emisia `.kmb` sau verificatorul oficial.

---

## 6. Surse primare publice consultate

Metadatele complete și adâncimea de verificare (`search_summary`) sunt consemnate în [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/SOURCES.json):
- D. G. Cantor (1989), *On arithmetical algorithms over finite fields*, J. Combin. Theory Ser. A 50(2):285–300 — https://doi.org/10.1016/0097-3165(89)90020-4
- P. C. van Oorschot, S. A. Vanstone (1989), *A geometric approach to root finding in $\mathrm{GF}(q^m)$*, IEEE Trans. Inf. Theory 35(2):444–453 — https://doi.org/10.1109/18.32128
- C. H. Bennett (1989), *Time/Space Trade-Offs for Reversible Computation*, SIAM J. Comput. 18(4):766–776 — https://doi.org/10.1137/0218053
- E. Knill (1995), *An analysis of Bennett's pebble game*, arXiv:math/9508218 — https://arxiv.org/abs/math/9508218
- S. Winograd (1980), *Arithmetic Complexity of Computations*, SIAM CBMS-NSF Vol. 33 — https://doi.org/10.1137/1.9781611970364
- S. V. Fedorenko, P. V. Trifonov (2002), *Finding roots of polynomials over finite fields*, IEEE Trans. Commun. 50(11):1709–1711 — https://arxiv.org/abs/cs/0606035
- A. Bostan, P. Flajolet, B. Salvy, É. Schost (2006), *Fast computation of special resultants*, J. Symb. Comput. 41(1):1–29 — https://hal.science/inria-00000960
- S. Gao, T. Mateer (2010), *Additive Fast Fourier Transforms over Finite Fields*, IEEE Trans. Inf. Theory 56(12):6265–6272, §II — https://doi.org/10.1109/TIT.2010.2079016
- R. Barbulescu, J. Detrey, N. Estibals, P. Zimmermann (2012), *Finding Optimal Formulae for Bilinear Maps*, WAIFI 2012 / IACR ePrint 2012/110 — https://eprint.iacr.org/2012/110
- J. von zur Gathen, J. Gerhard (2013), *Modern Computer Algebra* (ed. 3), Cap. 14 — https://doi.org/10.1017/CBO9781139856065
- D. J. Bernstein, T. Chou, P. Schwabe (2013/2015), *McBits: fast constant-time code-based cryptography*, CHES 2013 / IACR ePrint 2015/610 — https://eprint.iacr.org/2015/610
- S.-J. Lin, W.-H. Chung, Y. S. Han (2014), *Novel Polynomial Basis and Its Application to Reed-Solomon Erasure Codes*, FOCS 2014, §§II-B, III (Thm. 3.4) — https://arxiv.org/abs/1404.3458
- B. Grenet, J. van der Hoeven, G. Lecerf (2015), *Randomized root finding over finite FFT-fields using tangent Graeffe transforms*, ISSAC 2015 — https://hal.science/hal-01104279
- B. Grenet, J. van der Hoeven, G. Lecerf (2016), *Deterministic root finding over finite fields using Graeffe transforms*, AAECC 27(3):237–257, §§3–4 — https://hal.science/hal-01104251
- C. Bachoc, O. Serra, G. Zémor (2015), *Revisiting Kneser's Theorem for Field Extensions*, Thm. 1 — https://arxiv.org/abs/1510.01354
- W.-D. Li, M.-S. Chen, P.-C. Kuo, C.-M. Cheng, B.-Y. Yang (2018), *Frobenius Additive Fast Fourier Transform*, ISSAC 2018, §3 (Thm. 3.3) — https://arxiv.org/abs/1802.03932
- G. H. Low, V. Kliuchnikov, L. Schaeffer (2024), *Trading T gates for dirty qubits in state preparation and unitary synthesis*, Quantum 8, 1375, §§2, 5 — https://arxiv.org/abs/1812.00954

## 7. Reproducere

În PowerShell 7.5+ (din acest director):

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\pair_council_04\neon_partition'
$env:TMP=$env:TEMP=$PWD.Path
python -I -B ..\guard.py check.py
```

Fișiere produse exclusiv în `neon_partition`: [REPORT.md](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/REPORT.md), [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/check.py), [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/receipt.json), [SOURCES.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/pair_council_04/neon_partition/SOURCES.json).
