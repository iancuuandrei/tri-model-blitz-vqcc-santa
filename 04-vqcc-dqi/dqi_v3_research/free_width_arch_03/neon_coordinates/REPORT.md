<!-- SPDX-License-Identifier: Apache-2.0 -->
# Coordonate dinamice alternative pentru perechea adiacentă și reziduu (DQI RS [4095, 4025, 71])

**Pistă:** `neon_coordinates` · **Instanță fixă:** Reed–Solomon $[4095, 4025, 71]$ peste $\mathbb{F}_{4096}$ (caracteristică $2$, cel mult $35$ erori distincte nenule).  
**Reper certificat (neschimbat):** `#76` — **306,231705418 B**, $q = 889$, $325.266,923695$ T taxate.  
**Praguri pentru înlocuirea integrală a părții drepte pornind din $(D, Q, E)$ la $q = 889$:** $< 90.860,054259$ T ($< 1.081,667$ produse/sens la $84$ T/produs dus+întors) pentru $300$ B și $< 80.238,458979$ T ($< 955,220$ produse/sens) pentru $290$ B (acordând gratuit conversia finală $Q \to N$, cu $94.896$ T front stâng fix + $132.891,804150$ T S3 și scanare).

---

## 1. Verdict final

**NU trecem la build (`build = false`, `net_saving = null`).** Am construit și demonstrat **două familii complet noi** de coordonate dinamice reversibile în exact **70 de cuvinte** ($840$ de qubiți de date, fără bandă externă și fără materializarea seriei complete $F_r$), le-am verificat integral pe toate cele **102.400 + 14 + 664 = 103.078** de cazuri (inclusiv recuperarea ambelor rânduri finale și a tuturor celor 70 de momente inițiale fără bandă externă), am enumerat exhaustiv toate cele **65.536** de partiții fixe $18 \to 35$ și am implementat **două prototipuri exacte la nivel de porți** cu verificare completă a valorilor, fazei externe și a **574.643.176** perechi semn HMR–intrare:

1. **Familia 1 · Perechea Riccati cuplată Frobenius $(\Psi_m, W_m) = (Q_m/D_m \bmod z^{2m},\; D_m E_m \bmod z^{2r})$ — ELIMINATĂ RIGUROS.**  
   Oferă o identitate exactă de partajare printr-un **singur operator comun** $\Theta(z)$ și decuplare par/impar Frobenius în $z^2$ fără nicio reconstrucție a lui $(D_m, Q_m)$ la pașii ordinari, dar este eliminată de trei obstrucții demonstrate: (i) autosuficiența exactă cere $4m + 2h \ge 70$ ($m \ge 17$ pentru $h = 1$, neacoperind cele $339$ de cazuri dirijate cu $m < 17$ fără extensie); (ii) blocarea multi-pas $t \ge 2$ rupe autosuficiența lui $\Psi_m \bmod z^{2m}$ ($\Psi_{18}[36:44] \ne 0$); (iii) inversarea seriei de lungime crescătoare $2m + 2 \to 70$ costă singură $1.785$ produse/sens, ridicând totalul la **$3.572$ produse/sens = $300.048$ T ($496,946$ B)** chiar **înainte** de rezolvarea Padé de ordin $35$ necesară la ieșire.
2. **Familia 2 · Bijecția Local-Schur + Transferul unimodular $\mathrm{SL}_2(\mathbb{F}[[w]])$ în 5 factori fără ancile — SPARGEM PLAFONUL MODELULUI DE RANG (287,136 B PROJECTED), DAR OBSTRUCȚIA ÎN LOC LA 49 DE ANCILE BLOCHEAZĂ CÂȘTIGUL FIZIC (353,962 B PROJECTED).**  
   - **La nivelul modelului de rang biliniar** (exact aceeași convenție ca `frontier.py` din runda 02, care a rămas blocată la $1.217$ produse/sens = $102.228$ T = $310,703$ B pe toate cele $65.536$ de partiții deoarece actualiza rândurile complete pas cu pas cu $918$ produse/sens), eliminarea reconstrucției rândurilor la pașii ordinari prin matricea de transfer locală $M_t$ coboară minimul exhaustiv peste toate cele $65.536$ de partiții la **$919$ produse/sens = $77.196$ T = $287,136$ B** pe partiția în 3 blocuri **`(24, 30, 35)`** — economisind **$298$ produse/sens** față de runda 02 și coborând sub ambele praguri ($+13.664,054$ T marjă sub $300$ B, $+3.042,459$ T marjă sub $290$ B).
   - **La nivelul programării reale în loc pe $q = 889$ ($49$ de ancile, fără acces simultan gratuit la operanzi suprascriși)**, am demonstrat **de ce** această economie de rang nu se traduce într-un câștig net fizic: (a) necesitatea restaurării $Q[0:k] \leftrightarrow \tilde{H}[2:2t]$ și a recurenței locale înaintea fuziunii $\mathrm{SL}_2$, împreună cu factorul logaritmic al produselor triunghiulare în loc (`schedule` / `schedule_banded`), ridică limita inferioară peste toate cele $65.536$ de partiții la **$1.764$ produse/sens = $148.176$ T = $353,962$ B** chiar *fără* taxa decodării transportului de coadă $\lfloor A H / z^{2t} \rfloor / D$ și *fără* controale; (b) martorii de rang afin binar pe $2.048$ de stări valide la ancora $m=18, t=5$ ating **$948 > 840$ biți** pentru $(D, Q, M_5, T)$ și $(D, Q, H, u, v, T)$ (scăderea exactă de $12$ biți din $960$ provenind din identitatea $H_0 = u_0$) și **$900 > 840$ biți** pentru $(D, A, H, T)$, confirmând imposibilitatea citirii afine simultane în $70$ de cuvinte.
   - **Pe porți (VERIFIED pe toate cele $103.078$ de cazuri):** codificatorul Local-Schur $Q[0:8] \leftrightarrow \tilde{H}[2:10]$ costă **$2.730$ T/sens la $883$ Q** ($123.693.600$ verificări HMR), iar transferul unimodular $\mathrm{SL}_2$ în 5 factori pe cele $36$ de cuvinte superioare ale $(D_{18}, Q_{18}) \mapsto (A_{23}[6:24], B_{23}[5:23])$ (cu tratare coerentă a cazului singular $c_0 = 0$) costă **$9.894$ T/sens la $884$ Q** ($449.832.392$ verificări HMR reale incluzând $18$ cazuri reale $c_0 = 0$, plus $1.117.184$ verificări sintetice cu $64$ cazuri active forțate $c_0 = 0$).

---

## 2. Familia 1 · Perechea Riccati cuplată Frobenius $(\Psi_m, W_m)$

### 2.1 Definiție și bijecție exactă în 70 de cuvinte

La orice grad normal $m \in \{0, \dots, 35\}$ cu $r = 35 - m$, din identitatea Bézout $N_m Q_m + D_m P_m = z^{2m-2}$ și normalizarea $D_m(0) = 1$ rezultă necondiționat $\gcd(D_m, Q_m) = 1$. Definim coordonatele cuplate în exact $2m + 2r = 70$ cuvinte:

$$\Psi_m(z) := \frac{Q_m(z)}{D_m(z)} \pmod{z^{2m}} \quad (2m\text{ cuvinte}), \qquad W_m(z) := D_m(z)\,E_m(z) \pmod{z^{2r}} \quad (2r\text{ cuvinte}).$$

Cum $\deg Q_m < m$, $\deg D_m \le m$, $D_m(0) = 1$ și $\gcd(D_m, Q_m) = 1$, aproximantul Padé $[m-1/m]$ al lui $\Psi_m \bmod z^{2m}$ determină unic $(D_m, Q_m)$, iar $E_m = W_m / D_m \bmod z^{2r}$.

### 2.2 Identitatea de partajare prin operator comun $\Theta(z)$ și decuplarea Frobenius

Fie un salt arbitrar $h = 1 + \operatorname{ord}_z(E_m) = 1 + \operatorname{ord}_z(W_m)$, $\bar{W} = W_m / z^{h-1}$ și $\rho = \bar{W}_0 \ne 0$. Cum $W_m = z^{h-1} D_m U$, câtul normalizat $\alpha = \rho / (D_m U) \bmod z^{h+1}$ devine independent de $D_m$:

$$\alpha(z) = \frac{\rho}{\bar{W}(z)} \pmod{z^{h+1}}.$$

Definind **operatorul comun** $\Theta(z) := A(z)/D_m(z) = \alpha(z) + \rho z^{h+1} \Psi_m(z) \pmod{z^{2m+h+1}}$, ambele coordonate evoluează simultan din același $\Theta(z)$, fără reconstrucția lui $(D_m, Q_m)$ și fără împărțire la $D_m$ în reziduu:

$$\Psi_{m+h}(z) = \frac{z^{h-1}}{\rho\,\Theta(z)} \pmod{z^{2m + 2h}}, \qquad W_{m+h}(z) = \frac{\Theta(z^2)\,W_m(z) + \rho\,z^{h-1}\,\Theta(z)}{z^{2h}} \pmod{z^{2r - 2h}}.$$

În caracteristică $2$, $\Theta(z)^2 = \Theta(z^2) = A(z)^2 / D_m(z)^2$, astfel încât:
$$\Theta(z^2)\,W_m(z) + \rho\,z^{h-1}\,\Theta(z) = \frac{A^2}{D_m^2}(D_m E_m) + \rho\,z^{h-1}\frac{A}{D_m} = \frac{A(A E_m + \rho z^{h-1})}{D_m} = z^{2h} A E_{m+h} = z^{2h} W_{m+h}.$$
Deoarece $\Theta(z^2)$ conține exclusiv puteri pare ale lui $z$, înmulțirea $\Theta(z^2) W_m(z)$ se decuplează exact în două înmulțiri de lungime $r$ pe componentele pară și impară ale lui $W_m$ (ridicarea la pătrat fiind $\mathbb{F}_2$-liniară, $0$ T).

### 2.3 Inversa fără bandă externă, domeniul exact $m \ge 17$ și obstrucțiile care elimină familia

- **Inversa fără istoric:** din $(\Psi_{m+h}, W_{m+h})$ citim $h = 1 + \operatorname{ord}_z(\Psi_{m+h})$, $\rho = 1/[\Psi_{m+h}]_{h-1}$, obținem $\Theta = z^{h-1}/(\rho \Psi_{m+h}) \bmod z^{2m+h+1}$, extragem $\Psi_m = (\Theta + \alpha)/(\rho z^{h+1}) \bmod z^{2m}$ și refacem $W_m = (z^{2h} W_{m+h} + \rho z^{h-1} \Theta)/\Theta(z^2) \bmod z^{2r}$ prin două împărțiri de lungime $r$.
- **Granița de autosuficiență $4m + 2h \ge 70$:** termenul $\rho z^{h-1} \Theta(z)$ cere $2r - (h - 1) \le 2m + h + 1 \iff 4m + 2h \ge 70$. Pentru $h = 1$, rezultă exact **$m \ge 17$**.
  - **VERIFIED (`check.py`):** toate cele **$102.414/102.414$** probe locale ($102.400$ ponderate + $14$ istorice, $1.335.387$ salturi $h=1$ și $302$ salturi $h=2$, `frame_sha = dcb2b5fa...`, `terminal_psi_sha = 309572b8...`) și **$325$** probe dirijate cu $m \ge 17$ (salturi până la $h=18$, `terminal_psi_sha = d71de8d5...`) au trecut exact în ambele sensuri, cu $0$ erori la verificarea contra $\Psi_k = Q_k/D_k \bmod z^{2k}$ din `sweep` și la recuperarea lui $E_0 = W_0/D_0$. Toate cele **$339$** de probe dirijate cu $m < 17$ au confirmat exact deficitul $2r - 2 - 2m > 0$.
- **Obstrucția de blocare $t \ge 2$:** pentru un bloc multi-pas cu $u(0) \ne 0$, $\Theta_t = v + z^2 u \Psi_m$ determină $\Theta_t$ doar modulo $z^{2m+2}$, insuficient pentru $\Psi_{m+t} \bmod z^{2m+2t}$; pentru $m=18, t=5$ am verificat constructiv că $\Psi_{18}[36:44] \ne 0$ (`block_t5_extension_nonzero = true`).
- **Obstrucția de cost (PROJECTED):** fără blocare, doar pașii unitari $m = 18 \dots 34$ costă $1.785$ produse/sens pentru inversarea lui $\Theta$ la lungime $2m+2$, $512$ produse/sens pentru decuplarea par/impar a lui $W_m$ și $1.173$ produse/sens pentru scalări și produsul $\rho \Psi_m$, total **$3.470$ produse/sens + $102$ intrare = $3.572$ produse/sens ($300.048$ T $\implies 496,946$ B)** chiar înainte de reconstrucția Padé de ordin $35$ la ieșire. Familia $(\Psi_m, W_m)$ este eliminată definitiv.

---

## 3. Familia 2 · Bijecția Local-Schur + Transferul unimodular $\mathrm{SL}_2(\mathbb{F}[[w]])$ în 5 factori

### 3.1 Teorema bijecției Local-Schur în loc și extragerea locală a lui $M_t(z)$

Fie starea $(D_m, Q_m, E_m)$ și un bloc de avans $t$ cu $H = E_m[0:2t]$, $T = E_m[2t:]$ și $s = \operatorname{ord}_z(H) < t$. Definim reziduul dual local $\tilde{H}(z)$ de lungime $2t$ prin relația exactă a perechii Bézout:

$$D_m(z)\,\tilde{H}(z) + z^2 Q_m(z)\,H(z) \equiv 1 \pmod{z^{2t}}.$$

1. Prefixul $\tilde{H}[0:s+2] = D_m^{-1} \bmod z^{s+2}$ depinde exclusiv de $D_m$ (la $s = 0$: $\tilde{H}_0 = 1$, $\tilde{H}_1 = D_1$).
2. Pentru $k = 2t - s - 2 \le m$, aplicația:
   $$Q_m[0:k] \longleftrightarrow \tilde{H}[s+2:2t]$$
   este o **bijecție afină triunghiulară exactă în loc** pe $k$ cuvinte (zero ancile de stocare): la $s = 0$, $\hat{H} := \tilde{H}[2:2t] = \big(Q_m[0:k] H[0:k] + \lfloor (D_m(1 + D_1 z) + 1)/z^2 \rfloor\big) / D_m \bmod z^k$.
3. **Extragerea lui $M_t(z)$ fără citirea lui $(D_m, Q_m)$ și fără $F_r$ complet:** la fiecare pas interior de salt $h \ge 1$ al recurenței pe perechea locală $(e, \tilde{e})$ (lungime $\le 2t$), cum $D \tilde{e} = 1 + z^{h+1} Q U \equiv 1 \pmod{z^{h+1}}$, avem $D^{-1} \equiv \tilde{e} \pmod{z^{h+1}}$, deci:
   $$\alpha(z) = \frac{\tilde{e}(z)}{U(z)/\rho} \pmod{z^{h+1}}, \qquad e' = \frac{\alpha e + \rho z^{h-1}\tilde{e}}{z^{2h}}, \qquad \tilde{e}' = \frac{U}{\rho}.$$
   Aceasta produce întreaga matrice locală de transfer $M_t(z) = \begin{pmatrix} v & z^2 u \\ \tilde{v} & z^2 \tilde{u} \end{pmatrix}$ ($\det M_t = z^{2t}$) citind exclusiv $2t$ cuvinte locale și **fără a reconstrui rândurile complete $(D, Q)$ la pașii ordinari**. Pentru tăieturi foarte mici ($m < 2t - s - 2$, exclusiv în lotul dirijat), desprindem explicit primul salt $h = s + 1$ (`small_cut_split`).

### 3.2 Teorema transferului unimodular $\mathrm{SL}_2(\mathbb{F}[[w]]/(w^m))$ și factorizarea în 5 etape

Fie polinoamele inversate în $w = 1/z$: $\bar{D}(w) = \sum_{j=0}^{m-1} D_{m-j} w^j$, $\bar{Q}(w) = \sum_{j=0}^{m-1} Q_{m-1-j} w^j$, $\bar{A}(w) = \sum_{j=0}^{m-1} A_{m+t-j} w^j$, $\bar{B}(w) = \sum_{j=0}^{m-1} B_{m+t-1-j} w^j$ și matricea inversată:

$$\bar{M}_t(w) = \begin{pmatrix} a(w) & b(w) \\ c(w) & d(w) \end{pmatrix} := \begin{pmatrix} w^t v(1/w) & w^{t-1} u(1/w) \\ w^{t-1}\tilde{v}(1/w) & w^{t-2}\tilde{u}(1/w) \end{pmatrix}.$$

**Teoremă (Liniaritate exactă, unimodularitate și factorizare fără ancile):**
1. Deoarece $\deg v \le t$ și $\deg \tilde{v} \le t - 1$, constanta $D_0 = 1$ contribuie **identic zero** la $A[t+1:m+t+1]$ și $B[t:m+t]$. Transformarea celor $2m$ cuvinte superioare este strict liniară și unimodulară pentru **orice** secvență de salturi $h_1 + \dots + h_s = t$:
   $$\begin{pmatrix} \bar{A}(w) \\ \bar{B}(w) \end{pmatrix} \equiv \bar{M}_t(w)\begin{pmatrix} \bar{D}(w) \\ \bar{Q}(w) \end{pmatrix} \pmod{w^m}, \qquad \det \bar{M}_t(w) = a(w)d(w) + b(w)c(w) \equiv 1.$$
2. **Ramura singulară $c(0) = 0$ (fără creștere de grad):** când $c(0) = 0$, unimodularitatea $a(0)d(0) = 1$ garantează necondiționat $d(0) \ne 0$. Aplicând coerent pe coloane $\bar{M}_t \leftarrow \bar{M}_t \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix}$ și pre-forfecarea $\bar{Q} \leftarrow \bar{Q} \oplus \bar{D}$ (controlat pe 1 bit $z = \text{flag} \wedge [c(0) = 0]$), obținem $a' = a + b$ (păstrând termenul de vârf $w^t = 1$), $c' = c + d$ (fără creșterea gradului, cu $c'(0) = d(0) \ne 0$) și $d' = d$ nemodificat.
3. **Factorizarea în 5 etape fără ancile (caracteristică $2$):** pentru $c(0) \ne 0$ (unitate în $\mathbb{F}[[w]]/(w^m)$), fără a calcula $c^{-1}(w)$ explicit și fără a citi $b(w)$:
   $$\begin{pmatrix} a & b \\ c & d \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ 0 & c \end{pmatrix} \begin{pmatrix} 1 & a + 1 \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 1 & 1 \end{pmatrix} \begin{pmatrix} 1 & d + 1 \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 0 \\ 0 & c^{-1} \end{pmatrix}.$$

Pentru aplicarea în loc a lui $c(w)$ (lățime de bandă $bw = t - 1$), tăierea subvectorilor `low[-bw:]`, `high[:bw]` în `couple` reduce recurența triunghiulară la $m=18, t=5$ (`bw = 4`) de la $59$ la **$47$ produse** (`schedule_banded(18, 4) = 47`), economisind $24$ de produse pe cele două factorizări ale lui $c$.

### 3.3 Verificare completă pe cuvinte (VERIFIED pe toate cele 103.078 de cazuri)

Am verificat arhitectura completă Local-Schur + $\mathrm{SL}_2$ în 5 factori pe trei partiții distincte — ancora în 6 blocuri `(23, 27, 30, 32, 34, 35)`, optimul de rang în 3 blocuri `(24, 30, 35)` și schema în 2 blocuri `(27, 35)` — pe toate cele $102.400$ probe ponderate, $14$ istorice și $664$ dirijate (toate cele $19$ tăieturi și salturi până la $35$), verificând atât potrivirea exactă cu amprentele canonice din `sweep`, cât și **inversa fără bandă externă** din perechea finală $(D_k, Q_k, 0)$ până la tăietura $m \le 18$ și apoi până la toate cele $70$ de momente inițiale $S$:

| Partiție (VERIFIED) | Lot | Cazuri | Blocuri Local-Schur & $\mathrm{SL}_2$ | Ramuri $c_0 = 0$ tratate exact | Separări tăieturi mici | Erori tur / retur tăietură / momente $S$ |
|---|---|---:|---:|---:|---:|---:|
| `(23, 27, 30, 32, 34, 35)` | Local ($w_k^2$ + istoric) | 102.414 | 396.083 | 84 | 0 | 0 / 0 / 0 |
| `(23, 27, 30, 32, 34, 35)` | Dirijat | 664 | 1.202 | 12 | 158 | 0 / 0 / 0 |
| `(24, 30, 35)` | Local ($w_k^2$ + istoric) | 102.414 | 269.071 | 63 | 0 | 0 / 0 / 0 |
| `(24, 30, 35)` | Dirijat | 664 | 866 | 5 | 158 | 0 / 0 / 0 |
| `(27, 35)` | Local ($w_k^2$ + istoric) | 102.414 | 198.180 | 52 | 0 | 0 / 0 / 0 |
| `(27, 35)` | Dirijat | 664 | 663 | 3 | 175 | 0 / 0 / 0 |

Amprente canonice verificate identice cu `j.receipt('sweep')`:
- `source_hash`: `70d5835bf7d6fb007428f18b599f5f2e9524ee8e3843b6589165b11ee27d40ac`
- `extras_hash`: `13409f024f904e9706d013a06ff61ba09195abed67b2288ba3b7c7fc83b6672b`
- `local frame_sha`: `dcb2b5fad77ec69803894c5bcca27f83be273d53ed5655215f064db58b671ee7`
- `local final_DQ_sha`: `4f9980d838afc145d07a07a576c3d5a98997212bf551c92b7cbb5ca99ed94174`
- `designed frame_sha`: `c4c067eca8154ff60b2732725ba8c82a06f52b2275581db625991b6738129129`
- `designed final_DQ_sha`: `eb6bda1cbd92dfadf9dbad66cedef4cd29ecd7d3b2fc789dcb2317b4c3c7a852`

---

## 4. Enumerarea exhaustivă a celor 65.536 de partiții și obstrucția de rang afin

### 4.1 Modelul de cost din principii prime (PROJECTED, $q = 889 \dots 1150$)

Am enumerat toate cele $2^{16} = 65.536$ de partiții fixe ale traseului ordinar $18 \to 35$ în cinci modele comparabile direct cu `frontier.py` ($84$ T per produs dus+întors; pentru toate modelele, verificarea lățimii în intervalul $q \in [889, 1150]$ prin `j.whole3` selectează tot $q = 889$):

| Model de cost (PROJECTED, $q = 889$) | Partiție optimă | Produse / sens | T ambele sensuri | Scor total (B) | Marjă $300$ B (T) | Marjă $290$ B (T) |
|---|---|---:|---:|---:|---:|---:|
| Referință runda 02 (`frontier.py`, rânduri pas cu pas) | `(23, 27, 30, 33, 35)` | 1.217 | 102.228 | 310,703 | $-11.368$ | $-21.990$ |
| **Local-Schur + $\mathrm{SL}_2$, rang biliniar (coadă $E$)** | **`(24, 30, 35)`** | **919** | **77.196** | **287,136** | **$+13.664$** | **$+3.042$** |
| Local-Schur + $\mathrm{SL}_2$, rang biliniar (coadă Frobenius $W$) | `(24, 30, 35)` | 960 | 80.640 | 290,378 | $+10.220$ | $-402$ |
| **În loc $49$ ancile (fără taxa de suprapunere a transportului, coadă $E$)** | `(24, 29, 30, 31, 32, 33, 34, 35)` | **1.764** | **148.176** | **353,962** | **$-57.316$** | **$-67.938$** |
| În loc $49$ ancile (fără taxa de suprapunere, coadă $W$) | `(23, 28, 29, 30, 31, 32, 33, 34, 35)` | 1.781 | 149.604 | 355,306 | $-58.744$ | $-69.366$ |
| Riccati $(\Psi_m, W_m)$ pas cu pas (fără Padé de ieșire) | unitar | 3.572 | 300.048 | 496,946 | $-209.188$ | $-219.810$ |

Comparație pe partiții fixe reprezentative (produse/sens):

| Partiție | Runda 02 | `rank_E` | `rank_W` | `inplace_E` (fără transport/controale) | `inplace_W` (fără transport/controale) |
|---|---:|---:|---:|---:|---:|
| `(23, 27, 30, 32, 34, 35)` (ancora 6 blocuri) | 1.217 | 1.098 | 1.127 | 1.854 | 1.889 |
| `(24, 30, 35)` (3 blocuri) | 1.267 | **919** | **960** | 1.913 | 1.994 |
| `(27, 35)` (2 blocuri) | 1.398 | 967 | 1.011 | 2.095 | 2.206 |
| `(35,)` (1 bloc complet) | 1.845 | 1.396 | 1.446 | 3.059 | 3.200 |

**De ce există prăpastia de la $919$ la $1.764$ produse/sens?**
1. **Rangul biliniar (`919` produse/sens)** arată clar că problema fundamentală a rundei 02 nu era doar transportul de coadă ($299$ produse), ci blocarea în $918$ produse de actualizare pas cu pas a rândurilor complete: mutarea pe blocuri de transfer $M_t$ scade costul de rang cu **$298$ produse/sens** (până la **$287,136$ B**).
2. **Realizarea în loc la $49$ de ancile (`1.764` produse/sens)** suferă însă trei multiplicatori structurali: (i) triunghiulara în loc `schedule(n)` / `schedule_banded(n, bw)` plătește $O(n \log n)$ în loc de rangul $2n - 3$ (`2 * 47 + 18 + 21 + 22 = 155` produse pentru $\mathrm{SL}_2$ la $m=18, t=5$ vs $93$ rang biliniar); (ii) pentru a restaura $Q[0:k]$ înainte ca $\mathrm{SL}_2$ să acționeze pe $(D, Q)$ complet, codificarea $Q \leftrightarrow \tilde{H}$ și pașii locali Schur trebuie necalculați ($2\times$); (iii) coada $T$ în loc plătește $2 \cdot \text{schedule}(L)$ (chiar înainte de transportul $\lfloor A H / z^{2t} \rfloor / D$).

### 4.2 Martori de rang afin binar (VERIFIED pe $2.048$ stări valide la $m=18, t=5, s=0$)

| Vector de operanzi simultani | Cuvinte | Biți | Rang afin $\mathbb{F}_2$ măsurat | Amprentă SHA-256 martor | Consecință |
|---|---:|---:|---:|---|---|
| Stare Riccati $(\Psi_{18}, W_{18})$ | 70 | 840 | **840** | `5a30dfd42b1241bb...` | Bijecție exactă în $70$ cuvinte |
| Stare Local-Schur $(D[1:], \tilde{H}[2:10], Q[8:], H, T)$ | 70 | 840 | **840** | `9ac441f35d915428...` | Bijecție exactă în $70$ cuvinte |
| Stare comprimată $(D[1:], Q, v[1:], u, T)$ | 70 | 840 | **840** | `ef9040cafa1f8188...` | Bijecție exactă în $70$ cuvinte |
| $(D[1:], Q, H, v[1:], u, T)$ | 80 | 960 | **948** | `88d531d6dd6d7c18...` | **$948 > 840$** ($12$ biți dependenți din $H_0 = u_0$): $H$ și $(u, v)$ nu pot coexista cu $(D, Q, T)$ |
| $(D[1:], Q, v[1:], u, \tilde{v}, \tilde{u}, T)$ | 79 | 948 | **948** | `2106061b508a8372...` | **$948 > 840$**: întreaga matrice $M_5$ cu $4$ intrări nu poate coexista cu $(D, Q, T)$ |
| $(D[1:], A[1:], H, T)$ | 75 | 900 | **900** | `d70f761ab88adb46...` | **$900 > 840$**: operanzii transportului de coadă nu admit citire afină simultană |

---

## 5. Prototipuri exacte la nivel de porți (VERIFIED pe toate cele $103.078$ de cazuri)

Ambele circuite includ explicit toți cei **$840$ de qubiți de date vii + $1$ bit furnizat** pentru ramura activă $m = 18, t = 5, s = 0$ (`flag_sha` identic cu `opening.json` pe toate cele trei loturi: `weighted` $102.243$ active / $157$ inactive, `historical` $14/0$, `designed` $155/509$). Pe ramurile dezactivate, ambele circuite sunt identitatea exactă la nivel de bit, chiar și când pivotul este nul. Ambele au fost rulate dus și întors cu fază externă liniară intercalată între sensuri, verificând fiecare semn HMR și curățarea completă a ancilelor (`value_errors = 0`, `phase_errors = 0`, `dirty_scratch = 0`).

### 5.1 Prototipul A · Codificatorul Local-Schur în loc $Q[0:8] \leftrightarrow \tilde{H}[2:10]$ ($25$ porturi din $70$)

| Componentă (`local_schur`, $m=18, t=5, s=0$) | T dus | T întors | Vârf Q | Verificări HMR totale ($103.078$ cazuri) |
|---|---:|---:|---:|---:|
| Înmulțire în loc $Q[0:8] \leftarrow Q[0:8] \cdot H[0:8]$ (`mul_H`) | 1.254 | 1.254 | — | — |
| Decalaj $D_j + D_1 D_{j-1}$ cu $D_1^2$ liniar $0$ T (`D_offset`) | 402 | 402 | — | — |
| Împărțire în loc la $D[0:8]$ (`div_D`) | 918 | 918 | — | — |
| Factori de scară condiționali pe $H_0$ (`scales`) | 156 | 156 | — | — |
| **Total izolat, VERIFIED** | **2.730** | **2.730** | **883** | **123.693.600** ($1.200$/probă) |

### 5.2 Prototipul B · Transferul unimodular $\mathrm{SL}_2$ în 5 factori pe cele $36$ de cuvinte superioare ($55$ porturi din $70$)

Realizează într-un singur bloc reversibil toți cei $5$ pași $18 \to 23$ pe $(D[1:19], Q[0:18]) \mapsto (A[6:24], B[5:23])$, tratând coerent ramura singulară $c_0 = 0$ printr-un bit intern $z = \text{flag} \wedge [c_0 = 0]$ și transformarea pe coloane $(a, c) \leftarrow (a + b, c + d)$, $\bar{Q} \leftarrow \bar{Q} \oplus \bar{D}$ (care păstrează gradul și garantează $c'_0 = d_0 \ne 0$).

| Componentă (`sl2_5factor`, $m=18, t=5, s=0$) | T dus | T întors | Vârf Q | Verificări HMR totale ($103.078$ cazuri) |
|---|---:|---:|---:|---:|
| Detecție coerentă $z = \text{flag} \wedge [c_0 = 0]$ și ștergere (`c0_flag`) | 24 | 24 | — | — |
| Corecție coerentă pe coloane pentru $c_0 = 0$ (`c0_fallback`) | 432 | 432 | — | — |
| Împărțire triunghiulară cu bandă `bw=4` la $c(w)$ (`div_c_banded`, $47$ prod. + $18$ scări) | 3.294 | 3.294 | — | — |
| Forfecare 1: $\bar{D} \oplus= (d(w)+1)\bar{Q}$ (`shear_d`, $21$ prod.) | 1.134 | 1.134 | — | — |
| Forfecare mediană: $\bar{Q} \oplus= \bar{D}$ (`shear_mid`, $216$ CCX) | 216 | 216 | — | — |
| Forfecare 2: $\bar{D} \oplus= (a(w)+1)\bar{Q}$ (`shear_a`, $22$ prod. + $156$ CCX) | 1.344 | 1.344 | — | — |
| Înmulțire triunghiulară cu bandă `bw=4` cu $c(w)$ (`mul_c_banded`) | 3.294 | 3.294 | — | — |
| Factori de scară condiționali pe $c_0$ (`scales`) | 156 | 156 | — | — |
| **Total izolat, VERIFIED** | **9.894** | **9.894** | **884** | **449.832.392** ($4.364$/probă) |

- **Ramura $c_0 = 0$ exercitată real și sintetic (VERIFIED):** pe loturile reale au apărut **$18$ cazuri active cu $c_0 = 0$** ($17$ în `weighted`, $1$ în `designed`), toate trecute cu $0$ erori. În plus, am rulat un test dirijat sintetic dedicat ($256$ cazuri, $128$ active, **$64$ cazuri active forțate cu $c_0 = 0$**, $1.117.184$ verificări HMR, vârf $884$ Q, $9.894$ T/sens, $0$ erori).
- **Scop și omisiuni explicite ale prototipurilor:** Prototipul B primește intrările $(a, b, c, d)$ ale lui $M_5$ pe $19$ porturi de date distincte (total $55 \le 70$ cuvinte active în testul izolat); așa cum dovedește martorul de rang afin $948 > 840$, aceste $19$ cuvinte nu pot coexista simultan cu $(D, Q, T)$ în $70$ de cuvinte. Lipsesc de asemenea circuitul local $(H, \tilde{H}) \to M_5$ în $49$ ancile, completarea coeficienților mici $(A[1:6], B[0:5])$, ștergerea lui $M_5$ din $(A, B)$, decuplarea transportului de coadă $\lfloor A H / z^{2t} \rfloor / D$, controlul coerent al salturilor și ramurilor non-ordinare ($s > 0$, avans scurt, $m \le 17$) și conversia finală $Q \to N$.

---

## 6. Concluzie și implicații pentru runda următoare

1. **Câștigul algebric real:** evitarea reconstrucției rândurilor complete la pașii ordinari (prin matricea de transfer locală $M_t$ extrasă din $(H, \tilde{H})$ fără $F_r$ complet și aplicată în bloc prin factorizarea unimodulară $\mathrm{SL}_2$) sparge bariera modelului de rang din runda 02 ($1.217 \to 919$ produse/sens, $310,703\text{ B} \to 287,136\text{ B}$).
2. **Bariera fizică identificată cu precizie:** la lățime strictă $q = 889$ ($49$ de ancile), orice schemă pe blocuri care operează *în loc* prin produse triunghiulare $O(n \log n)$ și trebuie să restaureze $Q[0:k]$ și să rezolve suprapunerea transportului de coadă ($900$–$948 > 840$ biți) pierde întregul câștig de rang ($919 \to 1.764+$ produse/sens). Pentru a converti avantajul blocării într-un scor fizic $< 300$ B ar fi necesară fie o transformare care **evită** complet restaurarea lui $Q$ și dubla triunghiulară $c^{-1}, c$, fie o formulare a transferului de coadă care nu necesită simultan operanzii suprascriși $D, A, H, T$.
3. **Reproducere:** `python -I -B ..\guard.py check.py` din directorul `neon_coordinates` (cu prefixul de mediu din contract) reproduce determinist [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_coordinates/receipt.json) și [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/free_width_arch_03/neon_coordinates/handoff.json) cu vârf RSS măsurat în jur de $105$ MB ($< 295$ MB).
