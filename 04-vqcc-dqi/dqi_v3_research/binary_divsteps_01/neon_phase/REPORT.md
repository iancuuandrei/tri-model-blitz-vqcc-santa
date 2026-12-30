<!-- SPDX-License-Identifier: Apache-2.0 -->
# Raport `neon_phase` — Descompunere Cubic CP ($\Lambda^3(\mathbb{F}_2^N)$ / `CCZ`) pe blocurile mixte din `#76`

## 1. Verdict și încadrare

- **`CERTIFIED` (doar arhiva `#76`)**: $Q = 889$, $325{,}796$ T statici (`319,577 CCX + 5,331 CCZ + 888 CSWAP`, `Z_POW = 0`), medie oficială $325{,}266.92369466147$ T/shot, scor oficial `306.231705418 B`.
- **`VERIFIED` (munca curentă `neon_phase`)**:
  - **Demonstrații exacte fără goluri pentru câmpuri mici ($N \in \{6, 8, 9\}$)**: $R_{\Lambda^3}(\mathrm{mul}_{\mathrm{GF}(4)}) = 3$, $R_{\Lambda^3}(\mathrm{paired}_{\mathrm{GF}(4)}) = 4$, $R_{\Lambda^3}(\mathrm{mul}_{\mathrm{GF}(8)}) = 6$ (rangul cubic CP complet în 3 căi coincide exact cu rangul tripartit).
  - **Auto-validare autonomă a motorului C++20**: motorul redescoperă din zero `pair_gf4` ($6 \to 5$), `paired_gf8` ($9 \to 7$), descoperă o comprimare norm-cuplată peste $\mathrm{GF}(8)$ (`pair_gf8_norm6_semi`: $12 \to 11$), redescoperă integral comprimarea `#76` a lui `pair25` pornind de la `std30` necuplat ($30 \to 25$) și comprimă sămânța polarizată $\mathrm{GF}(16)$ a lui `paired62` ($110 \to 109$).
  - **Căutare deterministă mărginită pe blocurile reale `#76`**: niciuna dintre rulările din bugetul reproductibil (~58 s CPU efectiv) nu a găsit un certificat strict sub pragurile `#76`: `paired62` rămâne la **62**, `pair25` (`norm15` și chiar `allAB36`) rămâne la **25**, `pair70` (`norm42`) rămâne la **70**.
  - **Verificare exactă la nivel de porți reversibile (0 ancile, 0 porți `H`)**: certificatul cubic CP în 3 căi pe 48 fire pentru `paired62` (62 `CCZ` + 80 `CZ` + 0 `Z` + 2,794 `CX`) este verificat pe toate cele **18,473** intrări de pondere Hamming $\le 3$ (certificând exact polinomul de grad $\le 3$ pe toate cele $2^{48}$ intrări) + 4,096 shot-uri aleatorii (`0` erori); oracolul de fază mascat clasic în 2 etape pe 42 fire pentru `pair25` (max 25 `CCZ`/shot + 120 `CZ` + 5 `Z`) este verificat pe **1,024** shot-uri (`0` erori de valoare, `0` erori de fază, inclusiv măști și operanzi nuli).
- **`PROJECTED`**: `build: false`, `net_saving: null`, `new_score: null`. Rezultatul negativ mărginit la $N \in \{30, 48, 60\}$ **nu** constituie o demonstrație de optimalitate globală. Nu s-au efectuat emisii, compilări de circuit complet sau rulări ale verificatorului oficial.

---

## 2. Recensământ exact `#76` al blocurilor mixte analizate (`VERIFIED`)

Extras determinist din `RESULTS.json` și `evidence.zip/isolated/receipts/accounting/charge_paths.csv` (total: **49,896 T statici**):

| Bloc `#76` | Apel sursă | Instanțe | Cost/apel | T statici | Tip porți / `kickmix` | Economie la $-1$ `CCZ` |
|---|---|---:|---:|---:|---|---:|
| `paired62` $(y x, y x^2)$ peste $\mathrm{GF}(2^{12})$ | `aligned_native.py:52/altered` (`minorcircuit_22187.json`) | 720 | 62 | 44,640 | `CCX` (actualizare de valoare pe țintă murdară, 0 ancile, 0 `H`) | 720 T |
| `pair25` + `norm15` peste $\mathrm{GF}(64)$ | `return_pass.py:stream` (66) + `phase6.py` (15) | 81 | 25 + 15 | 2,025 + 1,215 = 3,240 | `CCZ` (`_selected_parity_ccz`: 1,200 T) + `init_and/CZ/del_and` (825 T) + `norm_paid` (1,215 T) | 81 T |
| `pair70` + `norm42` peste $\mathrm{GF}(2^{12})$ | `phase_lift.py:emit` + `norm_paid` | 18 | 70 + 42 | 1,260 + 756 = 2,016 | `init_and/CZ/del_and` (oracol de fază live, 0 `H`) | 18 T |

---

## 3. Justificarea completitudinii probelor exacte pe câmpuri mici (`VERIFIED`)

În $\Lambda^3(V^*)$ ($V = \mathbb{F}_2^N$), fiecare 3-plan $W = a \wedge b \wedge c$ are o 3-formă decomposable unică (deoarece $\mathbb{F}_2^\times = \{1\}$). Contracția $\iota_v(W)$ cu un vector primal $v \in V$ este o 2-formă alternantă decomposable: are rang $0$ dacă $v \in W^\perp$ și rang exact $2$ dacă $v \notin W^\perp$.

1. **`mul_gf4` ($N = 6$, exact $R_{\Lambda^3} = 3$)**:
   - Limita superioară: descompunere Karatsuba de 3 termeni verificată pe toate cele $4 \times 4 = 16$ perechi.
   - Limita inferioară (completă): pe toți cei $2^6 - 1 = 63$ vectori $v \ne 0$, $\operatorname{rank}(\iota_v(T)) = 4$. Dacă $T = W_1 + W_2$ ($r \le 2$), atunci $\dim(W_1^\perp) = 6 - 3 = 3 \ge 1$; pentru orice $0 \ne v \in W_1^\perp$ avem $\operatorname{rank}(\iota_v(T)) = \operatorname{rank}(\iota_v(W_2)) \le 2 < 4$, contradicție.

2. **`paired_gf4` ($N = 8$, exact $R_{\Lambda^3} = 4$)**:
   - Limita superioară: 4 termeni (baza standard $(x_i, y_j)$).
   - Limita inferioară (completă, fără goluri): pe toți cei $2^8 - 1 = 255$ vectori $v \ne 0$, histograma rangurilor de contracție este `{2: 9, 4: 102, 6: 144}` (0 vectori de rang 0 $\implies r \le 2$ exclus imediat, căci $\dim((W_1 + W_2)^\perp) \ge 2$).
   - Presupunem $T = W_1 + W_2 + W_3$ ($r = 3$). Atunci $\dim((W_1 + W_2)^\perp) \ge 8 - 6 = 2$. Alegem orice subspațiu 2-dimensional $P = \{0, v_1, v_2, v_1 \oplus v_2\} \subseteq (W_1 + W_2)^\perp$. Pentru fiecare $v \in P \setminus \{0\}$, $\iota_v(T) = \iota_v(W_3)$. Deoarece $\min_{v \ne 0}\operatorname{rank}(\iota_v(T)) = 2$, rezultă $P \cap W_3^\perp = \{0\}$, deci evaluarea $W_3 \to P^*$ este surjectivă. Există deci o bază $(e_1, e_2, e_3)$ a lui $W_3$ cu $e_1(v_1)=1, e_1(v_2)=0$, $e_2(v_1)=0, e_2(v_2)=1$, $e_3(v_1)=e_3(v_2)=0$. Aceasta forțează simultan:
     - toți cei 3 vectori nenuli din $P$ au $\operatorname{rank}(\iota_v(T)) = 2$;
     - dubla contracție $\iota_{v_2}(\iota_{v_1}(T)) = e_3 \ne 0$;
     - $\operatorname{rowspace}(\iota_{v_1}(T)) + \operatorname{rowspace}(\iota_{v_2}(T)) = \operatorname{span}(e_1, e_2, e_3) = W_3$ are dimensiune exact 3 și reproduce exact ambele contracții $\iota_{v_1}(W_3), \iota_{v_2}(W_3)$.
   - Verificare exhaustivă: cei 9 vectori de rang 2 conțin exact **6** subspații 2-dimensionale $P$ (verificate integral și validate printr-o aserțiune independentă `all_p2` că niciun 2-plan nu lipsește); **0** dintre cele 6 produc $e_3 \ne 0$ cu suport de dimensiune 3, deci **0** candidați $W_3$. Contradicție $\implies R_{\Lambda^3} = 4$.

3. **`mul_gf8` ($N = 9$, exact $R_{\Lambda^3} = 6$)**:
   - Limita superioară: 6 termeni (Karatsuba peste $\mathbb{F}_2[t]/(t^3 + t + 1)$), verificată pe toate cele 64 perechi.
   - Limita inferioară (completă, fără goluri): pe toți cei $2^9 - 1 = 511$ vectori $v \ne 0$, $\operatorname{rank}(\iota_v(T)) = 6$.
     - $r \le 4$ imposibil: $\dim((W_1 + W_2)^\perp) \ge 9 - 6 = 3 \ge 1 \implies \exists v \ne 0$ cu $\operatorname{rank}(\iota_v(T)) \le 2 + 2 = 4 < 6$.
     - Dacă $T = W_1 + \dots + W_5$ ($r = 5$): **fiecare** dintre cele $\binom{5}{3} = 10$ triplete trebuie să satisfacă $W_i \oplus W_j \oplus W_k = (\mathbb{F}_2^9)^*$, altfel un vector nenul din $(W_i + W_j + W_k)^\perp$ ar lăsa cel mult 2 plane active și rang $\le 4 < 6$.
     - Normalizare $\mathrm{GL}_9(\mathbb{F}_2)$ (care păstrează multisetul rangurilor de contracție și 3-formele exacte peste $\mathbb{F}_2$): din $W_1 \oplus W_2 \oplus W_3 = (\mathbb{F}_2^9)^*$ fixăm baza $W_1, W_2, W_3$; din tripletele $(2,3,4), (1,3,4), (1,2,4)$ obținem $W_4 = \{(x, Ax, Bx)\}$ cu $A, B \in \mathrm{GL}_3(\mathbb{F}_2)$, iar $\operatorname{diag}(I_3, A^{-1}, B^{-1})$ duce $W_4$ la $\{(x, x, x)\}$ păstrând $W_1, W_2, W_3$.
     - Ultimele 6 triplete cu $W_5$ caracterizează complet $W_5 = \{(x, Cx, Dx)\}$ prin condițiile necesare și suficiente: $C, D, C+I, D+I, C+D \in \mathrm{GL}_3(\mathbb{F}_2)$. În $\mathrm{GL}_3(\mathbb{F}_2)$ (ordin 168), exact **48** de matrice satisfac $M, M+I \in \mathrm{GL}_3(\mathbb{F}_2)$, acoperite integral de **2** clase de conjugare ($t^3 + t + 1$ și $t^3 + t^2 + 1$; verificat algoritmic prin `conj_union == set(no_ev1)`).
     - Verificăm exhaustiv **ambele**: toate cele **24** cazuri canonice (modulo conjugarea diagonală $\operatorname{diag}(P, P, P)$) **și direct toate cele 576 de perechi valide $(C, D)$ fără reducere prin conjugare**. În **100%** din cazuri (24/24 și 576/576), profilul de rang $(\min, \max)$ pe toți cei 511 vectori este **`4-8`**, cu **0** cazuri de rang constant 6. Contradicție $\implies R_{\Lambda^3} = 6$.

---

## 4. Căutare cubic CP, mutări nelocale și ablație controlată (`VERIFIED`)

Motorul determinist C++20 ([cubic_cp_search.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/cubic_cp_search.cpp)) operează în $\Lambda^3(\mathbb{F}_2^N)$ ($N \le 64$) cu reprezentare canonică RREF a 3-planelor, indexare $O(n \log n)$ pe bucket-uri de vectori, absorbitor exact modulo spațiul sloturilor de normă (`NormSpan`) și injecție simplactică multi-slot, plus 4 mutări nelocale exacte:
- **Move A (`nlA`)**: refactorizare subspațiu $d \le 6$ prin tabela Plücker exactă a tuturor celor 1,395 plane din $\mathbb{F}_2^6$ + decojire prin contracție la $d = 7$.
- **Move B (`nlB`)**: refactorizare globală $\mathrm{Sp}(2m, \mathbb{F}_2)$ a tuturor planelor ce partajează un vector comun $u$.
- **Move C (`nlC`)**: tăietură prin hiperplan și refactorizarea feliei de traversare.
- **Move D (`nlD`, mutare nouă — *2-Plane Pencil Bridge*)**: pe trei clustere $u_1 \wedge M_1 + u_2 \wedge M_2 + (u_1 \oplus u_2) \wedge M_3$, adaugă aceeași 2-formă arbitrară $M'$ tuturor celor trei ramuri ($u_1 \wedge (M_1 \oplus M') + u_2 \wedge (M_2 \oplus M') + (u_1 \oplus u_2) \wedge (M_3 \oplus M')$) și re-factorizează simplactic simultan toate trei ramurile fără a pierde termeni $u_1 \wedge u_2 \wedge y$.

Fiecare rulare este reverificată independent în Python prin reconstrucția exactă a tensorului cubic (0 nepotriviri).

### Auto-validare și câmpuri mici

| Caz | $N$ | Start $\to$ Best | Observație |
|---|---:|---:|---|
| `pair_gf4_norm_semi` | 10 | **6 $\to$ 5** | Redescoperă autonom `pair5` (3 sloturi normă) |
| `pair_gf4_standalone` / `dot2_gf4_full3` | 10 | 6 $\to$ 6 / 6 $\to$ 6 | Certificate 3-way mixed verificate |
| `paired_gf8_from9_semi` / `from7_full3` | 12 | **9 $\to$ 7** / 7 $\to$ 7 | Redescoperă autonom bariera 7 peste $\mathrm{GF}(8)$ |
| `pair_gf8_norm6_semi` | 15 | **12 $\to$ 11** | Descoperire autonomă norm-cuplată peste $\mathrm{GF}(8)$ (10 semi + 1 tripartit; nu bate $5\times 5 = 25$ pe $\mathrm{GF}(64)$, căci $3 \times 11 = 33$) |
| `pair_gf16_from15_semi` / `full3` / `allAB16` | 20 | 15 $\to$ 15 | Nicio scădere sub 15 nici cu toate 16 perechile $(a_i, b_j)$ gratuite |

### Blocuri reale `#76` și ablație local vs nelocal

| Bloc & Configurație | Pași | Start $\to$ Best | Plane non-$Z$-sep. / `full3` | `nlA` | `nlB` | `nlC` | `nlD` | Absorbții normă | `CZ` / `Z` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pair25` `from30_norm15_semi_nl` | 80k | **30 $\to$ 25** | 0 / 0 | 0 | 7 | 0 | 1 | 3,297 | 33 / 0 |
| `pair25` `norm15_full3_local_only` | 70k | 25 $\to$ 25 | 9 / 9 | 0 | 0 | 0 | 0 | 2,794 | 70 / 6 |
| `pair25` `norm15_full3_nl_s1` | 70k | 25 $\to$ 25 | 3 / 3 | 126 | 16 | 6 | 12 | 2,612 | 70 / 6 |
| `pair25` `norm15_full3_nl_s2` | 70k | 25 $\to$ 25 | 6 / 6 | 115 | 19 | 3 | 16 | 2,792 | 83 / 5 |
| `pair25` `allAB36_full3_nl` | 55k | 25 $\to$ 25 | 12 / 12 | 164 | 25 | 5 | 13 | 3,200 | 68 / 5 |
| `paired62` `semi_Z` / `repart_Y` / `repart_X` | 45k | 62 $\to$ 62 | 0 / 0 (6 repart. pe X) | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 18 |
| `paired62` `full3_local_only` | 75k | 62 $\to$ 62 | 9 (4 full3 + 5 repart.) | 0 | 0 | 0 | 0 | 0 | 37 / 0 |
| `paired62` `full3_nl_s1` (certificat verificat) | 75k | 62 $\to$ 62 | 14 (5 full3 + 9 repart.) | 68 | 32 | 1 | 6 | 0 | 80 / 0 |
| `paired62` `full3_nl_s2` / `s3` | 75k | 62 $\to$ 62 | 4 / 6 repart. | 62/35 | 31/19 | 0/0 | 4/3 | 0 | 27 / 32 |
| `paired62` `alt_gf8crt_seed` (67 termeni, `full3_nl`) | 60k | 67 $\to$ 67 | 16 (6 full3 + 10 repart.) | 46 | 15 | 0 | 3 | 0 | 205 / 9 |
| `paired62` `gf16_polar110_seed` (`full3_nl`) | 35k | **110 $\to$ 109** | 45 / 45 | 32 | 25 | 0 | 0 | 0 | 424 / 13 |
| `pair70` `norm42_semi_nl` / `norm42_full3_nl` | 25k | 70 $\to$ 70 | 0 / 35 | 0/31 | 0/5 | 0/0 | 0/1 | 2,382/1,430 | 132/459 |

**Concluzia ablației**: mutările nelocale A–D sunt puternic active în comprimarea excursiilor din varietatea 3-way mixed (de ex. 160 scăderi pe `pair25_s1`, 107 scăderi pe `paired62_s1`, iar `nlB`+`nlD` participă direct la redescoperirea `30 -> 25` pe `pair25`), însă niciun traseu nu a străpuns platourile 62, 25 sau 70 — inclusiv la repartitionare (`semi_Y`, `semi_X`), la deschiderea tuturor celor 36 de perechi $(a_i, b_j)$ pe `pair25` (`allAB36`) și de la semințe algebrice independente (`alt_gf8crt` 67, `gf16_polar110` 110).

---

## 5. Contabilitate arhitecturală (`kickmix`), termeni `CZ`/`Z`, timp de mască și Waring vs `CCZ`

1. **Absența porții `H` în `kickmix` (mixt vs tripartit)**:
   - Pentru blocul de **actualizare de valoare** `paired62` din `aligned_native.py` (`(d, e) ^= F(head, n)`), orice plan 3-way mixed care amestecă biții de ieșire $z$ în controale necesită $H^{\otimes 24}$ pe registrul țintă murdar `(d, e)`, neacceptat de `kickmix`; doar formele separate pe țintă $(X \oplus Y) \mid Z$ (`CCX`) pot intra direct fără `H`.
   - Pentru **oracolele de fază live** `pair25` (`return_pass.py`, `phase6.py`) și `pair70` (`phase_lift.py`), toate registrele $(a, b, z, t_k)$ sunt deja qubiți live în baza de calcul. Un certificat 3-way mixed se execută direct în `kickmix` cu **0 porți `H` și 0 ancile suplimentare**: proiecțiile pe $(a, b, z)$ folosesc `CX` controlați clasic de mască din $t_k$ în pivoții `(a, b, z)`, picioarele rămase în $S^*$ folosesc pivotare reversibilă CNOT pe ținte / `_selected_parity_ccz`, iar reziduurile pătratice/liniare devin `CZ`/`Z` (inclusiv $S \times S$ controlate clasic, toate la **0 T**).
2. **Timpul măștilor (`norm_paid` vs `pair25`/`pair70`)**: Etapa 1 (`norm_paid`) rulează **înainte** de inversia $z = N(a, b)^{-1}$; ponderile libere $F[t].w \in S^*$ depind exclusiv de măștile clasice deja disponibile înainte de inversie (condiție satisfăcută în `#76`). Etapa 2 (`pair25`/`pair70`) rulează după ce $z$ există.
3. **Verificare exactă a polinomului de fază și controale negative (`VERIFIED`)**:
   - **`paired62` (48 fire, 0 ancile, 0 `H`)**: 62 `CCZ` + 80 `CZ` + 0 `Z` + 2,794 `CX`; **0 / 18,473** erori pe toate intrările de pondere Hamming $\le 3$ (certificare matematică completă pe $2^{48}$ intrări) + **0 / 4,096** erori pe shot-uri aleatorii; fire păstrate identic. Control negativ fără `CZ`/`Z`: **2,724 / 18,473** și **1,986 / 4,096** erori de fază.
   - **`pair25` (42 fire live, oracol în 2 etape cu măști clasice, 0 ancile, 0 `H`)**: max 25 `CCZ`/shot (`rank_abz` = `{2: 22, 3: 3}`), 56 `CZ(abz,abz)` + 64 `CZ(abz,S)` + 0 `CZ(S,S)` + 2 `Z(abz)` + 3 `Z(S)`; **0 / 1,024** erori de valoare și **0 / 1,024** erori de fază (inclusiv $m_0 = m_1 = 0$ și operanzi nuli). Control negativ fără `CZ`/`Z`: **530 / 1,024** erori de fază.
4. **De ce rangul Waring / $T$ nu este economie facturată în `#76`**:
   - Expansiunea în $\mathbb{Z}_8$ a unui `CCZ` ($4 x y z = x + y + z - (x \oplus y) - (x \oplus z) - (y \oplus z) + (x \oplus y \oplus z) \pmod 8$) dă $7$ porți $T$ naiv, cu anulări între termeni comuni:
     - `paired_gf4` (4 `CCZ`): $28 \to 20$ porți $T$ impare (**$-8$ Waring $T$**, dar **0 economie facturată**);
     - `paired62` (62 `CCZ`, atât tripartit `#76` cât și certificatul 3-way mixed): $434 \to 424$ porți $T$ impare (**$-10$ Waring $T$**, dar **0 economie facturată**);
     - `pair25` (25 `CCZ`): $175 \to 175$ porți $T$ impare (**0 anulare Waring**, **0 economie facturată**).
   - În `#76` (`Z_POW = 0`), metrica oficială taxează `CCX`/`CCZ`/`CSWAP` întregi; reducerea numărului de termeni impari mod 8 într-un polinom de fază Clifford+$T$ nu reduce numărul de porți Toffoli/CCZ fără o schimbare de model de porți (nepermisă/netaxată ca economie directă în `kickmix`).

---

## 6. Reproducere deterministă și artefacte livrate

Toate rezultatele și fișierele [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/receipt.json) și [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/handoff.json) (fără timpi, deterministe la nivel de byte; **58.234 s** CPU efectiv, **37.4 MiB** vârf RSS, `EXE_TMP` șters automat la ieșire) se reproduc exact din directorul `neon_phase` cu:

```powershell
Set-Location 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\binary_divsteps_01\neon_phase'
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'; $env:TEMP=$env:TMP=(Get-Location).Path; $ErrorActionPreference='Stop'
# Notă Windows PowerShell 5.1: atribuirea '' șterge variabila din mediul procesului; setăm explicit șirul vid pentru guard.py:
$k = Add-Type -Name K32Env -Namespace T -PassThru -MemberDefinition '[DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] public static extern bool SetEnvironmentVariable(string name, string value);'
[void]$k::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', '')
python -I -B ..\guard.py check.py
```

### Integritate SHA-256

| Fișier | SHA-256 |
|---|---|
| [check.py](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/check.py) | `d869273badda5a96ab8ea90fa359c4dbe788000a4dcf0a653ed8a470e929a1f7` |
| [cubic_cp_search.cpp](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/cubic_cp_search.cpp) | `b9dc3da4230b2c00903d91ff91727bc2b619882a4b4a79b1f2a13aa8db644817` |
| [receipt.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/receipt.json) | `b4112b36a90fa6cf6e719db5b34d7c42976bf32ec25e7558b55a72b58e34a346` |
| [handoff.json](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_v3_research/binary_divsteps_01/neon_phase/handoff.json) | `bbfa6e5bd569c768775ec026559d83fdead46f6ad0f25fcfc9d0fec449425a35` |
