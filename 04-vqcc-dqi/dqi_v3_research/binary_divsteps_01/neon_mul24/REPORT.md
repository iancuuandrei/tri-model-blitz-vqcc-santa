<!-- SPDX-License-Identifier: Apache-2.0 -->
# neon_mul24 · Căutare binară directă pentru produsul 24×24→24 sub 99

**Verdict (`VERIFIED`).** Nicio descompunere biliniară peste $\mathbb{F}_2$ de rang $\le 98$ nu a fost găsită pe tensorul nativ $\mathbb{F}_{2^{24}}$ (`0x1053`, extensie $X^2 + X + 2048$) în **3.336.772** de mutări verificate (**2.603.393** pe $24\times 24\to 24$ nativ și **733.379** pe sub-blocuri și sume directe), cu **576/576** perechi de bază verificate (`0` discrepanțe) pentru fiecare certificat. **Nu revendicăm optimalitatea globală la 99** (`PROJECTED`: intervalul teoretic rămâne $66 \le \mu_2(24) \le 99$, `build=false`, `net_saving=null`).

Referința `CERTIFIED` pentru circuitul întreg rămâne [#76](../../../dqi_astra76_grandfusion_q889/RESULTS.json): `Q = 889`, `static_T = 325.796`, `charged_T = 325.266,92369466147`, scor `306,231705418 B` (`0` erori / `307.200` probe oficiale).

---

## 1. Tensor nativ, semințe algebrice distincte și certificate (`VERIFIED`, 576/576)

Toate cele 9 semințe sunt construite clean-room în reprezentarea nativă (`em(a, b)` peste `0x1053`, $\delta = 2048$, identică cu [`neon_bridge/check.py`](../../free_width_arch_30/neon_bridge/check.py) și [`neon_walk/check.py`](../../s3_chien_s2_council_01/neon_walk/check.py)) și verificate exhaustiv pe toate cele $24\times 24 = 576$ perechi de bază. Notăm $\mathcal{S}_{S_0} = \operatorname{span}_{\mathbb{F}_2}(\bigcup_{p=0}^{10} U_p \otimes U_p) \subset \mathbb{F}_2^{576}$ spațiul fix de interpolare al seminței de control `S0` (dimensiune exactă **176** = sumă directă $11 \times 16$).

| Sămânță | Structură algebrică | Rang | Perechi flip inițiale | Termeni în $\mathcal{S}_{S_0}$ | Dim. în afara $\mathcal{S}_{S_0}$ | SHA-256 (prefix 16) |
|---|---|---:|---:|---:|---:|---|
| `S0_control_GF16x11` | Control nativ: 11 locuri $\mathbb{F}_{16}$ (`0..10`) | 99 | 0 | 99 | 0 | `c3e40594765ed15b` |
| `S0b_sigma_GF16x11_inf` | Pivot bloc 1 loc ($\sigma$-echivariant: `0..9, inf`) | 99 | 0 | 90 | 5 | `09f2653db72a22dd` |
| `S0_6swap_GF16x11` | Pivot bloc 6 locuri (`5..15`) | 99 | 0 | 54 | 25 | `b73fd481bed4da66` |
| `S1_P1_GF8x9_GF64x3` | $\mathbb{P}^1(\mathbb{F}_8)$: $9\cdot\mathbb{F}_8 + 3\cdot\mathbb{F}_{64}$ | 99 | 0 | **0** | **75** | `df6fdeb4c7175eb3` |
| `S2_P1_GF4x5_GF16x6_GF64x2` | $\mathbb{P}^1(\mathbb{F}_4)$: $5\cdot\mathbb{F}_4 + 6\cdot\mathbb{F}_{16} + 2\cdot\mathbb{F}_{64}$ | 99 | 0 | **0** | **75** | `e3eb066edc3197fe` |
| `S3_Elliptic_GF8_14_1` | Curbă eliptică maximală $E/\mathbb{F}_8$ ($g=1$, $N_1=14$, +1 loc gr. 2) | 99 | 0 | **0** | **75** | `f469633f6ef20b0b` |
| `S4_P1_GF64x7_r105` | $\mathbb{P}^1(\mathbb{F}_{64})$: $7\cdot\mathbb{F}_{64}$ | 105 | 0 | 0 | 81 | `9d74b45190cdd2dc` |
| `S5_P1_GF2_CRT_r105` | $\mathbb{P}^1(\mathbb{F}_2)$ CRT (grade 1,2,3,4,6) | 105 | 0 | 0 | 81 | `58c5805d0c8d6024` |
| `SB168_Schoolbook_2x2_GF4096` | Calibrare: $4\times 42$ peste $\mathbb{F}_{2^{12}}$ | 168 | 210 | 0 | 144 | `d536aae09adca0e0` |

Curba eliptică $E/\mathbb{F}_8$ (`S3`) este $y^2 + xy = x^3 + x^2 + 1$ peste $\mathbb{F}_8$ (`0xB`), cu 14 puncte raționale și locul de grad 2 `(1, 58)` în $\mathbb{F}_{64}$, proiectată în $K$ la locul de grad 8 `Q = (4102, 1568351)`. Certificatele complete de 99 de triplete `(u, v, w)` pentru `S0` și `S3` sunt salvate direct în [receipt.json](receipt.json).

---

## 2. Obstrucții structurale exacte și pragul Kruskal (`VERIFIED`)

1. **Sumă directă și izolare la 99:** Toate cele 11 subspații $U_p \otimes U_p$ ale lui `S0` formează o sumă directă exactă de dimensiune **176** în $\mathbb{F}_2^{576}$ (extinzând [`place_spaces.py`](../../source76/research/place_spaces.py)). Reuniunea `S0` cu locul `inf` (108 termeni) are rang exact **104** (4 dependențe liniare = cele 4 felii ale produsului $\mathbb{F}_{16}$). Toate cele 6 semințe algebrice de rang 99 au **0** perechi de flip inițiale.
2. **Certificat exhaustiv Kruskal pe `S0`:** Verificarea tuturor celor $\binom{11}{6} = 462$ submulțimi de 6 locuri din `S0` confirmă rang plin **24/24** atât pe $U$ ($= V$), cât și pe $W$ (`462/462`). Prin urmare, rangurile Kruskal pentru selecții de câte un termen pe loc sunt $(k_U, k_V, k_W) = (6, 6, 6)$:
   - Cea mai scurtă sizigie (dependență liniară) între locuri distincte are lungimea exactă **7** pe fiecare dintre cele 3 moduri $(U, V, W)$.
   - Prin teorema de unicitate a lui Kruskal ($k_U + k_V + k_W = 18 \ge 2k + 2 \iff k \le 8$), **orice** mutare sau excursie care atinge $\le 8$ termeni (câte unul pe loc) are descompunere strict unică și **nu poate** părăsi $\mathcal{S}_{S_0}$ la rang 99 și nici scădea sub 99.
3. **Prag algebrico-geometric Weil + Cauchy–Schwarz:** Pentru construcții Chudnovsky–Chudnovsky peste $\mathbb{F}_{16}$ ($n=6$), $\mathbb{F}_8$ ($n=8$) și $\mathbb{F}_4$ ($n=12$), costul minim rămâne **$\ge 99$** pentru orice gen $g \ge 0$ (exact 99 la $\mathbb{F}_{16}$ [$g=0$], $\mathbb{F}_8$ [$g=0,1$, $\ge 102$ pentru $g\ge 2$] și $\mathbb{F}_4$ [$g=0,1,2$, $\ge 102$ pentru $g\ge 3$]; peste $\mathbb{F}_2$ [$g=0$] minimul exact este 105).
4. **Reuniuni matroidale în $\mathbb{F}_2^{576}$:** Toate cele 17 locuri ale $\mathbb{P}^1(\mathbb{F}_{16})$ (153 termeni) au rang matricial **126** (27 dependențe); reuniunea a 5 familii (555 termeni unici) are rang **300**; familiile disjuncte (`S1` $\cup$ `S3`, 198 termeni) au rang exact $99 + 99 - 24 = \mathbf{174}$ (intersecție strict egală cu subspațiul țintă 24-dim $\mathcal{T}$).

---

## 3. Contrast: Control vs. Meta-Walk cu pivoți coordonați și calibrare (`VERIFIED`)

Motorul determinist C++20 single-thread ([mul24_meta.cpp](mul24_meta.cpp)) combină: (i) pivoți multi-bloc **Star-Hub** (până la 3 moduri perpendiculare, $\Delta \le 18$, depășind pragul Kruskal $k \le 8$), (ii) pivoți pe **sizigii inter-bloc** (rang $\ge 5$ în modul complementar), (iii) amestecare nebiasată tabu-1 fără revenire prematură, (iv) contracție exactă pe rangul matricii binare $24\times 24$, (v) contracție și meta-flip pe plane de 3 chei ($k_a \oplus k_b \oplus k_c = 0$), și (vi) reducere globală pe 576 de biți peste $\mathbb{F}_2$.

| Experiment | Metodă / Sămânță | Pași | Flip-uri | Pivoți Star-Hub / Sizigii cross | Rang inițial → final | Max dim. afara $\mathcal{S}_{S_0}$ (excursie / final) |
|---|---|---:|---:|---:|---:|---:|
| `descent_SB168_to_126` | Calibrare coborâre (`SB168`) | 150.000 | 160.405 | 5.163 / 0 | **168 → 126** (pas 590) | 144 / 102 |
| `meta_HYB116_escape` | Calibrare hibrid 17-locuri (`HYB116`) | 150.000 | 150.313 | 67 / 11 | **116 → 115** (pas 1.477) | 36 / **29** (26 flip-uri) |
| `control_S0_ordinary_walk` | **Control** (flip + plus naiv pe `S0`) | 150.000 | 119.134 | 0 / 0 | 99 → 99 | **0 / 0** (blocat 100% în $\mathcal{S}_{S_0}$) |
| `meta_S0_kruskal_d18` | **Meta-Walk** ($\Delta=18$) pe `S0` | 300.000 | 308.592 | 2.120 / 36 | 99 → 99 | **18** / 0 |
| `meta_S0b_1swap_d18` | Meta-Walk ($\Delta=18$) pe `S0b` | 250.000 | 257.137 | 1.764 / 25 | 99 → 99 | 22 / 5 |
| `meta_S0_6swap_d18` | Meta-Walk ($\Delta=18$) pe `S0_6swap` | 250.000 | 258.102 | 2.003 / 20 | 99 → 99 | 43 / 25 |
| `meta_S1_GF8_GF64_d18` | Meta-Walk ($\Delta=18$) pe `S1` | 300.000 | 311.533 | 2.846 / 32 | 99 → 99 | 93 / 75 |
| `meta_S2_GF4_mix_d18` | Meta-Walk ($\Delta=18$) pe `S2` | 300.000 | 309.882 | 2.435 / 27 | 99 → 99 | 93 / 75 |
| `meta_S3_Elliptic_GF8_d18` | Meta-Walk ($\Delta=18$) pe `S3` ($E/\mathbb{F}_8$) | 300.000 | 311.340 | 2.794 / 26 | 99 → 99 | 93 / 75 |
| `meta_S4_GF64x7_r105_d16` | Meta-Walk ($\Delta=16$) pe `S4` | 200.000 | 208.740 | 2.172 / 19 | 105 → 105 | 96 / 81 |
| `meta_S5_P1_GF2_r105_d16` | Meta-Walk ($\Delta=16$) pe `S5` | 200.000 | 208.215 | 2.038 / 19 | 105 → 105 | 96 / 81 |
| 5 sume directe + `sub7places_S0_63` | $\mathbb{F}_8^2, \mathbb{F}_4\!\oplus\!\mathbb{F}_{16}, \mathbb{F}_{16}^2, \mathbb{F}_8\!\oplus\!\mathbb{F}_{64}, \mathbb{F}_{16}\!\oplus\!\mathbb{F}_{64}$ + 7 locuri `S0` | 710.000 | 733.379 | 19.287 / 16 | 12,12,18,21,24,63 (neschimbate) | 8 / 0 (pe 7 locuri) |

**Contrast clar:**
- Motorul coboară automat `168 → 126` (`-42` porți în 590 pași) pe `SB168` și `116 → 115` pe hibridul `HYB116` (mărind simultan dimensiunile în afara $\mathcal{S}_{S_0}$ de la `26 → 29` cu `61` meta-salturi și `26` perechi flip active).
- Pe sămânța de control `S0`, mersul ordinar (`control_S0_ordinary_walk`) vizitează 10.659 stări asimetrice de rang 99 fără a ieși **nici măcar 1 dimensiune** din $\mathcal{S}_{S_0}$ (`max_outside = 0`). Meta-walk-ul părăsește activ $\mathcal{S}_{S_0}$ în excursii (`max_outside = 18`, iar prin pivotări de bloc și familii disjuncte până la `75–93` dimensiuni în afara $\mathcal{S}_{S_0}$), dar toate colapsările revin în bazine izolate de rang **99** (`0` perechi flip).

---

## 4. Limite, ce lipsește și reproducere (`PROJECTED`)

- **Lipsă (`PROJECTED`):** Nu există niciun martor de rang $\le 98$. Optimalitatea la 99 rămâne deschisă (limita Griesmer pentru codul $[R, 24, 24]$ este 66). Nu s-a proiectat niciun circuit fizic (CNOT, auxiliare la `Q <= 889`, semne HMR sau verificare pe $\ge 102.400$ probe). `build = false`, `net_saving = null`.
- **Reproducere:** Din `neon_mul24`, cu prefixul CPU single-thread din mandat (`CUDA_VISIBLE_DEVICES=''`), `python -I -B ..\guard.py check.py` compilează tranzitoriu [mul24_meta.cpp](mul24_meta.cpp) (`g++ -O3 -std=c++20`), execută suita deterministă completă, regenerează [receipt.json](receipt.json) și [handoff.json](handoff.json) fără timpi și șterge binarul tranzitoriu la final (`--quick` rulează varianta rapidă de fum).
- **Surse fixate (SHA-256 în [receipt.json](receipt.json)):** [`neon_bridge/check.py`](../../free_width_arch_30/neon_bridge/check.py), [`neon_walk/check.py`](../../s3_chien_s2_council_01/neon_walk/check.py), [`THEOREM_POLARIZED_GF16_R5.md`](../../source76/THEOREM_POLARIZED_GF16_R5.md), [`wave10/flip.cpp`](../../source76/research/wave10/flip.cpp), [`place_spaces.py`](../../source76/research/place_spaces.py), [`ranklab.py`](../../source76/research/ranklab.py), [`RESULTS.json`](../../../dqi_astra76_grandfusion_q889/RESULTS.json), [`track6 REPORT.md`](../../../dqi_280b_moonshot/track6_arxiv_web_research/REPORT.md).
