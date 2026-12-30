# Raport `neon_mul12` — Căutare Meta Flip-Graph pentru Multiplicarea `GF(2^12)` (`0x1053`)

## 1. Rezumat Executiv și Etichetare Onestă

- **Obiectiv:** Căutare deterministă directă în **meta flip-graph binar** pentru tensorul de multiplicare $\mathbb{F}_{2^{12}} = \mathbb{F}_2[x]/(0\text{x}1053)$ ($12 \times 12 \to 12$), cu ținta $\le 41$ porți biliniare CCX.
- **`CERTIFIED` (ancoră `#76`, copiată verbatim din `dqi_astra76_grandfusion_q889/RESULTS.json`):** `Q = 889`, `static_T = 325796`, `mean_T = 325266.92369466147`, `mean_score_B = 306.231705418`, `sha256 = cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6`.
- **`VERIFIED` (verdictul prezentei căutări):** `NO_HIT_LE_41_IN_BOUNDED_META_SEARCH_OPTIMALITY_UNPROVED`. Cel mai bun rang atins și verificat exact pe toate cele `144/144` perechi de bază este **`42`** (`target_le_41_hit = false`). **Nu revendicăm optimalitatea** (`optimality_claimed = false`): absența unei descompuneri de rang $\le 41$ într-o căutare deterministă mărginită **nu** demonstrează $\mu_2(12) = 42$.
- **`PROJECTED`:** `build = false`, `net_saving = null`, `formal_tensor_only = true`. O eventuală reducere formală de rang tensorial ($42 \to \le 41$) nu este scor fizic de circuit; ar necesita sinteză reversibilă completă (CNOT/ancile/HMR), încadrare în `Q <= 889` și verificare pe $\ge 102\,400$ shot-uri pe toate site-urile afectate (în `#76`, doar sinteza folosește `660` apeluri `mul12` forward + `693` return = `1353` apeluri, distinct de blocurile polarizate $\mathbb{F}_{16}$).

---

## 2. Sursă Nativa Ancorată, Simetrii și Cei 12 Germinatori Algebric Distincți

Sursa nativă de rang 42 (`base_forms(12)` / `tensor_masks(12)`) a fost ancorată prin SHA-256 față de `free_width_arch_30/neon_bridge/check.py` (`1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d`). Suplimentar, am verificat explicit în `check.py`:
- **Simetria $S_3$ prin dualitatea urmei** (`G_TRACE`): `1728/1728` intrări exact simetrice în toate cele 3 moduri.
- **Bază normală ciclică $C_{12}$** (generator `2050`): `1728/1728` verificări exacte de invarianță circulantă sub Frobenius.
- **Echivarianță exactă Galois $C_2$ ($\sigma^6$) și $C_3$ ($\sigma^4$)** pe germinatorii simetrici dedicați.

Fiecare dintre cei **12 germinatori algebric distincți** (7 familii matematice) a trecut independent toate cele `144/144` verificări de coloană pe perechile $(e_i, e_j)$:

| Germinator | Familie algebrică | Rang | Simetrie | Termeni asim. ($u \ne v$) | Verificare | SHA-256 (sortat) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `P1_GF4_42_native` | $\mathbb{P}^1(\mathbb{F}_4)$ nativ `#76` | 42 | $1$ | 0 | 144/144 | `335240b39d38...0010` |
| `P1_GF4_42_alt_asym` | $\mathbb{P}^1(\mathbb{F}_4)$ locuri deg-2 disjuncte + twist asim. | 42 | $1$ | 33 | 144/144 | `4842f68891aa...12cf` |
| `P1_GF4_42_C2_equiv` | $\mathbb{P}^1(\mathbb{F}_4)$ echivariant $C_2$ | 42 | $C_2$ | 0 | 144/144 | `3e0c068f63bb...90f8` |
| `P1_GF4_42_C3_equiv` | $\mathbb{P}^1(\mathbb{F}_4)$ echivariant $C_3$ | 42 | $C_3$ | 0 | 144/144 | `273467546890...b1ce` |
| `P1_GF8_42_rat` | Subcorp transvers $\mathbb{P}^1(\mathbb{F}_8)$ (7 locuri raționale) | 42 | $1$ | 30 | 144/144 | `1cc938e8b2ad...5883` |
| `P1_GF8_42_C2_equiv` | $\mathbb{P}^1(\mathbb{F}_8)$ echivariant $C_2$ | 42 | $C_2$ | 0 | 144/144 | `11507f7309eb...40a4` |
| `E9_GF4_42_genus1_9rat_1deg3` | Curba eliptică $y^2+y=x^3/\mathbb{F}_4$ ($9\times 3+1\times 15$) | 42 | $1$ | 0 | 144/144 | `34505a49cb9d...342b` |
| `E8_GF4_42_genus1_8rat_2deg2` | Curba eliptică $y^2+xy=x^3+1/\mathbb{F}_4$ ($8\times 3+2\times 9$) | 42 | $1$ | 0 | 144/144 | `c2db6c8977a7...1f16` |
| `Tower_GF64x2_45_C2_equiv` | Turn bază normală $\mathbb{F}_{64^2}$ ($C_2$) | 45 | $C_2$ | 0 | 144/144 | `4db46f7b4a37...07d` |
| `P1_GF16_45_rat` | $\mathbb{P}^1(\mathbb{F}_{16})$ (5 locuri raționale, $5\times 9$) | 45 | $1$ | 18 | 144/144 | `c35c2e80cc68...a0dc` |
| `P1_GF2_45_direct_crt` | CRT direct pe $\mathbb{P}^1(\mathbb{F}_2)$ | 45 | $1$ | 0 | 144/144 | `c5521b1e7518...8d72` |
| `Karatsuba_54_pure_poly` | Karatsuba polinomial pur $\mathbb{F}_2[x]/(0\text{x}1053)$ (0 geometrie) | 54 | $1$ | 0 | 144/144 | `d22a2f9b16b4...f367` |

---

## 3. Arhitectura Căutării și Rezumat Cantitativ (`mode = full`, `master_seed = 2316559028401094978`)

Motorul determinist C++20 (`mul12_search.cpp`, `xoshiro256**` + `SplitMix64`, compilat tranzitoriu cu `g++ -O2 -std=c++20 -Wall -Wextra` fără avertismente și șters în `finally:`) execută 4 faze complementare:
1. **Faza 1 (per-germinator):** excursii adânci ($h \in \{1..5\}$), punți nelocale de 3 termeni ($x_a \oplus x_b = x_c$) și 4 termeni ($x_a \oplus x_b = x_c \oplus x_d$), reduceri exacte LDR de lungime arbitrară pe toate cele 3 moduri, lookahead 1-step & 2-step, peel de felii de rang 1, re-factorizări de submulțimi alese ($k=4..12$, 4 strategii nelocale = meta-muchii) și salturi exacte $S_3$/Frobenius/izotopie.
2. **Faza 2 (pool inter-familii):** îmbinări (*splicing*) pe subspații comune între scheme distincte din familii diferite + meta-muchii mari ($k=6..14$) + excursii.
3. **Faza 3 (orbite ciclice $C_2$ și $C_3$):** flip-graph echivariant dedicat pe orbite Galois (inclusiv spargeri/fuziuni orbită-fixat).
4. **Faza 4 (plimbări de orizont lung cu balanță detaliată):** 28 de lanțuri × 300.000 pași cu difuzie neînclinată deasupra minimului curent (fără atragere greedy prematură spre minimul local), LDR frecvent, punți nelocale 3/4-termeni și sonde meta-muchie pe mulțimi noi de factori.

### Contoare globale verificate (`receipt.json -> VERIFIED.search_totals`)

| Metrică | Valoare |
| :--- | ---: |
| Flip-uri elementare totale | `10,326,649` |
| Mutări triunghi (`triangle_moves`) | `182,466` |
| Plus-uri standard / țintite | `808` / `81,296` |
| Punți nelocale 3-termeni / 4-termeni (`tri` / `quad`) | `19,806` / `34,000` |
| Fuziuni (`merges`) / ștergeri zero (`zero_deletes`) | `152,242` / `431` |
| Reduceri exacte LDR (`ldr_reductions`) | `15,899` |
| Lookahead 1-pas / 2-pași (`lookahead1` / `lookahead2`) | `59,709` / `2,879` |
| Meta-muchii încercate / acceptate / cu reducere | `8,355` / `1,505` / `89` |
| Rank-1 slice peel hits | `2,191` |
| Splicing inter-familii încercat / acceptat | `240` / `1` |
| Salturi exacte $S_3$ / Frobenius / izotopie | `206` |
| Excursii complete | `2,428` |
| Mutări / reduceri echivariante $C_2$ | `81,036` / `15,000` |
| Mutări / reduceri echivariante $C_3$ | `19,294` / `4,999` |
| **Vârfuri distincte de rang 42 vizitate (`distinct_42_vertices`)** | **`37,812`** |
| **Mulțimi distincte de factori la rang 42 (`distinct_42_factor_sets`)** | **`31,605` (83.6%)** |

### Dovezi de evadare din subspațiul fix (Fixed-Span Escape) și Mobilitate pe Subcorpuri

Spre deosebire de mutările locale restrânse la un span fix al locurilor $\mathbb{F}_4$ sau $\mathbb{F}_8$, căutarea a produs certificate exacte de rang `42` complet ieșite din ambele familii de referință:
- **Certificat de evadare maximă (`max_escaped_42_certificate`):** rang `42`, verificat `144/144` (`0` nepotriviri), SHA-256 `fb66d1d59151370e64d1ac5c2deb95cb2c9bf3ba0139255503daca22817fcb49`:
  - `asymmetric_terms = 42/42` (100% asimetric, $u_k \ne v_k$);
  - `off_gf4_u = 42/42`, `off_gf4_v = 42/42`, `off_gf4_both = 42/42` (0 termeni în span-ul celor 14 locuri native $\mathbb{F}_4$);
  - `off_gf8_u = 42/42`, `off_gf8_v = 42/42` (0 termeni în span-ul celor 7 locuri $\mathbb{F}_8$);
  - `unique_u = unique_v = unique_w = 42/42`.
- **Observație structurală asupra mobilității (Faza 4):** lanțurile pornite din subcorpul transvers $\mathbb{P}^1(\mathbb{F}_8)$ ating **`5,523 – 5,707` mulțimi distincte de factori pe lanț**, de **~25×–50×** mai mult decât $\mathbb{P}^1(\mathbb{F}_4)$ (`100 – 253`) sau curba eliptică $E_9/\mathbb{F}_4$ (`1` mulțime de factori pe 458 vârfuri, sever blocată local), respectiv $E_8/\mathbb{F}_4$ (`139`). Germinatorii de rang mai mare (`45`, `54`) au activat reduceri LDR și meta-muchii dar nu au coborât sub rangul inițial în bugetul dat.

---

## 4. Verificări Exacte, Controale și Certificatul Cel Mai Bun

- **Cel mai bun certificat (`best_certificate`):** rang **`42`**, sursă `P1_GF4_42_native`, SHA-256 `335240b39d38836d7c16d4b5a27bd04732da1b97be1e947025af1d42046c0010`, **`144/144`** perechi de bază verificate (`0` nepotriviri).
- **Invarianți de cod liniar `[42, 12]`:** `d_min_U = 12`, `d_min_V = 12`, `d_min_W = 12` (ambele certificate: nativ și evadat maxim); marginea inferioară Griesmer necondiționată pentru $[n, 12, 12]_2$ este `31`.
- **Control negativ (1-bit flip pe masca `w` a termenului 0):** respins exact (`negative_control_bitflip_mismatches = 1`, `negative_control_rejected = true`).
- **Control pozitiv intern pe subcorpul $\mathbb{F}_{64}$ (`0x43`, același motor `IndexedState`):** `Schoolbook-36 -> 19`, `Karatsuba-18 -> 18` în `200,016` flip-uri (`passed = false` față de pragul $\le 16$, optimul cunoscut fiind `15`). Raportăm transparent acest diagnostic: arată direct că platourile de rang intermediar din flip-graph-ul binar pot capta plimbările neghidate chiar la $n=6$, întărind concluzia că **absența unui hit $\le 41$ la $n=12$ este un rezultat mărginit de căutare și nu o dovadă de optimalitate**.

---

## 5. Reproductibilitate și Integritatea Fișierelor (`neon_mul12`)

Comanda deterministă de reproducere (din folderul `neon_mul12`, CPU single-thread, fără GPU, sub `guard.py`):
```powershell
python -I -B ..\guard.py check.py
```
*(Mod rapid opțional: `python -I -B ..\guard.py check.py --quick`; fișierele livrate pe disc corespund rulării complete `mode = full`.)*

| Fișier livrat | SHA-256 verificat pe disc |
| :--- | :--- |
| `check.py` | `393bc12ac379949c4c4dfaaf8748076d5d8bb81978e0fd6f39c50cac7a969868` |
| `mul12_search.cpp` | `3169c6eff16f1c9dfd5f50ca470398f4556169ba882fad5909b7e0db4f07cde1` |
| `receipt.json` | `64ba4ba7aaf5844b32770f729208b0cde5f9d1fafcf6306ec9a63b2cc050d5b0` |
| `handoff.json` | `9324b67a11a22699d6ef6af7ef7909d07fdee0384295df480a8e5f3ed1e2b860` |
| `REPORT.md` | prezentul raport |
