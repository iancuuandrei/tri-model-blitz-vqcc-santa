# 01 — BIBLIA CHEMISTRY (`dfthcsos`, FeMoCo76o113e)

**Campion Certificat 3/3 (100% ALL-GREEN, ZERO `guarded.npz`):** **`277,677,784.50` (`277.68M`)** — `[Neon Chem #61]`  
**Public SOTA (`guarded.npz`):** `243.730M` (`kirilltym` V27, `3,210` CCX/pass, `A = 1,219`)  
**Miza strategică:** Chemistry reprezintă **60–75%** din drumul către `38×` (#1 Kaggle). Un Chemistry la `175M–190M` ALL-GREEN ne propulsează direct spre `38×` și câștigă premiul individual de `$10,000`.

---

## 1. Contractul Exact al Verificatorului Oficial Google

Verificat linie cu linie din sursa nemodificată: [`verify.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py) (SHA `0775be7a...`), [`costs_prepare.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/costs_prepare.py) (SHA `7f1e190c...`), [`circuits.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/circuits.py), [`dfthc_math.py`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/scoreinfra/dfthc_math.py).

- **Formula scorului:**
  $$\text{Score} = \lambda_{\text{eff}} \times Q_{\text{total}} \times \bigl(T_{\text{outer}} + T_{\text{inner}} + T_{\text{givens}} + 2 \cdot \text{CCX}_{\text{angles/pass}}\bigr)$$
- **Porți obligatorii de acceptare (`verify.py`):**
  - `error_1 <= 0.020` Ha (`20 mHa`), `error_2 <= 0.020` Ha (`20 mHa`).
  - `Lambda > 49.0`, `E_gap > 3.914898` Ha, `0 < E_gap < 2 * Lambda` (verificare `Decimal` 100-digit).
  - `H1_I` și `Hsym_lower` sunt suprascrise cu shift-urile fixe (`FeMoCo76o113e.fixed_shifts.npz`) → podea fizică dură **`λ_eff ≈ 46.86–46.92`** (demonstrat de Council #2/#4).
  - `QUBIT_CAP = 128` pe fiecare `ANGLE_k`; `selection` are exact `ceil(log2(76 + R·B))` qubiți; `Z_POW` **STRICT INTERZIS**.
  - **`J` și `brot` TREBUIE să fie identice pe toate cele `K = ceil(75/J)` circuite** (`circuits.py:388` → batch-urile variabile `(J_k)` sunt **ILEGALE**!).
  - **`Q_total = P_prep + J·brot + max(prep_temp, Q_angle - sel - J·brot)`:** deoarece `prep_temp ≈ 271 >> 82`, folosirea tuturor celor `128` qubiți în `ANGLE_k` costă **`0` qubiți extra** în `Q_total`!
- **Contract legal `discussion/753092` (`circuits.py:542–568`):**
  - `ANGLE_k` trebuie doar să fie o **involuție curată fără fază** pe orbita de 2 elemente `{(a, B_{k-1}(a)) ↔ (a, B_k(a))}` pentru toți `a < A` (`B_{-1} ≡ 0`).
  - **Simetrii exacte (`Δe = 0.000 mHa`):** (1) orice permutare a celor `R` frunze `ρ` și a celor `B` vectori `b`; (2) orice permutare + inversare de semn a celor `76` rânduri 1-body (`linear_sum_assignment`); (3) orice arbore de acoperire `tree_edges` cu rădăcina în `0` și orice sortare topologică a celor `75` muchii; (4) `u → -u` (`θ → θ ± π`) pe orice vector unitar!

---

## 2. Evoluția Certificată 100% ALL-GREEN (Zero `guarded.npz`)

| Versiune | Formă `(R,B,C)` | `A` | `Q` | CCX/pass | `T_walk` | `λ_eff` | **Scor Oficial (3/3 PASS)** | Locație |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `#48` Strict | `(13,127,32)` | 1,727 | 412 | 5,447 | 17,411 | 47.522 | `340.891M` | `chem_astra_wave12_allgreen_b7_sub220m` |
| `#48` Best | `(13,127,32)` | 1,727 | 405 | 4,859 | 16,235 | 47.512 | `312.402M` | `chem_astra_wave12_allgreen_b7_sub220m` |
| `#59` Neon Strict | `(11,127,37)` | 1,473 | 405 | 4,270 | 14,979 | 46.925 | `284.672M` | [`chem_neon59_allgreen_11_37_involution/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon59_allgreen_11_37_involution/RESULTS.md) |
| `#71` Astra 753092 | `(11,127,37)` | 1,473 | 405 | 4,126 | 14,691 | 46.925 | `279.198M` | [`chem_astra71_allgreen_753092_b63_and_11x37/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra71_allgreen_753092_b63_and_11x37/release/RESULTS.md) |
| **`#61` Neon 753092** | **`(11,127,37)`** | **1,473** | **405** | **4,086** | **14,611** | **46.925** | **`277.678M` (RECORD)** | [`chem_neon61_allgreen_753092_sub255m/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon61_allgreen_753092_sub255m/RESULTS.md) |
| `#71` B=63 rank426 | `(28,63,24)` | 1,840 | 390 | 5,494 | 16,873 | 46.928 | `308.806M` *(dovadă `A>1473`)* | [`chem_astra71_allgreen_753092_b63_and_11x37/`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra71_allgreen_753092_b63_and_11x37/release/RESULTS.md) |

*Reper clean-room pe `guarded.npz` (DOAR benchmark compilator, interzis pentru cash):* Wave 12 `#6` (`chem_neon_xhigh_involution_sub195m`) a certificat `3,303` CCX/pass (`247.26M`, `5` leaders `3+8` + `10` followers `4+7`, `nq = 125`), față de `kirilltym` V27 `3,210` CCX (`243.73M`).

---

## 3. Cele 7 Legi Matematice Exacte Demonstrare (Fundația `V5-APEX`)

1. **Legea #1 — Teorema 8 (`#61`, confirmată 3/3 de `#71` și `#72`): Pragul exact de thrashing `A <= 1,473`!**
   - Cu `J = 5, brot = 7, QUBIT_CAP = 128`, fanout-ul zero-`tmp_q` al lui `#61` dă `cap_emit = 92`, deci steering-ul `M = 8` (`3+8` leaders) cere strict `H_8 = ceil((A-1)/8) <= 2 × 92 = 184 ⟺ A <= 1,473`.
   - Orice tabelă necompresată cu `A > 1,473` (ex: `B28`, `A = 1,840`) face thrashing (`+1,368` CCX/pass → `308.8M` vs `277.7M`!).
2. **Legea #2 — Prăpastia `costs_prepare.py`: `X_o = 76 + R·C <= 512` (`R·C <= 436`) + `B = 63` / `B = 47`:**
   - Menținerea `R·C <= 436` scade `ceil(log2(X_o))` de la `10 → 9`, tăind `-2` qubiți și `~1,100–1,700` Toffoli non-loader.
   - **Capcana `B <= 32` la `brot = 7`:** `b2 = 16` declanșează `k2_opt = 5` în `costs_prepare.py:82` și explodează `Q` de la `388 → 627`! (Interzis la `brot = 7`!)
   - **Prăpastia `B = 47`:** `ceil((47+1)/16) = 3` (față de `4` la `B = 63`), tăind încă `-500` T non-loader (`T_nl ≈ 4,200`), dacă `R·B²` trece chimia.
3. **Legea #3 — Prăpastia `4+7` Follower (`m_k <= 24`, CONCENTRAT pe batch, NU împrăștiat!):**
   - Împrăștierea a `24` coloane eliminate uniform (`m_k = 28..29` în `#60`) deblochează **`0` followeri `4+7`**.
   - Concentrarea a `r = 6..10` ecuații de tranziție `P_k D_k(a) = G_k(h) ⊕ L_k(l)` în batch-uri specifice `k >= 1` coboară `m_k <= 24` (`20..23`), tăind `hi` la jumătate (`A/16` vs `A/8`, `~180–205` CCX/loader în loc de `270–285`).
4. **Legea #4 — Teorema 6 (`#61`): Palindromic Feistel Entropy Barrier:**
   - Pe tabele random/nestructurate, Feistel palindromic în 3 runde costă `>= 8·m_A` CCX ca să salveze `<= m_A` CCX → **`0`-CCX linear invariants** (cele `5` word-controls `G_0..G_4(h)` din gauge-ul de semn `word_j[6] ^ word_j[5]`) sunt strict optime pe tabele necompresate (`-70` CCX/pass).
5. **Legea #5 — Legea de Flatness (`#60`: `B28` vs `B26`/`R10`):**
   - `B28` (`55.5k` pași) a avut `e_c = 11.835`, `extra_quant = 14.875 mHa` → **`19.009 mHa` PASS**.
   - `B26` (`151.5k` pași cu `gamma = 0`!) a distrus flatness-ul: `e_c = 11.938`, dar `extra_quant = 17.009 mHa` → **`20.780 mHa` MISS**!
   - **Regulă dură:** NU supra-extinde faza continuă cu `gamma = 0`; evaluează SHL320 + focused relock la `45k–75k` pași!
6. **Legea #6 — Post-hoc pruning are tavan dur (`#72`):**
   - Pe `B28` înghețat, chiar cheltuind toată marja `0.99 mHa` (`19.01 → 19.995 mHa`), prunarea post-hoc a ajuns doar la `419–421` biți activi; rang `360` post-hoc a picat chimia. Reducerea masivă de rang **trebuie co-antrenată** cu trellis DP (`v5_guided.py`) + refit greutăți!
7. **Legea #7 — Tabelul exact `0.3%`-calibrat al formelor `A <= 1,473` (țintele active ale lui `[Astra GPU #74]` `V5-APEX`):**

| Formă `(R,B,C)` | `A` (`<=1473`) | `R·B²` | `R·C` | `Q` | `T_nl` | Proiecție `#61` (`3+8` fără co-train) | Proiecție `4+7` (cu co-train `m_k<=22`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(11, 127, 37)` *(certificat `#61`)* | 1,473 | 177,419 | 407 | 405 | 6,439 | **`277.68M` (REAL)** | `~260M` |
| **`(14, 95, 31)`** *(P1 `#74`)* | 1,406 | 126,350 | 434 | 405 | 5,744 | **`~260.8M`** | **`~235M–241M`** |
| **`(11, 111, 37)`** *(P2 `#74`)* | 1,297 | 135,531 | 407 | 405 | 6,000 | **`~257.7M`** | **`~230M–236M`** |
| **`(13, 95, 32)`** *(P3 `#74`)* | 1,311 | 117,325 | 416 | 405 | 5,621 | **`~251.6M`** | **`~225M–230M`** |
| **`(22, 63, 24)` / `(22, 63, 19)`** *(P4 `#74`)* | 1,462 | 87,318 | 528 / 418 | 390 / 387 | 5,245 / 4,710 | **`~234M–245M`** | **`~216M–227M`** |
| `(9, 127, 45)` *(forma `guarded`)* | 1,219 | 145,161 | 405 | 405 | 6,422 | `~260.6M` | `~237.9M` |
