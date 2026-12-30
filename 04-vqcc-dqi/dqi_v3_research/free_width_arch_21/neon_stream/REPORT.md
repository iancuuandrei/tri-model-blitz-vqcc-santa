<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI #76 · Compunerea blocurilor de corecție a derivatei în S1

**Verdict. Păstrăm #76 (`build=false`, `net_saving=null`).** Compunerea a două blocuri succesive de corecție a derivatei (`B₀..A₂` și `B₂..A₄`) împreună cu interogările intermediare nu reduce gradul algebric și nu atinge o economie netă la `Q ≤ 889` (cu atât mai puțin ținta de `≥ 2.000 T`). Cel mai bun program constructiv nou la `Q = 888` pentru `L = 5` (`B₀..B₂`) reduce `hoist6_pair.py` cu **3.108 T** (`11.928 → 8.820 T` pe ambele sensuri), dar depășește #76 (`6.236 T`) cu **+2.584 T**. Varianta de factorizare la pol (`L = 5`, o singură trecere pe noduri, rezolvând problema deschisă din `METHOD.md`) ajunge la **7.350 T** (`+1.114 T` peste #76) la vârful `936 Q`. Compunerea integrală a celor două blocuri (`L = 8`) la `Q = 888` costă **19.308 T** față de bugetul #76 de **9.812 T** (`+9.496 T`). Nu există nicio afirmație asupra scorului global al circuitului.

## VERIFIED · Frontiera arhivată #76 și identitatea Wronskiană

Din `../../source76` și `evidence.zip`, etapele `extract` (`55.212 T`) și `extract_return` (`59.972 T`) totalizează `115.184 T` statice, dintre care **82.560 T** (`41.280 T/sens`) provin din bucla de interogări și corecții pe nodurile `a = 3..16`: `aligned_166` (`29.880`), `plain_query` (`5.544`), `unaligned` (`2.958`), `hoist_block5` (`2.058`) și `chart_enter` (`840`). La `a = 3` există 49 de fire libere (`carry = 1` + 25), iar la `a ≥ 4` doar 25 (`carry` viu); pe retur la `a = 10..16`, `seam76` menține 877 fire vii (doar 12 libere).

Fie `F = GF(4096)` (mod `0x1053`), `K = F[θ]` (`θ² = θ + 2048`), `q_j(z) = z² + z + κ_j`, și matricea de transfer `M_k(z)` cu polinoamele `(U_k, V_k)` de grade `(k, k − 1)`. În caracteristica 2, determinantul `det M_{2j+1} = Q_d` satisface `(1/Q_n)' = 1/(∏_{i≤j} q_i)²`, anulând exact termenul încrucișat `n₀ d₀` din invariantul Wronskian `(∏ q_i)² (e²_{2j+1} + W(n_{2j+1}, d_{2j+1})) = e₀² + n₀ d₀`. Extrăgând rădăcina pătrată, pentru orice prefix de `L` semi-pași (`B₀, A₁, B₁, ..., B_j[, A_{j+1}]`, `m = ⌊(L+1)/2⌋`, `B_last = m − 1`):

    (∏_{r=0..B_last} q_r) e_L = e₀ + (H^(L)(z) n₀ + T^(L)(z) d₀) / ∏_{r=1..B_last} q_r(z),

unde `H_k(z) = Q_lin(k, z) c_k(z) + q_j(z) H_{k+2}(z) + H_{k+1}(z) P_k(z)` (`T^(L) = H_1`, `H^(L) = H_0`). Pentru două blocuri succesive (`0..3` și `4..7`) și interogările intermediare `(U_4, V_4, U_3, V_3)`:

    H^(8)(z) = q_2 q_3 H^(1)(z) + H^(2)(z) U_4(z) + q_2 T^(2)(z) U_3(z)   (grad exact 7, 8 cuvinte F),
    T^(8)(z) = q_2 q_3 T^(1)(z) + H^(2)(z) V_4(z) + q_2 T^(2)(z) V_3(z)   (grad exact 6, 7 cuvinte F).

* **Nicio scădere de grad și factorizarea la pol.** La fiecare pol `z = α_j`, `H^(2j+1)(α_j) = x_j(B_j, α_j) U_{2j}(α_j) = x_j(B_j, α_j) / n_{2j−1}(α_j) ≠ 0`, deci nu există nicio simplificare cu numitorul `∏ q_r`. Pe toate cele **102.400** probe ponderate + **14** istorice am verificat `819.312` evaluări ale compunerii `H^(8)/T^(8)`, `1.228.968` verificări directe ale Blocului 2 pe valorile purtate reale `(n_4, d_4)` (`a = 5..16`), `102.414/102.414` potriviri exacte ale polilor `H^(5)(α_2)` (cu `0` anulări) și `H^(7)(α_3)`. În schimb, pe puncte scalare `t ∈ {0..5}`, `U_4(t) = 0` apare de `30, 21, 30, 27, 28, 17` ori pe lotul real, iar aplicația `p₀ ↦ α√p₀ + β p₀` este 2-la-1 pentru orice `α, β ≠ 0`; astfel, doar **un singur** eșantion scalar `H_0(t)` poate locui necondiționat pe loc în `p_1`.
* **Obstrucție de rang afin (2.818 traiectorii de greutate 35).** Peste toate cele `1.561` trăsături liniare ale stării vii (33 capete, cuvinte brute `(Y_a, e_a)`, capete terminale, `carry_4`, `carry_5`, constanta `1`), fiecare familie nouă are rang complet independent: `H^(5)(0..5)` adaugă **+72/72** biți, `H^(6)(0..5)` **+72/72**, `H^(8)(0..7)` **+96/96**, Blocul 2 purtat `(H^(2), T^(2))` **+84/84**, iar matricea interogărilor intermediare `M^(1)` **+192/192**.

## VERIFIED · Circuite constructive pe porți (ambele sensuri)

Deoarece `q_r(t) ≠ 0` pentru orice `t ∈ F` (ireductibilitate), recurența inversă `H_k(t)` este **necondiționat inversabilă pe loc în `words[k][12:]`** (0 ancile pe treaptă), permițând grupuri de `S = 5` eșantioane la `a = 3` și `S = 3` la `a ≥ 4` la vârful `888 Q`, cu eliminare HMR a eșantionului final prin relațiile liniare de grad `L − 2` (`H_1`) și `L − 3` (`H_2`). Toate cele cinci circuite au fost simulate pe porți (`CCX`, `CX`, `SWAP`, `HMR`, `CZ_IF`) pe **102.670** traiectorii (`102.400` ponderate + `14` istorice + `256` cazuri de margine cu zerouri, `U_4(t) = 0`, `T(t) = 0`, spectatori nenuli), pe **ambele sensuri** (inclusiv restaurarea exactă a intrării și control negativ HMR), cu **0 erori** de valoare, fază, inversare sau auxiliare:

| Circuit (ambele sensuri) | `L` / noduri | Dus T | Ambele T | Buget #76 T | Δ vs #76 | Vârf Q | Coeficienți HMR verificați |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` · `hoist_block5` referință (#76) | 4 / 14 | 2.058 | **4.116** | 4.116 | 0 | 888 | 27.104.880 |
| `C1` · `L=5` `5+1` pe loc + HMR grad 4 | 5 / 14 | 4.410 | **8.820** | 6.236 | +2.584 | 888 | 56.673.840 |
| `C2` · `L=6` `3+3` pe loc (`carry_4` viu) | 6 / 13 | 5.640 | **11.280** | 7.306 | +3.974 | 888 | 29.568.960 |
| `C3` · `L=8` `3+3+2` două blocuri (`carry_5`) | 8 / 12 | 9.654 | **19.308** | 9.812 | +9.496 | 888 | 39.425.280 |
| `C4` · `L=5` pol `R_2`, o singură trecere | 5 / 14 | 3.675 | **7.350** | 6.236 | +1.114 | 936 | 86.242.800 |

`C1` este cea mai ieftină construcție la `Q ≤ 889` pentru `L = 5` (economisind `3.108 T` față de `hoist6_pair.py` = `11.928 T`), dar al doilea lot de produse pe noduri (`14 × 84 = 1.176 T/sens`) depășește singur întreaga economie a lui `B₂` (`1.060 T/sens`). `C4` elimină complet produsele repetate (`14 × 99 = 1.386 T/sens`), însă calculul și ștergerea lui `U_4(α_2)` + `R_2` (`693 T/sens`) și cele `38` înmulțiri în `F` (`1.596 T/sens`) ridică costul la `3.675 T/sens` și vârful la `936 Q`.

## PROJECTED · Praguri de lățime, Blocul 2 purtat și limite

* **Limite la `Q ≤ 889` vs lățime nelimitată (pe sens).** Chiar acordând gratuit descompunerea și costul zero de retragere (doar planșeul `L(L+1)/2` înmulțiri `F` pe niveluri + produsele minime pe noduri pentru `S_max` eșantioane vii), `L = 5` (`+242 T/sens`), `L = 8` (`+170 T/sens`), `L = 10` (`+585 T/sens`) și `L = 12` (`+508 T/sens`) pierd din start față de #76. Pentru `L = 6`, marginii de `1.079 T/sens` (`25,7` produse `F`) i se opun minimum `54` produse `F` (`2.268 T/sens`) doar pentru popularea pe loc în cele 2 cuvinte libere. Cu lățime nelimitată, economia teoretică atinge un maxim la `L = 10` (`5.034 T` pe ambele sensuri la **`1.188 Q`**), respectiv `4.412 T` pentru două blocuri `L = 8` la **`1.116 Q`** și `2.968 T` pentru `L = 6` la **`1.044 Q`** — toate cu regres masiv în `Q² T`.
* **Blocul 2 purtat `(H^(2), T^(2))` aplicat la `(n_4, d_4)`.** Păstrarea celor 84 de biți peste `a = 5..16` ar economisi optimist cel mult `2 × (1.072 − 546) = 1.052 T`, dar ridică vârful la `960 Q` la dus și **`973 Q`** la retur (cu `seam76`); recalcularea per nod pierde `+10.960 T`.
* **Inversarea buclelor (nod-interior, pas-exterior).** Necesită `+24 Q` per nod suplimentar (`+336 Q` pentru toate cele 14 noduri); la `B = 2` noduri simultan marja pe pereche este negativă (`2 × 35 − 84 = −14 T`), iar pragul de rentabilitate `B = 3` cere minimum `+72 Q` (`949 Q` pe retur).

## Reproducere

În PowerShell 7 (sau prin `pwsh` din PowerShell 5.1, păstrând prefixul obligatoriu CPU/1-thread), din `free_width_arch_21\neon_stream`, comanda de mai jos regenerează determinist doar `receipt.json` și `handoff.json` (verificat pe două rulări identice octet cu octet, vârf RSS `143 MB < 400 MB`):

```powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'; Set-Location -LiteralPath 'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_v3_research\free_width_arch_21\neon_stream'; $env:TEMP=$env:TMP=(Get-Location).Path; python -I -B ..\guard.py check.py
```

Fișiere produse: `check.py`, `receipt.json`, `handoff.json`, `REPORT.md`.
