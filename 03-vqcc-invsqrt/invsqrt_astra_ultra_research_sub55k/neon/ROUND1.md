# Round 1 Research Report — Quantum Phase Palettes, Streaming Kickback, HMR Arithmetic & Beyond-Padé Rationals (`invsqrt`)

**Agent:** Quantum Phase & Measurement-Conditioned Arithmetic Theorist (Gemini 4 Neon)  
**Benchmark:** VQCC Benchmark I (`invsqrt`: $|x\rangle|0\dots 0\rangle \mapsto e^{2\pi i/\sqrt{x}}|x\rangle|0\dots 0\rangle$, $x \in [1, 3{,}133{,}452]$, rel. err. $\le 2^{-24}$, restored $x$, clean scratch)  
**Objective:** Minimize $Q \cdot (\text{mean Toffoli} + T/4)$, aiming $< 58{,}583.97$ (stretch $55{,}000$) vs. Astra `#69` (`61,050.64` analytical / `61,050.72` native `vqk`, $Q=36$, `1,459.75` T + `235.851` rot + `0.25` direct T = `1,695.851` T-eq).  
**Hygiene:** CPU-only, 1 compute thread (`bounded.py` peak $\le 444.6\text{ MB} < 500\text{ MB}$), no bytecode, WSL `vqk` run under `ulimit -v 983040 --threads 2`, all writes strictly inside `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon`, all temporary `.kmx`/`.kmb` deleted.

---

## Executive Verdict — What Passes, What Fails Net Score, and Why

| Pillar | Result & Verification Status | Official / Verified Metric | Net vs Astra `#69` (`61,050.72`) |
|---|---|---|---|
| **1. Phase Palettes:** Binary-Aligned Clifford+T-Wrapped Signed-Radix Folding (`L=3, K=2 -> R=32` & Cascaded `L=6=3+3 -> R=31`) | **PASSES official WSL `vqk` (`3,133,452/3,133,452`, `0` fails)** at **`Q=36, R=32, T=2, margin=58,713,142`** ([exp8c_vqk_q36_r32_receipt.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8c_vqk_q36_r32_receipt.json)); `L=6` (`R=31`) passes all-$3.13\text{M}$ LP (`margin=58.76M–63.54M`) | Rot+T: **`229.005` T-eq** (`R=32`, `-7.10` T-eq gross) & **`220.921–221.411` T-eq** (`R=31`, `-14.69` to `-15.18` T-eq gross). Real-gate `Q=36` score: `63,567.61` (`+71.0` T router on 2 free wires; **`15.0` T** on unconstrained 14 free wires) | **Defeats `F-INV-08`** (0 rescaling, 0 extra qubits in phase word), **BUT loses net on `#69`'s 4-residue `k`-mux router** (`+4.65` to `+4.90` T-eq even with $\infty$ ancillas, `+63.90` T-eq on 2 free wires). **Strict net win (`-2.10` to `-9.0` T-eq) ONLY if `(h2,h1,h0)` is obtained for $\le 5$ T** (fixed-shift or residue-fused router). |
| **2. Direct In-Recurrence Streaming Kickback** | **CLOSED (scoped proof + exact pricing)** ([exp9_streaming_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp9_streaming_rational_results.json)) | `S1` 100% 2-to-1 remainder collapse (`0` qubits freed); `S2` pre-shift by $k$/$k\bmod 2$/$k\bmod 4$ costs `+16,568` / `+2,741` / `+6,648` score; `S3` additive split `R>=51` (`+4,532` score) | **Strictly dominated** (no surviving sub-`61k` path on non-restoring `MAIN` with 10-way `k`-shift). |
| **3. Sub-1-Toffoli HMR Arithmetic (`MAIN`, `DIV2`, `HO`)** | **EXHAUSTIVELY TIGHT ON ASTRA `#69`** ([exp7_hmr_mdp_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7_hmr_mdp_results.json), [exp7b_non_adder_audit.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7b_non_adder_audit.json)) | Exact Bellman MDP (`pay2`+`CREDIT`+`top_phase`) proves **`0.0000` gap** on all 34 reverse adder rows (`partial_bank` beats pure clean-wire MDP on `C=2, L=6,7`); GF(2) degree bounds lock `BM` (`L=7,C=3`), `LIFT` (`g3+m_h0` `2.25` T, deg 7), `RECOVER` (`8.0` T, 0-T erase), `restore_top` (`6.5` T), `DIV2` (`keep_count=5`) | **`0.000` T remaining gap** within Astra `#69`'s fixed-wire carry/repair architecture. Requires freeing $\ge 1$ wire in `BM` (`C=3 -> 4` saves `0.75 T/row * 14 = 10.5 T`) or replacing `MAIN` entirely. |
| **4. Rational Alternatives Beyond Baseline Padé `[1/1]`** | **Arithmetic BREAKTHROUGH (`m=3..6` PASS all $3.13\text{M}$ `uint64`), Width-Entropy OBSTRUCTION (`Q >= 38`)** ([exp3_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp3_rational_results.json), [exp9_streaming_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp9_streaming_rational_results.json)) | `Dyadic-MM [1/1]` passes at **$m=6$** (`0` fails, `+176M` slack); **Pure-Dyadic Padé `[1/2]`** passes at **$m=5$** (`+486M` slack); **Pure-Dyadic Padé `[2/2]`** passes at **$m=3, 4$**; Rational `HO` passes at **$m=5$**. Width-entropy bound: **$Q_{\text{Pade [1/1]}}(m) \ge \max(55-2m, 29+m) \ge 38$** | Beats `#69` (`61,050`) or `< 58,584` **ONLY IF** Stage 1 avoids coexisting $D_{\text{trunc}}$ + running quotient $W$ (breaking $Q \ge 38$) AND slashes total `C` below `1,541` T-eq (`58,584 / 38`). |

**Honest Bottom Line for Sub-58.5k / Sub-55k:** Neither phase folding inside `#69`'s 4-residue router, nor HMR carry-game micro-repairs inside `#69`'s fixed wire budget, nor direct two-stage rational division (`Q >= 38`) reaches `< 58,583.97` alone. Breaking `< 58,584` (and `55,000`) requires either **(i)** a **lower-$Q$ ($Q \le 34–35$)** arithmetic backbone (where $Q \cdot C$ drops by `1,700–3,400` immediately), **(ii)** a **non-`k`-muxed / fused-residue router** that harvests our `-15` T-eq `L=6` phase folding net positive, or **(iii)** a **self-referential rational recurrence** that avoids coexisting $D_{\text{trunc}}$ and $W$ to break the $Q \ge 38$ width-entropy wall.

---

## Pillar 1: Non-Dyadic, Signed, Rational & Clifford+T Phase Palettes

### 1.1 Construction: Binary-Aligned Clifford+T-Wrapped Signed-Radix Phase Folding

Prior ternary towers (`MASTER_ARCHIVE` **`F-INV-08`**) used irrational-in-base-2 weights $3^{-i}$, requiring full-width $Y \mapsto 3^L Y$ rescaling (`+90..+225` T and `+1` qubit octave crossing). We defeat `F-INV-08` on a 33-bit phase word $W \in [0, 2^{33})$ ($\phi = W \cdot 2^{-36} \pmod{1/8}$ turns, plus Clifford+T bits $W \gg 33$):

1. **Split** $W$ into top $L$ bits $H = W[33-L..32]$, **unchanged middle binary bits** $W[K..32-L]$, and bottom $K$ fine bits $F = W[0..K-1]$.
2. **MSB-Wrap Mod $1/8$ Turn (Zero-Comparator Carry):** Map $H \in [0, 2^L - 1]$ to the symmetric balanced integer
   $$H_w = H - 2^L \cdot h_{L-1} \in [-2^{L-1},\; 2^{L-1}-1] \subseteq [-(M-1)/2,\; +(M-1)/2]$$
   where $M = \prod_{i=0}^{K-1} b_i \ge 2^L$. Wrapping adds $h_{L-1} \cdot 2^L \cdot 2^{-(3+L)} = \frac{1}{8} h_{L-1}$ turns — an exact **single-bit Clifford+T carry** (`T` gate on $h_{L-1}$, $0.25$ T-eq, zero comparator gates; e.g. $L=3: H=4 \mapsto -4$ fits in $[-4, +4]$; $L=6: H_w \in [-32, +31] \subset [-40, +40]$).
3. **Paired Cancelling Rotations:** Express $H_w = \sum_{i=0}^{K-1} d_i \prod_{r<i} b_r$ in balanced mixed-radix digits $d_i$. For $b_i = 3$, pair $d_i \in \{-1, 0, +1\}$ with fine bit $f_i = W[i]$ using two rotations $(+w_i,\; -w_i + \theta_{f_i})$:
   $$p_i = [d_i = +1] \lor ([d_i = 0] \land f_i), \qquad n_i = [d_i = -1] \lor ([d_i = 0] \land f_i).$$
   When $d_i = 0$ and $f_i = 1$, both rotations fire so $+w_i + (-w_i + \theta_{f_i}) = \theta_{f_i}$ cancels the coarse weight exactly. Whenever $d_i$ and $f_i$ are disjoint on the domain, `OR` simplifies to **zero-AND `XOR`**: $p_i = P_i \oplus f_i$, $n_i = N_i \oplus f_i$.
   - For **`L = 3` (`H - 8 h_2`)**, the 3-bit-to-2-trit converter requires only **3 products** (verified bit-exact):
     $$P_1 = (1 \oplus h_2) h_1,\quad N_1 = h_2 \oplus h_0(h_1 \oplus P_1),\quad P_0 = (h_0 \oplus h_1)(1 \oplus h_1 \oplus h_2),\quad N_0 = h_0 \oplus P_0 \oplus P_1 \oplus N_1.$$
   - For **`L = 6` (`R = 31`, `-2` rotations)**, we further proved **two compact decompositions**:
     - **Base-9 decomposition** ([exp8a_design_folded_encoders.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8a_design_folded_encoders.py)): $H_6 - 64 h_5 = (H_{\text{lo}} - H_{\text{hi},w}) + 9 H_{\text{hi},w} = r_{\text{lo}} + 9 r_{\text{hi}}$ with $r_{\text{lo}}, r_{\text{hi}} \in [-4, +4]$ and **single-bit carry** $c_9 \in \{0, 1\}$ (never $-1$) for all $64$ values of $H_6$.
     - **Cascaded `3 + 3` Octal Folding:** Block B ($H_B = W[27..29] - 8 h_{29} \in [-4, +3]$, 3 products, paired with $f_0, f_1$ active only for $k \le 1$ where $H_B = 0$) feeds its 1-bit carry $h_{29}$ into Block A ($H'_A = W[30..32] + h_{29} - 8 c_A \in [-4, +3]$, paired with $f_2, f_3$ active only for $k \le 3$ where $H_A = h_{29} = 0$). **Zero fine-bit collisions on `W_clean`**, reducing a 6-bit base-81 converter to two 3-bit blocks!

### 1.2 Scoped Theorems — Exact Meaning, Optimal Radix, and Zero-Collision Ceiling Over `#69`'s Masks

1. **Minimal Abelian Phase-Folding Theorem:** Over any abelian group $\mathbb{R}/\frac{1}{8}\mathbb{Z}$, $m=2$ rotations cannot compress 3 bits and $m=3$ cannot compress 4 bits (by involution symmetry $S \mapsto \Sigma - S$); $m=4$ ($L=3, K=2$: $5 \to 4$ rotations) is the unique minimal folding gadget.
2. **Unique Optimality of Balanced Ternary (`b=3`):** A cancelling group of $r \ge 2$ rotations encodes $2^r - 1$ coarse states plus 1 fine bit, achieving compression efficiency $\eta(r) = \frac{\log_2(2^r - 1)}{r - 1}$. Because $\eta(2) = \log_2 3 \approx 1.5850 > \eta(3) = \frac{\log_2 7}{2} \approx 1.4037 > \eta(4) \approx 1.3023$, **balanced ternary ($r=2, b=3$) is uniquely optimal** among all cancelling radices, bounding rotation reduction by $\Delta R \le \lfloor L(1 - 1/\log_2 3)\rfloor \approx \lfloor 0.369 L \rfloor$.
3. **Exact Disjointness & $\Delta R_{\max} = 2$ Ceiling on `#69`'s 26-bit $Y$ (`y[25] \equiv 1`):**
   - Verified across all $3{,}133{,}452$ inputs ([exp8a_design_folded_encoders.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8a_design_folded_encoders.py)): $y[25] \equiv 1$ everywhere, and $W_{\text{obs}}[27..32] \equiv W_{\text{clean}}[27..32]$ with **0 mismatches**.
   - On $W_{\text{clean}} = y \ll k$: $f_i \ne 0 \implies k \le i$, while $H = W[33-L..32] \ne 0 \implies k \ge 8 - L$.
     - **`L=3, K=2` (`R=32`):** $H \ne 0 \iff k \ge 5$, $F \ne 0 \iff k \le 1$ (and even gating $f_i = [k \le 3] \land W_{\text{obs}}[i] = (1 \oplus l \oplus h) \land W_{\text{obs}}[i]$ gives **0 collisions** across all $3{,}133{,}452$ inputs!).
     - **`L=6, K=4` (`R=31`):** At $k=2$, $H \in \{0,1\} \implies d_1=d_2=d_3=0$ while $f_0=f_1=0$; at $k=3$, $H \in \{0..3\} \implies d_2=d_3=0$ while $f_0=f_1=f_2=0$ $\implies$ **0 collisions** on $W_{\text{clean}}$!
     - **`L >= 9` (`R <= 30`):** At $k=0$, $H = W[33-L..25]$ varies over $\ge 2$ values (since $y_{24}$ varies freely), making $d_0=0$ impossible at $k=0$ and dropping fine bits of weight up to $2^{-31}$ ($\approx 2^{33}$ uint64 units $\gg$ tolerance). Since $L \le 8$ (via implicit origin $H_0=1$ at $L=8$) yields $\lfloor 0.369 \times 8 \rfloor = \mathbf{2}$, **$\Delta R_{\max} = 2$ ($R = 33 \to 31$) is the exact zero-collision ceiling** on any 26-bit $y$ in a 33-bit phase word.

### 1.3 Verified All-3,133,452 Exact `uint64`, LP, and Official WSL `vqk` Evidence

Receipts: [exp4_binary_aligned_folding.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp4_binary_aligned_folding.json), [exp4c_astra69_folding_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp4c_astra69_folding_results.json), [exp5_folded_lp_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp5_folded_lp_results.json), [exp8a_msbwrap_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8a_msbwrap_results.json).

| Config | Word / Mask | $L$ | Radices | $R$ | Fails | Min Margin (`uint64`) | Rot+T Charge (1T / 2T) | $\Delta$ vs `#69` (`236.101`) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Astra `#69` baseline | `W_obs` | 0 | — | 33 | 0 | `+58,713,142` | `236.101` (1T) | `0.000` |
| `Clean_R33_base` (LP) | `W_clean` | 0 | — | 33 | 0 | `+63,541,007` | `235.574` / `235.824` | `-0.527` / `-0.277` |
| `Clean_L3_3x2_R32` (LP) | `W_clean` | 3 | `[3,3]` | 32 | 0 | `+63,541,007` | `228.244` / `228.494` | `-7.857` / `-7.607` |
| `Obs_L3_3x2_R32` (LP) | `W_obs` | 3 | `[3,3]` | 32 | 0 | `+58,713,142` | `228.755` / `229.005` | `-7.346` / `-7.096` |
| **`L3_MSBwrap_XOR_k<=3_Wobs`** (no refit!) | `W_obs` + XOR $f_i$ | 3 | `[3,3]` | **32** | **0** | **`+58,713,142`** | **`228.755` / `229.005`** | **`-7.346` / `-7.096`** |
| `Clean_L6_3x4_R31` (LP) | `W_clean` | 6 | `[3]*4` | **31** | **0** | **`+63,541,007`** | **`220.921` / `221.171`** | **`-15.180` / `-14.930`** |
| `Obs_L6_3x4_R31` (LP) | `W_obs` | 6 | `[3]*4` | **31** | **0** | **`+58,756,817`** | **`221.411` / `221.661`** | **`-14.690` / `-14.440`** |
| `Clean_L7_3337_R31` (LP) | `W_clean` | 7 | `[3,3,3,7]` | 31 | 0 | `+63,541,007` | `220.921` / `221.171` | `-15.180` / `-14.930` |
| `Clean_L9_3x6_sh2_R30` (LP) | `W_clean` | 9 | `[3]*6` | 30 | INFEAS | `-304,064,493` | $\infty$ | — |
| `Obs_L9_3x6_sh2_R30` (LP) | `W_obs` | 9 | `[3]*6` | 30 | INFEAS | `-305,086,545` | $\infty$ | — |
| *(Ideal `W32` / `W31` ref)* | `W32` / `W31` | 6 | `[3]*4` | 30 / 29 | 0 / 0 | `+352.8M` / `+84.7M` | `203.216` / `204.612` | `-13.948` / `-14.511` |

### 1.4 Real-Gate Emitter Results (`exp6b`, `exp8b`, `exp8c`) & Exact `k`-Mux Crossover Proof

1. **What `exp6b` achieves** ([exp6b_exact_L3_L6_emitter.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp6b_exact_L3_L6_emitter.py), peak `37.1 MB`, `0.52s`):
   - Structural / permutation / ANF analyzer (not a circuit emitter). Verified via `K.Sim` the exact `first(True)` output on 4-bit blocks `(w0,w1,w2,w3)` by $r = k \bmod 4$: `r=0: (w2,w3,w0^w2,w1^w3)`, `r=1: (w1,w2,w0^w2,w1^w3)`, `r=2: (w0,w1,w0^w2,w1^w3)`, `r=3: (w3,w0,w0^w2,w1^w3)`, showing `u5 = h0` for $k \in \{7,8,9\}$ and `v5 = h1` for $k \in \{8,9\}$. Also proved ([exp8a_design_folded_encoders.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8a_design_folded_encoders.py)) that care-set compression on $k \in \{8,9\}$ ($x \in [1,63]$) cannot collapse $(y_{24}..y_{21})$: all `16/16` patterns occur at $k=8$ ($51$ inputs) and `11/16` at $k=9$ ($12$ inputs).
2. **Real-Gate `Tape(36)` Emitter (`exp8b`) & Official WSL `vqk` Certification (`exp8c`):**
   - [exp8b_emit_real_gate_folded_router.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8b_emit_real_gate_folded_router.py) (`36.1 MB`, `0.68s`, receipt [exp8b_real_emitter_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8b_real_emitter_results.json)) emits a complete real-gate `Tape(36)` (`len(c.free)==2`) modified router `route_L3_folded` implementing `L3_MSBwrap_XOR_k<=3_Wobs` (`R=32`, deleting `j=30,31,0,1`, converting `j=32` to direct `T` carry $h_2$, and emitting `p1,n1,p0,n0` via `cswap(a,q,y5)` + HMR/CCZ uncomputation). Verified **bit-exact** (`diff0 = 0x0000000000000000`, `qubits_restored=True`) across 2,048 inputs (all $x \in [1, 512]$ + stratified) and all 8 random HMR seeds!
   - [exp8c_build_q36_r32_kmx.py](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8c_build_q36_r32_kmx.py) + [run_vqk_r32.sh](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/run_vqk_r32.sh) integrated `route_L3_folded` into the **full 36-qubit Astra `#69` oracle**, compiled via official pinned `kickmix.so` (`SHA c66b3216...`), and passed official WSL `vqk verify invsqrt --threads 2 --shots-per-x 1` ([exp8c_vqk_q36_r32_receipt.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8c_vqk_q36_r32_receipt.json)):
     - **`status: "PASS"`**, **`verified_shots: 3,133,452`**, **`failed_shots: 0`**, `num_qubits: 36`, **`rotation_count: 32.0`**, **`t_count: 2.0`**, **`min_margin_units: 58,713,142`** (exact match to `#69`), `rotation_t_each: 28.563141` (`229.005130` T-eq rot+T, `-7.096` T-eq vs `#69`), `toffoli_count: 1536.762`, **`score: 63,567.61`** (`1.24s`).
3. **Exact `k`-Mux Encoder Crossover Proof (Why Net Score Lost on `#69`):**
   - Astra `#69`'s `router.py` costs only **`104.000` T** total because it streams `j=31` ($r=3$), `j=30` ($r=2$), and `j=32` ($r=0$) across **three separate residues**, so `(h0, h1, h2)` never coexist; stashing `(h1, h0)` across residues would require `+2` qubits (`Q=38`, `+3,390` score penalty).
   - Computing `(h2, h1, h0)` simultaneously at one time point on `len(c.free)==2` via dirty-wire toggles cost `+71.0` T (`175.0` vs `104.0` T -> `+63.90` T-eq net).
   - **Crucially, even with unconstrained clean ancillas (`Tape(48)`, 14 clean wires, 0-T `and_erase` everywhere, verified in `exp8b`)**, extracting `(h2, h1, h0)` across the 5 active shifts $k \in \{5..9\}$ (`1` T unswitch5 + `9` T for `lb, lba, la, z2, h&z2, lba&q, h&v5, (lb^lba)&q, (lba^h)&u5`) + `3` T coordinator encoder `(P1,N1,P0,N0)` + `2` T `(f0,f1)` gating = **`15.0` T** vs `3.0` T deleted from `router.py` + `7.096–7.346` T-eq rotation savings = **`+4.65` to `+4.90` T-eq NET WORSE even at $C_{\text{free}} = \infty$**!
   - Similarly for **`L=6 = 3+3` (`R=31`)**: deleting `j=27..32` removes `10.0` T from `router.py` (`5` T at `r=3` where `term_enter(3)+emit_term_pair(3)` vanishes completely, `1` T at `r=2`, `1` T at `r=1`, `3` T at `r=0`) + `14.69–15.18` T-eq rotation savings = **`24.7–25.2` T-eq gross budget**, but extracting 6 bits across 8 shift positions $k \in \{2..9\}$ plus two 3-bit encoders + 4 fine-bit gates requires $\ge 32$ T even with unlimited ancillas.
   - **Exact Reopening Condition:** Our folding yields a **strict net win (`-2.10` to `-9.0` T-eq)** on any architecture where `(h2,h1,h0)` (or `H_6`) is available for $\le 5$ T (e.g., fixed-shift phase words or a redesigned residue-aligned router that collocates top bits in one pass without extra qubits).

---

## Pillar 2: Direct In-Recurrence Streaming Kickback — Quantitative Obstruction Proofs

Receipt: [exp9_streaming_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp9_streaming_rational_results.json) (peak `444.6 MB`, `14.38s`).

1. **Theorem S1 (100% 2-to-1 Remainder Collapse in `MAIN`):** Each non-restoring division step updates $R_{t+1} = 2 R_t - s_t D$ with odd $D$ and invariant $|R_t| < D$. Given $(D, R_{t+1})$, **both** candidate preimages $R_t^\pm = (R_{t+1} \pm D)/2$ are integers of the same parity satisfying $|R_t^\pm| < D$. Thus every state is strictly 2-to-1; measuring or dropping any quotient bit $w_t$ before `MAIN` reverse begins destroys invertibility, so streaming kickback frees **0 qubits** (`Q` unchanged).
2. **Theorem S2 (Pre-Shift Streaming Obstruction):** Replacing `#69`'s `104.000` T `router.py` by pre-shifting dividend $U$ before `MAIN` is strictly dominated at every granularity:
   - **Full $k \in [0,9]$ pre-shift:** Widens `MAIN` by $+9$ wires ($Q \ge 45$) and $+9$ rows $\implies$ `Q*C >= 77,618` (**`+16,568` worse**).
   - **Partial $k \bmod 2$ pre-shift:** Widens $U$ by $+1$ wire ($Q \ge 37$), adds `+1` `MAIN` row (`+18.25` T) + `50` T `CSWAP` pre-shift fwd+rev while keeping a 5-way shift router (`-40` T) $\implies \Delta T \approx +28.25$ T, `Q*C >= 63,792` (**`+2,741` worse**).
   - **Partial $k \bmod 4$ pre-shift:** $+3$ wires ($Q \ge 39$), `Q*C >= 67,698` (**`+6,648` worse**).
   - **Partial `BM_TAIL` streaming (`y[0..6]`):** Cannot free wires (`S1`), and `y[0..6]` must still be routed across $10$ shift positions $k \in [0,9]$ without sharing `router.py`'s amortized `first(True)`/`switch()` layers.
3. **Theorem S3 (Additive-Split Rotation Explosion):** Kicking back `1/c` (`DIV1`) and `HO` separately without summing $U = Q + \text{HO}$ requires $R_1 + R_2 \ge 33 + 18 = 51$ arbitrary rotations (`+125.9` T-eq $\implies$ **`+4,532` score worse** at $Q=36$).

---

## Pillar 3: Sub-1-Toffoli HMR-Conditioned Arithmetic (`MAIN`, `DIV2`, `HO`)

Receipts: [exp7_hmr_mdp_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7_hmr_mdp_results.json) (`29.0 MB`, `0.97s`), [exp7b_non_adder_audit.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7b_non_adder_audit.json) (`38.4 MB`, `0.66s`).

### 3.1 Exact Unconstrained Adaptive Bellman MDP (`pay2` CCZ + `CREDIT` + `top_phase`)

We solved the exact stochastic shortest-path Bellman equation $V^*(u, T, P, D)$ over all reachable states (up to ~30,000 states per $(L, C)$) permitting **arbitrary adaptive classical branching** (`BIT_STORE0/1`, `PUSH_CONDITION`), immediate free adjacent repayments, `pay2(i)` cubic `CCZ` repayments (`1.0` T without wire $i-1$), and `top_phase` (`0.0` T top carry repayment):

| $(L, C, \text{top\_phase})$ | Stage in Astra `#69` | MDP no `pay2` | **MDP WITH `pay2`** | **Astra `#69`** | Gap (`#69 - V*`) |
|---|---|---:|---:|---:|---:|
| `(4, 2, 0)` | Reference | `6.2500` | `6.2500` | `6.250` | **`0.0000`** |
| `(5, 2, 0)` | `BM_HEAD` row 30 (`partial7`) | `8.3750` | `8.1250` | `8.125` | **`0.0000`** |
| `(6, 2, 0)` | `BM_HEAD` row 31 (`partial_bank`) | `10.8125` | `10.3125` | **`10.125`** | **`-0.1875`** (`#69` beats clean-wire MDP via live-data borrow!) |
| `(7, 2, 0)` | `BM_HEAD/BM` rows 32, 33 (`partial_bank`) | `13.5938` | `12.7812` | **`12.125`** | **`-0.6562`** (`#69` beats clean-wire MDP!) |
| `(5, 3, 0)` | `BM_TAIL` row 50 | `7.0000` | `7.0000` | `7.000` | **`0.0000`** |
| `(6, 3, 0)` | `BM_TAIL` rows 48, 49 & `LIFT` upper | `8.5000` | `8.5000` | `8.500` | **`0.0000`** |
| `(6, 3, 1)` | `FIVE` row 25 (`last_word`) | `7.5000` | `7.5000` | `7.500` | **`0.0000`** |
| `(7, 3, 0)` | `BM` 13 rows + `BM_TAIL` row 47 (14 rows!) | `10.2500` | `10.2500` | `10.250` | **`0.0000`** |
| `(7, 6, 0)` | `DIV2` row 24 (`j=12`) | `8.5000` | `8.5000` | `8.500` | **`0.0000`** |

- **GF(2) Algebraic Degree Lower Bound for `BM` (`L=7, C=3`):** Carry $c_4$ relative to anchor $c_0$ has GF(2) degree 5 ($(a_0 \oplus c_0)(a_0 \oplus s_0)p_1 p_2 p_3$), which cannot be phase-repaid in $\le 2$ Toffoli-like gates (1 `AND` + 1 `CCZ` reaches at most degree 4). Hence `(g2, g4, g6)` repair excess `2.25` T (`10.25` T total) is a strict algebraic bound.
- **Note on `LIFT` Upper Adder (`[high[1]]*8`):** We proved that because all 8 source bits equal $s = \text{high}[1]$, the upper addition is a pure sign-extension incrementer $c_{3+k} \oplus s = (c_3 \oplus s)\prod_{j=0}^{k-1}(t_j \oplus s)$. However, its algebraic degree still grows by $+1$ per bit, so `pay2` bridges at most 2 steps and its `(L=6, C=3)` Bellman optimum remains `8.5000` T.

### 3.2 Exhaustive Audit of Every Non-Adder HMR Sub-Block (`exp7b`)

- **`FIVE` (`18.0` T non-adder = `9` F + `9` R):** `last_word` (`x,y,v,r` = `4` T F/R), `compute_g + compute_c4` (`2` T F/R, deg 3), `fold_maj_a/b/abz` (`3` T F/R); every single intermediate is erased at `0.00` T via `and_erase`.
- **`LIFT` (`29.75` T = `13.0` F + `16.75` R):** Forward = `populate()` (`3` T) + `10`-bit `NW.fwd` (`10` T). Reverse = `populate()` (`3` T) + `c1,c2,c3` (`3` T) + `L=6, C=3` (`8.50` T) + `g3 + m_h0` repair (`2.25` T). Because `high[0]` (`lift_neg`) has ANF degree 4 ($z_1 z_2 c_1 z_0$) and $c_2$ has degree 3, $c_3 = \text{MAJ}(h_0, t_2, c_2)$ has GF(2) degree 7, locking `g3` repair (`2.00` T: `w_c1, w_c2, w_b, high[0]`) + `m_h0 & ~g3` (`0.25` T: `w_b`). Substituting `high[0] = L_0 ^ X_2 Y_2` into `c_3` gives `CCZ(X_2, Y_2, t_2^c_2, cond=g3)` (`0.50` T, saves 1 HMR, `0.00` T net). Keeping `high[0]` alive avoids `m_h0` but drops `L=6` to `C=2` (`+1.625` T > `1.25` T saved).
- **`RECOVER` (`8.0` T = `0` F + `8` R):** `residue.rebuild` (`carry_pair`, 5 `ANDC` + 3 `CCX`), all 5 intermediates uncomputed for `0.00` T (`HMR` + `CZ` + `and_erase`).
- **`DIV2` (`244.5` T, `keep_count=5`, `j=13..17` kept, `j=12` unkept at `+0.50` T excess):** Swapping `j=12` into `keep_js` in place of `j=13` shifts `j=13` to `(L=6, C=5)` (`+0.50` T) while `j=12` stays at `(L=6, C=5)` (`+0.50` T, `+0.50` T worse); keeping all 6 leaves `0` clean wires for `do_j18()` (`+3.0` T dirty-wire `CCCX` > `1.5` T saved).
- **`BM_HEAD` (`32.0` T non-adder):** `head.init` (`5` F + `1` R = `6` T); `frame16/15/14` (each `n_in=5`, ANF deg 4, `3` F + `3` R = `6` T) + `w23` (`n_in=6`, ANF deg 4, `25` terms, `4` F + `4` R = `8` T) with `initial_zero=False` on `reg[14]`.
- **`BM` `restore_top` (`6.5` T):** `n_in=7`, ANF deg 5, `49` terms (`6` fwd products + `0.50` T cubic cleanup on `g = hmr(b)` with 2 free wires).

---

## Pillar 4: Rational Alternatives Beyond Baseline Padé `[1/1]`

Receipts: [exp3_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp3_rational_results.json), [exp9_streaming_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp9_streaming_rational_results.json).

### 4.1 All-3,133,452 Exact `uint64` Verification Beyond Baseline Padé `[1/1]`

| Rational Family | Formula $R(\varepsilon)$ | Min $m$ | Cont. Rel. Err. / $2^{-24}$ | `y26` Fails (all $3.13\text{M}$) | `y26` Min Slack (`uint64`) | `y25` Fails |
|---|---|---:|---:|---:|---:|---:|
| Baseline Padé `[1/1]` | $\frac{1 + \frac{1}{4}\varepsilon}{1 + \frac{3}{4}\varepsilon}$ | `7` (`6` FAILS: `1.977x`, `84,563` fails) | `0.2485x` | **0** | `+459,981,247` | **0** |
| **Dyadic Minimax `[1/1]`** | $\frac{1 + (\frac{1}{4} - 3\cdot 2^{-19})\varepsilon}{1 + \frac{3}{4}\varepsilon}$ | **`6`** (cuts $m$ by 1!) | **`0.5015x`** | **0** | **`+176,070,999`** | **0** |
| **Pure-Dyadic Padé `[1/2]`** | $\frac{1 + \frac{1}{2}\varepsilon}{1 + \varepsilon + \frac{1}{8}\varepsilon^2}$ | **`5`** (pure powers of 2!) | **`0.1212x`** | **0** | **`+485,759,747`** | **0** |
| **Pure-Dyadic Padé `[2/2]`** | $\frac{1 + \frac{3}{4}\varepsilon + \frac{1}{16}\varepsilon^2}{1 + \frac{5}{4}\varepsilon + \frac{5}{16}\varepsilon^2}$ | **`4`** (passes even at **`m=3`**: `0.857x`, `0` fails on `y26`!) | **`0.0289x`** | **0** | **`+486,842,262`** | **0** (`m=4`) |
| **Rational `HO`** | $1 - \frac{1}{2}\varepsilon + \frac{\frac{3}{8}\varepsilon^2}{1 + \frac{5}{6}\varepsilon}$ | **`5`** (`m=6`: `0.0129x`; dyadic `7/8` fails at `m=6`: `540` fails) | **`0.2036x`** | **0** | **`+480,852,935`** | **0** |

### 4.2 Scoped Width-Entropy Challenge to Direct Two-Stage Padé `[1/1]` & Higher Rationals

Evaluating $W = \frac{2\delta}{4c^2 + 3\delta}$ to $2^{-25}$ requires $w_Q = 25 - m$ quotient bits and $b_{\text{den}} = \max(0, 25 - 2m)$ top $\delta$-bits in $D_{\text{trunc}}$ ($w_D = m + b_{\text{den}} = 25 - m$ for $m \le 12$).
- Because $D_{\text{trunc}}$ and the running remainder/quotient $W$ must coexist during Stage 1, $Q_{\text{S1}} \ge 3 + w_D + w_Q + 2 = 55 - 2m$, while `MAIN` needs $Q_{\text{main}} \ge 29 + m$ (even after paying `unD` to uncompute $\delta_{\text{hi}}$ from $(q, W_{\text{top}})$).
- Minimizing over **all** integers $m$:
  $$Q_{\text{Pade [1/1]}}(m) \ge \max(55 - 2m,\; 29 + m) \ge \mathbf{38} \qquad (\text{at } m=9;\; m=7 \Rightarrow Q \ge 41,\; m=6 \Rightarrow Q \ge 43,\; m=5 \Rightarrow Q \ge 45).$$
- Unlike `DIV1` ($(2c+B)B = \delta$, where $\delta$ does not multiply $B$), Padé `[1/1]`'s remainder equation $(2 - 3W)\delta = 4c^2 W$ divides by $2 - 3W$, blocking a zero-extra-wire self-referential recurrence. Higher rationals (`[1/2]`, `[2/2]`, Rational `HO`) lower $m$ to $3..5$ (`exp9`), which **worsens** $Q_{\text{S1}} \ge 55 - 2m \in [45, 49]$ AND requires squaring $\delta^2$ (extra register + `~220–300` T vs `#69`'s `126.75` T `HO`).
- **Condition for Reopening:** Beating `< 58,584` via Padé `[1/1]` or `Dyadic-MM [1/1]` requires either **(a)** an algebraic reformulation that eliminates coexisting $D_{\text{trunc}}$ and $W$ (breaking $Q \ge 38$), or **(b)** driving total $C < 1{,}541$ T-eq at $Q=38$ (vs `#69`'s `1,695.85` T-eq — note `exp3` already shows `core_fwd = 599–608` T at $m=7..9$ vs `#69`'s `550` T).

---

## Cross-Check Against `MASTER_ARCHIVE` Negative Evidence (`F-INV-01`..`F-INV-10`)

- **`F-INV-01 / F-INV-02` (Polynomial/Newton/Goldschmidt & $R \le 28$ dyadic wall):** Respected; our rational work challenges Padé `[1/1]` and extends to pure-dyadic `[1/2]`/`[2/2]` without re-testing polynomial/Newton lanes; our phase folding reaches `R = 32` (official `vqk PASS`) and `R = 31` (LP `PASS`), confirming $R \le 30$ fails on `#69`'s unchanged $Y$.
- **`F-INV-08` (Irrational $3^{-i}$ ternary towers):** **Explicitly overturned in phase representation** via Binary-Aligned Clifford+T-Wrapped Signed-Radix Folding (zero $3^L Y$ rescaling, zero extra qubits in phase word, official `vqk PASS` at `Q=36, R=32`), while establishing the **new** `k`-mux extraction crossover wall on `#69`'s 4-residue router.
- **`F-INV-05 / F-INV-06` (Carry DP & HMR ceiling):** Independently verified and sharpened via unconstrained adaptive Bellman MDP with `pay2` (`CCZ`), `CREDIT`, and `top_phase`, proving `0.0000` gap on all 34 reverse adder rows and auditing every non-adder block in `HO`, `DIV2`, and `MAIN`.

---

## Reproducible Receipts & Artifact Manifest (`neon/` Only)

All commands run CPU-only, 1 thread via `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe -B -u ..\research\bounded.py <script>` (or WSL `ulimit -v 983040` for [run_vqk_r32.sh](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/run_vqk_r32.sh)). Zero `.kmx`/`.kmb` or `__pycache__` files remain.

| Receipt File | Peak RSS / Time | SHA-256 | Purpose |
|---|---:|---|---|
| [exp3_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp3_rational_results.json) | `< 100 MB` | `4A2E3DFF...1DEBD1D` | Exact `Fraction` Padé/Minimax `[1/1]..[2/2]` accuracy & truncated width audit |
| [exp4_binary_aligned_folding.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp4_binary_aligned_folding.json) | `< 450 MB` | `83162F5F...922086C` | Ideal `W32`/`W31` binary-aligned folding (`R=29..32`) across all $3.13\text{M}$ inputs |
| [exp4c_astra69_folding_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp4c_astra69_folding_results.json) | `< 450 MB` | `B36295BC...55216A8` | Unfitted `#69` `W_obs` folding (`L=3,4,6,7,9`) & exact collision counts |
| [exp5_folded_lp_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp5_folded_lp_results.json) | `< 450 MB` | `F6C80805...A5B95E` | Cutting-plane HiGHS exact minimax LP on `W_clean` & `W_obs` (`R=29..33`) |
| [exp7_hmr_mdp_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7_hmr_mdp_results.json) | `29.0 MB` / `0.97s` | `5D0C4A34...F527E71` | Exact adaptive Bellman MDP (`pay2`+`CREDIT`+`top_phase`) on all `(L, C)` |
| [exp7b_non_adder_audit.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp7b_non_adder_audit.json) | `38.4 MB` / `0.66s` | `6FFD8D27...5F5746` | Full `#69` stage/formula/non-adder HMR audit (`FIVE,LIFT,RECOVER,DIV2,BM_HEAD,BM`) |
| [exp8a_msbwrap_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8a_msbwrap_results.json) | `444.6 MB` / `43.2s` | `0E1AB9B3...857331` | All-$3.13\text{M}$ `H - 2^L h_{L-1}` XOR-merged verify + `h=1` care-set + base-9 proof |
| [exp8b_real_emitter_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8b_real_emitter_results.json) | `36.1 MB` / `0.68s` | `28D9200E...26462B` | Real-gate `Tape(36)` & `Tape(48)` `L=3` emitters (`K.Sim` 8/8 seeds bit-exact) |
| [exp8c_vqk_q36_r32_receipt.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp8c_vqk_q36_r32_receipt.json) | `52.8 MB` + WSL `1.24s` | `A38F0954...720CCB` | **Official WSL `vqk` `PASS` (`3,133,452/3,133,452`, `Q=36, R=32, T=2, margin=58.71M`)** |
| [exp9_streaming_rational_results.json](/D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/exp9_streaming_rational_results.json) | `444.6 MB` / `14.4s` | `773AD13E...ECB4DDE` | All-$3.13\text{M}$ beyond-Padé `uint64` verify + `Q >= 38` LB + streaming `S1–S3` audit |

---

## Round 2 Open Questions & Attack Surfaces (Ready for Coordinator Objections)

1. **Can a residue-aligned or `k`-grouped router beat the `15.0` T extraction wall for `L=3` (`R=32`) or `24.7` T wall for Cascaded `L=6 = 3+3` (`R=31`)?** Specifically: what is the minimum Toffoli cost of computing `(P1^f1, N1^f1, P0^f0, N0^f0)` when integrated *directly* into `router.py` (rather than post-`r=0` extraction) or by reusing `term_enter` / `first(True)` without adding qubits?
2. **Can `Dyadic-MM [1/1]` (`m=6`, `0` fails on `y25`) or `Pure-Dyadic Padé [1/2]` (`m=5`) pair with a *non-coexisting* (streaming/in-place) denominator recurrence** to break the $Q_{\text{S1}} \ge 55 - 2m$ wall?
3. **Can `Q=35` or `Q=34` arithmetic (`-1,700` to `-3,400` score)** combine with our `L=3` / `L=6` phase folding if a narrower `Y` word ($W_{31}$ or $W_{32}$ with `R=29` or `R=30`!) has enough slack (`+84.7M` / `+352.8M`)?
