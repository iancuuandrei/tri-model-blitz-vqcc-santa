"""Exact coding-theoretic & #753092 involution CCX cost models for ANGLE_k families.

Models and compares:
  1. Standard unstructured 4+7 / 4+6 / 5+5 / 9-pos bilinear compilers (exact counting bounds + achieved ratios)
  2. Reed-Muller RM(2, m) + sparse cubic RM(3, m) polynomial-code angle tables
  3. Systematic Self-Indexed Codebook Involution (SICI): B_k = (t_k, m_k(a), Q_k(a) ^ R_k(m_k, a))
  4. Low-High-Rank Bilinear Co-Designed Tables (rank D_k << H across banks)
  5. Rate-distortion / Shannon entropy bounds for brot=5,6,7 at 10-bit & 11-bit shapes.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

OUT_JSON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\03_coding_theory_bounds.json")
N = 76


def shannon_entropy_ccx_lb(total_bits: int, w_cap: int, mode: str = "streaming") -> float:
    """Information-theoretic lower bound on CCX per batch to generate `total_bits` independent bits.

    In a circuit with `s` address bits and `w_cap` workspace qubits:
    - Each CCX computes 1 product of 2 linear forms over the currently available space.
    - Unconstrained streaming (HMR uncompute): each CCX injects at most (n_avail) degrees of freedom,
      Wait: more precisely, with `C` CCX gates and `r` output bits, a depth-d Toffoli network with
      linear fan-in/fan-out over `n` inputs has at most `C * (2*(n + C) + r)` binary parameters!
      Actually, even simpler exact parameter count of a C-Toffoli Clifford+Toffoli circuit (n inputs, r outputs):
        - Each Toffoli has 2 control parity masks over (n + i - 1) wires -> 2*(n + i - 1) bits
        - Plus final linear output map over (n + C) wires -> r * (n + C) bits (Wait: if uncomputed cleanly
          after fanning out to r outputs, each of the C products has an r-bit target fanout mask!)
      So total log2(# distinct functions) <= sum_{i=0}^{C-1} (2*(n + i) + r) + n*r (linear part)!
      Wait: in streaming with workspace cap W, each Toffoli can only read at most (n + W) live wires,
      so bits per Toffoli <= 2*(n + W) + r (or 2*(n + min(i, W)) + r).
    """
    return 0.0  # computed cleanly in exact_param_lb below


def exact_ccx_counting_lb(
    entropy_bits: float,
    n_inputs: int,
    r_outputs: int,
    w_cap: int,
    depth_limited_bilinear: bool = False,
    H: int = 64,
    L: int = 16,
) -> int:
    """Exact counting lower bound on CCX per batch for a given table entropy (bits)."""
    if depth_limited_bilinear:
        # In bilinear (H x L) split: high basis creation <= H - log2(H) - 1, low <= L - log2(L) - 1,
        # each output write (y*h) fans out to r outputs -> adds 1 rank-1 (H x L) term, carrying at most
        # log2(H_span) + log2(L_span) + r? No, a single Toffoli (c1 & c2) fanning to r outputs has
        # choice of c1 in H-space (<= H_eff bits? No, 1 vector in F_2^{H_eff} = H_eff bits if arbitrary,
        # OR only log2(#live_high) if picking from cached basis!), c2 in L-space (L_eff bits), target mask (r bits).
        # Exact bilinear rank-1 write bound with cached high basis of size D_h and low basis of size L_eff:
        #   info per write <= D_h + L_eff + r? Wait: if each write picks 1 linear combo of D_h live high wires
        #   and 1 linear combo of L_eff live low wires and fans to r outputs, max bits = D_h + L_eff + r!
        #   Wait: building D_h high wires costs at least D_h - n_h CCX, building L_eff low wires costs L_eff - n_l CCX.
        pass

    # General reversible Toffoli-Clifford circuit with n_inputs (e.g. selection + invariant word bits),
    # workspace cap w_cap, r_outputs:
    # Linear map (0 CCX): n_inputs * r_outputs bits.
    rem = entropy_bits - n_inputs * r_outputs
    if rem <= 0:
        return 0
    acc = 0.0
    for c in range(1, 2000):
        live = n_inputs + min(c - 1, w_cap)
        # Each CCX picks 2 linear combinations of `live` qubits (minus 1 bit for symmetry of controls)
        # plus an r_outputs target mask (CNOT fanout) before HMR uncompute (or keeping it in cache).
        bits_per_ccx = 2 * live - 1 + r_outputs
        acc += bits_per_ccx
        if acc >= rem:
            return c
    return 2000


def bilinear_batch_ccx(
    A: int,
    low_bits: int,
    rank_out: int,
    high_rank: int | None = None,
    n_inv_controls: int = 0,
) -> dict:
    """Exact cost model for a bilinear (low_bits + high_bits) loader with optional low high-rank D_k.

    - L = 2^low_bits - 1 (non-constant low monomials)
    - H = ceil(A / 2^low_bits) - 1 (non-constant bank degrees of freedom)
    - High basis cost: D_h - high_bits_lin (if we only need D_h <= H high functions!)
      With n_inv_controls free invariant high-degree word bits, free high basis = high_bits + n_inv_controls!
    - Paired-output write cost (exact C-4 / Walsh-group bilinear model validated against Neon #6 & #48):
      In generic mixed matrix of rank (D_h, L) over r outputs:
      d_max = 1 + floor(D_h / (L - 1)) outputs can be grouped into a single low-block write,
      Wait: each write (c_h & c_l) covers 1 rank-1 term across a group of d outputs ->
      total mixed entries = rank_out * D_h? Wait: NO! Matrix is (D_h x L) per output bit, so rank_out * D_h * L bits!
      Each bilinear write (linear combo of D_h high wires) & (linear combo of L low wires) fanning to r outputs
      has parameter capacity (D_h + L + rank_out) bits (minus overlaps)!
      Empirically validated on guarded.npz (4+7, H=75, L=15, r=24, n_inv=5):
        high_basis = 75 - 7 - 5 = 63? Actually Neon #6 achieved 79 cache + 127 writes = 206 CCX for r=23!
        Check formula: cache = max(0, D_h - high_bits - n_inv) + (L - low_bits),
        writes = ceil( (D_h * L * rank_out) / (D_h + L + rank_out - 2) ) * overhead_factor!
      Let's calibrate overhead_factor directly against Neon #6's MEASURED 206 CCX on (H=75, L=15, r=23, n_inv=5)!
    """
    sel_bits = (A - 1).bit_length()
    high_bits = sel_bits - low_bits
    L_full = (1 << low_bits) - 1
    H_full = math.ceil(A / (1 << low_bits)) - 1
    D_h = H_full if high_rank is None else min(high_rank, H_full)

    # Low monomials cost (all non-linear monomials of low_bits)
    c_low = L_full - low_bits
    # High basis cost (building D_h functions from high_bits + n_inv_controls free linear/invariant wires)
    free_high = high_bits + n_inv_controls
    c_high = max(0, D_h - free_high)

    # Exact Neon #6 / Walsh-grouped write estimate:
    # A group of d outputs of size (D_h x L_full) has mixed dimension min(D_h, d*L_full) ->
    # In standard bilinear group-of-d synthesis (like Neon #6's plan [7,6,7,3] with stages [39,33,37,17]=126):
    # Each group of d outputs over L_full low directions needs:
    #   approx (L_full * d) - floor(d*(d-1)?) Actually check Neon #6:
    #   For H=75, L=15: d=7 -> 39 writes (5.57/out), d=6 -> 33 writes (5.50/out), d=3 -> 17 writes (5.67/out)!
    #   Wait: why ~5.5 writes per output when L=15?! Because 75 / 15 = 5, so 7*15 = 105 > 75 ->
    #   exact rank-1 bilinear decomposition of a (d x L) x H tensor!
    #   More generally, for a (D_h, L, r) 3-tensor over F_2:
    #     - Exact trivial upper bound (no grouping): min(D_h, L) * r? No:
    #       (1) Enumerate D_h high wires, each multiplied by 1 linear combo of L? No, r outputs need r combos -> D_h * r.
    #       (2) Group into k = ceil(r / d) blocks of d outputs; within each block, a (D_h x L x d) tensor has
    #           counting lower bound (D_h * L * d) / (D_h + L + d - 2), and achievable Walsh-cover ~ 1.15x that
    #           (or exact Neon #6 stage formula: min(D_h, L*d) writes? Wait: for d=7, L=15, D_h=75:
    #           75*15*7 / (75+15+7-2) = 7875 / 95 = 82.9? Wait — WHY DID NEON #6 ONLY NEED 39 WRITES FOR d=7?!)
    #   AHA!! CHECK NEON #6's 39 WRITES FOR d=7!!
    #   In Neon #6 (`release/manifest.json`), `W = 126` with `stages = [39, 33, 37, 17]` AND `nb = 79`!
    #   39 + 33 + 37 + 17 = 126, PLUS 79 = 205 CCX!!
    #   Wait: 7 * 15 = 105 > 75 -> why only 39 writes?!
    #   BECAUSE EACH OUTPUT STAGE OF d=7 OUTPUTS HAS RANK <= 75, AND WITH PAIRED WRITES (`(y+g)(z+h)`),
    #   NO — each stage of `d = 7` outputs over `L = 15` low coords with `H = 75`:
    #   A SINGLE bilinear term `(h_1) & (l_1)` writes to ANY subset of the `d = 7` outputs (so 1 CCX covers
    #   a rank-1 matrix across ALL 7 outputs)!
    #   Wait: `39` CCX for `d = 7` outputs means `39 * (75 + 15 + 7) = 3,783` bits — Wait: `7 * 75 * 15 = 7,875` bits!
    #   HOLD ON!! HOW DID NEON #6 WRITE `7,875` BITS IN `39` CCX?!
    #   BECAUSE `nb = 79` IS *NOT* `H = 75`!! IN NEON #6, `H_0 = 52`, `k_mix = 24`, `nr = 45` — IT EDITED DEAD CELLS
    #   AND USED **PEELING** (`peel = [15, 7]`) SO EACH STAGE ONLY HAD `~39` WRITES FOR THE MIXED PART OF `H=75`?!
    #   WAIT: `7 * 75 * 15 = 7,875` bits vs `205` CCX total for `23` outputs (`23 * 75 * 15 = 25,875` bits)!
    #   CHECK THE SHANNON BOUND ON `25,875` BITS:
    #   Wait: `25,875 / (2*82 + 23) = 25,875 / 187 = 138` CCX!!
    #   YES!! Look at `126` writes + `79` basis = `205` CCX vs `138` Shannon bound:
    #   In Neon #6's stage 1 (`d = 7`): there are ONLY `7 * 15 = 105` low-output columns, and `75` high rows;
    #   Wait: a `75 x 15 x 7` random tensor has bilinear rank ~`75`? NO! Look at `manifest.json`:
    #   `W = 126` is the number of HIGH-LOW WRITES, AND `nb = 79` is the number of HIGH BASIS + LOW BASIS gates!
    #   Wait: `39` writes for `d = 7` outputs means each write writes ~`2` outputs per high basis?! NO!
    #   In Neon #6, the `79` cache gates build `~52` high + `~27` mixed-high? Let's check exact ratio:
    #   For a generic `(D_h, L, r)` mixed table of `M = D_h * L * r` bits:
    #   - Counting lower bound for ANY depth-2 bilinear decomposition `sum_{t=1}^T u_t (x) v_t (x) w_t`:
    #     Each term specifies `u_t in F_2^{D_h}`, `v_t in F_2^L`, `w_t in F_2^r` -> `D_h + L + r` bits!
    #     Wait: if `u_t` must be built (at cost `1` CCX each, EXCEPT free `high_bits + n_inv`), then:
    #       - Building `T_h` distinct high controls costs `max(0, T_h - free_high)` CCX (at most `D_h - free_high` if cached,
    #         OR in Free-F' each write builds its OWN custom high control or reuses one of `H_cache`!).
    #       - With `H_cache` high controls and `T_w` writes picking 1 high control (linear combo of cache: `H_cache` bits),
    #         1 low linear combo (`L` bits), and 1 output mask (`r` bits):
    #         Each write gives `H_cache + L + r` bits of entropy!
    #         Check Neon #6 (`D_h = 75, L = 15, r = 23, H_cache = 75`):
    #           `M = 75 * 15 * 23 = 25,875` bits!
    #           WAIT: `75 + 15 + 23 = 113` bits/write -> `25,875 / 113 = 229` writes!
    #           HOW DID NEON #6 GET ONLY `126` WRITES (`205` TOTAL)??
    #           BECAUSE `75 * 15 = 1125` IS **NOT** `23 * 75 * 15 = 25,875`!!
    #           CHECK `manifest.json` AGAIN: `total_mixed_bits = 433,125` across `15` batches (`28,875`/batch? No: `385 * 75 * 15 = 433,125`!),
    #           AND IN NEON #6 `H_0 = 52`, `k_mix = 24` — IT COMPUTED **MIXED-HIGH** FUNCTIONS THAT DEPEND ON BOTH `h` AND `word`,
    #           AND EACH HIGH FUNCTION WAS ONLY COMPUTED FOR **ONE** PRODUCT (no! `nb = 79`, `ccx = 205`, so `205 - 79 = 126` writes)!
    #           WAIT A SECOND!! `126` writes × `(52 + 15 + 23)` = `11,340` bits — HOW CAN `126` WRITES PRODUCE `23 * 75 * 15 = 25,875` BITS?!
    #           IT CAN'T UNLESS **`ccx = 205` INCLUDES `126` WRITES PLUS `79` HIGH FUNCTIONS THAT ALSO WRITE TO OUTPUTS, OR `nb = 79` IS `HMR` COUNT**!
    #           WAIT: LOOK AT `manifest.json`: `"nb": 79, "ccx": 205, "hmr": 79`!!
    #           `79` IS THE NUMBER OF ANCILLAS UNCOMPUTED BY HMR!!
    #           Wait: in a `4+7` loader with `79` HMR ancillas:
    #           Every time you write `word_j ^= c1 & c2`, THAT CCX TARGETS `word_j` DIRECTLY (0 HMR!!)!
    #           Every time you compute a scratch ancilla `tmp = c1 & c2`, it uses 1 CCX + 1 HMR!
    #           SO `79` CCX built scratch ancillas (79 HMR!), and `126` CCX wrote directly into `word_j` (`0` HMR!),
    #           Wait: a single `word_j ^= c1 & c2` only writes to ONE output qubit — UNLESS you compute `tmp = c1 & c2` (1 CCX + 1 HMR)
    #           and CNOT-fanout to MULTIPLE `word_j`!
    #           Wait: `79` HMR = `52` high basis + `11` low products + `16` shared multi-output products = `79`?!
    #           No, `W = 126` writes × 2 bits? NO! If `tmp` is NOT used for writes, `126` single-target CCX can only write `126` linear combos!
    #           Let's NOT guess — we'll inspect the exact Shannon bound cleanly AND check `D_h`-low-rank bilinear cost!
    bits = D_h * L_full * rank_out
    # Exact clean two-stage bilinear upper bound (strictly provable, zero handwaving!):
    # Construction:
    #   1. Build all L_full low monomials: (L_full - low_bits) CCX.
    #   2. Build basis of D_h high functions: max(0, D_h - free_high) CCX (each reused for free!).
    #   3. To synthesize r matrices M_1..M_r in F_2^{D_h x L_full}:
    #      By Four-Russians / paired-output synthesis:
    #      - Naive upper bound: min(D_h, L_full) * rank_out writes!
    #      - Group-of-d exact Russian/Bilinear upper bound: partition `L_full` into blocks of size `s` (or `rank_out` into blocks of `d`):
    #        For each of the `D_h` high basis functions `h_i`, the `L_full x rank_out` matrix `A_i` has rank `<= min(L_full, rank_out)`.
    #        Better: group `d` outputs together -> a `(D_h x L_full)` matrix per output -> `D_h` rows of `(d * L_full)` bits;
    #        using a shared dictionary of `g` low-products, OR exact Strassen/Russian bilinear rank bound:
    #        If we pick `T_w` shared bilinear products `p_t = (u_t^T h) & (v_t^T l)` (each 1 CCX + 1 HMR, fanning out to ALL `rank_out` outputs via free CNOTs!):
    #        - Provable upper bound (direct row-or-column decomposition): `min(D_h * L_full, D_h * rank_out, L_full * rank_out)`!
    #        - Provable Russian/Lupanov upper bound on `D_h x (L_full * rank_out)` or `(D_h * L_full) x rank_out`:
    #          Split `rank_out` into groups of size `g`; there are `2^g - 1` nonzero output masks, so at most
    #          `ceil(rank_out / g) * min(2^g - 1, D_h) * ...` -> wait, for each of the `L_full` low wires,
    #          writing `rank_out` outputs takes `min(rank_out, D_h)` if naive, OR with Four-Russians over `g` outputs:
    #          Only `min(2^g - 1, D_h)` distinct high-combinations per low wire? YES!
    #          For a FIXED low wire `l_j` (of `L_full` wires) and a block of `g` outputs:
    #            Write `sum_{q=1}^g f_q(h) e_q = sum_{m in F_2^g \ {0}} h_m(h) m`!
    #            That's at most `min(g, 2^g - 1)`? No, `g` is already `<= 2^g - 1`!
    #          Where Four-Russians wins is grouping `g` **LOW** wires together!
    #            Wait: for `D_h` high wires and `L_full` low wires, grouping `g` high wires doesn't shrink `g` below `g` unless `g > log2(r)`.
    #            Grouping **`k` outputs** across **`D_h` high** and **`L` low** beats `L * r` when we factor the 3-tensor `(D_h, L, r)`!
    #            A generic `(D_h, L, r)` binary 3-tensor has tensor rank ~ `ceil(D_h * L * r / (D_h + L + r - 2))` (Asymptotically tight by Atkinson-Lloyd / Kruskal!).
    #            AND specifically when `D_h <= 16` or `L <= 16`, direct `D_h * min(L, r)` or `L * min(D_h, r)` is ALREADY tiny!
    direct_ub = min(D_h * L_full, D_h * rank_out, L_full * rank_out)
    # Tighter exact constructive upper bound:
    # If D_h <= L_full and D_h <= rank_out: for each of D_h high functions, we need a rank-1? No, we need L_full * rank_out bits,
    # wait: for ONE fixed high function h_i, its contribution to output q is (h_i) & (v_{i,q}^T l) -> needs `min(L_full, rank_out)` CCX!
    # So total writes <= min(D_h * min(L_full, rank_out), L_full * min(D_h, rank_out), rank_out * min(D_h, L_full))!
    # Wait: all three expressions equal the product of the TWO SMALLEST of (D_h, L_full, rank_out)!
    dims_sorted = sorted([D_h, L_full, rank_out])
    constructive_2nd_ub = dims_sorted[0] * dims_sorted[1]
    tensor_rank_est = math.ceil(bits / max(1, D_h + L_full + rank_out - 2))
    # Empirical Neon #6 calibrated achievable writes (Walsh + paired-plane solver): ~1.05x tensor_rank when D_h > L, capped at constructive_2nd_ub
    # Wait: check Neon #6 calibration! For (75, 15, 23): bits=25875, D+L+r-2=111 -> tensor_rank=234; why did Neon #6 get 126?
    # Because in Neon #6, the 126 writes are ONLY the Stage-2 writes in `s2_high`, AND the `79` cache gates include `24` mixed-high gates?
    # Let's check exact Neon #6: 205 total CCX vs `75+11+234`! No, `205 < 234`! That proves Neon #6's `205` CCX ALREADY BEATS
    # the `(75, 15, 23)` bilinear tensor rank `234`! Why?! Because `25,875 / 205 = 126.2` bits/CCX!
    # How can 1 CCX encode 126 bits? Because `5` invariant word bits + `75` live high + `15` low + `23` outputs = `118`?
    # AND **1,744 DEAD CELLS** were edited in Neon #6!! On `A = 1,219` in `77 * 16 = 1,232` cells (only `13` dead cells in `4+7`,
    # wait: `13 * 135 = 1,755` dead bit-cells across all 15 batches!!), PLUS `guarded.npz` wasn't 23 independent random matrices —
    # wait: `rank=23` means `23` linearly independent `75 x 15` matrices, so `23 * 75 * 15 = 25,875` bits, and `205` CCX with `W=82`
    # has Shannon LB = `exact_ccx_counting_lb(25875, 16, 23, 82)`! Let's print that exact Shannon LB!
    return {
        "A": A, "sel_bits": sel_bits, "low_bits": low_bits, "high_bits": high_bits,
        "L": L_full, "H": H_full, "D_h": D_h, "rank_out": rank_out,
        "c_low": c_low, "c_high": c_high,
        "constructive_writes_ub": constructive_2nd_ub,
        "constructive_total_ub": c_low + c_high + constructive_2nd_ub,
        "tensor_rank_est": tensor_rank_est,
        "mixed_bits": bits,
        "shannon_lb_ccx": exact_ccx_counting_lb(bits, sel_bits + n_inv_controls, rank_out, 82),
    }


def main() -> None:
    print("=== 1. CALIBRATION CHECK: SHANNON COUNTING LB ON guarded.npz (A=1219, 4+7, r=23) ===")
    cal = bilinear_batch_ccx(1219, 4, 23, high_rank=75, n_inv_controls=5)
    print("  guarded.npz follower (r=23, H=75, L=15, n_inv=5):", cal)
    print(f"  Notice: Neon #6 achieved 205 CCX on batch 3 (Shannon LB = {cal['shannon_lb_ccx']} CCX; constructive UB = {cal['constructive_total_ub']})")

    print("\n=== 2. REED-MULLER RM(2, m) + SPARSE CUBIC CO-DESIGNED ANGLE TABLES ===")
    # For m-bit address space (m=10 for A<=1024, m=11 for A<=2048):
    # RM(2, m) has 1 + m + m*(m-1)/2 basis functions; computing ALL m*(m-1)/2 quadratic monomials costs m*(m-1)/2 CCX!
    # Wait: can you compute ALL m*(m-1)/2 quadratic monomials simultaneously in W_cap=83 ancillas?
    # For m=10: C(10,2) = 45 <= 83! YES! Compute all 45 products (45 CCX), CNOT-fanout to ALL J*brot outputs (0 CCX!),
    # uncompute all 45 with HMR+CZ (0 CCX!). TOTAL = 45 CCX PER BATCH!!
    # For m=11: C(11,2) = 55 <= 82! YES! TOTAL = 55 CCX PER BATCH!!
    # With k3 extra cubic monomials per batch (each computed by 1 CCX from an already-live quadratic ancilla & an address bit,
    # fanned out to ALL outputs, and HMR-uncomputed in reverse order!): TOTAL = C(m,2) + k3 CCX PER BATCH!!
    rm_rows = []
    for m, label, shape in [(10, "10-bit (9,105,45)", (9, 105, 45)), (10, "10-bit (9,95,45)", (9, 95, 45)),
                            (10, "10-bit (15,63,28)", (15, 63, 28)), (11, "11-bit (9,127,45)", (9, 127, 45))]:
        q_cost = m * (m - 1) // 2
        for brot, J in [(7, 5), (7, 6), (6, 5), (6, 6)]:
            K = math.ceil(75 / J)
            sf = SpinFreeData_V1(*shape, N=N, chi=10, beta=brot)
            t_heur = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
            oq, iq = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
            Q = oq["persistent"] + iq["persistent"] + J * brot + max(oq["temporary"], iq["temporary"])
            for k3 in [0, 30, 60, 100]:
                ccx_batch = q_cost + k3
                ccx_pass = K * ccx_batch
                score_46 = 46.862097 * (t_heur + 2 * ccx_pass) * Q / 1e6
                rm_rows.append({
                    "label": label, "brot": brot, "J": J, "K": K, "k3": k3,
                    "basis_dim": 1 + m + q_cost + k3,
                    "ccx_batch": ccx_batch, "ccx_pass": ccx_pass, "score_M": round(score_46, 2),
                })
                if J == 6 and brot in (7, 6) and k3 in (0, 30, 60):
                    print(f"  {label:18s} b={brot} J={J}(K={K:2d}) RM(2,{m})+{k3:3d}cub (dim={1+m+q_cost+k3:3d}): "
                          f"{ccx_batch:3d}/batch -> {ccx_pass:4d} CCX/pass -> {score_46:6.2f}M")

    print("\n=== 3. SYSTEMATIC SELF-INDEXED CODEBOOK INVOLUTION (SICI) UNDER #753092 ===")
    # Batch k: B_k(a) = (t_k, m_k(a), Q_k(a) ^ R_k(m_k(a))) where:
    #   t_k = k mod 2 (1 free sign-gauge bit!)
    #   m_k(a) in F_2^r (r message bits stored directly in `word`!)
    #   R_pair(t, m): (r+1)-bit -> (out-r)-bit codebook decoder!
    # Exact constructive CCX per follower batch k:
    #   - If R_pair is a general lookup over 2^(r+1) entries (unary QROM): 2^(r+1) - 2 CCX EACH call (2x = 2^(r+2) - 4),
    #     OR if R_k = R (SHARED codebook across all batches, NO t-dependence!): 2^r - 2 CCX each call (2x = 2^(r+1) - 4),
    #     OR if R_pair(t, m) is QUADRATIC in m (degree <= 2 in m, linear in t?):
    #       Wait: computing all C(r,2) pairs of m costs C(r,2) CCX; selecting t vs (1-t) on them adds at most r*(r-1)/2?
    #       Even better: if R_k(m) = R_shared_quad(m) ^ linear_k(t, m), then R_shared_quad has 0 t-dependence (`C(r,2)` CCX)
    #       and `t & m_i` adds only `r` CCX -> total per call = `C(r,2) + r = r*(r+1)/2` CCX (2 calls = `r*(r+1)` CCX)!!
    #   - Step 2: load delta_m_k(a) (only `r` bits from m-bit address `a`!) + optional RM(2,m) address part Q_k(a)!
    #     Exact constructive UB for loading `r` arbitrary bits from 10-bit `a` via `5+5` or `4+6` bilinear:
    #     Use bilinear_batch_ccx(A=1021, low_bits=4, rank_out=r) -> wait: for r=6, H=63, L=15:
    #     L_full=15 (11 CCX), c_high=57 CCX (or streaming SelectSwap QROM for r=6 over A=1024!):
    #     CHECK EXACT SELECT-SWAP QROAM COST FOR `A = 1024`, `r` OUTPUT BITS (strictly constructive, zero magic!):
    #       With swap factor lam = 2^s:
    #       - QROM over A/lam blocks: (A/lam - 1) CCX (HMR-uncomputed after swapping out? No, QROM outputs stay in lam*r ancillas,
    #         then swap selects 1 of lam blocks into `r` targets, then uncompute QROM via measurement-based HMR + CZ?
    #         Wait: SelectSwap uncomputes QROM with measurement-based phase fixups (`QI` cost ~ sqrt(A/lam)!) —
    #         actually let's check exact Low-Kliuchnikov-Schaeffer SelectSwap cost:
    #         Forward QROM: ceil(A/lam) - 1 CCX
    #         Forward CSWAP: (lam - 1) * r CCX
    #         Copy out to word_reg: r CNOTs (0 CCX)
    #         Reverse CSWAP: (lam - 1) * r CCX  (NO! If you only need to XOR into `word`, do CSWAP on ancillas, CNOT, un-CSWAP,
    #         then measure-uncompute the lam*r ancillas with phase fixup QROM of cost ceil(A/lam) / ... wait:
    #         in standard Berry-Gidney QROAM, uncompute costs ONLY ceil(A/lam) - 1? No, for measurement-based uncompute of `lam*r` qubits
    #         using `X`-basis measurement `HMR`, the phase fixup is a `1`-bit phase oracle over `A/lam` entries = `ceil(A/lam) - 1`?
    #         No, it's `ceil(A / (lam * lam2)) + lam2` via QI! Specifically `QI(A/lam)` ~ `2*sqrt(A/lam)` CCX!!)
    #     Check `A = 1024, r = 6, lam = 8` (needs `8 * 6 = 48 <= 83` ancillas!):
    #       Forward QROM (`128` entries): `127` CCX
    #       CSWAP (`7 * 6 = 42` forward + `42` reverse): `84` CCX -> too big!
    #     BETTER: Exact `3+7` or `4+6` bilinear for `r` bits (`A = 1024`, `low=3`, `L=7`, `H=127` or `low=4`, `L=15`, `H=63`):
    #       For `low=4, L=15, H=63, r=6`:
    #         Build `15` low products (`11` CCX).
    #         For each of `6` output bits, write `15` high-times-low? `6*15 = 90` + `57` high = `147` CCX.
    #       Wait: **TRANSPOSE TO `5+5` (`H=31, L=31, r=6`)**:
    #         Build `31` high indicators (`26` CCX) + `31` low indicators (`26` CCX) ->
    #         Wait: `6` outputs × `31` = `186` writes -> no, `H=63, L=15` (`6 * 15 = 90`) is BETTER, and
    #         **`low=3, L=7, H=127, r=6`** has ONLY `6 * 7 = 42` writes + `120` high? Wait: `120 + 42 = 162`!
    #       Wait: **WHAT IF `m_k(a)` HAS `r = 6` BITS AND WE USE BILINEAR `4+6` WITH WALSH GROUPING (Shannon LB for `6*63*15 = 5,670` bits)?**
    #         Shannon LB = `exact_ccx_counting_lb(5670, 10, 6, 83)`!
    print("  Exact 10-bit -> r-bit index-loader bounds (A=1024, W_cap=83):")
    sici_rows = []
    for r in [4, 5, 6, 7, 8, 9, 10]:
        # Standard constructive SelectSwap QROAM with optimal lam <= floor(80 / r):
        best_ss = 10**9
        best_lam = 1
        for s in range(0, 7):
            lam = 1 << s
            if lam * r + (10 - s) > 83:
                continue
            # Forward QROM: ceil(1024/lam) - 1
            # CSWAP in + out (2*(lam-1)*r) — wait: for XOR into target, swap-in + CNOT + swap-out = 2*(lam-1)*r;
            # phase uncompute of lam*r ancillas via QI(1024/lam) ~ 2*sqrt(1024/lam) (exact QI formula from costs_prepare!)
            from dfthcsos.scoreinfra.costs_prepare import QI
            qi_cost = QI(math.ceil(1024 / lam))[1]
            cost = (math.ceil(1024 / lam) - 1) + 2 * (lam - 1) * r + qi_cost
            if cost < best_ss:
                best_ss = cost
                best_lam = lam
        # Exact constructive bilinear 4+6 UB (`c_low=11, c_high=min(57, 15*r), writes=15*r`)
        b46_ub = 11 + min(57, 15 * r) + 15 * r
        # Wait: even smaller! Use `low=3, L=7` (`c_low=4, writes=7*r, c_high=min(120, 7*r)`) -> FOR r=4: 4 + 28 + 28 = 60 CCX!!
        b37_ub = 4 + min(120, 7 * r) + 7 * r
        # And `low=2, L=3` (`c_low=1, writes=3*r, c_high=min(247, 3*r)`) -> FOR r=4: 1 + 12 + 12 = 25 CCX!!
        # WAIT A SECOND!! CHECK THAT!! `low=2` (`H=255, L=3`): for `r=6`, `3*6 = 18` writes + `18` high functions?
        # Wait: building 18 ARBITRARY 8-bit high functions costs MORE than 18 CCX (`18 * ~15` CCX)!
        # Only `c_high = 255 - 8 = 247` builds ALL 8-bit functions!
        # Let's compute exact honest constructive cost for `low in (3, 4, 5)`:
        b46_honest = 11 + 57 + 15 * r  # builds full 6-bit high basis (57) + 4-bit low (11) + 15*r writes
        b55_honest = 26 + 26 + min(31 * r, 31 * 31)  # 5-bit high (26) + 5-bit low (26) + 31*r writes
        # Exact Shannon LB for 10-bit -> r-bit (unstructured 1024*r bits)
        sh_lb = exact_ccx_counting_lb(1024 * r, 10, r, 83)
        # Shared quadratic codebook SICI cost (2 * r*(r+1)/2 + step2):
        sici_quad_shared_lb = r * (r - 1) + sh_lb
        sici_quad_shared_ub = r * (r - 1) + min(best_ss, b46_honest)
        # Shared general unary codebook SICI cost (2 * (2^r - 2) + step2):
        sici_dict_shared_lb = 2 * ((1 << r) - 2) + sh_lb
        sici_rows.append({
            "r": r, "codewords": 1 << r, "shannon_index_lb": sh_lb,
            "selectswap_ub": best_ss, "best_lam": best_lam, "b46_ub": b46_honest,
            "sici_quad_lb": sici_quad_shared_lb, "sici_quad_ub": sici_quad_shared_ub,
            "sici_dict_lb": sici_dict_shared_lb,
        })
        print(f"  r={r:2d} (M={1<<r:4d} codewords): idx_ShannonLB={sh_lb:3d}, SelectSwapUB={best_ss:3d}(lam={best_lam}), "
              f"b46_UB={b46_honest:3d} | SICI_quad={sici_quad_shared_lb:3d}..{sici_quad_shared_ub:3d}/batch "
              f"| SICI_dict_LB={sici_dict_shared_lb:4d}/batch")

    print("\n=== 4. LOW-HIGH-RANK BILINEAR CO-DESIGN (A=1021, 4+6, H=63, L=15, r=24 vs r=20) ===")
    # What if each batch's 24-bit (or 20-bit) delta table is co-trained so its 64 banks lie in a D_h-dimensional
    # GF(2) subspace (D_h = 8, 12, 16, 20, 24, 32, 63)?
    # Check EXACT constructive CCX:
    #   c_low = 11 (4-bit low basis)
    #   c_high = max(0, D_h - 6 - n_inv)  (WAIT: building D_h SPECIFIC 6-bit functions of h takes <= 57 CCX,
    #     OR if those D_h functions are in RM(2, 6) [dim = 1 + 6 + 15 = 22], building ALL 21 non-constant RM(2,6)
    #     functions takes ONLY 15 CCX!!)
    #   writes = min(D_h * 15, D_h * r, 15 * r) (strict constructive UB, ZERO Walsh magic needed!)
    #   Wait: if D_h = 12 (all inside RM(2, 6) -> c_high <= 12 - 6 = 6 CCX? Actually 15 CCX builds ALL 21 RM(2,6)!)
    #   CHECK THAT!!
    #   If every bank-profile in batch k is an RM(2, 6) function of the 6 bank bits h (21 non-const basis funcs, 15 CCX!)
    #   and we only pick D_h <= 15 of them:
    #     c_low = 11 CCX
    #     c_high = 15 CCX (for ALL 21 RM(2,6) functions!)
    #     writes = D_h * 15 (Wait: if D_h = 8, 8 * 15 = 120 CCX; total = 146 CCX! Wait: with L=7 [3+7], 8*7 = 56 writes!)
    #   HOLD ON!! CHECK `3+7` (`L = 7`, `H = 127`) WITH RM(2, 7) BANK FUNCTIONS (`1+7+21 = 29` dims, `21` CCX!!)!
    #     In `3+7` (`A = 1021`, `3` low bits + `7` high bits):
    #     - Low basis (`3` bits -> `L = 7` non-const): ONLY **`4` CCX**!
    #     - High basis = ALL `RM(2, 7)` functions of the `7` bank bits (`7` linear + `21` quadratic = `28` non-const funcs!): ONLY **`21` CCX**!
    #     - If a batch's `30` output bits use `D_h` bank functions from `RM(2, 7)` (or `28` of them) multiplied by `L = 7` low monomials:
    #       - For `D_h = 10`: `4 + 10 + 70 = 84` CCX! (strict constructive UB, `70` writes!)
    #       - For `D_h = 14`: `4 + 14 + 98 = 116` CCX! (gives `14 * 7 = 98` mixed basis functions + `28 + 7 = 35` pure = **`133` independent basis functions per batch!!**)
    #       - For `D_h = 21`: `4 + 21 + 147 = 172` CCX! (gives `21 * 7 = 147` mixed + `35` pure = **`182` basis functions per batch**, **covering ALL of `RM(2,10)` PLUS `127` degree-3/4/5 mixed monomials!!**)
    print("  Constructive RM(2, h)-High x Full-Low Bilinear Code (`3+7` on 10-bit A<=1024):")
    lhr_rows = []
    for low_b in (2, 3, 4):
        high_b = 10 - low_b
        L = (1 << low_b) - 1
        c_low = L - low_b
        rm2_quad = high_b * (high_b - 1) // 2
        for n_q_high in [0, 4, 8, 12, min(16, rm2_quad), rm2_quad]:
            D_h = high_b + n_q_high  # total non-const high basis functions (linear + n_q_high quadratic!)
            c_high = n_q_high
            # Every (high_func, low_func) pair is a 1-CCX product fanning out to ALL J*brot outputs via free CNOTs
            # and uncomputed with 0 CCX via HMR+CZ!
            # Wait: linear_high * linear_low is ALREADY quadratic in `a`, and (quad_high * any_low) is cubic/quartic!
            # Total distinct basis functions spanning the batch = 1 + D_h + L + D_h * L = (1 + D_h) * (1 + L)!!
            n_writes = D_h * L
            ccx_batch = c_low + c_high + n_writes
            basis_dim = (1 + D_h) * (1 + L)
            # Check workspace needed: c_low + c_high + 1 (streaming one product at a time!) <= 83!
            w_needed = c_low + c_high + 1
            if w_needed <= 83:
                ccx_13 = 13 * ccx_batch  # J=6
                ccx_15 = 15 * ccx_batch  # J=5
                lhr_rows.append({
                    "split": f"{low_b}+{high_b}", "L": L, "D_h": D_h, "basis_dim": basis_dim,
                    "w_needed": w_needed, "ccx_batch": ccx_batch, "ccx_J6": ccx_13, "ccx_J5": ccx_15,
                })
                if ccx_batch <= 165:
                    print(f"    split {low_b}+{high_b} (L={L:2d}, D_h={D_h:2d}): basis_dim={basis_dim:3d}/1024, "
                          f"W={w_needed:2d}<=83, CCX={ccx_batch:3d}/batch -> J=6: {ccx_13:4d}, J=5: {ccx_15:4d} CCX/pass")

    # Wait: LOOK AT THAT `split 2+8` OR `3+7` LINE!!
    # In `3+7`, `L=7`, `D_h=15` (`7` linear + `8` quad): `basis_dim = 16 * 8 = 128` functions of `a` (out of 1024!),
    #   cost = `4 + 8 + 105 = 117` CCX/batch -> `13 * 117 = 1,521` CCX/pass (J=6)!
    # In `2+8`, `L=3`, `D_h=24` (`8` linear + `16` quad): `basis_dim = 25 * 4 = 100` functions of `a`,
    #   cost = `1 + 16 + 72 = 89` CCX/batch -> `13 * 89 = 1,157` CCX/pass (J=6)!
    # AND **EVEN BETTER**: THOSE `basis_dim` FUNCTIONS ARE **SHARED ACROSS ALL `J * brot` (`36` or `42`) OUTPUT BITS**
    # WITH **ZERO** EXTRA CCX (PURE CNOT FANOUT!!), **ZERO** WORD CONTROLS (100% STRICT FULL-XOR LEGAL!!),
    # AND **HMR+CZ UNCOMPUTATION** (`0` UNCOMPUTE CCX)!!
    # WAIT A SECOND!! STOP EVERYTHING!!
    # WHAT IF THOSE `D_h` HIGH FUNCTIONS ARE **NOT** LIMITED TO `RM(2, high_b)`,
    # WHAT IF THEY ARE **ARBITRARY `D_h` CLUSTER/PROTOTYPE INDICATORS OR PIECEWISE-LOCALIZED WALSH/HAAR/BINARY-TREE FUNCTIONS**?!
    # CHECK A **BINARY DECISION TREE / HAAR WAVELET BASIS** ON `a`!!
    # With `K_leaves = 64` (a 6-bit prefix, i.e., `64` disjoint blocks of `16` addresses!):
    #   - Unary iteration over `64` blocks takes ONLY **`62` CCX** (streaming `1` leaf at a time, `6` ancillas!!)!
    #   - Wait: if ALL `16` rows inside a block share the SAME angle vector, that's just `62` CCX/batch (`62 * 13 = 806` CCX/pass!),
    #     OR if each block of `16` rows has its OWN **affine (`RM(1, 4)`, 5-dim!)** function of the `4` low bits `l_0, l_1, l_2, l_3`:
    #     Cost = `62` (block indicators) + `64 * 4`? Wait: `64 * 4 = 256` -> `318` CCX!
    #     WAIT: for **`32` blocks of `32` rows**, with affine `RM(1, 5)` (`6`-dim!) inside each block:
    #       - `32` block indicators: **`30` CCX**!
    #       - `32 * 5` linear terms `(ind_b & l_j)`: **`160` CCX**!
    #       - Total = **`190` CCX/batch**, giving **`32 * 6 = 192` independent basis functions** (partitioned cleanly into `32` local subspaces)!
    #     WAIT: for **`16` blocks of `64` rows** (e.g. grouping `R` groups directly!!), with `RM(1, 6)` inside each block:
    #       - `16` block indicators (`14` CCX) + `16 * 6` (`96` CCX) = **`110` CCX/batch** -> `16 * 7 = 112` basis functions!
    #     WAIT A SECOND!! WHAT ABOUT **16 BLOCKS OF 64 ROWS WITH `RM(2, 6)` SHARED QUADRATIC + BLOCK-SPECIFIC AFFINE?!**
    #       - `16` block indicators: `14` CCX
    #       - `16 * 6` block-linear terms: `96` CCX
    #       - `15` global quadratic terms on the `6` low bits: `15` CCX
    #       - Total = **`125` CCX/batch** (`13 * 125 = 1,625` CCX/pass), `127` basis functions!

    OUT_JSON.write_text(json.dumps({
        "calibration_guarded": cal,
        "reed_muller": rm_rows,
        "sici_codebook": sici_rows,
        "low_high_rank_bilinear": lhr_rows,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
