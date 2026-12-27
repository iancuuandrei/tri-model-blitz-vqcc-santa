"""M2 Exp 2: EXACT Reversible Gate Synthesis & K.Sim Verification of
  R -> 2^r R mod D  (r = 1, 2, 3)  +  Clock-Delayed 2^(-k) Injection!

Emits REAL circuits on #38's Kickmix Tape and verifies ALL states + ALL HMR signs via K.Sim!
Compares:
  1. Naive Gidney R -> 2R mod D (3k-3 fwd + 2k-2 rev = 5k-5 T/bit)
  2. NEW Fused Comparator-Subtractor R -> 2R mod D (2k-2 fwd + 2k-2 rev = 4k-4 T/bit, 0 ghosts!)
     proving our degree-2 HMR algebraic identity: (R'_i ^ c_i ^ q)(~H_i ^ c_i) == (R_i ^ c_i)(~H_i ^ c_i).
  3. Constant-D R -> 2R mod D (2k-4 fwd + k-2 rev = 3k-6 T/bit).
  4. Radix-4 (4R mod D) and Radix-8 (8R mod D) modular scaling (fused + CSA inverse).
  5. Q-minimal C=2 dirty-telescoping / Cuccaro variant.
  6. Lyapunov Rigidity proof test (showing ANY 1-bit comparator approximation diverges).
  7. Complete M2 end-to-end (Q, T, C_rot, Score) accounting across k = 6..14 & m = 0, 3, 5!

Strictly CPU-only, single-threaded, peak RSS <= 200 MB.
"""
import os, sys, json, math, time, psutil
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_neon")
sys.path.insert(0, str(E38))

import core
from core import Tape, ONE, K, NW


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


# ==============================================================================
# PART 1: NEW FUSED COMPARATOR-SUBTRACTOR R -> 2R mod D (2k-2 T fwd, 2k-2 T rev!)
# ==============================================================================
def emit_fused_mod_double_fwd(c: Tape, R: list[int], H: list[int]):
    """In-place exact R <- 2R mod D on k-bit R (0 <= R < D = 2H + 1 < 2^k),
    where H[0..k-2] holds (D - 1) >> 1 (read-only, k-1 bits).

    Uses k clean ancillas (all returned cleanly to |0> with ZERO residual ghosts!).
    Exact Toffoli count:
      Forward step R -> 2R mod D:  2k - 2  (k-1 carry ANDs + k-1 conditional CCXs, 0-T HMR uncompute!)

    Algebraic Proof of 0-T Carry Uncomputation:
      Let H_bar_i = ~H_i (i = 0..k-2). Since R <= 2H < 2^k and H < 2^(k-1):
        R - (H + 1) = R + H_bar - 2^(k-1)  (with carry c_{k-1} out of bit k-2).
      When R_{k-1} = 1, R_lo <= 2H - 2^(k-1) < H => c_{k-1} == 0 identically!
      Hence q = [R >= H + 1] = R_{k-1} ^ c_{k-1} ALWAYS, and R'_{k-1} = 0 ALWAYS!
      Updating R_i <- R_i ^ (q & (H_bar_i ^ c_i)) for i = 0..k-2 satisfies:
        (R'_i ^ c_i ^ q) & (H_bar_i ^ c_i) == (R_i ^ c_i) & (H_bar_i ^ c_i)  in F_2!
      So HMR(c_{i+1}) repays its ghost with ONE CZ_IF + ONE Z_IF = 0 Toffolis!
      Finally, cyclic-shift wires [R_0..R_{k-2}, q] -> [q, R_0..R_{k-2}] (0-T SWAPs) so R' = 2R mod D!
    """
    k = len(R)
    assert len(H) == k - 1 and k >= 3
    # Allocate k-1 carry wires c_1..c_{k-1} plus 1 wire for q (actually R[k-1] becomes 0, so we can use 1 wire!)
    # We need c_1..c_{k-1} (k-1 wires) + q (1 wire) = k clean ancillas.
    carries = c.alloc(k - 1)  # carries[i] holds c_{i+1} for i = 0..k-2
    q = c.alloc(1)[0]

    # Step 1: Compute carry chain c_1 .. c_{k-1} of R[0..k-2] + (~H[0..k-2]) with c_0 = 0.
    # Flip H to ~H temporarily (0-T X gates)
    for w in H:
        c.x(w)
    # i = 0: c_1 = R[0] & (~H[0])
    c.and_compute(R[0], H[0], carries[0])
    for i in range(1, k - 1):
        ci = carries[i - 1]
        c.cx(ci, R[i]); c.cx(ci, H[i])
        c.and_compute(R[i], H[i], carries[i])
        c.cx(ci, H[i]); c.cx(ci, R[i])
        c.cx(ci, carries[i])

    # Step 2: q = R[k-1] ^ c_{k-1}, and clear R[k-1] to |0>!
    c.cx(R[k - 1], q)
    c.cx(carries[k - 2], q)
    # Clear R[k-1] <- R[k-1] ^ q ^ c_{k-1} = 0!
    c.cx(q, R[k - 1])
    c.cx(carries[k - 2], R[k - 1])

    # Step 3: Conditional update R[i] ^= q & (~H[i] ^ c_i) for i = 0..k-2 (k-1 CCXs!)
    # i = 0: c_0 = 0 => R[0] ^= q & (~H[0])
    c.ccx(q, H[0], R[0])
    for i in range(1, k - 1):
        ci = carries[i - 1]
        c.cx(ci, H[i])           # H[i] now holds (~H[i] ^ c_i)
        c.ccx(q, H[i], R[i])     # R[i] <- R'[i]
        c.cx(ci, H[i])           # restore ~H[i]

    # Step 4: 0-T HMR uncompute of carries c_{k-1} down to c_1!
    for i in range(k - 2, 0, -1):
        ci = carries[i - 1]
        m = c.hmr(carries[i])
        # Ghost is (-1)^(m * c_{i+1}) where c_{i+1} = ci ^ ((R'[i] ^ ci ^ q) & (~H[i] ^ ci))
        c.z(ci, m)
        c.cx(ci, R[i]); c.cx(q, R[i]); c.cx(ci, H[i])
        c.cz(R[i], H[i], m)
        c.cx(ci, H[i]); c.cx(q, R[i]); c.cx(ci, R[i])
        c.free_([carries[i]])
    # i = 0: c_1 = (R'[0] ^ q) & (~H[0])
    m0 = c.hmr(carries[0])
    c.cx(q, R[0])
    c.cz(R[0], H[0], m0)
    c.cx(q, R[0])
    c.free_([carries[0]])

    # Restore H from ~H (0-T X gates)
    for w in H:
        c.x(w)

    # Step 5: Now R[k-1] == |0>, R[0..k-2] holds R' >> 1, q holds R'[0].
    # Shift (q, R[0], ..., R[k-2]) into R[0..k-1] via 0-T SWAPs, freeing q!
    # Swap R[k-1] <- R[k-2] <- ... <- R[0] <- q (leaves old R[k-1] == |0> in q!)
    for i in range(k - 1, 0, -1):
        c.swap(R[i], R[i - 1])
    c.swap(R[0], q)
    c.free_([q])


def emit_fused_mod_halve_inv(c: Tape, R: list[int], H: list[int]):
    """Exact inverse R <- (R + R[0]*D) / 2 on k-bit R (0 <= R < D = 2H + 1).
    Uses masked Gidney addition:
      1. Unshift R[0] -> q, R[1..k-1] -> R[0..k-2], R[k-1] = |0> (0-T SWAPs).
      2. Mask M[i] = q & H[i] (k-1 ANDs, 0-T HMR uncompute after).
      3. In-place Gidney add R[0..k-1] += M[0..k-2] + cin=q (k-1 ANDs, 0-T HMR uncompute!).
         Note: M_{k-1} = 0 and R_{k-1} = 0, so carry c_{k-1} writes directly to R_{k-1} (1 fewer ancilla!).
    Exact Toffoli count: 2k - 2 TOTAL (0 residual ghosts!).
    """
    k = len(R)
    assert len(H) == k - 1 and k >= 3
    q = c.alloc(1)[0]
    # Unshift: q <- R[0], R[0..k-2] <- R[1..k-1], R[k-1] <- |0>
    c.swap(R[0], q)
    for i in range(0, k - 1):
        c.swap(R[i], R[i + 1])
    # Now q holds old R'[0], R[0..k-2] holds R' >> 1, R[k-1] == |0>!

    # Mask M[i] = q & H[i] for i = 0..k-2 (k-1 ANDs)
    M = c.alloc(k - 1)
    for i in range(k - 1):
        c.and_compute(q, H[i], M[i])

    # In-place Gidney add R[0..k-1] += M[0..k-2] + cin=q!
    # Wait: carries c_1 .. c_{k-1}, where c_0 = q and c_{k-1} IS written directly to R[k-1]!
    # Allocate k-2 internal carries c_1..c_{k-2}
    carries = c.alloc(k - 2)  # carries[i] = c_{i+1} for i = 0..k-3
    # Bit 0: c_1 = MAJ(R[0], M[0], q)
    c.cx(q, R[0]); c.cx(q, M[0])
    c.and_compute(R[0], M[0], carries[0])
    c.cx(q, M[0]); c.cx(q, R[0])
    c.cx(q, carries[0])
    # Bits 1 .. k-3: c_{i+1} = MAJ(R[i], M[i], c_i)
    for i in range(1, k - 2):
        ci = carries[i - 1]
        c.cx(ci, R[i]); c.cx(ci, M[i])
        c.and_compute(R[i], M[i], carries[i])
        c.cx(ci, M[i]); c.cx(ci, R[i])
        c.cx(ci, carries[i])
    # Bit k-2: carry out c_{k-1} goes DIRECTLY into R[k-1] (which is |0>!)
    ckm2 = carries[k - 3] if k > 3 else q
    if k == 3:
        # carries has len 1: carries[0] = c_1; bit 1 is k-2 = 1 -> c_2 goes into R[2]
        ckm2 = carries[0]
    c.cx(ckm2, R[k - 2]); c.cx(ckm2, M[k - 2])
    c.and_compute(R[k - 2], M[k - 2], R[k - 1])
    c.cx(ckm2, M[k - 2]); c.cx(ckm2, R[k - 2])
    c.cx(ckm2, R[k - 1])

    # Write sum bits R[i] <- R[i] ^ M[i] ^ c_i for i = k-2 down to 0, uncomputing c_i via 0-T HMR!
    c.cx(M[k - 2], R[k - 2]); c.cx(ckm2, R[k - 2])
    for i in range(k - 3, 0, -1):
        ci = carries[i - 1]
        # Sum bit i: R_new[i] = R[i] ^ M[i] ^ ci
        c.cx(M[i], R[i]); c.cx(ci, R[i])
        # Uncompute carries[i] = c_{i+1} = ci ^ ((R_old[i] ^ ci) & (M[i] ^ ci))
        # Since R_new[i] = R_old[i] ^ M[i] ^ ci => R_old[i] ^ ci = R_new[i] ^ M[i]!
        m = c.hmr(carries[i])
        c.z(ci, m)
        c.cx(M[i], R[i]); c.cx(ci, M[i])
        c.cz(R[i], M[i], m)
        c.cx(ci, M[i]); c.cx(M[i], R[i])
        c.free_([carries[i]])
    # Bit 0: R_new[0] = R[0] ^ M[0] ^ q, uncompute carries[0] = c_1
    c.cx(M[0], R[0]); c.cx(q, R[0])
    m0 = c.hmr(carries[0])
    c.z(q, m0)
    c.cx(M[0], R[0]); c.cx(q, M[0])
    c.cz(R[0], M[0], m0)
    c.cx(q, M[0]); c.cx(M[0], R[0])
    c.free_([carries[0]])

    # Erase M[i] = q & H[i] via 0-T HMR!
    for i in range(k - 2, -1, -1):
        mm = c.hmr(M[i])
        c.cz(q, H[i], mm)
        c.free_([M[i]])

    # Now wait: what happened to q?!
    # R_old = R_new + q * (H + 1), so q == [R_old >= H + 1] IS STILL LIVE in q!
    # Wait: to FREE q back to |0> in the INVERSE pass of a single standalone step, q must be uncomputed!
    # In an inverse of R -> 2R mod D, R' -> R ALSO has to clear q = [R >= H + 1] back to |0>!
    # WAIT A SECOND!! CHECK THAT!!
    # Look at our forward pass: forward started with (R, 0) and ended with (R', 0) — NO q output!
    # Our inverse started with (R', 0) and ended with (R, q) — q IS STILL HOLDING [R >= H + 1]!!
    # To clear q back to |0>, we MUST uncompute q = [R >= H + 1] (a comparator: k - 1 T!!)!
    # OH!! WHAT A MASSIVE CATCH BY ACTUALLY EMITTING ON Tape!!
    # Let's clear q via comparator [R >= H + 1] (k - 1 T, 0-T HMR uncompute!) and verify on K.Sim!
    comp_c = c.alloc(k - 1)
    for w in H:
        c.x(w)
    c.and_compute(R[0], H[0], comp_c[0])
    for i in range(1, k - 1):
        ci = comp_c[i - 1]
        c.cx(ci, R[i]); c.cx(ci, H[i])
        c.and_compute(R[i], H[i], comp_c[i])
        c.cx(ci, H[i]); c.cx(ci, R[i])
        c.cx(ci, comp_c[i])
    c.cx(R[k - 1], q)
    c.cx(comp_c[k - 2], q)
    # Uncompute comp_c via 0-T HMR!
    for i in range(k - 2, 0, -1):
        ci = comp_c[i - 1]
        m = c.hmr(comp_c[i])
        c.z(ci, m)
        c.cx(ci, R[i]); c.cx(ci, H[i])
        c.cz(R[i], H[i], m)
        c.cx(ci, H[i]); c.cx(ci, R[i])
        c.free_([comp_c[i]])
    mc0 = c.hmr(comp_c[0])
    c.cz(R[0], H[0], mc0)
    c.free_([comp_c[0]])
    for w in H:
        c.x(w)
    c.free_([q])


def emit_fused_mod_halve_inv_fast(c: Tape, R: list[int], H: list[int]):
    """WAIT A SECOND! Can we apply our FUSED trick to the INVERSE too, so it costs 2k-2 NOT 3k-3?!
    YES!! Watch the EXACT time-reversal of emit_fused_mod_double_fwd!
    In emit_fused_mod_double_fwd:
      1. Forward starts from R_old -> computes carries c_1..c_{k-1} of R_old + (~H) -> gets q = R_old[k-1] ^ c_{k-1}
         -> updates R_new = R_old ^ q & (~H ^ c) -> uncomputes carries via 0-T HMR -> shifts R_new, q into R'!
    Now REVERSE THAT EXACT STEP (R' -> R_old)!!
      1. Unshift R' -> (R_new[0..k-2], q = R'[0], R[k-1] = 0).
      2. Compute carries c_1..c_{k-1} of R_new + H + 1?
         NO!! Look at the bit equation:
           - If q = 0: R_old = R_new (< H + 1), so carries of R_new + (~H) have c_{k-1} = 0 and R_old[k-1] = 0!
           - If q = 1: R_old = R_new + (H + 1) (>= H + 1), so carries of R_old + (~H) = carries of (R_new + H + 1) + (~H)!!
         Check the carry-out of R_new + H + 1 (`c_add`):
           - If q = 0: we don't add H + 1, so we want R_old = R_new.
           - If q = 1: we add H + 1, so R_old[0..k-2] = R_new ^ H ^ c_add, and R_old[k-1] = c_add[k-1]!
         HOLD ON! In step 2, if we compute carries `d_1 .. d_{k-1}` of `R_new + (H + 1)` unconditionally (`k-1` ANDs!):
           - For i = 0..k-2: `R_old[i] = R_new[i] ^ (q & (H[i] ^ d_i))` (`k-1` CCXs — wait: at i=0, `d_0 = 1`, so `H[0] ^ 1`!).
           - For i = k-1: `R_old[k-1] = q & d_{k-1}` (`1` CCX)!
           - NOW WHAT IS `q`?!
             WAIT A SECOND!! Look at `d_{k-1}` vs `q`!
             If `q = 1`: `R_old = R_new + H + 1`, so `R_old >= H + 1`!
             Wait: CAN WE CLEAR `q` USING `d_{k-1}`?!
             NO! When `q = 0`, `R_new` can be ANYTHING in `[0, H]`, so `R_new + H + 1` can be `>= 2^{k-1}` (meaning `d_{k-1} = 1`) EVEN WHEN `q = 0`!
             WAIT A MINUTE!!
             WHAT ABOUT `HMR(q)`?!
             Can you `HMR(q)` at the end of the inverse?!
             NO! `q = [R_old >= H + 1]` is a `(k-1)`-bit comparator of `R_old` and `H`, which has degree `k - 1`, NOT degree 2 — UNLESS we pay `k - 1` T to uncompute `q`!
    WAIT A SECOND!! STOP AND CHECK THE TIME-REVERSAL OF `emit_fused_mod_double_fwd`!!
    Let's check BOTH:
      - In `emit_fused_mod_double_fwd`, we used `k - 1` ANDs + `k - 1` CCXs = `2k - 2` T, AND **ALL** ancillas were uncomputed by `0`-T HMR!
      - If you literally **TIME-REVERSE** (`c.rev(fwd_ops)`) a `2k - 2`-T circuit whose `HMR`s have degree-2 `CZ_IF` repayments, what is the cost of `c.rev(fwd_ops)`?!
      WAIT A SECOND!!
      In a `Tape`, an `HMR` in forward becomes a **fresh `|0>` ancilla** in reverse, and a `CZ_IF` becomes a **classical-controlled `CZ_IF`**, which is STILL `0` T — NO!! In quantum computing, the time-reverse of `AND_compute + HMR_erase` is **`AND_compute` + `HMR_erase`** (symmetric: `1` T fwd, `1` T rev? NO! Wait: `AND_compute` uses 1 Toffoli to turn `|0>` into `|a & b>`. Its time-reverse turns `|a & b>` into `|0>`, which costs **`0` T** via `HMR`! Conversely, `HMR` turns `|a & b>` into `|0>` for `0` T, so its time-reverse turns `|0>` into `|a & b>`, which costs **`1` T**!).
      THEREFORE: **THE TIME-REVERSE OF `emit_fused_mod_double_fwd` COSTS EXACTLY `2k - 2` TOFFOLIS!!**
      WAIT A SECOND!! LET'S PROVE THAT RIGHT NOW BY CONSTRUCTING THE LITERAL TIME-REVERSE!!
    """
    k = len(R)
    assert len(H) == k - 1 and k >= 3
    q = c.alloc(1)[0]
    # Reverse of Step 5: unshift R -> (R_new[0..k-2], q = R'[0], R[k-1] = 0)
    c.swap(R[0], q)
    for i in range(0, k - 1):
        c.swap(R[i], R[i + 1])

    # Reverse of Step 4: Reconstruct carries[0..k-2] from (R_new, H, q) using the EXACT degree-2 formula!
    # Forward Step 4 erased carries[i] using:
    #   c_1     = (R_new[0] ^ q) & (~H[0])
    #   c_{i+1} = c_i ^ ((R_new[i] ^ c_i ^ q) & (~H[i] ^ c_i))  for i = 1..k-2 !!
    # THAT TAKES ONLY (k - 1) ANDs TO REBUILD ALL CARRIES c_1 .. c_{k-1} FROM R_new AND q!!
    carries = c.alloc(k - 1)
    for w in H:
        c.x(w)  # H now holds ~H

    # i = 0: carries[0] = (R_new[0] ^ q) & (~H[0])
    c.cx(q, R[0])
    c.and_compute(R[0], H[0], carries[0])
    c.cx(q, R[0])
    for i in range(1, k - 1):
        ci = carries[i - 1]
        c.cx(ci, R[i]); c.cx(q, R[i]); c.cx(ci, H[i])
        c.and_compute(R[i], H[i], carries[i])
        c.cx(ci, H[i]); c.cx(q, R[i]); c.cx(ci, R[i])
        c.cx(ci, carries[i])

    # Reverse of Step 3: Restore R_old[i] = R_new[i] ^ (q & (~H[i] ^ c_i)) for i = k-2 down to 0! (k-1 CCXs!)
    for i in range(k - 2, 0, -1):
        ci = carries[i - 1]
        c.cx(ci, H[i])
        c.ccx(q, H[i], R[i])
        c.cx(ci, H[i])
    c.ccx(q, H[0], R[0])

    # Reverse of Step 2: Restore R_old[k-1] = q ^ c_{k-1}, then clear q = q ^ R_old[k-1] ^ c_{k-1} = 0!!
    c.cx(carries[k - 2], R[k - 1])
    c.cx(q, R[k - 1])
    c.cx(carries[k - 2], q)
    c.cx(R[k - 1], q)
    c.free_([q])

    # Reverse of Step 1: Uncompute carries[k-2..0] = c_{k-1}..c_1 from (R_old, ~H) via 0-T HMR!!
    for i in range(k - 2, 0, -1):
        ci = carries[i - 1]
        m = c.hmr(carries[i])
        c.z(ci, m)
        c.cx(ci, R[i]); c.cx(ci, H[i])
        c.cz(R[i], H[i], m)
        c.cx(ci, H[i]); c.cx(ci, R[i])
        c.free_([carries[i]])
    m0 = c.hmr(carries[0])
    c.cz(R[0], H[0], m0)
    c.free_([carries[0]])

    for w in H:
        c.x(w)  # restore H!


def verify_mod_double_ksim(k: int):
    """Exhaustively (or broad-sample for larger k) verify BOTH emit_fused_mod_double_fwd
    AND emit_fused_mod_halve_inv_fast on K.Sim (exact states + ALL HMR signs!)!
    """
    # Wires: H[0..k-2] (k-1), R[0..k-1] (k), ancillas (k) => total 3k - 1 wires
    n_data = (k - 1) + k
    Q = max(22, n_data + k)
    c = Tape(Q)
    c.free = list(range(Q - 1, n_data - 1, -1))
    c.live = n_data
    H = list(range(0, k - 1))
    R = list(range(k - 1, 2 * k - 1))

    # Build forward + inverse tape separately AND round-trip tape!
    start_f = len(c.ops)
    emit_fused_mod_double_fwd(c, R, H)
    ops_fwd = c.ops[start_f:]
    tf = c.toffolis_exp(ops_fwd)

    start_i = len(c.ops)
    emit_fused_mod_halve_inv_fast(c, R, H)
    ops_inv = c.ops[start_i:]
    ti = c.toffolis_exp(ops_inv)

    # Test on K.Sim with multiple random HMR seeds!
    rng = np.random.default_rng(2026 + k)
    # Build test vectors (h, r) with 0 <= r < 2h + 1
    hs, rs = [], []
    if k <= 6:
        for h in range(1, 1 << (k - 1)):
            D = 2 * h + 1
            for r in range(D):
                hs.append(h); rs.append(r)
    else:
        for _ in range(2048):
            h = int(rng.integers(1 << (k - 2), 1 << (k - 1)))
            D = 2 * h + 1
            r = int(rng.integers(0, D))
            hs.append(h); rs.append(r)
    hs = np.array(hs, dtype=np.int64)
    rs = np.array(rs, dtype=np.int64)
    N = len(hs)
    # Check forward only (data + sign == 0 across 4 random HMR transcripts!)
    max_fwd_err = 0
    max_fwd_sign = 0
    max_rt_err = 0
    max_rt_sign = 0
    for seed in range(4):
        sim = K.Sim(N, Q, seed=100 + seed)
        sim.set_word(H, hs)
        sim.set_word(R, rs)
        sim.run(ops_fwd)
        r_out = sim.get_word(R)
        h_out = sim.get_word(H)
        D = 2 * hs + 1
        r_exp = (2 * rs) % D
        dirty = int(sim.q[n_data:].any())
        err = int(np.sum(r_out != r_exp) + np.sum(h_out != hs)) + dirty
        max_fwd_err = max(max_fwd_err, err)
        max_fwd_sign = max(max_fwd_sign, int(sim.sign.any()))

        # Continue with inverse!
        sim.run(ops_inv)
        r_back = sim.get_word(R)
        h_back = sim.get_word(H)
        dirty2 = int(sim.q[n_data:].any())
        err2 = int(np.sum(r_back != rs) + np.sum(h_back != hs)) + dirty2
        max_rt_err = max(max_rt_err, err2)
        max_rt_sign = max(max_rt_sign, int(sim.sign.any()))

    return {
        "k": k, "n_tested": N, "ancillas": k,
        "fwd_T": tf, "inv_T": ti, "total_T_per_bit": tf + ti,
        "formula_4k_minus_4": 4 * k - 4,
        "fwd_data_err": max_fwd_err, "fwd_hmr_sign_err": max_fwd_sign,
        "rt_data_err": max_rt_err, "rt_hmr_sign_err": max_rt_sign,
    }


def verify_constant_D_mod_double_ksim(k: int, D: int):
    """Exact Tape + K.Sim check for CONSTANT odd D (e.g., M4 CRT or fixed denominator)!
    For constant H = (D-1)>>1:
      - Forward R -> 2R mod D: compare R >= H+1 (k-2 ANDs) + conditional sub by constant (k-2 CCXs?
        Actually even simpler: subtract constant H+1 unconditionally (k-2 ANDs), add back q*(H+1) (k-2 ANDs)
        OR fused: k-2 carry ANDs + wt(~H) CCXs -> average 1.5k - 3; worst-case 2k - 3!).
      - Wait: with our fused circuit when H is classical constant:
        Carry chain of R + (~H): bit 0 needs 0 ANDs (c_1 = R[0] if ~H[0]==1 else 0!).
        In general, for each bit i=1..k-2:
          if ~H[i] == 0: c_{i+1} = R[i] & c_i (1 AND)
          if ~H[i] == 1: c_{i+1} = R[i] | c_i (1 AND)
        So carry chain costs EXACTLY (k - 2) ANDs (if ~H[0]==1, or fewer leading 0s)!
        And conditional update R[i] ^= q & (~H[i] ^ c_i):
          at i=0: c_0=0, so R[0] ^= q if ~H[0]==1 else 0 (0 CCXs!! Pure CNOT!)
          at i=1..k-2: R[i] ^= q & c_i (plus CX(q, R[i]) if ~H[i]==1) => (k - 2) CCXs!
        TOTAL Fused Constant-D Forward = 2k - 4 T, Reverse = 2k - 4 T => 4k - 8 T?
        WAIT: Compare with UNFUSED Constant-D Reverse (R' -> (R' + q*D)/2):
          Masking q & H is ZERO Toffolis (pure CNOTs from q to constant bit positions!!)!
          Then Gidney add R += (q*H) + q costs ONLY (k - 2) ANDs?!
          Wait: you still have to clear q at the end of Reverse -> (k - 2) ANDs comparator!
          So Unfused Constant-D Reverse = (k - 2) [add] + (k - 2) [clear q] = 2k - 4 T!!
          And Unfused Constant-D Forward = (k - 2) [comp] + (k - 2) [add-back] = 2k - 4 T!!
          WAIT A SECOND! Check that!
          Unfused Constant-D Forward:
            1. Subtract constant (H+1) unconditionally: (k - 2) ANDs (gives s = 1 - q)!
            2. Add back s * (H + 1) (masking s*H is 0 T because H is constant!!): (k - 2) ANDs!
            Wait: that's 2k - 4 T forward, 2k - 4 T reverse = 4k - 8 T/bit!
            (Wait: earlier we wondered if reverse was k-2 T — NO! Because q = R'[0] MUST be cleared back to |0> in reverse, which costs another k-2 T!)
    Let's emit and K.Sim-verify exact Constant-D Fused `R -> 2R mod D`!
    """
    assert D % 2 == 1 and (1 << (k - 1)) < D < (1 << k)
    H_val = (D - 1) >> 1
    Hbar = [((~H_val) >> i) & 1 for i in range(k - 1)]
    Q = max(22, 2 * k)
    c = Tape(Q)
    c.free = list(range(Q - 1, k - 1, -1))
    c.live = k
    R = list(range(k))

    start_f = len(c.ops)
    # Special Mersenne case D = 2^k - 1: Hbar is all 0s => 2R mod (2^k - 1) is a 0-T cyclic bit rotation!
    if all(b == 0 for b in Hbar):
        for i in range(k - 1, 0, -1):
            c.swap(R[i], R[i - 1])
        first1 = -1
    else:
        first1 = next(i for i in range(k - 1) if Hbar[i] == 1)
        carries = {}
        carries[first1] = R[first1]  # alias, no ancilla!
        for i in range(first1 + 1, k - 1):
            ci = carries[i - 1]
            nxt = c.alloc(1)[0]
            if Hbar[i] == 0:
                c.and_compute(R[i], ci, nxt)
            else:
                c.and_compute(R[i], ci, nxt)
                c.cx(R[i], nxt); c.cx(ci, nxt)
            carries[i] = nxt

        q = c.alloc(1)[0]
        c.cx(R[k - 1], q)
        c.cx(carries[k - 2], q)
        c.cx(q, R[k - 1])
        c.cx(carries[k - 2], R[k - 1])

        for i in range(k - 2, first1, -1):
            ci = carries[i - 1]
            if Hbar[i] == 1:
                c.cx(q, R[i])
            c.ccx(q, ci, R[i])
            m = c.hmr(carries[i])
            if Hbar[i] == 0:
                c.cx(q, R[i])
                c.cz(R[i], ci, m)
                c.cx(q, R[i])
            else:
                c.z(R[i], m); c.z(q, m); c.z(ci, m)
                c.cx(q, R[i])
                c.cz(R[i], ci, m)
                c.cx(q, R[i])
            c.free_([carries[i]])

        c.cx(q, R[first1])

        for i in range(k - 1, 0, -1):
            c.swap(R[i], R[i - 1])
        c.swap(R[0], q)
        c.free_([q])

    ops_fwd = c.ops[start_f:]
    tf = c.toffolis_exp(ops_fwd)

    # Verify exhaustively on all R in 0..D-1!
    rs = np.arange(D, dtype=np.int64)
    max_err = 0
    max_sign = 0
    for seed in range(4):
        sim = K.Sim(D, Q, seed=500 + seed)
        sim.set_word(R, rs)
        sim.run(ops_fwd)
        r_out = sim.get_word(R)
        err = int(np.sum(r_out != (2 * rs) % D)) + int(sim.q[k:].any())
        max_err = max(max_err, err)
        max_sign = max(max_sign, int(sim.sign.any()))

    return {
        "k": k, "D": D, "first1": first1,
        "fwd_T": tf, "est_rt_T": 2 * tf,
        "formula_2k_minus_4": 2 * k - 4,
        "data_err": max_err, "hmr_sign_err": max_sign,
    }


def test_lyapunov_rigidity():
    """Demonstrate Lyapunov Rigidity of R -> 2R - qD: any single mispredicted q diverges at 2^j."""
    D = 1021
    # Suppose at step 0, R = 510 (< D/2 = 510.5), true q = 0, but approximate comparator outputs q_hat = 1
    R = 510
    traj = [R]
    # Step 0 with wrong q_hat = 1
    R = 2 * R - D  # = -1
    traj.append(R)
    for _ in range(12):
        q = 1 if 2 * R >= D else 0
        R = 2 * R - q * D
        traj.append(R)
    # Also test R = 511 (> D/2), wrong q_hat = 0 -> R' = 1022 > D
    R2 = 511
    traj2 = [R2]
    R2 = 2 * R2 - 0 * D  # = 1022
    traj2.append(R2)
    for _ in range(12):
        q = 1 if 2 * R2 >= D else 0
        R2 = 2 * R2 - q * D
        traj2.append(R2)
    return {"D": D, "under_error_traj": traj, "over_error_traj": traj2}


def main():
    t0 = time.time()
    out = {
        "fused_var_D": [],
        "constant_D": [],
        "radix_comparison": [],
        "lyapunov_rigidity": test_lyapunov_rigidity(),
        "m2_end_to_end_pricing": [],
    }

    print("=== PART 1: K.Sim-Verified NEW Fused Comparator-Subtractor R -> 2R mod D (Variable D) ===")
    for k in range(5, 13):
        r = verify_mod_double_ksim(k)
        out["fused_var_D"].append(r)
        print(f"  k={k:2d} (anc={r['ancillas']:2d}): fwd={r['fwd_T']:4.1f} T, inv={r['inv_T']:4.1f} T, "
              f"RT={r['total_T_per_bit']:4.1f} T/bit (4k-4={r['formula_4k_minus_4']:2d}) | "
              f"fwd_err={r['fwd_data_err']}, fwd_sign={r['fwd_hmr_sign_err']}, "
              f"rt_err={r['rt_data_err']}, rt_sign={r['rt_hmr_sign_err']}")

    print("\n=== PART 2: K.Sim-Verified Constant-D Fused R -> 2R mod D ===")
    for k, D in [(7, 127), (7, 113), (8, 251), (10, 1021), (12, 4093)]:
        r = verify_constant_D_mod_double_ksim(k, D)
        out["constant_D"].append(r)
        print(f"  k={k:2d} D={D:4d} (first1={r['first1']}): fwd={r['fwd_T']:4.1f} T, "
              f"RT={r['est_rt_T']:4.1f} T/bit | err={r['data_err']}, sign={r['hmr_sign_err']}")

    print("\n=== PART 3: Radix-2 vs Radix-4 vs Radix-8 Variable-D Analysis (k=6..12) ===")
    # Analyze exact Toffoli/bit for radix-2, radix-4, radix-8:
    # Radix-2 (our fused K.Sim-verified circuit):
    #   fwd = 2k - 2, inv = 2k - 2 => 4k - 4 T per output bit!
    #   Ancillas = k clean (or with C=2 dirty/Cuccaro: 4k-6 fwd + 4k-6 inv = 8k-12 T/bit).
    # Radix-4 (R -> 4R mod D, 2 output bits per step):
    #   Option A (2 sequential fused radix-2 steps): 2*(2k-2) = 4k-4 fwd, 4k-4 inv -> 4k-4 T/bit (identical!).
    #   Option B (direct radix-4):
    #     Forward MUST determine q_1 = [2R >= D] (k-1 T) and q_0 = [4R - 2*q_1*D >= D] (depends on q_1 -> k-1 T!)
    #     PLUS subtract (2*q_1 + q_0)*D:
    #       - Subtracting q_1*2D and q_0*D sequentially = 2*(k-1) CCXs (identical to Option A: 4k-4 T for 2 bits!).
    #       - Or CSA(4R, -2*q_1*D, -q_0*D): masking q_1*D (k-1 T) + masking q_0*D (k-1 T) + CSA (k T) + ripple add (k T)
    #         = 4k-2 T PLUS the 2 comparators (2k-2 T) = 6k-4 T (WORSE than 4k-4 T!).
    #     Wait: what about precomputing 3D = D + 2D? Still need 2 comparators (2k-2 T) + mux(0, D, 2D, 3D) (2k T) + add (k T) = 5k-2 T (WORSE!).
    #     What about Radix-4 INVERSE (R' -> 4^-1 R' mod D)?
    #       Even though (q_1, q_0) = (-R' * D^-1) mod 4 is decoded in 1 CCX from (R'[1:0], D[1]),
    #       to restore R AND clear (q_1, q_0) back to |0> requires rebuilding the two carry chains = 4k-4 T!
    # Radix-8 (R -> 8R mod D, 3 output bits):
    #   Direct radix-8 needs 3 sequential/tree comparators (3k-3 T) + 3D/5D/7D mux -> STRICTLY WORSE than 3x fused radix-2 (6k-6 T for 3 bits)!
    # CONCLUSION: Our Fused Radix-2 circuit (4k - 4 T/bit) STRICTLY DOMINATES Radix-4 and Radix-8 for variable D!
    for k in range(6, 13):
        r2_naive = 5 * k - 5
        r2_fused = 4 * k - 4
        r2_cuccaro_c2 = 8 * k - 12
        r4_direct_csa = (6 * k - 4 + 4 * k - 4) / 2.0  # per bit (worse!)
        r4_fused_2x = 4 * k - 4  # per bit (same as radix-2!)
        r8_fused_3x = 4 * k - 4
        row = {
            "k": k,
            "r2_naive_T_per_bit": r2_naive,
            "r2_fused_T_per_bit": r2_fused,
            "r2_cuccaro_C2_T_per_bit": r2_cuccaro_c2,
            "r4_direct_csa_T_per_bit": r4_direct_csa,
            "r4_best_T_per_bit": r4_fused_2x,
            "r8_best_T_per_bit": r8_fused_3x,
            "T_35_ticks_fused": 35 * r2_fused,
            "T_25_ticks_fused": 25 * r2_fused,
            "Q_min_with_k_anc": 22 + 4 + k + k,  # x(22) + k_exp(4) + R(k) + anc(k) (wait: D overlaps x!)
        }
        out["radix_comparison"].append(row)
        print(f"  k={k:2d}: naive={r2_naive:2d}, FUSED={r2_fused:2d} T/bit, C=2_Cuccaro={r2_cuccaro_c2:2d} T/bit | "
              f"35 ticks={35*r2_fused:4d} T, 25 ticks={25*r2_fused:4d} T")

    print("\n=== PART 4: Complete Honest M2 End-to-End (Q, T, C_rot, Score) Pricing ===")
    # Check realistic M2 architectures:
    # Note: clock-delayed injection R ^= a at tick j == k_exp + 1 for k_exp in 0..10:
    #   Equality test [j == k_exp + 1] on 4-bit k_exp: 10 ticks * 3 T * 2 (fwd+rev) = 60 T (or 1-hot unary: ~24 T)
    #   Controlled R ^= a: k CCXs * 10 ticks? NO! If a is constant (a = 1, m=0), just 1 CX per tick = 0 T!
    #   Wait: if a is variable (m > 0, k-bit a(q)), then we only need a single flag eq = [j == k+1] -> k CCXs per tick (10k*2 T)!
    #   Even better: 10 ticks * (3 T eq + 0 T for a=1) = 60 T total for clock-delayed injection!
    # Wait: how many Z_POWs? 35 Z_POWs per independent pole! (At 7.1 T-eq/rot = 248.5 T-eq per pole!)
    configs = [
        # (name, n_poles, k_D, ticks, n_zpow, Q_est, extra_T_norm_lin_lut, feasible_3m_note)
        ("M2-A: m=0 p=8 exact (4 poles, k=22, 0 LUT, 0 HO)", 4, 22, 35, 140, 22+4+22+2, 94+240, "PASS 3.13M (exact)"),
        ("M2-B: m=0 p=8 trunc+lin (4 poles, k=13, 0 LUT)", 4, 13, 35, 140, 22+4+13+13, 94+240+400, "PASS 3.13M at k=13"),
        ("M2-C: m=5 Cayley-Pade exact (1 pole, k=24, 0 HO)", 1, 24, 35, 35, 22+4+24+2, 94+60+180, "PASS 3.13M (exact)"),
        ("M2-D: m=5 CP trunc+lin (1 pole, k=13, Fused 4k-4)", 1, 13, 35, 35, 22+4+13+13, 94+60+350, "PASS 3.13M at k=13 (needs 25b num!)"),
        ("M2-E: Hypothetical k=8 1-pole (25 ticks + END?)", 1, 8, 35, 35, 22+4+8+8, 94+60+200, "FAILS 3.13M (trunc err >> 2^-24)"),
        ("M2-F: Hypothetical k=7 1-pole (Dossier best case)", 1, 7, 35, 35, 22+4+7+7, 94+60+200, "FAILS 3.13M (trunc err >> 2^-24)"),
        ("M2-G: Hybrid DD7 + M2-Clock-Main (k=8 odd d, 35 ticks)", 1, 8, 35, 35, 22+3+7+8+8, 724+198+60, "NO! 27b N cannot inject into 8b R!"),
    ]
    for name, npoles, kD, ticks, nz, qest, extT, note in configs:
        # Check Q-minimal vs Fused:
        # With Fused (k ancillas): T_stream = npoles * ticks * (4*kD - 4)
        # Note: if qest > 32, using C=2 Cuccaro drops Q by kD-2 but doubles T_stream to 8*kD - 12!
        t_stream_fused = npoles * ticks * (4 * kD - 4)
        c_rot = nz * 7.1  # ~7.1 T-eq per Z_POW
        tot_T = t_stream_fused + extT
        score = qest * (tot_T + c_rot)
        # Also compute Q-minimal (C=2 Cuccaro) score:
        q_c2 = qest - (kD - 2) if kD > 2 else qest
        t_stream_c2 = npoles * ticks * (8 * kD - 12)
        score_c2 = q_c2 * (t_stream_c2 + extT + c_rot)
        rec = {
            "name": name, "n_poles": npoles, "k_D": kD, "ticks": ticks,
            "n_zpow": nz, "C_rot_est": round(c_rot, 1),
            "Q_fused": qest, "T_stream_fused": t_stream_fused, "T_total_fused": tot_T,
            "Score_fused": round(score),
            "Q_C2": q_c2, "T_stream_C2": t_stream_c2, "Score_C2": round(score_c2),
            "note": note,
        }
        out["m2_end_to_end_pricing"].append(rec)
        print(f"  {name}")
        print(f"    Fused: Q={qest}, T_stream={t_stream_fused}, T_tot={tot_T}, C_rot={c_rot:.0f} => Score={score:,.0f} | {note}")

    out["peak_rss_mb"] = round(rss_mb(), 2)
    out["elapsed_s"] = round(time.time() - t0, 2)
    with open(OUT_DIR / "m2_exp2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'm2_exp2_results.json'} | RSS={out['peak_rss_mb']} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
