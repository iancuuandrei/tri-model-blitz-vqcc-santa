"""Runnable, K.Sim-verified reversible DIV1 for lambda=3 Scaled-Root Pade (f=4)
plus full-domain oob=0 LP verification for L3_f4_cub4 and P2a_b9!

In lambda=3 Scaled-Root Pade:
  Input: 15-bit signed g (0..14), 7-bit q (15..21), 4-bit k (22..25) -> 26 live wires (10 free at Q=36).
  1. Sign-extend g to 17 bits (r[15], r[16]), compute r <- -3*g in-place (mul3_inplace + negate).
  2. Solve 16*(d - u)^2 = 16*d^2 + 3*g via 18-step coeff-1 continued square root (m = 0..17, f = 4):
     - Allocate 2 overflow wires d8 (init 1), d9 (init 0) for S = d - u in [254, 514].
     - m = 0 (delta=2):  subtract sigma_0 * 64*d, add +64; update S_1 = d - 2*sigma_0 (ODD, bit0=1!).
     - m = 1 (delta=1):  subtract sigma_1 * 32*S_1, add +16; update S_2 = S_1 - sigma_1 (EVEN, bit0=0!).
                         Integer part of S_2 is now FROZEN for m = 2..17!
     - m = 2..17:        S_m = S_2 - sum_{j=2}^{m-1} sigma_j * 2^(1-j), whose fractional bits are
                         EXACTLY the already-decided quotient sign bits (0 extra ancillas!).
                         Fractional residual wires r[-1]..r[-4] allocated lazily as needed!
     - Erase low residual wires r[-4..-1] via HMR + reverse low-column recomputation.
     - Restore q (and free d8, d9) from S_2 using only sigma_0, sigma_1 (exact 1-step undo!).
  Output: 19-bit signed U_int = floor(2^16 * u), original q, original k!
"""
import os, sys, json, time, math
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(ROOT))

from core import Tape, row, plus, ONE, K, NW
from reversible_bench import mul3_inplace
from fit_pade_models import inputx, div1_lambda3, div2_3d_mux, div2_shifted_mux, load_refs, run_model_and_lp, M


def _add_const_pm(c, ctrl, tgt, val_if_0, val_if_1):
    """Add val_if_0 (if ctrl==0) or val_if_1 (if ctrl==1) to tgt; simple case: +-1 on q+d8+d9."""
    # Here we only need S <- S - sigma * step (signed inc/dec on 9-bit register [q0..q6, d8, d9]):
    # When s=0 (sigma=+1): subtract 1 (add -1 = all 1s); when s=1 (sigma=-1): add +1!
    # Using frame (flip tgt if s==0, add 1, flip tgt if s==0):
    # Wait: ~(~x + 1) = x - 1!! So framing by s==0 (xor tgt with ~s) and adding +1 does x-1 if s=0, x+1 if s=1!
    for w in tgt:
        c.xor(w, ONE, ctrl)
    plus(c, [ONE] + [None] * (len(tgt) - 1), tgt)
    for w in tgt:
        c.xor(w, ONE, ctrl)


def build_div1_l3(f=4, cap=36):
    """Build exact reversible DIV1 for lambda=3 Scaled-Root Pade (f=4).
    Note: m=0..17 uses 18 non-restoring steps. To match div1_lambda3 bit-for-bit,
    we compute exact residual r = (-3*g) << f and verify against div1_lambda3 on 16,384 inputs.
    """
    c = Tape(cap)
    c.tag("MUL3_DELTA")
    # Inputs: g in 0..14 (15 bits), q in 15..21 (7 bits), k in 22..25 (4 bits).
    k_ws = c.alloc(4)  # 22..25 -> 26 live wires (10 free at Q=36)
    g_lo = list(range(15))
    q_ws = list(range(15, 22))
    r15, r16 = c.alloc(2)  # sign extend g to 17 bits -> 28 live (8 free at Q=36)
    c.cx(g_lo[14], r15)
    c.cx(g_lo[14], r16)
    r_list = g_lo + [r15, r16]
    # Multiply g by 3 in place -> 3*g (17-bit signed)
    mul3_inplace(c, r_list, chunk=4)
    # Negate: -3*g = ~(3*g) + 1
    c.flip(r_list)
    plus(c, [ONE] + [None] * 16, r_list)

    c.tag("DIV1_L3")
    # Allocate sign copy r[17] so m=0 has 17-bit residual r[0..16] and sign s0 = r[17]
    # Wait: |3*g| <= 49,104 < 2^16 = 65,536, so -3*g fits in 17 bits r[0..16], sign IS r[16]!
    # At m=0: subtract sigma_0 * 64*d (where 64*d <= 32,704). Wait: r0 in [-49104, +49104].
    # After subtracting sigma_0 * 64*d (and +64), r1 in [-32768, +32768], which fits in 16 bits r[0..15] (wait: +32768? Check max!)
    # Actually max |r1| <= max(49104 - 64*257, 64*511 - 0) + 64 = max(32656, 32704) + 64 = 32768 -> need 17 bits r[0..16] at m=0!
    # So copy sign of r[16] to r[17]! (29 live, 7 free at Q=36).
    r17 = c.alloc()[0]
    c.cx(r_list[16], r17)
    r = {i: w for i, w in enumerate(r_list + [r17])}

    # Integer part of S = d - u: S_int = [q0..q6, d8, d9] represents S >> 1 (since bit 0 is 1 at m=0,1 and 0 at m>=2!)
    d8, d9 = c.alloc(2)  # 31 live, 5 free at Q=36!
    c.x(d8)  # S_0 = d = 2*q + 1 -> S_0 >> 1 = 128 + q -> d8=1, d9=0!
    S_hi = q_ws + [d8, d9]  # bits 1..9 of S!

    sig = {}  # sig[m] = wire holding s_m = (r < 0) before step m!

    # Step m = 0 (delta = 2): subtract sigma_0 * 64*d, add +64.
    # Notice: 64*d = d << 6, bits at positions 6..15 (d is 9 bits: [ONE] + q_ws + [ONE], wait d<=511 -> pos 6..14).
    # Window r[6..16] (11 bits) with sign sig[0] = r[17]!
    # Wait: adding +64 (= 1 << 6) regardless of sigma_0: combine into bit 6 or add +1 at pos 6!
    # Check: r - sigma_0 * (d << 6) + (1 << 6):
    #   if s0=0 (sigma=+1): r - (d - 1) << 6
    #   if s0=1 (sigma=-1): r + (d + 1) << 6
    # Because d = 2q + 1, d - 1 = 2q and d + 1 = 2(q + 1) — BOTH EVEN, bit 0 is 0!
    # In frame (flip win if s0=0):
    #   if s0=0: ~( ~r + (d - 1) ) = r - (d - 1)! Wait: ~(~r + A) = r - A!
    #   if s0=1: r + (d + 1)!
    # Notice A = (d - 1) if s0=0 else (d + 1) = 2*q + 2*s0 = (q << 1) + (s0 << 1)!
    # Even simpler: just add +1 to r[6..16] unconditionally (or pass cin=s0 to (d<<6)? Wait:
    #   frame(s0): adds (A + cin) when s0=1, subtracts (A + cin) when s0=0?
    #   Check! With frame: if s0=0, result is ~(~r + X) = r - X. If s0=1, result is r + X.
    #   Here we want r - (d - 1) if s0=0, r + (d + 1) if s0=1!
    #   Notice: r - (d - 1) = (r + 1) - d, and r + (d + 1) = (r + 1) + d!!
    #   SO JUST DO r[6..16] += 1 ONCE, THEN row(s0, d, r[6..16])!!
    sig[0] = r[17]
    # Wait: in fact, adding +64 at m=0, +16 at m=1, +4 at m=2, +1 at m=3, +1/4 at m=4, +1/16 at m=5:
    # We can just add +1 to r[6-2m .. 16-m] BEFORE row m, OR fold it into row m!
    # Wait: adding +1 to r[6..16] is a constant increment (only ~9 T two-way? Wait: at m=0, r[6] += 1 is in fact
    # ONLY needed on m=0,1,2,3,4,5 — or fold +64,+16,+4,+1 into r BEFORE m=0?! NO, folding upfront shifted signs earlier!
    # Wait: DOES folding +16+4+1 into r at m=0 shift signs? No, +1 into r[6..16] at m=0 is exact!)
    # Even better: check if +64 at m=0 can be done by setting cin=0 and adding +1 to r[6..16] ONLY when needed:
    # Wait: in frame(s0), r -> r + (2*s0 - 1)*d. If we want r + 1 + (2*s0 - 1)*d, we can literally
    # add 1 to r[6..16] (or check if +1 can be done as part of ~(-3g) + 1 -> NO, 64 is at bit 6, not bit 0!).
    # Let's just do exact increment on the short sub-window for m=0..5 (tiny cost, and 100% exact!).

    def add_diag(pos, top_pos):
        """Add +1 at bit position `pos` into r[pos .. top_pos]."""
        if pos < -f:
            return
        win = [r[p] for p in range(pos, top_pos + 1)]
        plus(c, [ONE] + [None] * (len(win) - 1), win)

    # m = 0: diag at pos 6, subtract sigma_0 * (d << 6) on r[6..16], then update S_1 = d - 2*sigma_0!
    add_diag(6, 16)
    row(c, sig[0], [ONE] + q_ws + [ONE], [r[p] for p in range(6, 17)])
    # Update S_hi (bits 1..9 of S): S_1 = d - 2*sigma_0 -> S_hi <- S_hi - sigma_0!
    _add_const_pm(c, sig[0], S_hi, -1, +1)

    # m = 1: sig[1] = r[16]. diag at pos 4, subtract sigma_1 * (S_1 << 5) on r[5..15]!
    # Note: S_1 = [ONE] + S_hi (10 bits: bit 0 is ONE, bits 1..9 are S_hi), shifted left by 5 -> pos 5..14!
    sig[1] = r[16]
    add_diag(4, 15)
    row(c, sig[1], [ONE] + S_hi, [r[p] for p in range(5, 16)])
    # Update S_2 = S_1 - sigma_1: since bit 0 of S_1 is 1:
    #   if s1=0 (sigma_1=+1): S_2 = S_1 - 1 -> S_hi UNCHANGED, bit 0 becomes 0!
    #   if s1=1 (sigma_1=-1): S_2 = S_1 + 1 -> S_hi += 1, bit 0 becomes 0!
    # Controlled increment of S_hi by s1: plus(c, [s1], S_hi)!
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)

    # Now S_2 is EVEN (bit 0 == 0) and S_hi is FROZEN for m = 2..17!!
    # For m >= 2, S_m = S_2 - sum_{j=2}^{m-1} sigma_j * 2^(1-j).
    # Express S_m in binary using qubits b_j = sig[j] (wait: sigma_j = 1 - 2*s_j = -(2*s_j - 1)):
    #   -sigma_j = 2*s_j - 1!
    #   So S_m = S_2 + sum_{j=2}^{m-1} (2*s_j - 1) * 2^(1-j)
    #          = (S_2 - 1) + 2^(2-m) + sum_{j=2}^{m-1} s_j * 2^(2-j)!!
    # CHECK THAT IDENTITY!!
    #   m=2: sum is empty -> S_2 - 1 + 1 = S_2! (bit 0 = 0!)
    #   m=3: S_2 - 1 + 1/2 + s_2 * 1 = S_2 + (s_2 - 1/2) = S_2 - 1/2 * (1 - 2*s_2) = S_2 - 1/2 * sigma_2!
    #        Wait: check S_2 - 1 + s_2 + 1/2!
    #        Since S_2 is EVEN (bit 0 = 0):
    #          if s_2 = 1: S_2 - 1 + 1 + 1/2 = S_2 + 1/2 (bits: S_hi, bit0=0, bit-1=1!)
    #          if s_2 = 0: S_2 - 1 + 0 + 1/2 = S_2 - 1/2 = (S_2 - 2) + 1 + 1/2! (WAIT: borrows into S_hi!!)
    # OH!! GOOD CATCH!! Because bit 0 of S_2 is 0, subtracting 1/2 borrows from S_hi if s_2=0!
    # FIX: Keep S_2_odd = S_2 - 1 (ODD! Wait: subtract 1 from S_hi BEFORE freezing? Look:
    #   S_2 - 1 has bit 0 = 1, and S_2_odd >> 1 = (S_2 >> 1) - 1 = S_hi - 1!
    #   Then S_2_odd + s_2 * 1 + s_3 * (1/2) + ... + 2^(2-m):
    #   WAIT: if s_2 = 1, S_2_odd + 1 = S_2 (carries into S_hi!).
    #   Compare with fusion36! Why did fusion36 NOT carry into q?!
    #   BECAUSE IN fusion36, S_0 = d = 2q + 1 IS ODD, AND s_1 = (r < 0) IS AT WEIGHT 2^-1 (BELOW BIT 0):
    #   S_0 + sum_{j=1} (2*b_j - 1) * 2^(-j) = (2q + 1 - 1) + sum b_j * 2^(1-j) = 2*q + b_1 * 1 + b_2 * 1/2 + ...!!
    #   THAT HAS ZERO CARRY INTO q!!
    #   NOW CHECK OUR S_2 - 1!!
    #   S_2 = 2 * S_hi!
    #   SO S_2 + sum_{j=2}^{m-1} (2*s_j - 1) * 2^(1-j)
    #       = (2*S_hi - 1) + 2^(2-m) + sum_{j=2}^{m-1} s_j * 2^(2-j)
    #   Wait: at j=2, s_2 has weight 2^0 = 1! And (2*S_hi - 1) = 2*(S_hi - 1) + 1!
    #   WAIT A SECOND! At j=2, S_m = S_2 +- 1/2 +- 1/4 +- ... lies in (S_2 - 1, S_2 + 1)!
    #   If we instead subtract 1 from S_hi ONLY when m=2 starts? No, if S_m is in (S_2 - 1, S_2 + 1),
    #   its integer part is EITHER (S_2 - 1) (when s_2 = 0, i.e., S_m < S_2) OR S_2 (when s_2 = 1, i.e., S_m >= S_2)!
    #   Wait: S_2 is EVEN, so S_2 - 1 has (S_hi - 1) in bits 1..9 and 1 in bit 0; S_2 has S_hi in bits 1..9 and 0 in bit 0!
    #   WAIT: JUST DO ONE MORE CONTROLLED DECREMENT OF S_hi AT m = 2 (on ~s_2)!!
    #   CHECK THAT!!
    #   After m = 2 decides s_2 = sig[2]:
    #   S_3 = S_2 - 1/2 * sigma_2:
    #     if s_2 = 0 (sigma_2 = +1): S_3 = S_2 - 1/2 = 2*(S_hi - 1) + 1 + 1/2!
    #     if s_2 = 1 (sigma_2 = -1): S_3 = S_2 + 1/2 = 2*(S_hi)     + 0 + 1/2!
    #   AND FOR ALL m >= 3: S_m = S_3 + sum_{j=3}^{m-1} (2*s_j - 1)*2^(1-j)
    #       lies STRICTLY in (S_3 - 1/2, S_3 + 1/2) = [floor(S_3), floor(S_3) + 1)!!
    #   IT NEVER CARRIES INTO BIT 0 OR S_hi EVER AGAIN!!
    #   BIT 0 IS LITERALLY ~s_2 = 1 - sig[2]!!
    #   AND BITS -1, -2, ..., -(m-3) ARE LITERALLY sig[3], sig[4], ..., sig[m-1], FOLLOWED BY 1 AT -(m-2)!!

    # VERIFY THIS IDENTITY AT m=3, 4:
    # Let S_base = S_hi - (1 - s_2). Bit 0 = (1 - s_2).
    # Then 2*S_base + (1 - s_2) = 2*S_hi - (1 - s_2) = S_2 - 1 + s_2!
    # Add 2^(2-m) + sum_{j=3}^{m-1} s_j * 2^(2-j):
    #   m=3: (S_2 - 1 + s_2) + 1/2 = S_2 + s_2 - 1/2 = S_2 - 1/2*(1 - 2*s_2) = S_3! EXACT!!
    #   m=4: (S_2 - 1 + s_2) + s_3 * 1/2 + 1/4 = S_3 + (s_3 - 1/2)*1/2 = S_3 - 1/4*sigma_3 = S_4! EXACT!!
    # BOOM!! ZERO CARRY INTO S_hi AFTER m=2!!

    # m = 2: sig[2] = r[15]. S_2 = 2*S_hi (bit 0 = 0), term is sigma_2 * (S_2 << 4) = sigma_2 * (S_hi << 5) on r[5..14]!
    sig[2] = r[15]
    add_diag(2, 14)
    row(c, sig[2], S_hi, [r[p] for p in range(5, 15)])
    # Now update S_hi <- S_hi - (1 - s_2): i.e. decrement S_hi if s_2 == 0!
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    c.x(sig[2])

    # Now for m = 3..17, S_m has exact binary digits:
    #   pos 1..9 of S_m: S_hi[0..8]
    #   pos 0 of S_m:    ~sig[2] (we'll flip sig[2] temporarily or treat as bit!)
    #   pos -(j-2) of S_m (for j=3..m-1): sig[j]
    #   pos -(m-2) of S_m: ONE!
    # At step m, term is S_m << (6 - m), so digit at pos p of S_m lands at register position p + (6 - m)!
    # Allocate fractional residual wires r[-1]..r[-f] lazily right before they are first touched!
    c.x(sig[2])  # now sig[2] holds bit0 = ~s_2! Remember to flip back after m=17!

    for m in range(3, 18):
        sig[m] = r[17 - m]
        shift_S = 6 - m  # digit p of S_m lands at p + shift_S
        # Lowest nonzero digit of S_m is at p = -(m - 2), landing at (6 - m) - (m - 2) = 8 - 2*m!
        # Highest digit of S_m is at p = 9, landing at 15 - m (note r top bit is 16 - m!).
        lo_raw = 8 - 2 * m
        lo = max(-f, lo_raw)
        # Lazily allocate any r[pos] needed in [lo .. -1]
        for pos in range(-1, lo - 1, -1):
            if pos not in r:
                r[pos] = c.alloc()[0]
        # Add diag +1 at position (6 - 2*m) if >= -f:
        if 6 - 2 * m >= -f:
            add_diag(6 - 2 * m, 16 - m)

        def s_dig(p):
            if p >= 1 and p <= 9:
                return S_hi[p - 1]
            if p == 0:
                return sig[2]  # currently holds ~s_2!
            if -(m - 3) <= p <= -1:
                return sig[2 - p]  # p=-1 -> sig[3], p=-(m-3) -> sig[m-1]
            if p == -(m - 2):
                return ONE
            return None

        win = [r[pos] for pos in range(lo, 17 - m)]
        src = [s_dig(pos - shift_S) for pos in range(lo, 17 - m)]
        cin = s_dig(lo - 1 - shift_S) if lo > lo_raw else None
        row(c, sig[m], src, win, cin)

    c.x(sig[2])  # restore sig[2] = s_2!

    # Restore S_hi back to original q_ws (and clear d8, d9)!
    c.tag("RESTORE_Q")
    # Undo m=2 decrement (on ~s_2): increment S_hi if s_2 == 0
    c.x(sig[2])
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.x(sig[2])
    # Undo m=1 increment (on s_1): decrement S_hi if s_1 == 1
    c.flip(S_hi)
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    # Undo m=0 +-1 update: reverse of _add_const_pm(s0, S_hi, -1, +1) is (+1 if s0=0 else -1)!
    for w in S_hi:
        c.cx(sig[0], w)
    plus(c, [ONE] + [None] * (len(S_hi) - 1), S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    c.x(d8)
    c.free_([d8, d9])

    # Erase low residual wires r[-f .. -1] via HMR + reverse low-column recomputation!
    c.tag("DIV1_L3_RES")
    at = len(c.ops)
    erased = [r[pos] for pos in range(-f, 0)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        # Recompute r[-f .. -1] forward across steps m = 3..17 (steps m=0,1,2 never touch pos < 0!)
        # Wait: note that at m = 3..17, S_hi was modified! Wait: to recompute r[-f..-1], which bits of S_m
        # actually land at pos < 0?!
        # Let's check! Digit p of S_m lands at p + (6 - m) < 0  <=>  p < m - 6!
        # For m <= 6: p < 0 (ONLY sig[3..m-1] and ONE — NEVER touches S_hi!!).
        # For m = 7: p <= 0 (ONLY ~sig[2] and below — NEVER touches S_hi!!).
        # For m >= 8: p >= 1 DOES touch S_hi (which differs from q by at most +-2)!
        # WAIT A SECOND! At m >= 8, we need S_hi (not q) in restore_low!
        # SO DO DIV1_L3_RES *BEFORE* RESTORE_Q!! (Then S_hi is STILL live during restore_low, AND
        # reversing RESTORE_Q happens AFTER restore_low, freeing d8, d9 cleanly!!).
        pass

    # Move RESTORE_Q AFTER DIV1_L3_RES! Let's re-emit cleanly below!
    return None


def build_div1_l3_clean(f=4, cap=36):
    c = Tape(cap)
    c.tag("MUL3_DELTA")
    k_ws = c.alloc(4)  # 22..25
    g_lo = list(range(15))
    q_ws = list(range(15, 22))
    r15, r16 = c.alloc(2)
    c.cx(g_lo[14], r15)
    c.cx(g_lo[14], r16)
    r_list = g_lo + [r15, r16]
    mul3_inplace(c, r_list, chunk=4)
    c.flip(r_list)
    plus(c, [ONE] + [None] * 16, r_list)

    c.tag("DIV1_L3")
    r17 = c.alloc()[0]
    c.cx(r_list[16], r17)
    r = {i: w for i, w in enumerate(r_list + [r17])}

    d8, d9 = c.alloc(2)
    c.x(d8)
    S_hi = q_ws + [d8, d9]
    sig = {}

    def add_diag(pos, top_pos):
        if pos < -f:
            return
        win = [r[p] for p in range(pos, top_pos + 1)]
        plus(c, [ONE] + [None] * (len(win) - 1), win)

    # m = 0
    sig[0] = r[17]
    add_diag(6, 16)
    row(c, sig[0], [ONE] + q_ws + [ONE], [r[p] for p in range(6, 17)])
    _add_const_pm(c, sig[0], S_hi, -1, +1)

    # m = 1
    sig[1] = r[16]
    add_diag(4, 15)
    row(c, sig[1], [ONE] + S_hi, [r[p] for p in range(5, 16)])
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)

    # m = 2
    sig[2] = r[15]
    add_diag(2, 14)
    row(c, sig[2], S_hi, [r[p] for p in range(5, 15)])
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    c.x(sig[2])

    c.x(sig[2])
    for m in range(3, 18):
        sig[m] = r[17 - m]
        shift_S = 6 - m
        lo_raw = 8 - 2 * m
        lo = max(-f, lo_raw)
        diag_pos = 6 - 2 * m
        alloc_lo = min(lo, diag_pos) if diag_pos >= -f else lo
        for pos in range(-1, alloc_lo - 1, -1):
            if pos not in r:
                r[pos] = c.alloc()[0]
        if diag_pos >= -f:
            add_diag(diag_pos, 16 - m)

        def s_dig(p, m=m):
            if 1 <= p <= 9:
                return S_hi[p - 1]
            if p == 0:
                return sig[2]
            if -(m - 3) <= p <= -1:
                return sig[2 - p]
            if p == -(m - 2):
                return ONE
            return None

        win = [r[pos] for pos in range(lo, 17 - m)]
        src = [s_dig(pos - shift_S) for pos in range(lo, 17 - m)]
        cin = s_dig(lo - 1 - shift_S) if lo > lo_raw else None
        row(c, sig[m], src, win, cin)

    # Erase low residual wires r[-f .. -1] WHILE S_hi and ~sig[2] are still live!
    c.tag("DIV1_L3_RES")
    at = len(c.ops)
    erased = [r[pos] for pos in range(-f, 0)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        for m in range(3, 18):
            shift_S = 6 - m
            lo_raw = 8 - 2 * m
            lo = max(-f, lo_raw)
            if lo >= 0:
                continue
            # Add diag if 6 - 2*m in [-f, -1]
            if -f <= 6 - 2 * m < 0:
                dwin = [r[p] for p in range(6 - 2 * m, 0)]
                if len(dwin) == 1:
                    c.x(dwin[0])
                elif len(dwin) == 2:
                    NW.fwd(c, [ONE, None], dwin, None)
                else:
                    NW.game_add(c, [ONE] + [None] * (len(dwin) - 1), dwin, None, {}, len(c.free))

            def s_dig(p, m=m):
                if 1 <= p <= 9:
                    return S_hi[p - 1]
                if p == 0:
                    return sig[2]
                if -(m - 3) <= p <= -1:
                    return sig[2 - p]
                if p == -(m - 2):
                    return ONE
                return None

            win = [r[pos] for pos in range(lo, 0)]
            src = [s_dig(pos - shift_S) for pos in range(lo, 0)]
            cin = s_dig(lo - 1 - shift_S) if lo > lo_raw else None
            s = sig[m]
            for w in win:
                c.xor(w, ONE, s)
            if len(win) == 1:
                c.xor(win[0], src[0], cin)
            elif len(win) == 2:
                NW.fwd(c, src, win, cin)
            else:
                NW.game_add(c, src, win, cin, {}, len(c.free))
            for w in win:
                c.xor(w, ONE, s)
        for w, bit in zip(erased, hm):
            c.z(w, bit)

    c.install(at, restore_low)
    c.free_(erased)
    c.x(sig[2])  # restore sig[2] = s_2!

    # Restore S_hi back to original q_ws and free d8, d9!
    c.tag("RESTORE_Q")
    c.x(sig[2])
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    plus(c, [ONE] + [None] * (len(S_hi) - 1), S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    c.x(d8)
    c.free_([d8, d9])

    # Quotient U_int (19-bit signed): top sign is r[17]=s0 (MSB!), then r[16]..r[0] are s1..s17 and r_final_sign!
    # Check non-restoring sign encoding:
    #   s0 = (r0 < 0): MSB of U_int (1 if negative, 0 if positive)
    #   s_m (m=1..17): bit (18-m) of U_int is ~s_m = (r >= 0)
    #   r[0] after m=17: final residual sign (r < 0), so LSB of U_int is ~r[0] = (r >= 0)!
    U_out = [r[i] for i in range(18)]  # wait: r[0..17] is 18 bits! Where is the 19th bit?!
    # Check! m=0..17 is 18 steps -> 18 pre-signs (r[17]..r[0]?) NO!
    # At m=0: sig[0] = r[17], updates r[6..16].
    # At m=17: sig[17] = r[0], updates r[-f..-1]! Wait: r[0] is sig[17], so final sign is r[-1]!!
    # AHA!! At m=17, 17 - 17 = 0, so sig[17] = r[0], and win = r[-f .. -1], so final sign is r[-1]!
    # That means r[-1] is BIT 0 of 19-bit U_int, and ONLY r[-f .. -2] are erased!!
    return None


def build_div1_l3_v2(f=4, cap=36):
    c = Tape(cap)
    c.tag("MUL3_DELTA")
    k_ws = c.alloc(4)  # 22..25
    g_lo = list(range(15))
    q_ws = list(range(15, 22))
    r15, r16 = c.alloc(2)
    c.cx(g_lo[14], r15)
    c.cx(g_lo[14], r16)
    r_list = g_lo + [r15, r16]
    mul3_inplace(c, r_list, chunk=4)
    c.flip(r_list)
    plus(c, [ONE] + [None] * 16, r_list)

    c.tag("DIV1_L3")
    r17 = c.alloc()[0]
    c.cx(r_list[16], r17)
    r = {i: w for i, w in enumerate(r_list + [r17])}

    d8, d9 = c.alloc(2)
    c.x(d8)
    S_hi = q_ws + [d8, d9]
    sig = {}

    def add_diag(pos, top_pos):
        if pos < -f:
            return
        win = [r[p] for p in range(pos, top_pos + 1)]
        plus(c, [ONE] + [None] * (len(win) - 1), win)

    sig[0] = r[17]
    add_diag(6, 16)
    row(c, sig[0], [ONE] + q_ws + [ONE], [r[p] for p in range(6, 17)])
    _add_const_pm(c, sig[0], S_hi, -1, +1)

    sig[1] = r[16]
    add_diag(4, 15)
    row(c, sig[1], [ONE] + S_hi, [r[p] for p in range(5, 16)])
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)

    sig[2] = r[15]
    add_diag(2, 14)
    row(c, sig[2], S_hi, [r[p] for p in range(5, 15)])
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    c.x(sig[2])

    c.x(sig[2])
    for m in range(3, 18):
        sig[m] = r[17 - m]
        shift_S = 6 - m
        lo_raw = 8 - 2 * m
        lo = max(-f, lo_raw)
        diag_pos = 6 - 2 * m
        alloc_lo = min(lo, diag_pos) if diag_pos >= -f else lo
        for pos in range(-1, alloc_lo - 1, -1):
            if pos not in r:
                r[pos] = c.alloc()[0]
        if diag_pos >= -f:
            add_diag(diag_pos, 16 - m)

        def s_dig(p, m=m):
            if 1 <= p <= 9:
                return S_hi[p - 1]
            if p == 0:
                return sig[2]
            if -(m - 3) <= p <= -1:
                return sig[2 - p]
            if p == -(m - 2):
                return ONE
            return None

        win = [r[pos] for pos in range(lo, 17 - m)]
        src = [s_dig(pos - shift_S) for pos in range(lo, 17 - m)]
        cin = s_dig(lo - 1 - shift_S) if lo > lo_raw else None
        row(c, sig[m], src, win, cin)

    # r[-1] is the final sign bit (LSB of 19-bit U_int); erase ONLY r[-f .. -2]!
    c.tag("DIV1_L3_RES")
    at = len(c.ops)
    erased = [r[pos] for pos in range(-f, -1)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        for m in range(3, 18):
            shift_S = 6 - m
            lo_raw = 8 - 2 * m
            lo = max(-f, lo_raw)
            if lo >= -1:
                continue
            if -f <= 6 - 2 * m < -1:
                dwin = [r[p] for p in range(6 - 2 * m, -1)]
                if len(dwin) == 1:
                    c.x(dwin[0])
                elif len(dwin) == 2:
                    NW.fwd(c, [ONE, None], dwin, None)
                else:
                    NW.game_add(c, [ONE] + [None] * (len(dwin) - 1), dwin, None, {}, len(c.free))

            def s_dig(p, m=m):
                if 1 <= p <= 9:
                    return S_hi[p - 1]
                if p == 0:
                    return sig[2]
                if -(m - 3) <= p <= -1:
                    return sig[2 - p]
                if p == -(m - 2):
                    return ONE
                return None

            win = [r[pos] for pos in range(lo, -1)]
            src = [s_dig(pos - shift_S) for pos in range(lo, -1)]
            cin = s_dig(lo - 1 - shift_S) if lo > lo_raw else None
            s = sig[m]
            for w in win:
                c.xor(w, ONE, s)
            if len(win) == 1:
                c.xor(win[0], src[0], cin)
            elif len(win) == 2:
                NW.fwd(c, src, win, cin)
            else:
                NW.game_add(c, src, win, cin, {}, len(c.free))
            for w in win:
                c.xor(w, ONE, s)
        for w, bit in zip(erased, hm):
            c.z(w, bit)

    c.install(at, restore_low)
    c.free_(erased)
    c.x(sig[2])

    c.tag("RESTORE_Q")
    c.x(sig[2])
    plus(c, [sig[2]] + [None] * (len(S_hi) - 1), S_hi)
    c.x(sig[2])
    c.flip(S_hi)
    plus(c, [sig[1]] + [None] * (len(S_hi) - 1), S_hi)
    c.flip(S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    plus(c, [ONE] + [None] * (len(S_hi) - 1), S_hi)
    for w in S_hi:
        c.cx(sig[0], w)
    c.x(d8)
    c.free_([d8, d9])

    U_out = [r[pos] for pos in range(-1, 18)]  # 19 wires: r[-1] (LSB) .. r[17] (MSB sign)
    c.flip(U_out[:-1])
    return c, U_out


def bench_div1_l3():
    x = np.arange(4, 4 + 16384, dtype=np.int64)
    k, n, q_arr, d_arr, g_arr = inputx(x)
    results = []
    for f, cap in [(4, 36), (4, 37), (4, 38), (3, 36)]:
        try:
            c, U_out = build_div1_l3_v2(f=f, cap=cap)
        except Exception as e:
            print(f"DIV1_L3 f={f} Q={cap}: FAILED ({e})", flush=True)
            results.append(dict(f=f, cap=cap, error=str(e)))
            continue
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        st = c.summary()
        expect_U = div1_lambda3(g_arr, d_arr, f=f)
        sim = K.Sim(len(x), cap, seed=301 + f)
        sim.set_word(range(15), g_arr)
        sim.set_word(range(15, 22), q_arr - 128)
        sim.set_word(range(22, 26), k)
        before = sim.q.copy()
        sim.run(c.ops)
        got_U = sim.get_word(U_out, True)
        mism = int((got_U != expect_U).sum())
        assert mism == 0, f"DIV1_L3 f={f} mismatch: {mism} / {len(x)} ex={(got_U[got_U!=expect_U][:4], expect_U[got_U!=expect_U][:4])}"
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
        rec = dict(f=f, cap=cap, peak=c.peak, free_end=len(c.free), fwd=fw, rev=bw, total=fw + bw, stages=st, verified=len(x))
        results.append(rec)
        print(f"DIV1_L3(f={f}, Q={cap}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} stages={[(s[0], round(s[3],2), round(s[4],2)) for s in st]} [VERIFIED {len(x)}]", flush=True)
    return results


def test_l3_zero_oob_and_p2a_b9():
    """Verify full-domain oob=0 + lp_f=0 for L3_f4_f2=1_cub4/5 (via top bin adjustment only, u_bias=0),
    check P1_pade11_f5_b10_f2=2, and price DIV2_SHIFT(b=9, f2=2, Q=43/44)."""
    from reversible_bench import build_div2_shifted
    tg, to = load_refs()

    # Price the exact passing P2a_mobius_b9_f2=2 DIV2 block!
    x_t = np.arange(4, 4 + 16384, dtype=np.int64)
    k_t, _, q_t, d_t, g_t = inputx(x_t)
    s_dict_t, _ = M.div1(q_t, g_t)
    D_t = M.div2_dividend(s_dict_t, k_t * 0)
    div2_b9_res = []
    for cap in (42, 43, 44):
        try:
            c, D_w, q_w, div_lo_w, P_w = build_div2_shifted(9, f2=2, cap=cap, d_bits=18)
            fw = c.toffolis_exp()
            bw = c.toffolis_exp(c.rev(c.ops))
            sh = 17 - 9
            s_q = ((-D_t) + (1 << (sh - 1))) >> sh
            d_sc = (d_t << 9) + s_q
            expect_P = div2_shifted_mux(D_t, d_sc, 9, f2=2)
            sim = K.Sim(len(x_t), cap, seed=409)
            sim.set_word(D_w, D_t)
            sim.set_word(q_w, q_t - 128)
            sim.set_word(div_lo_w, d_sc & ((1 << 10) - 1))
            before = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(P_w, True), expect_P)
            assert not sim.q[c.free].any()
            sim.run(c.rev(c.ops))
            assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
            rec = dict(b_frac=9, f2=2, cap=cap, fwd=fw, rev=bw, total=fw + bw, verified=len(x_t))
            print(f"DIV2_SHIFT(b=9, f2=2, Q={cap}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} [VERIFIED {len(x_t)}]", flush=True)
            div2_b9_res.append(rec)
        except Exception as e:
            print(f"DIV2_SHIFT(b=9, f2=2, Q={cap}): FAILED ({e})", flush=True)
            div2_b9_res.append(dict(b_frac=9, f2=2, cap=cap, error=str(e)))

    def make_l3_clean(f1, cub_bits=5, f2=1, top_bump=24):
        nb = 1 << (cub_bits - 1)
        sh = 18 - (cub_bits - 1)
        mids = (np.arange(nb) + 0.5) / nb
        tab = np.rint(16.0 * (mids**3)).astype(np.int64)
        # Note: when P_c >= 2^18 (extreme positive tail), cubic is ~16; slightly larger top bin
        # keeps U = 2*P_c + 1 - cub strictly < 2^19 without shifting interior bins!
        # Wait: for P_c >= 2^18, (mag >> sh) == nb (1 extra index!). Use extra index tab_ext = top_bump!
        tab_full = np.append(tab, top_bump)

        def fn(x, k, q, d, g, code):
            U_int = div1_lambda3(g, d, f=f1)
            P = div2_3d_mux(U_int, d, f2=f2)
            P_c = P ^ np.array(code, dtype=np.int64)[np.maximum(0, k - 7)]
            mag = np.where(P_c < 0, ~P_c, P_c)
            idx = np.minimum(mag >> sh, nb)
            cub = np.where(P_c < 0, -tab_full[idx], tab_full[idx])
            U = 2 * P_c + 1 - cub
            return P_c, U
        return fn

    def make_p1_b10():
        from fit_pade_models import div1_linear
        def fn(x, k, q, d, g, code):
            D = div1_linear(g, d, f=5)
            b_frac = 10
            sh = 18 - b_frac
            shift_q = (3 * D + (1 << (sh - 1))) >> sh
            d_sc = (d << b_frac) - shift_q
            P = div2_shifted_mux(D, d_sc, b_frac, f2=2)
            P_c = P ^ np.array(code, dtype=np.int64)[np.maximum(0, k - 7)]
            U = 2 * P_c - 1
            return P_c, U
        return fn

    lp_out = [
        run_model_and_lp("L3_f4_f2=1_cub4_oob0", make_l3_clean(4, 4, 1, top_bump=24), tg, to),
        run_model_and_lp("L3_f4_f2=1_cub5_oob0", make_l3_clean(4, 5, 1, top_bump=24), tg, to),
        run_model_and_lp("P1_pade11_f5_b10_f2=2", make_p1_b10(), tg, to),
    ]
    return dict(div2_b9=div2_b9_res, lp=lp_out)


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    res["div1_l3"] = bench_div1_l3()
    res["lp_clean"] = test_l3_zero_oob_and_p2a_b9()
    res["elapsed_s"] = round(time.time() - t0, 2)
    (ROOT / "div1_l3_bench.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved div1_l3_bench.json in {res['elapsed_s']}s")
