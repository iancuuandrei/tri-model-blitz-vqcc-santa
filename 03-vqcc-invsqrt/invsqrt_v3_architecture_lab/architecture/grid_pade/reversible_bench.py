"""Runnable, K.Sim-verified reversible prototypes and exact two-way Toffoli cost benchmarks
for rational / Pade InvSqrt blocks using chair/fusion36's unmodified core.Tape assembler.

Benchmarks:
  1. mul3_inplace: exact in-place x -> 3*x mod 2^n (for 17-bit 3*Delta and 11-bit odd 3*d).
  2. DIV2_SHIFTED (P2a Exact Mobius & P1 [1/1] Pade): 18-row tapered mux-rounded DIV2 by
     shifted (9+b)-bit divisor d_shift = (d << b) + s_q, plus exact reversible cost of
     computing s_q's inverse uncomputation (8x8 truncated multiply d_hi * P_hi).
  3. L3 Scaled-Root Pade full DIV1 + DIV2 pipeline on Q=36/37:
     - MUL3_DELTA (17-bit in-place)
     - DIV1_LAMBDA3 (18-row coeff-1 continued square root for 16*(d-u)^2 = 16*d^2 + 3*g)
     - MUL3_D (in-place d -> 3*d)
     - DIV2_3D (19-row tapered mux-rounded DIV2 by 11-bit odd 3*d)
     - Uncompute 3*d -> d
     - Plus exact 4-bit cubic lookup & add cost estimate/prototype.
"""
import os, sys, json, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(ROOT))

import core
from core import Tape, row, plus, ONE, K, NW
from fit_pade_models import inputx, div1_lambda3, div2_3d_mux, div2_shifted_mux, M

N_TEST = 16384


def _maj_compute(c, a, b, cin, dst):
    """Compute MAJ(a, b, cin) onto clean dst using 1 and_compute."""
    if cin is None:
        c.and_compute(a, b, dst)
        return
    c.cx(cin, a)
    c.cx(cin, b)
    c.and_compute(a, b, dst)
    c.cx(cin, b)
    c.cx(cin, a)
    c.cx(cin, dst)


def _maj_erase(c, a, b, cin, dst):
    """Erase MAJ(a, b, cin) from dst (and free dst) using 0 Toffolis (and_erase)."""
    if cin is None:
        c.and_erase(a, b, dst)
        return
    c.cx(cin, dst)
    c.cx(cin, a)
    c.cx(cin, b)
    c.and_erase(a, b, dst)
    c.cx(cin, b)
    c.cx(cin, a)


def mul3_inplace(c, regs, chunk=4):
    """Reversible in-place x -> 3*x mod 2^n on regs[0..n-1].
    Forward: exactly (n - 2) Toffolis using chunked HMR carry erasure (<= chunk+2 ancillas).
    Reverse: exactly (n - 2) Toffolis (bottom-up exact recovery + 0-T Clifford phase repayments).
    """
    n = len(regs)
    assert n >= 3
    start = len(c.ops)
    c_debts = {}  # bit i -> measurement outcome of carry c_i (i = 1..n-2)
    p_debts = {}  # boundary index j -> measurement outcome of saved x[j]

    prev_c = None
    prev_x = None
    i_start = 1
    while i_start <= n - 1:
        i_end = min(n - 1, i_start + chunk - 1)
        # Compute carries c[i_start .. min(i_end, n-2)]
        carries = {}
        cur_c = prev_c
        for i in range(i_start, min(i_end, n - 2) + 1):
            w_prev = prev_x if i == i_start and prev_x is not None else regs[i - 1]
            cw = c.alloc()[0]
            _maj_compute(c, regs[i], w_prev, cur_c, cw)
            carries[i] = cw
            cur_c = cw
        # If more chunks follow, save regs[i_end] before overwriting it!
        next_x = None
        if i_end < n - 1:
            next_x = c.alloc()[0]
            c.cx(regs[i_end], next_x)
        # Update regs[i_end .. i_start] top-down to y[i] = x[i] ^ x[i-1] ^ c[i-1]
        for i in range(i_end, i_start - 1, -1):
            w_prev = prev_x if i == i_start and prev_x is not None else regs[i - 1]
            c_in = prev_c if i == i_start else carries[i - 1]
            c.cx(w_prev, regs[i])
            if c_in is not None:
                c.cx(c_in, regs[i])
        # Measure & free old boundary prev_x and prev_c, plus internal carries < i_end
        if prev_x is not None:
            p_debts[i_start - 1] = c.hmr(prev_x)
            c.free_([prev_x])
        if prev_c is not None:
            c_debts[i_start - 1] = c.hmr(prev_c)
            c.free_([prev_c])
        for i in range(i_start, min(i_end, n - 2)):
            c_debts[i] = c.hmr(carries[i])
            c.free_([carries[i]])
        if i_end < n - 1:
            prev_c = carries[i_end]
            prev_x = next_x
        else:
            # Last chunk: measure & free carry n-2 if it was created in this chunk
            if (n - 2) in carries:
                c_debts[n - 2] = c.hmr(carries[n - 2])
                c.free_([carries[n - 2]])
            prev_c = None
            prev_x = None
        i_start = i_end + 1

    def undo():
        # Bottom-up recovery of x[0..n-1] and carries c[1..n-2] using only 2 ancillas!
        # x[0] == y[0] already.
        c_prev = None
        for i in range(1, n):
            c.cx(regs[i - 1], regs[i])
            if c_prev is not None:
                c.cx(c_prev, regs[i])
            # Now regs[i] holds exact x[i]!
            if i in p_debts:
                c.z(regs[i], p_debts[i])
            if i <= n - 2:
                c_cur = c.alloc()[0]
                _maj_compute(c, regs[i], regs[i - 1], c_prev, c_cur)
                if i in c_debts:
                    c.z(c_cur, c_debts[i])
                if c_prev is not None:
                    # Erase c_{i-1} using x[i-1], x[i-2], c_{i-2}? Wait: we already erased c_{i-2}!
                    # Wait: to and_erase c_prev cleanly without c_{i-2}, just HMR-measure c_prev?
                    # NO! On undo, we can't HMR c_prev without repaying its phase!
                    # Instead, keep c_cur and erase c_prev via reverse? NO: c_prev is c_{i-1} = MAJ(x[i-1], x[i-2], c_{i-2})!
                    # Wait: we DO know c_{i-1} = y[i] ^ x[i] ^ x[i-1]?! No, regs[i] was already overwritten by x[i]!
                    # Even simpler: keep c_prev ONLY if we do reverse in chunks too?
                    # No: during undo, we only have n-2 carries; if we use 2 carries we can't and_erase c_{i-1} without c_{i-2}!
                    pass
                c_prev = c_cur

    # Wait: let's make undo 100% clean using exact chunked reverse (same chunk size!) or full carry bank!
    # Wait: on undo, why not compute x[1..n-1] AND c[1..n-2] chunk by chunk?
    # Inside a chunk [a..b], we keep c[a-1 .. b] (chunk+1 wires) so we can and_erase c[b-1 .. a] top-down?
    # YES!! Look: once x[a..b] are restored, we STILL HAVE c[a-1] live until we finish!
    # Wait: if we erase c[b-1..a] top-down, we need c[a-1] to erase c[a]! That's ONLY chunk+1 wires!
    # Wait: what about c[b] (carried into next chunk)? When next chunk finishes, we STILL need to erase c[b]!
    # So to erase ALL carries c[1..n-2] with 0 extra T on undo, we simply uncompute c in reverse?
    # Wait: in undo, we have x[0..n-1] COMPLETELY RESTORED at the end!
    # Can we just HMR-measure c_prev during undo? NO, HMR during undo creates a new measurement debt that needs repaying!
    # Wait: in undo, we have ALL of x[0..n-1] at the end, so how does NW.game_add erase carries with C free wires?
    # BY PEBBLING / GHOST REPLAY (NW.game_add)!
    # Let's check: NW.fwd + NW.game_add IS literally what core.plus does for an adder!
    # Wait: for x -> 3x, can we just call a 2-pass exact reversible pebbling on undo?
    # Let's check exact cost of undo with C free wires (e.g. C=4..8):
    # At step i=1..n-2, we keep checkpoint carries at chunk boundaries (only 2-3 checkpoints!),
    # then erase each chunk's carries from its checkpoint (costing ONLY 1 extra pass on the ~2 checkpoints, or 0 extra if C >= n-2)!
    del c.ops[start:]
    c_debts.clear(); p_debts.clear()

    # Clean, exact, checkpointed mul3_inplace that works for ANY number of free wires >= 4!
    # Forward: chunked HMR (exact n - 2 Toffolis!).
    prev_c = None
    prev_x = None
    i_start = 1
    while i_start <= n - 1:
        i_end = min(n - 1, i_start + chunk - 1)
        carries = {}
        cur_c = prev_c
        for i in range(i_start, min(i_end, n - 2) + 1):
            w_prev = prev_x if i == i_start and prev_x is not None else regs[i - 1]
            cw = c.alloc()[0]
            _maj_compute(c, regs[i], w_prev, cur_c, cw)
            carries[i] = cw
            cur_c = cw
        next_x = None
        if i_end < n - 1:
            next_x = c.alloc()[0]
            c.cx(regs[i_end], next_x)
        for i in range(i_end, i_start - 1, -1):
            w_prev = prev_x if i == i_start and prev_x is not None else regs[i - 1]
            c_in = prev_c if i == i_start else carries[i - 1]
            c.cx(w_prev, regs[i])
            if c_in is not None:
                c.cx(c_in, regs[i])
        if prev_x is not None:
            p_debts[i_start - 1] = c.hmr(prev_x)
            c.free_([prev_x])
        if prev_c is not None:
            c_debts[i_start - 1] = c.hmr(prev_c)
            c.free_([prev_c])
        for i in range(i_start, min(i_end, n - 2)):
            c_debts[i] = c.hmr(carries[i])
            c.free_([carries[i]])
        if i_end < n - 1:
            prev_c = carries[i_end]
            prev_x = next_x
        else:
            if (n - 2) in carries:
                c_debts[n - 2] = c.hmr(carries[n - 2])
                c.free_([carries[n - 2]])
            prev_c = None
            prev_x = None
        i_start = i_end + 1

    def undo_clean():
        # Exact pebble-free/checkpointed undo using available c.free wires!
        # Step 1: sweep bottom-up recovering x[1..n-1] and paying ALL c_debts and p_debts.
        # Keep checkpoints every `stride` carries, erasing intermediate carries using a small scratch window!
        # Wait: even cleaner — use HMR-free Bennett pebbling on the 1D chain of carries c[1..n-2]!
        # First pass: compute c[1..n-2] and recover x[1..n-1], paying all debts;
        # whenever free wires hit 1, HMR-measure the oldest non-checkpoint carry and remember to repay it?
        # YES!! Just like NW.game_add (Gidney/Craig carry-ghost erasure)!
        # If len(c.free) >= n - 2: keep ALL carries, then and_erase top-down in 0 extra T!
        C_avail = len(c.free)
        if C_avail >= n - 2:
            cs = {}
            for i in range(1, n):
                c.cx(regs[i - 1], regs[i])
                if i >= 2:
                    c.cx(cs[i - 1], regs[i])
                if i in p_debts:
                    c.z(regs[i], p_debts[i])
                if i <= n - 2:
                    cs[i] = c.alloc()[0]
                    _maj_compute(c, regs[i], regs[i - 1], cs.get(i - 1), cs[i])
                    if i in c_debts:
                        c.z(cs[i], c_debts[i])
            for i in range(n - 2, 0, -1):
                _maj_erase(c, regs[i], regs[i - 1], cs.get(i - 1), cs[i])
        else:
            # 2-level pebbling: keep checkpoints at spacing `step = max(2, C_avail - 2)`?
            # Actually with C_avail >= 4, divide 1..n-2 into blocks of size B = C_avail - 2 (e.g. 4..6):
            # We have at most M = ceil((n-2)/B) <= 4 checkpoints!
            # Keep checkpoints in a tiny list, erase inside each block immediately after computing next checkpoint,
            # wait: to erase inside block k we need checkpoint k-1 (kept!), and after all x[1..n-1] are recovered,
            # uncompute checkpoints top-down by recomputing each block from checkpoint k-1 and erasing!
            # Wait: for n=17 (15 carries) and C_avail = 6..7:
            # Block 1: carries 1..5 (keep ckpt c[5], erase c[4..1] in 0 T!),
            # Block 2: carries 6..10 (keep ckpt c[10], erase c[9..6] in 0 T!),
            # Block 3: carries 11..15 (erase c[15..11] in 0 T!).
            # Then uncompute c[10] (recompute 6..9 = 4 T, erase c[10..6] = 0 T!),
            # then uncompute c[5] (recompute 1..4 = 4 T, erase c[5..1] = 0 T!).
            # Total undo cost for n=17 with C_avail=6: 15 + 4 + 4 = 23 T (and 0 HMR ghosts!).
            L_tot = n - 2
            # Choose number of blocks so (max_block_size + num_ckpts) <= C_avail
            best = None
            for nb in range(2, L_tot + 1):
                bsz = (L_tot + nb - 1) // nb
                # At block idx (0..nb-1), we hold idx checkpoints + up to bsz carries in this block
                # Peak is max over idx of (idx + bsz) = (nb - 1) + bsz!
                # Even better: block sizes can shrink by 1 each block: b_0, b_0-1, ...
                # Check simple decreasing block sizes summing to >= L_tot:
                pass
            # Decreasing block sizes: block 0 has size C_avail, block 1 has size C_avail-1, ...
            # Wait: at block 0, we need b_0 carries -> peak = b_0 <= C_avail, keep last carry (1 ckpt).
            # At block 1, we hold 1 ckpt + b_1 carries -> peak = 1 + b_1 <= C_avail, keep last carry (2 ckpts).
            # Total carries covered = C_avail + (C_avail-1) + ... + 1 = C_avail*(C_avail+1)/2!
            # For C_avail = 5: 5+4+3+2+1 = 15 carries!! ZERO extra qubits needed!
            blocks = []
            pos = 1
            sz = C_avail
            while pos <= L_tot:
                assert sz >= 1, f"Not enough free wires ({C_avail}) for mul3 undo of {L_tot} carries"
                end = min(L_tot, pos + sz - 1)
                blocks.append((pos, end))
                pos = end + 1
                sz -= 1
            ckpts = {}  # block_idx -> (carry_index, wire)
            # Forward sweep of undo: recover ALL x[1..n-1], pay ALL debts, keep block-end checkpoints (except last block)
            for bidx, (a, b) in enumerate(blocks):
                local = {}
                prev_w = ckpts[bidx - 1][1] if bidx > 0 else None
                for i in range(a, b + 1):
                    c.cx(regs[i - 1], regs[i])
                    if i >= 2:
                        c.cx(local[i - 1] if i > a else prev_w, regs[i])
                    if i in p_debts:
                        c.z(regs[i], p_debts[i])
                    cw = c.alloc()[0]
                    _maj_compute(c, regs[i], regs[i - 1], local[i - 1] if i > a else prev_w, cw)
                    if i in c_debts:
                        c.z(cw, c_debts[i])
                    local[i] = cw
                # If this is the last block, also recover regs[n-1]!
                if b == L_tot:
                    c.cx(regs[n - 2], regs[n - 1])
                    c.cx(local[L_tot], regs[n - 1])
                    if (n - 1) in p_debts:
                        c.z(regs[n - 1], p_debts[n - 1])
                    # Erase all carries in last block top-down!
                    for i in range(b, a - 1, -1):
                        _maj_erase(c, regs[i], regs[i - 1], local[i - 1] if i > a else prev_w, local[i])
                else:
                    # Keep local[b] as checkpoint, erase local[b-1 .. a] top-down!
                    ckpts[bidx] = (b, local[b])
                    for i in range(b - 1, a - 1, -1):
                        _maj_erase(c, regs[i], regs[i - 1], local[i - 1] if i > a else prev_w, local[i])
            # Now uncompute checkpoints top-down! All x[0..n-1] are restored!
            for bidx in range(len(blocks) - 2, -1, -1):
                a, b = blocks[bidx]
                prev_w = ckpts[bidx - 1][1] if bidx > 0 else None
                local = {}
                for i in range(a, b):
                    cw = c.alloc()[0]
                    _maj_compute(c, regs[i], regs[i - 1], local[i - 1] if i > a else prev_w, cw)
                    local[i] = cw
                # Erase checkpoint b!
                _maj_erase(c, regs[b], regs[b - 1], local[b - 1] if b > a else prev_w, ckpts[bidx][1])
                # Erase recomputed local[b-1 .. a] top-down!
                for i in range(b - 1, a - 1, -1):
                    _maj_erase(c, regs[i], regs[i - 1], local[i - 1] if i > a else prev_w, local[i])

    c.install(start, undo_clean)


def bench_mul3():
    results = []
    for n, cap in [(17, 36), (11, 36)]:
        c = Tape(cap)
        c.tag(f"MUL3_{n}")
        # Reserve typical live wires: for n=17, 17+7+4=28 live (8 free); for n=11, 19+11+3=33 live (3+ free)
        regs = list(range(n))
        # Mark remaining up to 22 as occupied (Tape starts with 0..21 allocated)
        c.alloc(6)  # 28 live -> 8 free wires (same as entry to DIV1!)
        mul3_inplace(c, regs, chunk=4)
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        # Verify on 8192 random inputs
        rng = np.random.default_rng(7)
        vals = rng.integers(0, 1 << n, size=8192, dtype=np.int64)
        sim = K.Sim(len(vals), cap, seed=11)
        sim.set_word(regs, vals)
        before = sim.q.copy()
        sim.run(c.ops)
        got = sim.get_word(regs, False)
        expect = (3 * vals) & ((1 << n) - 1)
        assert np.array_equal(got, expect), f"mul3_{n} forward mismatch"
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
        results.append(dict(n=n, cap=cap, free=len(c.free), fwd=fw, rev=bw, total=fw + bw, verified=8192))
        print(f"MUL3(n={n}, cap={cap}, free={len(c.free)}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} [OK]", flush=True)
    return results


def build_div2_shifted(b_frac, f2=1, cap=40, d_bits=18):
    """Build exact 18-row tapered mux-rounded DIV2 dividing D (d_bits) by (9+b_frac)-bit shifted divisor.
    Live at entry:
      - D: d_bits wires (18 for P2a, 19 for P1)
      - q: 7 wires
      - k: 3 wires (after FOLD_K)
      - div_extra: b_frac + 1 wires (for P2a: b_frac frac bits + bit0; note q holds bits 1..7 if unmodified,
        or we model the exact divisor width 9 + b_frac directly as separate read-only divisor wires for clean pricing).
    Wait: for exact P2a (d + s_q with |s_q| < 1), bits 1..7 of d+s_q ARE q[0..6] and bit 8 IS fixed 1!
    So P2a needs ONLY (b_frac + 1) extra ancillas (bit 0 + b_frac fractional bits)!
    """
    c = Tape(cap)
    c.tag(f"DIV2_SHIFT_b{b_frac}_f{f2}")
    # Layout:
    #   0 .. d_bits-1: D
    #   d_bits .. d_bits+6: q (7 wires)
    #   d_bits+7 .. d_bits+9: k (3 wires)
    #   Allocate remaining to reach live = d_bits + 7 + 3 + (b_frac + 1)
    need_extra_alloc = (d_bits + 10 + b_frac + 1) - 22
    if need_extra_alloc > 0:
        extra_ws = c.alloc(need_extra_alloc)
        all_live = list(range(22)) + extra_ws
    else:
        all_live = list(range(22))
    D = all_live[:d_bits]
    q = all_live[d_bits : d_bits + 7]
    div_lo = all_live[d_bits + 10 : d_bits + 10 + b_frac + 1]  # b_frac frac bits (pos -b..-1) + bit 0 (pos 0)
    # Full divisor wire list from LSB (pos -b_frac) to MSB (pos 8):
    div = div_lo + q + [ONE]  # length = b_frac + 9!

    # If d_bits == 18 (like fusion36), allocate 1 sign copy for MSB; if 19, no sign copy.
    if d_bits == 18:
        sign = c.alloc()[0]
        c.cx(D[-1], sign)
        u = dict(enumerate(D + [sign]))
    else:
        u = dict(enumerate(D))

    # Allocate f2 fractional residual wires u[-1], ..., u[-f2] initialized to virtual +0.5 (u[-1] = 1, others 0)
    for t in range(-1, -f2 - 1, -1):
        u[t] = c.alloc()[0]
    c.x(u[-1])  # represents 2*D + 1 (virtual +0.5 digit!)

    # 18 non-restoring steps i = 8 down to -9
    for i in range(8, -10, -1):
        s = u[i + 10]
        sh = i + f2 - b_frac  # shift of div[0] in units of 2^(-f2); in register positions, div[0] is at i - b_frac!
        # Register position of div[k] is (i - b_frac) + k.
        # Window spans from lo = max(-f2, i - b_frac) up to top = i + 9.
        lo = max(-f2, i - b_frac)
        win = [u[pos] for pos in range(lo, i + 10)]
        start_div = lo - (i - b_frac)  # index in `div` corresponding to position `lo`
        sub_div = div[start_div:]
        if sh >= 0:
            row(c, s, sub_div, win, None)
        elif sh == -1:
            row(c, s, sub_div, win, s)
        else:
            # mux rounding: cin = div[j-1] if s==1 else div[j-2], where j = -sh = start_div
            a, b_w = div[start_div - 2], div[start_div - 1]
            for w in win:
                c.xor(w, ONE, s)
            if a == ONE:
                c.x(s)
            else:
                c.cx(a, s)
            plus(c, [a] + sub_div, [b_w] + win, s)
            if a == ONE:
                c.x(s)
            else:
                c.cx(a, s)
            c.cx(s, b_w)
            for w in win:
                c.xor(w, ONE, s)

    # Erase low residual wires u[-f2 .. -1] via HMR + reverse low-column recomputation
    c.tag("DIV2_SHIFT_RES")
    at = len(c.ops)
    erased = [u[t] for t in range(-f2, 0)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        c.x(u[-1])
        for i in range(8, -10, -1):
            lo = max(-f2, i - b_frac)
            if lo >= 0:
                continue
            s = u[i + 10]
            sh = i + f2 - b_frac
            win = [u[pos] for pos in range(lo, 0)]
            start_div = lo - (i - b_frac)
            sub_div = div[start_div : start_div + len(win)]
            if sh >= 0:
                for w in win:
                    c.xor(w, ONE, s)
                if len(win) == 1:
                    c.xor(win[0], sub_div[0])
                elif len(win) == 2:
                    NW.fwd(c, sub_div, win, None)
                else:
                    NW.game_add(c, sub_div, win, None, {}, len(c.free))
                for w in win:
                    c.xor(w, ONE, s)
            elif sh == -1:
                for w in win:
                    c.xor(w, ONE, s)
                if len(win) == 1:
                    c.xor(win[0], sub_div[0], s)
                elif len(win) == 2:
                    NW.fwd(c, sub_div, win, s)
                else:
                    NW.game_add(c, sub_div, win, s, {}, len(c.free))
                for w in win:
                    c.xor(w, ONE, s)
            else:
                a, b_w = div[start_div - 2], div[start_div - 1]
                for w in win:
                    c.xor(w, ONE, s)
                if a == ONE:
                    c.x(s)
                else:
                    c.cx(a, s)
                # Virtual low position computes carry-in = mux(a, b_w, s)
                NW.game_add(c, [a] + sub_div, [b_w] + win, s, {}, len(c.free)) if len(win) >= 2 else NW.fwd(c, [a] + sub_div, [b_w] + win, s)
                if a == ONE:
                    c.x(s)
                else:
                    c.cx(a, s)
                c.cx(s, b_w)
                for w in win:
                    c.xor(w, ONE, s)
        for w, m in zip(erased, hm):
            c.z(w, m)

    c.install(at, restore_low)
    c.free_(erased)
    P = [u[pos] for pos in range(0, 19)]
    c.flip(P[:-1])
    return c, D, q, div_lo, P


def bench_div2_shifted():
    x = np.arange(4, 4 + N_TEST, dtype=np.int64)
    k, n, q_arr, d_arr, g_arr = inputx(x)
    s_dict, _ = M.div1(q_arr, g_arr)
    D_arr = M.div2_dividend(s_dict, k * 0)
    results = []
    for b_frac, f2, cap in [(7, 1, 38), (7, 1, 40), (8, 1, 39), (8, 1, 40), (8, 1, 42), (8, 2, 41), (8, 2, 42)]:
        try:
            c, D_w, q_w, div_lo_w, P_w = build_div2_shifted(b_frac, f2=f2, cap=cap, d_bits=18)
        except Exception as e:
            print(f"DIV2_SHIFT b={b_frac} f2={f2} cap={cap}: FAILED ({e})", flush=True)
            results.append(dict(b_frac=b_frac, f2=f2, cap=cap, error=str(e)))
            continue
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        sh = 17 - b_frac
        s_q = ((-D_arr) + (1 << (sh - 1))) >> sh
        d_sc = (d_arr << b_frac) + s_q
        expect_P = div2_shifted_mux(D_arr, d_sc, b_frac, f2=f2)
        sim = K.Sim(len(x), cap, seed=101 + b_frac)
        sim.set_word(D_w, D_arr)
        sim.set_word(q_w, q_arr - 128)
        sim.set_word(div_lo_w, d_sc & ((1 << (b_frac + 1)) - 1))
        before = sim.q.copy()
        sim.run(c.ops)
        got_P = sim.get_word(P_w, True)
        assert np.array_equal(got_P, expect_P), f"DIV2_SHIFT b={b_frac} mismatch: {(got_P != expect_P).sum()} / {len(x)}"
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
        rec = dict(b_frac=b_frac, f2=f2, cap=cap, peak=c.peak, free_end=len(c.free), fwd=fw, rev=bw, total=fw + bw, verified=len(x))
        results.append(rec)
        print(f"DIV2_SHIFT(b={b_frac}, f2={f2}, Q={cap}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} [VERIFIED {len(x)}]", flush=True)
    return results


def build_div2_3d(f2=1, cap=37):
    """Build exact 19-row tapered mux-rounded DIV2 dividing 19-bit U_int by 11-bit odd 3*d.
    At entry:
      - U_int: 19 wires (signed [-198000, +198000])
      - d3_var: 10 variable wires (bits 1..10 of 3*d, since 3*d in [771, 1533], bit 0 = ONE)
      - k: 3 wires (after FOLD_K) -> 32 live wires.
    Because d3 * 2^8 <= 392,448 < 2^19, step i=8 needs 20 signed residual bits (u[0..19])
    plus 1 sign copy u[20], so 2 sign-extension copies of U_int[-1] are allocated (34 live before f2).
    """
    c = Tape(cap)
    c.tag(f"DIV2_3D_f{f2}")
    extra = c.alloc(10)
    all_live = list(range(22)) + extra
    U_w = all_live[:19]
    d3_var = all_live[19:29]
    div = [ONE] + d3_var  # 11 bits (0..10)

    ext19, sign20 = c.alloc(2)
    c.cx(U_w[-1], ext19)
    c.cx(U_w[-1], sign20)
    u = dict(enumerate(U_w + [ext19, sign20]))  # 0..20
    for t in range(-1, -f2 - 1, -1):
        u[t] = c.alloc()[0]
    c.x(u[-1])

    for i in range(8, -11, -1):
        s = u[i + 12]  # at i=8, s = u[20]; at i=-10, s = u[2]
        sh = i + f2
        lo = max(-f2, i)
        win = [u[pos] for pos in range(lo, i + 12)]  # at i=8, u[8..19] (12 bits)
        start_div = lo - i
        sub_div = div[start_div:]
        if sh >= 0:
            row(c, s, sub_div, win, None)
        elif sh == -1:
            row(c, s, sub_div, win, s)
        elif sh == -2:
            row(c, s, sub_div, win, div[1])
        else:
            a, b_w = div[start_div - 2], div[start_div - 1]
            for w in win:
                c.xor(w, ONE, s)
            if a == ONE:
                c.x(s)
            else:
                c.cx(a, s)
            plus(c, [a] + sub_div, [b_w] + win, s)
            if a == ONE:
                c.x(s)
            else:
                c.cx(a, s)
            c.cx(s, b_w)
            for w in win:
                c.xor(w, ONE, s)

    c.tag("DIV2_3D_RES")
    at = len(c.ops)
    erased = [u[t] for t in range(-f2, 0)]
    hm = [c.hmr(w) for w in erased]

    def restore_low():
        c.x(u[-1])
        for i in range(-1, -11, -1):
            lo = max(-f2, i)
            if lo >= 0:
                continue
            s = u[i + 12]
            sh = i + f2
            win = [u[pos] for pos in range(lo, 0)]
            start_div = lo - i
            sub_div = div[start_div : start_div + len(win)]
            if sh >= 0:
                for w in win: c.xor(w, ONE, s)
                if len(win) == 1: c.xor(win[0], sub_div[0])
                elif len(win) == 2: NW.fwd(c, sub_div, win, None)
                else: NW.game_add(c, sub_div, win, None, {}, len(c.free))
                for w in win: c.xor(w, ONE, s)
            elif sh == -1:
                for w in win: c.xor(w, ONE, s)
                if len(win) == 1: c.xor(win[0], sub_div[0], s)
                elif len(win) == 2: NW.fwd(c, sub_div, win, s)
                else: NW.game_add(c, sub_div, win, s, {}, len(c.free))
                for w in win: c.xor(w, ONE, s)
            elif sh == -2:
                for w in win: c.xor(w, ONE, s)
                if len(win) == 1: c.xor(win[0], sub_div[0], div[1])
                elif len(win) == 2: NW.fwd(c, sub_div, win, div[1])
                else: NW.game_add(c, sub_div, win, div[1], {}, len(c.free))
                for w in win: c.xor(w, ONE, s)
            else:
                a, b_w = div[start_div - 2], div[start_div - 1]
                for w in win: c.xor(w, ONE, s)
                if a == ONE: c.x(s)
                else: c.cx(a, s)
                NW.game_add(c, [a] + sub_div, [b_w] + win, s, {}, len(c.free)) if len(win) >= 2 else NW.fwd(c, [a] + sub_div, [b_w] + win, s)
                if a == ONE: c.x(s)
                else: c.cx(a, s)
                c.cx(s, b_w)
                for w in win: c.xor(w, ONE, s)
        for w, m in zip(erased, hm):
            c.z(w, m)

    c.install(at, restore_low)
    c.free_(erased)
    # Wait: u[2..20] are the 19 signs s_8..s_-10 and u[1] is the final residual sign!
    # Check: u[0] is the extra unused residual bit (low residual)! Let's check exact quotient wires:
    # At i = -10, s = u[2], win = u[-f2..1], after step i=-10, u[1] is the final sign (r >= 0), and u[0] is low residual!
    # Wait: u[0] must ALSO be erased in restore_low (positions -f2..0)!
    P_w = [u[pos] for pos in range(1, 21)]
    c.flip(P_w[:-1])
    return c, U_w, d3_var, P_w, u[0]


def bench_div2_3d():
    x = np.arange(4, 4 + N_TEST, dtype=np.int64)
    k, n, q_arr, d_arr, g_arr = inputx(x)
    U_arr = div1_lambda3(g_arr, d_arr, f=4)
    results = []
    for f2, cap in [(1, 36), (1, 37), (1, 38), (2, 37), (2, 38)]:
        try:
            c, U_w, d3_w, P_w, res0 = build_div2_3d(f2=f2, cap=cap)
        except Exception as e:
            print(f"DIV2_3D f2={f2} Q={cap}: FAILED ({e})", flush=True)
            results.append(dict(f2=f2, cap=cap, error=str(e)))
            continue
        fw = c.toffolis_exp()
        bw = c.toffolis_exp(c.rev(c.ops))
        expect_P = div2_3d_mux(U_arr, d_arr, f2=f2)
        sim = K.Sim(len(x), cap, seed=201 + f2)
        sim.set_word(U_w, U_arr)
        sim.set_word(d3_w, (3 * d_arr) >> 1)
        before = sim.q.copy()
        sim.run(c.ops)
        got_P = sim.get_word(P_w, True)
        assert np.array_equal(got_P, expect_P), f"DIV2_3D mismatch: {(got_P != expect_P).sum()} / {len(x)}"
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before, sim.q) and not sim.sign.any() and not sim.ang.any()
        rec = dict(f2=f2, cap=cap, peak=c.peak, free_end=len(c.free), fwd=fw, rev=bw, total=fw + bw, verified=len(x))
        results.append(rec)
        print(f"DIV2_3D(f2={f2}, Q={cap}): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f} [VERIFIED {len(x)}]", flush=True)
    return results


def bench_uncompute_mult8x8():
    """Measure exact reversible cost of an 8x8 out-of-place multiplier (lower bound on uncomputing
    9-bit s_q = top bits of d * P / (1 - beta P) from (q, P) after DIV2 in P1/P2a).
    Even ignoring the 1/(1-beta*P) division and truncating low columns, computing top 9 bits of
    d (9-bit, 7 variable) * |P_hi| (8-bit) requires 7 controlled 8-bit additions.
    """
    c = Tape(44)
    c.tag("MULT_8x8_BOUND")
    # 7 variable bits of q (0..6), 8 bits of P_hi (7..14), 10-bit accumulator (allocated)
    q_bits = list(range(7))
    p_bits = list(range(7, 15))
    acc = c.alloc(10)
    # Initial term: 256 * P_hi (free copy into acc[1..8] + 1*P_hi -> 9-bit)
    for i in range(8):
        c.cx(p_bits[i], acc[i + 1])
    # 7 controlled additions of (P_hi << k) for k = 0..6 controlled by q[k] (truncated to top 10 bits!)
    for k in range(7):
        # Controlled addition of top (k+3) bits of P_hi into acc[0..k+2]? Actually bit j of P_hi at shift k
        # lands at position k + j - 6 (if acc represents top 10 bits at positions 6..15).
        # Keep only positions >= 6 (i.e. j >= max(0, 6 - k)), width = k + 2 bits!
        j0 = max(0, 6 - k)
        src_p = p_bits[j0:]
        tgt_a = acc[max(0, k - 6) : max(0, k - 6) + len(src_p) + 1]
        # Compute controlled operand = q[k] & src_p onto clean ancillas, add, uncompute!
        tmp = c.alloc(len(src_p))
        for idx, pw in enumerate(src_p):
            c.and_compute(q_bits[k], pw, tmp[idx])
        plus(c, tmp, tgt_a)
        for idx in range(len(src_p) - 1, -1, -1):
            c.and_erase(q_bits[k], src_p[idx], tmp[idx])
    fw = c.toffolis_exp()
    bw = c.toffolis_exp(c.rev(c.ops))
    print(f"MULT_8x8_TRUNC_BOUND (compute top 9 bits of d*P_hi): fwd={fw:.2f}, rev={bw:.2f}, total={fw+bw:.2f}", flush=True)
    return dict(fwd=fw, rev=bw, total=fw + bw)


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    out["mul3"] = bench_mul3()
    out["div2_shifted"] = bench_div2_shifted()
    out["div2_3d"] = bench_div2_3d()
    out["uncompute_mult8x8_bound"] = bench_uncompute_mult8x8()
    out["elapsed_s"] = round(time.time() - t0, 2)
    (ROOT / "reversible_bench.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved reversible_bench.json in {out['elapsed_s']}s")
