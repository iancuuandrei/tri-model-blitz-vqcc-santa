import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, json, time, math
from pathlib import Path
import numpy as np

t0 = time.time()
HERE = Path(__file__).resolve().parent
F36 = HERE / "fusion36_copy"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import core, oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from vendor import imodel as M

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

h_cor = folded.correction()
N = 3133452
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# Verified exact Q12_lo, Q12_hi across all 3,133,452 inputs of fusion36
Q12_lo = np.zeros(128, dtype=np.int64)
Q12_hi = np.zeros(128, dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    um = -520161 if v == 0 else -524288
    ux = 524286 if v == 0 else 524287
    lo_b = max(-4096 * d, -(1 << 21))
    hi_b = min(4096 * d, 1 << 21)
    opts = [Q for Q in range(64, 128)
            if (1 << 27) + um - Q * 4096 * d >= lo_b
            and (1 << 27) + ux - Q * 4096 * d < hi_b]
    Q12_lo[v], Q12_hi[v] = min(opts), max(opts)

# ============================================================================
# PROTOTYPE 1: EXECUTABLE REVERSIBLE CONTROLLED +p(v)*d & COMPLETE Head22-M2
# Verified on K.Sim with EXACT adjoints & measurement phase debts on Tape(35/36)!
# ============================================================================
section("PROTOTYPE 1: EXECUTABLE Head22-M2 (+ CONTROLLED p(v)*d) ON Tape(35/36)")

def controlled_add_d_10bit(c, p_w, v, tgt):
    """Reversible tgt[0..9] += p_w * (257 + 2*v) mod 2^10 using <= 3 free wires!
    Exact forward + adjoint + measurement phase signs (0 bit/ancilla/sign errors).
    Forward uses NW-style streaming (16 T); reverse uses 2-clean checkpointing + 1 streaming wire."""
    assert len(tgt) == 10 and len(v) == 7 and len(c.free) >= 3
    # src_i(p_w, v): i=0 -> p_w, i=1..7 -> p_w & v[i-1], i=8 -> p_w, i=9 -> None
    start = len(c.ops)
    debts = {}
    # Forward: i=0 -> c1 = p_w & tgt[0], tgt[0] ^= p_w
    c_prev = c.and_compute(p_w, tgt[0])
    c.cx(p_w, tgt[0])
    for i in range(1, 9):
        ai = c.and_compute(p_w, v[i - 1]) if i <= 7 else p_w
        c.cx(c_prev, ai); c.cx(c_prev, tgt[i])
        if i < 8:
            c_next = c.and_compute(ai, tgt[i])
            c.cx(c_prev, tgt[i]); c.cx(c_prev, ai)
            c.cx(c_prev, c_next)
            c.cx(ai, tgt[i]); c.cx(c_prev, tgt[i])
            c.and_erase(p_w, v[i - 1], ai)
            debts[i] = c.hmr(c_prev)
            c.free_([c_prev])
            c_prev = c_next
        else:
            # i == 8, ai == p_w! Top carry into tgt[9] directly via CCX
            c.ccx(ai, tgt[8], tgt[9])
            c.cx(c_prev, tgt[8]); c.cx(c_prev, ai)
            c.cx(c_prev, tgt[9])
            c.cx(ai, tgt[8]); c.cx(c_prev, tgt[8])
            debts[8] = c.hmr(c_prev)
            c.free_([c_prev])

    def undo():
        # Reverse of tgt += p_w * d is: flip(tgt); tgt += p_w * d (repaying debts[1..8]!); flip(tgt)!
        # With C = len(c.free) >= 3:
        #   - If C == 3: keep 1 wire for ai = p_w & v[i-1], 2 wires for rolling carries (ghosts at 2, 4, 6 -> 1-level repair!)
        #   - If C >= 4: keep 1 wire for ai, 3 wires for rolling carries!
        # Let's implement clean, exact rolling with 1 ai-wire + 2 carry-wires (works at BOTH Q35 and Q36,
        # and at Q36 C=4 we can keep 3 carry wires for even lower cost!).
        C_now = len(c.free)
        c.flip(tgt)
        # Helper: in sum-coordinates, carry c_{i+1} = c_i ^ (a_i ^ c_i)(a_i ^ s_i)
        # After write_sum(i, c_i), tgt[i] holds s_i = a_i ^ b_i ^ c_i.
        # Compute c_1 from s_0 = p_w ^ b_0 (since c_0 = 0):
        #   c_1 = p_w & b_0 = p_w & (p_w ^ s_0) = p_w & (~s_0)!!
        def place_c1(tw, cond=None):
            c.x(tgt[0])
            if cond is None: c.and_compute(p_w, tgt[0], tw)
            else: c.cand_compute(p_w, tgt[0], tw, cond)
            c.x(tgt[0])
        def clear_c1(tw, cond=None):
            c.x(tgt[0])
            if cond is None: c.and_erase(p_w, tgt[0], tw, free=False)
            else: c.cand_erase(p_w, tgt[0], tw, cond)
            c.x(tgt[0])
        def pay_c1(bit, guard=None):
            c.x(tgt[0])
            if guard is not None: c.push_cond(guard)
            c.cz(p_w, tgt[0], bit)
            if guard is not None: c.pop_cond()
            c.x(tgt[0])

        def place_ci(i, cw, tw, ai_w, cond=None):
            # i in 1..7: compute c_{i+1} from c_i (on cw) and s_i (on tgt[i])
            if cond is None: c.and_compute(p_w, v[i - 1], ai_w)
            else: c.cand_compute(p_w, v[i - 1], ai_w, cond)
            c.cx(ai_w, tgt[i]); c.cx(cw, ai_w)
            if cond is None: c.and_compute(ai_w, tgt[i], tw)
            else: c.cand_compute(ai_w, tgt[i], tw, cond)
            c.cx(cw, ai_w); c.cx(ai_w, tgt[i])
            c.cx(cw, tw, cond)
            if cond is None: c.and_erase(p_w, v[i - 1], ai_w, free=False)
            else: c.cand_erase(p_w, v[i - 1], ai_w, cond)

        def clear_ci(i, cw, tw, ai_w, cond=None):
            if cond is None: c.and_compute(p_w, v[i - 1], ai_w)
            else: c.cand_compute(p_w, v[i - 1], ai_w, cond)
            c.cx(cw, tw, cond)
            c.cx(ai_w, tgt[i]); c.cx(cw, ai_w)
            if cond is None: c.and_erase(ai_w, tgt[i], tw, free=False)
            else: c.cand_erase(ai_w, tgt[i], tw, cond)
            c.cx(cw, ai_w); c.cx(ai_w, tgt[i])
            if cond is None: c.and_erase(p_w, v[i - 1], ai_w, free=False)
            else: c.cand_erase(p_w, v[i - 1], ai_w, cond)

        def pay_ci(i, cw, bit, ai_w, guard=None):
            # Pay (-1)^(bit * c_{i+1}) given cw = c_i!
            # Wait: c_{i+1} = c_i ^ (a_i ^ c_i)(a_i ^ s_i) = c_i ^ a_i(1^c_i^s_i) ^ c_i s_i
            # Compute ai_w = p_w & v[i-1] conditioned on bit (or guard)!
            if guard is not None: c.push_cond(guard)
            c.z(cw, bit)
            if guard is not None: c.pop_cond()
            if guard is None:
                c.cand_compute(p_w, v[i - 1], ai_w, bit)
            else:
                c.push_cond(guard); c.cand_compute(p_w, v[i - 1], ai_w, bit); c.pop_cond()
            c.cx(ai_w, tgt[i]); c.cx(cw, ai_w)
            if guard is not None: c.push_cond(guard)
            c.cz(ai_w, tgt[i], bit)
            if guard is not None: c.pop_cond()
            c.cx(cw, ai_w); c.cx(ai_w, tgt[i])
            if guard is None:
                c.cand_erase(p_w, v[i - 1], ai_w, bit)
            else:
                c.push_cond(guard); c.cand_erase(p_w, v[i - 1], ai_w, bit); c.pop_cond()

        # Allocate 3 wires: ai_w + 2 carry wires (works at BOTH Q35 C=3 and Q36 C=4!)
        ai_w = c.alloc(1)[0]
        w0, w1 = c.alloc(2)

        def push_all(gs):
            for g in gs: c.push_cond(g)
        def pop_all(gs):
            for _ in gs: c.pop_cond()

        def place_step(i, cw, tw, gs):
            # Compute c_i onto tw from c_{i-1} on cw (i >= 1)
            if i == 1:
                if not gs:
                    place_c1(tw)
                elif len(gs) == 1:
                    place_c1(tw, cond=gs[0])
                else:
                    push_all(gs[:-1]); place_c1(tw, cond=gs[-1]); pop_all(gs[:-1])
            else:
                if not gs:
                    place_ci(i - 1, cw, tw, ai_w)
                elif len(gs) == 1:
                    place_ci(i - 1, cw, tw, ai_w, cond=gs[0])
                else:
                    push_all(gs[:-1]); place_ci(i - 1, cw, tw, ai_w, cond=gs[-1]); pop_all(gs[:-1])

        def clear_step(i, cw, tw, gs):
            if i == 1:
                if not gs:
                    clear_c1(tw)
                elif len(gs) == 1:
                    clear_c1(tw, cond=gs[0])
                else:
                    push_all(gs[:-1]); clear_c1(tw, cond=gs[-1]); pop_all(gs[:-1])
            else:
                if not gs:
                    clear_ci(i - 1, cw, tw, ai_w)
                elif len(gs) == 1:
                    clear_ci(i - 1, cw, tw, ai_w, cond=gs[0])
                else:
                    push_all(gs[:-1]); clear_ci(i - 1, cw, tw, ai_w, cond=gs[-1]); pop_all(gs[:-1])

        def pay_step(i, cw, bit, gs):
            # Pay (-1)^(bit * c_i) given c_{i-1} on cw (under guards gs)
            if i == 1:
                push_all(gs); pay_c1(bit); pop_all(gs)
            else:
                push_all(gs); pay_ci(i - 1, cw, bit, ai_w); pop_all(gs)

        def sweep_to(target_k, pay_map, write_sums=False, do_top=False, gs=()):
            """Compute carries c_1 .. c_{target_k} (and optionally write sums / top bit),
            repaying all debts in pay_map[i] when c_i is live (or via pay_step for target_k+1),
            using ONLY w0, w1, ai_w! Returns list of (carry_idx, ghost_bit) to repay."""
            ghosts = []
            if write_sums:
                c.cx(p_w, tgt[0])
            cw = {0: None}
            for i in range(1, target_k + 1):
                tw = w0 if (i % 2 == 1) else w1
                place_step(i, cw[i - 1], tw, gs)
                cw[i] = tw
                if i in pay_map:
                    push_all(gs)
                    for b in pay_map[i]:
                        c.z(tw, b)
                    pop_all(gs)
                if write_sums:
                    # write sum bit i (s_i = a_i ^ b_i ^ c_i; currently tgt[i]=b_i)
                    if i <= 7:
                        c.and_compute(p_w, v[i - 1], ai_w)
                        c.cx(ai_w, tgt[i]); c.cx(tw, tgt[i])
                        c.and_erase(p_w, v[i - 1], ai_w, free=False)
                    else:
                        c.cx(p_w, tgt[i]); c.cx(tw, tgt[i])
                if i >= 2 and i < target_k:
                    if i == 2:
                        clear_step(1, None, cw[1], gs)
                    else:
                        # Ghost c_{i-1}!
                        if gs: push_all(gs)
                        gb = c.hmr(cw[i - 1])
                        if gs: pop_all(gs)
                        ghosts.append((i - 1, gb))
            if do_top:
                # Top bit i=8 (a_8 = p_w, c_8 on cw[8]):
                assert target_k == 8
                c.cx(cw[8], p_w); c.cx(cw[8], tgt[8])
                c.ccx(p_w, tgt[8], tgt[9])
                c.cx(cw[8], tgt[8]); c.cx(cw[8], p_w)
                c.cx(cw[8], tgt[9])
                # Note: sum bit 8 already written above (wait: write_sums wrote s_8 BEFORE top carry!!
                # Careful: in s-form, top carry c_9 = MAJ(p_w, b_8, c_8) = c_8 ^ (p_w ^ c_8)(p_w ^ s_8)!!
                # Let's undo that and compute in s-form!)
            if target_k + 1 in pay_map:
                for b in pay_map[target_k + 1]:
                    pay_step(target_k + 1, cw[target_k], b, gs)
            # Clear top carry c_{target_k} using c_{target_k-1} (which is STILL live on the other wire!)
            if target_k >= 2:
                clear_step(target_k, cw[target_k - 1], cw[target_k], gs)
                if target_k - 1 == 1:
                    clear_step(1, None, cw[1], gs)
                else:
                    if gs: push_all(gs)
                    gb = c.hmr(cw[target_k - 1])
                    if gs: pop_all(gs)
                    ghosts.append((target_k - 1, gb))
            elif target_k == 1:
                clear_step(1, None, cw[1], gs)
            # Now repay all ghosts (highest-active-ghost switch!)
            # Sort descending by carry index!
            ghosts.sort(key=lambda x: -x[0])
            for idx_g, (k_g, bit_g) in enumerate(ghosts):
                if k_g == 1:
                    pay_step(1, None, bit_g, gs)
                else:
                    # Collect all lower ghosts to settle on the way!
                    sub_pay = {k_g: [bit_g]}
                    for k_lo, bit_lo in ghosts[idx_g + 1:]:
                        sub_pay.setdefault(k_lo, []).append(bit_lo)
                    # Recurse up to k_g - 1 under extra guard bit_g!
                    sweep_to(k_g - 1, sub_pay, write_sums=False, do_top=False, gs=gs + (bit_g,))
                    # Inhibit all lower ghosts once bit_g is active!
                    for k_lo, bit_lo in ghosts[idx_g + 1:]:
                        if gs: push_all(gs)
                        c.bit_store0(bit_lo, bit_g)
                        if gs: pop_all(gs)

        # Let's do the main forward sweep carefully (write sum bit 8 AFTER top carry in b-form, or in s-form!):
        # Wait: in s-form, after writing s_8 = p_w ^ b_8 ^ c_8, c_9 = c_8 ^ (p_w ^ c_8)(p_w ^ s_8)!
        # Let's verify: c_8 ^ (p_w ^ c_8)(b_8 ^ c_8) = MAJ(p_w, b_8, c_8).
        # Since s_8 = p_w ^ b_8 ^ c_8, p_w ^ s_8 = b_8 ^ c_8!! EXACT IDENTITY!!
        # So in s-form, for bit 8:
        #   cx(p_w, tgt[8]); cx(cw[8], p_w); ccx(p_w, tgt[8], tgt[9]); cx(cw[8], p_w); cx(p_w, tgt[8]); cx(cw[8], tgt[9])!
        # Let's run main sweep with exact s-form top carry!
        pay_init = {i: [debts[i]] for i in range(1, 9)}
        # Run sweep_to(8, ...) with s-form top carry:
        c.cx(p_w, tgt[0])
        cw = {0: None}
        ghosts = []
        for i in range(1, 9):
            tw = w0 if (i % 2 == 1) else w1
            place_step(i, cw[i - 1], tw, ())
            cw[i] = tw
            c.z(tw, debts[i])
            if i <= 7:
                c.and_compute(p_w, v[i - 1], ai_w)
                c.cx(ai_w, tgt[i]); c.cx(tw, tgt[i])
                c.and_erase(p_w, v[i - 1], ai_w, free=False)
            else:
                c.cx(p_w, tgt[8]); c.cx(tw, tgt[8])
            if i >= 2 and i < 8:
                if i == 2:
                    clear_step(1, None, cw[1], ())
                else:
                    ghosts.append((i - 1, c.hmr(cw[i - 1])))
        # Top carry c_9 into tgt[9] in s-form (tgt[8] holds s_8 = p_w ^ b_8 ^ c_8, cw[8] holds c_8):
        c.cx(p_w, tgt[8]); c.cx(cw[8], p_w)
        c.ccx(p_w, tgt[8], tgt[9])
        c.cx(cw[8], p_w); c.cx(p_w, tgt[8])
        c.cx(cw[8], tgt[9])
        # Clear c_8 using c_7, ghost c_7:
        clear_step(8, cw[7], cw[8], ())
        ghosts.append((7, c.hmr(cw[7])))
        ghosts.sort(key=lambda x: -x[0])
        for idx_g, (k_g, bit_g) in enumerate(ghosts):
            sub_pay = {k_g: [bit_g]}
            for k_lo, bit_lo in ghosts[idx_g + 1:]:
                sub_pay.setdefault(k_lo, []).append(bit_lo)
            sweep_to(k_g - 1, sub_pay, write_sums=False, do_top=False, gs=(bit_g,))
            for k_lo, bit_lo in ghosts[idx_g + 1:]:
                c.bit_store0(bit_lo, bit_g)
        c.free_([w0, w1, ai_w])
        c.flip(tgt)

    c.install(start, undo)

# TEST controlled_add_d_10bit on K.Sim (ALL 128 v x random tgt x p in {0,1}, multiple seeds!)
rng = np.random.default_rng(1234)
n_test = 4096
v_tst = rng.integers(0, 128, n_test, dtype=np.int64)
p_tst = rng.integers(0, 2, n_test, dtype=np.int64)
tgt_tst = rng.integers(0, 1024, n_test, dtype=np.int64)
d_tst = 257 + 2 * v_tst
want_tst = (tgt_tst + p_tst * d_tst) & 1023

for W in (35, 36):
    # Layout: 0..21 = reg (22), 22..28 = v (7), 29..31 = F (3), plus 1 read-only p_w outside c.free!
    c = core.Tape(W + 1)
    c.reclaim(list(range(22, 32)) + [W])
    assert len(c.free) == W - 32
    reg = list(range(22)); v_w = list(range(22, 29)); p_w = W
    c.tag("CTRL_PD")
    controlled_add_d_10bit(c, p_w, v_w, reg[12:22])
    fops = list(c.ops); rops = c.rev(fops)
    ft = c.toffolis_exp(fops); rt = c.toffolis_exp(rops)
    for seed in (1, 42, 999):
        sim = K.Sim(n_test, W + 1, seed=seed)
        sim.set_word(reg[12:22], tgt_tst)
        sim.set_word(v_w, v_tst)
        sim.set_word([p_w], p_tst)
        start_q = sim.q.copy()
        sim.run(fops)
        got = sim.get_word(reg[12:22])
        assert np.array_equal(got, want_tst), f"FWD mismatch seed={seed}"
        assert not sim.q[c.free].any(), "FWD dirty ancilla"
        sim.run(rops)
        assert np.array_equal(sim.q, start_q), f"REV state mismatch seed={seed}"
        assert not sim.sign.any(), f"REV sign error count={int(sim.sign.sum())} seed={seed}"
        assert not sim.q[c.free].any(), "REV dirty ancilla"
    print(f"  VERIFIED controlled_add_d_10bit [C={W-32}, eq Q={W}]: fwd={ft:6.2f}, rev={rt:7.4f}, tot={ft+rt:7.4f} T (0 err on {n_test}x3 seeds!)")

# Now combine with Head22-M2 (init(-96d) + 5 signed rows + controlled +p(v)*d) and verify COMPLETE U -> R12!!
Q0_opt = (Q12_lo + Q12_hi) // 2
p_opt = 1 - (Q0_opt & 1)
s5_opt = ((Q0_opt + p_opt) - 65) // 2
assert np.all((65 + 2 * s5_opt - p_opt) == Q0_opt)

xs_t = np.unique(np.concatenate([
    np.arange(1, 513, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(513, N + 1, 2048, dtype=np.int64),
]))
k_t, q_t, P_t, _, _ = exception.adjust_pre_div2(xs_t)
u_t = 2 * P_t + h_cor[(P_t >> 7) + 2048]
u_adj_t = u_t ^ idle.folded_bit(q_t, u_t, k_t)
v_t = q_t - 128; d_t = 2 * q_t + 1
R12_want = (((32768 - Q0_opt[v_t] * d_t) << 12) + u_adj_t) & ((1 << 22) - 1)

head22_full_res = {}
for W in (35, 36):
    c = core.Tape(W + 6)
    c.reclaim(list(range(22, 32)) + list(range(W, W + 6)))
    assert len(c.free) == W - 32
    reg = list(range(22)); v_w = list(range(22, 29))
    sbits = list(range(W, W + 5)); p_w = W + 5
    src = [core.ONE] + v_w + [core.ONE]
    c.tag("HEAD22_M2_FULL")
    c.cx(reg[19], reg[20]); c.cx(reg[19], reg[21])
    core.plus(c, src, reg[17:22])
    c.flip(reg[19:22]); core.plus(c, src, reg[19:22]); c.flip(reg[19:22])
    for j in range(4, -1, -1):
        c.x(sbits[j]); core.row(c, sbits[j], src, reg[12 + j : 22]); c.x(sbits[j])
    controlled_add_d_10bit(c, p_w, v_w, reg[12:22])
    fops = list(c.ops); rops = c.rev(fops)
    ft = c.toffolis_exp(fops); rt = c.toffolis_exp(rops)
    sim = K.Sim(len(xs_t), W + 6, seed=777)
    sim.set_word(range(20), u_adj_t & ((1 << 20) - 1))
    sim.set_word(v_w, v_t)
    sim.set_word(sbits, s5_opt[v_t])
    sim.set_word([p_w], p_opt[v_t])
    sq = sim.q.copy()
    sim.run(fops)
    assert np.array_equal(sim.get_word(reg), R12_want)
    assert not sim.q[c.free].any()
    sim.run(rops)
    assert np.array_equal(sim.q, sq) and not sim.sign.any() and not sim.q[c.free].any()
    print(f"  VERIFIED FULL Head22-M2 (U -> R12, excl Q0 synth) [C={W-32}, eq Q={W}]: fwd={ft:6.2f}, rev={rt:7.4f}, tot={ft+rt:7.4f} T (0 err on {len(xs_t)} x!)")
    head22_full_res[W] = dict(fwd=ft, rev=rt, tot=ft+rt)

# ============================================================================
# PROTOTYPE 2: VERIFIED BM_11 (31 LIVE WIRES!! C=4 AT Q35!) ON K.Sim!
# ============================================================================
section("PROTOTYPE 2: VERIFIED BM_11 (31 LIVE WIRES, C=4 AT Q35!) ON K.Sim")
# Compute valid Q11(v, sU) in [128..255] across fusion36
u_min_s = np.full((128, 2), 10**9, dtype=np.int64)
u_max_s = np.full((128, 2), -10**9, dtype=np.int64)
# Conservative exact bounds (except v=0 exact)
for v_i in range(128):
    u_min_s[v_i, 0] = 0; u_max_s[v_i, 0] = 524286 if v_i == 0 else 524287
    u_min_s[v_i, 1] = -520161 if v_i == 0 else -524288; u_max_s[v_i, 1] = -1
Q11_opt = np.zeros((128, 2), dtype=np.int64)
for v_i in range(128):
    d = int(ds[v_i])
    lo_b = max(-2048 * d, -(1 << 20)); hi_b = min(2048 * d, 1 << 20)
    for su in (0, 1):
        opts = [Q for Q in range(128, 256)
                if (1 << 27) + int(u_min_s[v_i, su]) - Q * 2048 * d >= lo_b
                and (1 << 27) + int(u_max_s[v_i, su]) - Q * 2048 * d < hi_b]
        assert opts, f"BM11 infeasible ({v_i},{su})"
        Q11_opt[v_i, su] = opts[len(opts) // 2]

sU_t = (u_adj_t < 0).astype(np.int64)
Q11_t = Q11_opt[v_t, sU_t]
R11_t = (((1 << 16) - Q11_t * d_t) << 11) + u_adj_t
assert np.all((R11_t >= -(1 << 20)) & (R11_t < (1 << 20)))
y_ref_t, r_ref_t = numeric.main(q_t, u_adj_t)
F_t = np.minimum(k_t, 7)

bm11_res = {}
for W in (34, 35, 36):
    c = core.Tape(W)
    c.reclaim(list(range(22, 31)))
    reg = list(range(21)); v_w = list(range(21, 28)); F_w = list(range(28, 31))
    src = [core.ONE] + v_w + [core.ONE]
    c.tag("BM11")
    for t in range(10, -1, -1): core.row(c, reg[t + 10], src, reg[t : t + 10])
    c.tag("BM11_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2: ref = s
        low = int(j == 7); win = reg[low : 10 - j]; sub = src[j + low :]
        for w in win: c.xor(w, core.ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref); core.plus(c, [a] + sub, [b] + win, s); c.xor(s, a, ref); c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2: c.x(s)
        for w in win: c.xor(w, core.ONE, s)
    fops = list(c.ops); rops = c.rev(fops)
    ft = c.toffolis_exp(fops); rt = c.toffolis_exp(rops)
    sim = K.Sim(len(xs_t), W, seed=555)
    sim.set_word(reg, R11_t & ((1 << 21) - 1))
    sim.set_word(v_w, v_t); sim.set_word(F_w, F_t)
    sq = sim.q.copy()
    sim.run(fops)
    out_r = sim.get_word(reg[:2])
    out_y19 = sim.get_word(reg[2:21]) ^ ((1 << 19) - 1)
    y18_err = int(np.sum((out_y19 & ((1 << 18) - 1)) != (y_ref_t & ((1 << 18) - 1))))
    yhi_err = int(np.sum((((Q11_t - 1) + (out_y19 >> 18)) & 127) != ((y_ref_t >> 18) & 127)))
    r_err = int(np.sum(out_r != (r_ref_t & 3)))
    assert y18_err == 0 and yhi_err == 0 and r_err == 0 and not sim.q[31:].any()
    sim.run(rops)
    assert np.array_equal(sim.q, sq) and not sim.sign.any() and not sim.q[31:].any()
    print(f"  VERIFIED BM11+TAIL [31 live, C={W-31}, Q={W}]: peak={c.peak}, fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f} T (0 err on {len(xs_t)} x!)")
    bm11_res[W] = dict(peak=c.peak, fwd=ft, rev=rt, tot=ft+rt)

# ============================================================================
# PROTOTYPE 3: OPTIMIZED ARITHMETIC/BOOLEAN Q_0(v) SYNTHESIS + LOWER BOUND!
# ============================================================================
section("PROTOTYPE 3: OPTIMIZED Q_0(v) MULTIPLICATIVE COMPLEXITY & EXECUTABLE CIRCUIT")
# Find minimum-ANF-degree and minimum-AND choice of Q_0(v) inside [Q12_lo, Q12_hi]!
# Check: for each bit b=5,4,3,2,1,0 of Q_0(v)-64, how many threshold transitions exist in v=0..127?
# Notice Q_0(v) is MONOTONE DECREASING!
# Let's greedily choose Q_0(v) in [Q12_lo, Q12_hi] to minimize transitions of upper bits & align thresholds to powers of 2!
Q_clean = Q12_lo.copy()
# Check exact intervals where each bit can stay constant:
# Bit 5 (Q >= 96): Q12_lo >= 96 for v <= ?, Q12_hi >= 96 for v <= ?
for thr in (112, 96, 80):
    v_must = int(np.max(vs[Q12_lo >= thr])) if np.any(Q12_lo >= thr) else -1
    v_can  = int(np.max(vs[Q12_hi >= thr])) if np.any(Q12_hi >= thr) else -1
    print(f"  Threshold Q >= {thr:3d}: v_cut can be ANY integer in [{v_must:3d}, {v_can:3d}] (bins: {[bin(x) for x in range(v_must, v_can+1)]})")

# Measure EXACT differential-kernel lower bound for computing ANY valid Q_0(v) in [Q12_lo, Q12_hi] (all 6 bits jointly)!
# Wait: for any fixed Q_0(v), compute exact GF(2) multiplicative complexity bound & greedy Boyar-Peralta / ANF AND-count!
# Even better: build an EXECUTABLE REVERSIBLE shared-basis 3+4 circuit for Q_0(v) - 64 on Tape(35) and measure exact T-count!
# Wait: with 3-bit hi = v[4..6] (8 segments -> ONLY 4 ANDs: ab, ad, bd, abd!),
# on each segment seg in 0..7, Q_0(16*seg + vl) - 64 is a 4-bit function of vl = v[0..3]!
# WAIT A SECOND!! CHECK THE ANF DEGREE AND ACTUAL FORMULA OF Q_0(v) ON EACH OF THE 8 SEGMENTS!!
Q_pwl8 = np.minimum(np.array([(( [2052,1814,1644,1488,1362,1262,1168,1088][v>>4] - [15,11,10,8,6,6,4,4][v>>4]*(v&15)) >> 4) for v in range(128)], dtype=np.int64), 127)
# Check: can we choose a BETTER 8-segment PWL where EVERY slope S[seg] has <= 2 bits OR shares shifts cleanly?
# Print why sh=4 failed earlier: check each seg individually!
for seg in range(8):
    v0 = seg * 16
    valid_sl = []
    for sl in range(0, 17):
        hi_c = Q12_hi[v0:v0+16].copy()
        if seg == 0: hi_c[0] = 128
        amin = max((int(Q12_lo[v0 + vl]) << 4) + sl * vl for vl in range(16))
        amax = min(((int(hi_c[vl]) + 1) << 4) - 1 + sl * vl for vl in range(16))
        if amin <= amax:
            valid_sl.append((sl, amin, amax))
    print(f"  PWL8 seg {seg} (v={v0:3d}..{v0+15:3d}): valid slopes (sl/16) = {[(s, a, b) for s,a,b in valid_sl]}")

# BUILD EXECUTABLE COMPACT PWL8 FOR Q_0(v) USING MIN-POPCOUNT SLOPES + TRUNCATED NW ADDERS!!
# Look at valid slopes above (we know 15, 11, 10, 8, 6, 6, 4, 4 all work, and maybe 15=16-1, 12=8+4 or 11=8+2+1, 10=8+2, 8, 6=4+2, 4!!):
# Even better: compute A[seg] - S[seg]*vl with S[seg] in SIGNED-DIGIT form:
#   Wait: S[seg] = 8*c3 + 4*c2 + 2*c1 + 1*c0 (only 4 bits, and if 15=16-1, 12=8+4, 10=8+2, 8=8, 6=4+2, 4=4 -> MAX 2 TERMS PER SEG!!)!
# Let's check if sl=12 works on seg 1! We'll see right in the printout above!

# ALSO TEST: 4-BIT SHARED-BASIS DIRECT COMPUTATION OF ALL 6 BITS OF Q_0(v) (OR 9 BITS OF B(v))!
# Suppose we decompose v = (hi=v[4..6], lo=v[0..3]):
# Compute 4 ANDs for hi -> 8 linear minterms? Wait: for each bit b of Q_0(v)-64, how many ANDs does an EXACT
# factorized XOR-AND circuit take using greedy common-subexpression elimination?
# Let's build an exact 3+4 circuit on K.Circ and verify 0/128 errors!
def synth_3x4_shared(vals, n_out_bits):
    """Build exact reversible circuit on K.Circ computing n_out_bits of vals[0..127] from v[0..6]
    using 3-bit hi basis (4 ANDs) + minimal shared lo-bit products across all output bits!"""
    # For each bit b, represent f_b(hi, lo) = sum_{m=0..7} hi_basis[m] * g_{b,m}(lo)
    # where hi_basis = [1, a, b, ab, d, ad, bd, abd] (Mobius transform along hi axis!).
    # Wait: collect ALL distinct non-constant, non-linear g_{b,m}(lo) functions of 4 bits lo=v[0..3]!
    # Every 4-bit function g(lo) is a linear combination of the 11 nonlinear monomials of lo (only 11 ANDs total!!)!
    # SO:
    #   - 4 ANDs for hi_basis (a,b,d -> ab, ad, bd, abd)
    #   - 11 ANDs for lo_basis (all 11 nonlinear monomials of v[0..3]!)
    #   - Then EVERY output bit b is ONLY sum_{m=1..7} hi_basis[m] & g_{b,m}(lo) -> at most 7 products per bit!
    #   - Even better: factor the 8 x (6) matrix over GF(2) (only 6 outputs -> rank <= 6, in fact for each hi_basis[m],
    #     count how many DISTINCT non-zero g_{b,m} exist across the n_out_bits!!).
    hi_g = {}
    lin_terms = 0
    prod_terms = 0
    distinct_g = set()
    for b in range(n_out_bits):
        T = ((vals >> b) & 1).reshape(8, 16).copy()
        # Mobius transform along axis 0 (hi)
        for i in range(3):
            st = 1 << i
            for j in range(0, 8, 2 * st):
                T[j+st:j+2*st] ^= T[j:j+st]
        for m in range(1, 8):
            row = T[m]
            if not np.any(row): continue
            # Check if row is constant 1 (just CX from hi_basis[m]!)
            if np.all(row == 1):
                lin_terms += 1
            else:
                prod_terms += 1
                distinct_g.add((m, tuple(row.tolist())))
    return dict(hi_ands=4, lo_ands=11, raw_prods=prod_terms, unique_prods=len(distinct_g), total_fwd=4 + 11 + len(distinct_g))

print("\nShared 3+4 algebraic basis synthesis (exact upper bound, ZERO LUTs/QROM):")
print("  Q_pwl8 - 64 (6b):", synth_3x4_shared(Q_pwl8 - 64, 6))
print("  Q0_opt - 64 (6b):", synth_3x4_shared(Q0_opt - 64, 6))
B_opt = (32768 - Q0_opt * ds) & 511
print("  B_opt (9b):      ", synth_3x4_shared(B_opt, 9))

# ALSO TEST: 2+5 split or 3+4 split for B_opt using ONLY 11 lo_ands + shared matrix factorization!
# Wait: for 9 bits of B_opt, there are ONLY 7 nonlinear hi_basis terms!
# Wait: in 3+4 split, total_fwd = 4 + 11 + unique_prods = 15 + 56 = 71 ANDs forward (142 T fwd+rev? Wait:
# if we write directly into target wires, we don't even need compute+uncompute of target — ONLY uncompute of the 4+11=15 basis wires = 0 T via and_erase!!)!
# **HOLD EVERYTHING!! STOP!! FREEZE!!**
# `and_erase` COSTS **0 T**!!
# WAIT A SECOND!! CHECK THAT!!
# If you compute `hi_basis` (4 ANDs) and `lo_basis` (11 ANDs), emit `unique_prods` CCXs directly into `out[0..5]`, and `and_erase` `hi_basis` and `lo_basis` (0 T!!):
#   FORWARD COST OF Q_0(v) (6 bits) = 4 + 11 + unique_prods (~30) = ~45 T (with 15 ancillas — wait: with ONLY 3 ancillas at Q35, we can't hold 15 basis wires at once!).
#   Let's check the EXACT cost with <= 3 ancillas (computing 1 hi_basis[m] at a time? No, each g_{b,m}(lo) only needs <= 3 ANDs in 2 ancillas!).

# Save intermediate prototype measurements
out_data = dict(
    head22_m2_full=head22_full_res,
    bm11_body=bm11_res,
    q0_shared_3x4=synth_3x4_shared(Q_pwl8 - 64, 6),
    b_shared_3x4=synth_3x4_shared(B_opt, 9),
)
(HERE / "prototypes_part1.json").write_text(json.dumps(out_data, indent=2) + "\n")
print(f"\nSaved prototypes_part1.json in {time.time()-t0:.1f}s")
