"""Test BREAKTHROUGH IDEA: Early FOLD_K (freeing f3 BEFORE DIV1 j=5 or j=6 or j=7)!
Measures:
  1. EXACT Tape(36) Toffoli savings in DIV1 when free wires increase by +1 at j=5, j=6, or j=7
     (including bundling j=14 in restore_bundle with 6 clean wires!).
  2. Exact arithmetic & LP check on x=1..255 when parking (k=8, k=9) into (r[-3], r[-2]) at j=6
     or (r[-2], r[-1]) at j=5!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from core import Tape, plus, ONE, NW
from front import front_start, div1

print("=== 1. EXACT Tape(36) DIV1 COST WITH +1 FREE WIRE AT j=5, j=6, OR j=7 ===", flush=True)
def measure_div1(free_at_j=None, bundle_j14=False):
    c = Tape(36)
    F, d, v = front_start(c)
    if free_at_j == 1:
        c.free_([F[3]])
    # Re-implement div1 with optional free_([F[3]]) at j=5,6,7 and optional j=14 in restore_bundle
    c.tag("DIV1")
    r = dict(enumerate(d))
    sig = {}

    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            bits[:2] = [ONE, -1]
            bits[2] = -2
        cin = None
        if j <= 2:
            neg = bits[2:2+j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5:
                cin = dig(p - 1); neg.append(cin)
            elif j == 6:
                cin = a
            elif j <= 16:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                if low: NW.game_add(c, [x]+bits, [y]+tgt, a, {}, len(c.free))
                else: plus(c, [x]+bits, [y]+tgt, a)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
                return
            else:
                cin = dig(-6)
        for t in tgt: c.xor(t, ONE, a)
        neg = [z for z in neg if z != -2]
        c.flip(neg)
        start = len(c.ops); blk = len(c.blocks)
        plus(c, bits, tgt, cin)
        if j <= 2:
            from stream import splice
            def emit(slot, w):
                if slot == -2: c.x(w)
            c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg)
        for t in tgt: c.xor(t, ONE, a)

    i_div1 = len(c.ops)
    b_start_j = 14 if bundle_j14 else 15
    for j in range(1, b_start_j):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
            if free_at_j == 5: c.free_([F[3]])
        if j == 6:
            r[-3] = c.alloc()[0]
            c.xor(r[-3], ONE, sig[5], sig[4])
            if free_at_j == 6: c.free_([F[3]])
        if j == 7:
            r[-4], r[-5] = c.alloc(2)
            c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
            if free_at_j == 7: c.free_([F[3]])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        step(j, [r[k] for k in range(p, 15 - j)])

    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(b_start_j, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 16:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c, [x]+bits, [y]+tgt, a)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
        else:
            cin = dig(-6)
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        for j in range(7, b_start_j):
            step(j, [r[-5], r[-4]], True)
        kept = {}
        # If bundle_j14: keep w1 of j=14 (1 wire) + (w1,w2) of j=15,16 (4 wires) + w0 of j=17 (1 wire) = 6 wires!
        # Wait: at restore_bundle entry, c.free has 6 wires if free_at_j is set!
        if bundle_j14:
            # j=14: keep w1 ONLY (1 wire!), compute w2 transiently? Wait: we need r[-4] updated -> keep w1, and_erase w2!
            # Better: keep w1 (1 wire!), compute w2 & and_erase w2 (no, can't and_erase w2 after r[-4]^=w2? YES! w2 only used for r[-4]^=w2, wait: w2 = maj(bits[0], r[-5], w1) -> can't erase w2 if r[-5] changed! So undo r[-5] or use ccx!).
            # Specifically: compute w1 (1 wire, KEPT!), then ccx(bits[0]^w1, r[-5]^w1, r[-4]) (1 T, NO wire!), then update r[-5], r[-4]!
            # That costs 1+1=2 T in DIV1_LOW for j=14 AND saves 1 T in j=14 reverse (and w1 reduces j=14 rev by 1 bit)!
            j = 14
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            low_tgt = [r[-5], r[-4]]
            for w in low_tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.cx(a, x); c.cx(a, y)
            w1 = c.and_compute(x, y)
            c.cx(a, y); c.cx(a, x); c.cx(a, w1)
            # Update r[-4] ^= bits[1] ^ maj(bits[0], r[-5], w1) using CCX (0 extra wire!)
            c.cx(w1, bits[0]); c.cx(w1, r[-5])
            c.ccx(bits[0], r[-5], r[-4])
            c.cx(w1, r[-5]); c.cx(w1, bits[0]); c.cx(w1, r[-4])
            c.xor(r[-5], bits[0], w1)
            c.xor(r[-4], bits[1])
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in low_tgt: c.xor(w, ONE, a)
            kept[14] = (w1,)

        for j in (15, 16):
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            low_tgt = [r[-5], r[-4]]
            for w in low_tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.cx(a, x); c.cx(a, y)
            w1 = c.and_compute(x, y)
            c.cx(a, y); c.cx(a, x); c.cx(a, w1)
            c.cx(w1, bits[0]); c.cx(w1, r[-5])
            w2 = c.and_compute(bits[0], r[-5])
            c.cx(w1, r[-5]); c.cx(w1, bits[0]); c.cx(w1, w2)
            c.xor(r[-5], bits[0], w1)
            c.xor(r[-4], bits[1], w2)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in low_tgt: c.xor(w, ONE, a)
            kept[j] = (w1, w2)

        a, p, dig, bits, neg = _step_params(17)
        cin = dig(-6)
        low_tgt = [r[-5], r[-4]]
        for w in low_tgt: c.xor(w, ONE, a)
        c.flip(neg)
        c.cx(cin, bits[0]); c.cx(cin, r[-5])
        w0 = c.and_compute(bits[0], r[-5])
        c.cx(cin, r[-5]); c.cx(cin, bits[0]); c.cx(cin, w0)
        c.xor(r[-5], bits[0], cin)
        c.xor(r[-4], bits[1], w0)
        c.flip(neg)
        for w in low_tgt: c.xor(w, ONE, a)

        c.z(r[-5], b0); c.z(r[-4], b1)

        tgt17 = [r[k] for k in range(p, 15 - 17)]
        for w in tgt17: c.xor(w, ONE, a)
        c.flip(neg); c.flip(tgt17)
        if 1 in debts_tail[17]: c.z(w0, debts_tail[17][1])
        NW.game_add(c, bits[1:], tgt17[1:], w0, {}, 0)
        c.xor(r[-5], bits[0], cin)
        c.flip(tgt17)
        c.cx(cin, w0); c.cx(cin, bits[0]); c.cx(cin, r[-5])
        c.and_erase(bits[0], r[-5], w0)
        c.cx(cin, r[-5]); c.cx(cin, bits[0])
        c.flip(neg)
        for w in tgt17: c.xor(w, ONE, a)

        for j in (16, 15):
            w1, w2 = kept[j]
            a, p, dig, bits, neg = _step_params(j)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            tgt = [r[k] for k in range(p, 15 - j)]
            d = debts_tail[j]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(tgt)
            if 1 in d: c.z(w1, d[1])
            if 2 in d: c.z(w2, d[2])
            sub_d = {k - 2: m for k, m in d.items() if k > 2}
            NW.game_add(c, bits[1:], tgt[1:], w2, sub_d, len(c.free))
            c.xor(r[-5], bits[0], w1)
            c.flip(tgt)
            c.cx(w1, w2); c.cx(w1, bits[0]); c.cx(w1, r[-5])
            c.and_erase(bits[0], r[-5], w2)
            c.cx(w1, r[-5]); c.cx(w1, bits[0])
            c.cx(a, w1); c.cx(a, x); c.cx(a, y)
            c.and_erase(x, y, w1)
            c.cx(a, y); c.cx(a, x)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)

        if bundle_j14:
            (w1,) = kept[14]
            a, p, dig, bits, neg = _step_params(14)
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            tgt = [r[k] for k in range(p, 15 - 14)]
            d = debts_tail[14]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(tgt)
            if 1 in d: c.z(w1, d[1])
            sub_d = {k - 1: m for k, m in d.items() if k > 1}
            NW.game_add(c, bits, tgt, w1, sub_d, len(c.free))
            c.flip(tgt)
            c.cx(a, w1); c.cx(a, x); c.cx(a, y)
            c.and_erase(x, y, w1)
            c.cx(a, y); c.cx(a, x)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)

    c.install(bundle_start, restore_bundle)
    ops = c.ops[i_div1:]
    f = c.toffolis_exp(ops)
    rv = c.toffolis_exp(c.rev(ops))
    return f, rv, f + rv

b_f, b_r, b_t = measure_div1(None, False)
print(f"  Baseline DIV1 (free_at=None):   fwd={b_f:6.2f} rev={b_r:6.2f} tot={b_t:6.2f} (delta= 0.00)", flush=True)
for fj, b14 in [(7, False), (7, True), (6, True), (5, True), (1, True)]:
    f, rv, tot = measure_div1(fj, b14)
    print(f"  free_at_j={fj} bundle_j14={str(b14):5s}: fwd={f:6.2f} rev={rv:6.2f} tot={tot:6.2f} (delta={tot-b_t:+.2f} T!)", flush=True)

# Part 2: Exact arithmetic check of parking (k=8, k=9) into r[-3]/r[-2] at j=6 or r[-2]/r[-1] at j=5!
print("\n=== 2. ARITHMETIC CHECK OF EARLY FOLD_K AT j=5 / j=6 ON x=1..255 ===", flush=True)
from numeric import M, main, reference
from norm_root import SMALL_N
from folded import correction
from router import observable

x = np.arange(1, 256, dtype=np.int64)
k_orig, _, q, dr = M.norm_root(x)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q_in = q.copy(); dr_in = dr.copy(); k_route = k_orig.copy()
for j in range(1, 4):
    m = x == j
    k_route[m] = 8; q_in[m] = q3[j-1]; dr_in[m] = dr3[j-1]

# Simulate DIV1 step-by-step matching M.div1, with XOR injection at j=5 or j=6!
import inspect
print(inspect.getsource(M.div1), flush=True)
print(inspect.getsource(M.div2_dividend), flush=True)
