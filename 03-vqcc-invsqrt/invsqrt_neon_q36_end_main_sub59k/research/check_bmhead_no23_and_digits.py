# SPDX-License-Identifier: Apache-2.0
"""1) Check exact Boolean functions for frame16/15/14 in BM_HEAD reverse WITHOUT reg[23]!
2) Check exact care sets & SAT minimum AND counts for:
   - frame16_no23, frame15_no23, frame14_no23 (to unlock -8.00 T via top_phase = m_23!)
   - joint (w23, w24, w25) forward recoding (target <= 6 T vs current 8 T!)
   - joint (q18, q19, q20) reverse recoding (target <= 12.5 T vs current 15 T!)"""
import time, numpy as np
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

def build_bm_states():
    v = np.repeat(np.arange(128, dtype=np.int64), 256)
    u = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d = 257 + 2 * v
    use = (u <= (1 << 27) // (d - 1) + 16) & (u + 4095 >= -(1 << 27) // (d + 1) - 16)
    v, d, u = v[use], d[use], u[use]
    bits = {f'v{i}': (v >> i) & 1 for i in range(7)}
    bits.update({f'q{15+i}': (v >> i) & 1 for i in range(7)})

    # Simulate exact bm.py register bits reg[14..23] at every cut!
    # Initially after init(c, v, reg):
    # R16 = 2^27 + u - 3*d*2^17
    # head.py computes R16[17..23] into reg[17..23], then c.flip(r[17:])!
    # Wait: let's track exact unframed acc R_t and exact framed reg[22] at each step!
    acc = (1 << 27) + u
    R = {}
    w = {}
    for t in range(18, 10, -1):
        R[t] = acc.copy()
        w[t + 9] = (acc >= 0).astype(np.int64)
        bits[f'w{t+9}'] = w[t + 9]
        acc = acc - np.where(acc >= 0, d << t, -(d << t))

    # Trace exact bit 22 of reg in bm.py:
    # After init: reg[22] = (~(R[16] >> 22)) & 1, reg[23] = (~(R[16] >> 23)) & 1
    # Note: frame16 flips reg[14..22] by (1 ^ (w25 ^ w26))! Wait: check bm.py!
    # In bm.py:
    #   for t in (16, 15, 14):
    #       frame(spec, ..., flip=(t==16)):
    #           q = reg[14]; cx(q, reg[15:23]); if flip: x(q); q ^= f; cx(q, reg[15:23])
    #   Note: when flip=True:
    #       w_new = w ^ q ^ (q ^ 1 ^ f) = w ^ 1 ^ f!
    #   When flip=False:
    #       w_new = w ^ f!
    #   Where f = w[t+9] ^ w[t+10]!
    # Let's verify using actual R[16], R[15], R[14], R[13]:
    # After init: reg[22] = 1 ^ ((R[16] >> 22) & 1).
    # After frame16 (flip=True, f16 = w25 ^ w26; note w26=1 always? Let's check w26!):
    print("w27 unique:", np.unique(w[27]), "w26 unique:", np.unique(w[26]), "w25 unique:", np.unique(w[25]))
    # Note: after init, reg[17..23] = ~R[16][17..23] (complement frame because w26=0? Wait R18=2^27+u>=0 -> w27=1, R17>=0 -> w26=1!)
    # Let's check: in verify_logic.py, frame{t} == w{t+9} ^ w{t+10} where bits[r{t}] = (acc >> 23) & 1 (UNCOMPLEMENTED R[t][23]!)
    # Wait: in bm.py, after init, reg[23] = ~(R[16] >> 23 & 1)? Let's check actual Tape Sim on bm.py!
    return v, u, d, R, w, bits

def check_exact_bm_cuts():
    # Run bm.py on 22,853 prefix bins using K.Sim to get 100% EXACT reg[14..23] at every cut!
    import sys
    sys.path.insert(0, r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_xhigh_sub52k_breaker\src_cr')
    from core import Tape, K, ONE, plus
    from head import init
    from formulae import frame16, frame15, frame14
    from program import via, program

    v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
    u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d_arr = 257 + 2 * v_arr
    use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
    v_arr, u_arr = v_arr[use], u_arr[use]
    n_pts = len(v_arr)

    c = Tape(36)
    c.tag('BM_HEAD')
    # Fixed wires 0..21: let U = 0..19 (20 wires), v = 20..26 (7 wires -> alloc 5 more)
    U = list(range(20))
    v_w = [20, 21] + c.alloc(5)
    reg = U + c.alloc(4)  # reg[0..23]
    src = [ONE] + v_w + [ONE]

    cuts = {}
    init(c, v_w, reg)
    cuts['after_init'] = len(c.ops)

    tables = {'16': frame16, '15': frame15, '14': frame14}
    def frame(p, ins, flip):
        q = reg[14]
        for w0 in reg[15:23]: c.cx(q, w0)
        if flip: c.x(q)
        via(c, ins, q, p, reg[:3], initial_zero=False)
        for w0 in reg[15:23]: c.cx(q, w0)

    for t in (16, 15, 14):
        spec = tables[str(t)]
        frame(spec, v_w[::-1][:4] + [reg[23]], t == 16)
        cuts[f'after_frame{t}'] = len(c.ops)
        plus(c, src, reg[t:])
        cuts[f'after_plus{t}'] = len(c.ops)
    c.x(reg[23])
    frame(program('w23'), v_w[::-1][:5] + [reg[23]], False)
    c.x(reg[23])
    cuts['after_w23'] = len(c.ops)

    # Simulate all 22,853 bins!
    s = K.Sim(n_pts, 36, seed=1)
    s.set_word(U, u_arr & ((1 << 20) - 1))
    s.set_word(v_w, v_arr)

    snap = {}
    pos = 0
    for name, end in cuts.items():
        s.run(c.ops, start=pos, stop=end)
        pos = end
        snap[name] = {
            'reg22': s.q[reg[22]].astype(np.int64).copy(),
            'reg21': s.q[reg[21]].astype(np.int64).copy(),
            'reg20': s.q[reg[20]].astype(np.int64).copy(),
            'reg23': s.q[reg[23]].astype(np.int64).copy(),
        }

    # Check targets: frame{t} = reg22_before ^ reg22_after (Wait: frame16 has flip=True so delta = 1 ^ f16!)
    for t, before_k, after_k, flip in [
        (16, 'after_init', 'after_frame16', True),
        (15, 'after_plus16', 'after_frame15', False),
        (14, 'after_plus15', 'after_frame14', False),
    ]:
        # In reverse, we enter at `after_k` (right after plus{t} reverse!) and want to compute the frame toggle!
        tgt = snap[before_k]['reg22'] ^ snap[after_k]['reg22']
        if flip: tgt ^= 1
        # Check if tgt is determined by (v6..v{lo}, reg22_at_after_k) [NO reg23!!]
        for label, cols in [
            ('v6..v3 + r22_post', [(v_arr >> i) & 1 for i in [6,5,4,3]] + [snap[after_k]['reg22']]),
            ('v6..v2 + r22_post', [(v_arr >> i) & 1 for i in [6,5,4,3,2]] + [snap[after_k]['reg22']]),
            ('v6..v1 + r22_post', [(v_arr >> i) & 1 for i in [6,5,4,3,2,1]] + [snap[after_k]['reg22']]),
            ('v6..v0 + r22_post', [(v_arr >> i) & 1 for i in [6,5,4,3,2,1,0]] + [snap[after_k]['reg22']]),
            ('v6..v3 + r22,21_post', [(v_arr >> i) & 1 for i in [6,5,4,3]] + [snap[after_k]['reg22'], snap[after_k]['reg21']]),
            ('v6..v2 + r22,21_post', [(v_arr >> i) & 1 for i in [6,5,4,3,2]] + [snap[after_k]['reg22'], snap[after_k]['reg21']]),
        ]:
            key = np.zeros(n_pts, dtype=np.int64)
            for j, col in enumerate(cols): key |= col << j
            dmap = {}; bad = 0
            for k0, y0 in zip(key, tgt):
                if k0 in dmap:
                    if dmap[k0] != y0: bad += 1
                else: dmap[k0] = y0
            if bad == 0:
                print(f'REVERSE frame{t} DETERMINED by {label:22s} (keys={len(dmap)}/{1<<len(cols)})', flush=True)
                # Try SAT k=2, 3 right here!
                pats = {tuple((int(k0) >> j) & 1 for j in range(len(cols))): (int(y0),) for k0, y0 in dmap.items()}
                for k_and in (2, 3):
                    t0 = time.time()
                    base, coef, rc = encode(pats, len(cols), 1, k_and, ret_rows=True)
                    with Solver(name='cadical195', bootstrap_with=base) as sol:
                        for pk, pv in pats.items(): sol.append_formula(rc(pk, pv))
                        sol.conf_budget(100000)
                        res = sol.solve_limited()
                        st = 'SAT' if res is True else ('UNSAT' if res is False else 'TIMEOUT')
                        print(f'   SAT k={k_and} ({label}): {st} ({time.time()-t0:.2f}s)', flush=True)
                        if res is True:
                            mdl = set(l for l in sol.get_model() if l > 0)
                            print('   PROG:', extract(mdl, coef, len(cols), 1, k_and), flush=True)
                            break
                break
            else:
                print(f'REVERSE frame{t} on {label:22s}: collisions={bad}', flush=True)

if __name__ == '__main__':
    check_exact_bm_cuts()
