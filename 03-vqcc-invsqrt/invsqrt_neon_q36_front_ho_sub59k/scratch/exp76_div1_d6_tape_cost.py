"""Measure EXACT Tape(36) DIV1 Toffoli savings when rows j in d6_set use 0-AND carry cin = digit(-6)
and restore_bundle packs ALL 5 clean wires tightly across the tail!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
from core import Tape, plus, ONE, NW
from front import front_start

def measure_div1_d6(d6_set):
    c = Tape(36)
    F, d, v = front_start(c)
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

    def is_d6(j):
        return j == 17 or j in d6_set

    # Compute exact bundle start: pack from j=17 downwards using up to 5 wires
    # (d6 row uses 1 wire, MAJ row uses 2 wires; partial 1-wire MAJ row if 1 wire left!)
    wires_used = 0
    full_bundled = []
    partial_j = None
    for j in range(17, 6, -1):
        need = 1 if is_d6(j) else 2
        if wires_used + need <= 5:
            wires_used += need
            full_bundled.append(j)
        else:
            if wires_used == 4 and need == 2:
                partial_j = j
                wires_used = 5
            break
    b_start_j = partial_j if partial_j is not None else min(full_bundled)

    def step(j, tgt, low=False):
        a, p, dig, bits, neg = _step_params(j)
        if j <= 2:
            bits[:2] = [ONE, -1]; bits[2] = -2
            cin = None; neg = bits[2:2+j]
        elif j <= 5:
            cin = dig(p - 1); neg.append(cin)
        elif j == 6:
            cin = a
        elif is_d6(j):
            cin = dig(-6)
            if (-6) + j < 6:
                neg.append(cin)
        else:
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
        for t in tgt: c.xor(t, ONE, a)
        neg = [z for z in neg if z != -2]
        c.flip(neg)
        start = len(c.ops); blk = len(c.blocks)
        if low: NW.game_add(c, bits, tgt, cin, {}, len(c.free))
        else: plus(c, bits, tgt, cin)
        if j <= 2:
            from stream import splice
            def emit(slot, w):
                if slot == -2: c.x(w)
            c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg)
        for t in tgt: c.xor(t, ONE, a)

    i_div1 = len(c.ops)
    for j in range(1, b_start_j):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2); c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
        if j == 6:
            r[-3] = c.alloc()[0]; c.xor(r[-3], ONE, sig[5], sig[4])
        if j == 7:
            r[-4], r[-5] = c.alloc(2); c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        step(j, [r[k] for k in range(p, 15 - j)])

    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(b_start_j, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if is_d6(j):
            cin = dig(-6)
            if (-6) + j < 6: neg.append(cin)
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
        else:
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
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        for j in range(7, b_start_j):
            step(j, [r[-5], r[-4]], True)
        kept = {}
        for j in range(b_start_j, 18):
            a, p, dig, bits, neg = _step_params(j)
            low_tgt = [r[-5], r[-4]]
            if is_d6(j):
                cin = dig(-6)
                if (-6) + j < 6: neg.append(cin)
                for w in low_tgt: c.xor(w, ONE, a)
                c.flip(neg)
                c.cx(cin, bits[0]); c.cx(cin, r[-5])
                w0 = c.and_compute(bits[0], r[-5])
                c.cx(cin, r[-5]); c.cx(cin, bits[0]); c.cx(cin, w0)
                c.xor(r[-5], bits[0], cin)
                c.xor(r[-4], bits[1], w0)
                c.flip(neg)
                for w in low_tgt: c.xor(w, ONE, a)
                kept[j] = ('d6', w0)
            elif j == partial_j:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in low_tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.cx(a, x); c.cx(a, y)
                w1 = c.and_compute(x, y)
                c.cx(a, y); c.cx(a, x); c.cx(a, w1)
                c.cx(w1, bits[0]); c.cx(w1, r[-5])
                c.ccx(bits[0], r[-5], r[-4])
                c.cx(w1, r[-5]); c.cx(w1, bits[0]); c.cx(w1, r[-4])
                c.xor(r[-5], bits[0], w1); c.xor(r[-4], bits[1])
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in low_tgt: c.xor(w, ONE, a)
                kept[j] = ('part', w1)
            else:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in low_tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.cx(a, x); c.cx(a, y)
                w1 = c.and_compute(x, y)
                c.cx(a, y); c.cx(a, x); c.cx(a, w1)
                c.cx(w1, bits[0]); c.cx(w1, r[-5])
                w2 = c.and_compute(bits[0], r[-5])
                c.cx(w1, r[-5]); c.cx(w1, bits[0]); c.cx(w1, w2)
                c.xor(r[-5], bits[0], w1); c.xor(r[-4], bits[1], w2)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in low_tgt: c.xor(w, ONE, a)
                kept[j] = ('maj', w1, w2)

        c.z(r[-5], b0); c.z(r[-4], b1)

        for j in range(17, b_start_j - 1, -1):
            a, p, dig, bits, neg = _step_params(j)
            tgt = [r[k] for k in range(p, 15 - j)]
            d = debts_tail[j]
            kind = kept[j][0]
            if kind == 'd6':
                w0 = kept[j][1]
                cin = dig(-6)
                if (-6) + j < 6: neg.append(cin)
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(tgt)
                if 1 in d: c.z(w0, d[1])
                sub_d = {k - 1: m for k, m in d.items() if k > 1}
                NW.game_add(c, bits[1:], tgt[1:], w0, sub_d, len(c.free))
                c.xor(r[-5], bits[0], cin)
                c.flip(tgt)
                c.cx(cin, w0); c.cx(cin, bits[0]); c.cx(cin, r[-5])
                c.and_erase(bits[0], r[-5], w0)
                c.cx(cin, r[-5]); c.cx(cin, bits[0])
                c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
            elif kind == 'part':
                w1 = kept[j][1]
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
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
            else:
                w1, w2 = kept[j][1], kept[j][2]
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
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

    c.install(bundle_start, restore_bundle)
    ops = c.ops[i_div1:]
    f = c.toffolis_exp(ops); rv = c.toffolis_exp(c.rev(ops))
    return f, rv, f + rv, b_start_j, partial_j

bf, br, bt, _, _ = measure_div1_d6(set())
print(f"Baseline DIV1: fwd={bf:6.2f} rev={br:6.2f} tot={bt:6.2f}", flush=True)
for ds in [{16}, {15}, {14}, {16, 15}, {16, 15, 14}, {16, 15, 14, 13}, {16, 15, 14, 13, 12}]:
    f, rv, tot, bs, pj = measure_div1_d6(ds)
    print(f"  d6={str(sorted(ds)):22s} (bundle>={bs}, part={pj}): fwd={f:6.2f} rev={rv:6.2f} tot={tot:6.2f} (delta={tot-bt:+6.2f} T!)", flush=True)
