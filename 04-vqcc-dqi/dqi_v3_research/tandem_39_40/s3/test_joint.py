# SPDX-License-Identifier: Apache-2.0
"""Isolated side-by-side rank-five tests in the #76 return chart."""
from primitives76 import A, M, NS, Builder, Place, places, scope, wave, mv
from joint76 import emit, geometry, infinity
from test_sweep import mul_tensor
from random import Random
from pathlib import Path
import itertools,json

SEED, SHOTS = 767635,256


def anf():
    """Exhaust all degree <= 2 columns on 36 variables, including infinity."""
    ld = wave.gf16_polarized_lift_data()
    inf_l,inf_w = infinity(wave)
    def eval_terms(terms,v):
        x=0
        for a,b,w in terms:
            if (v&a).bit_count()%2 and (v&b).bit_count()%2:
                x ^= w
        return x
    checked = 0
    for j in range(17):
        lab = ld['p_labels'][j] if j<16 else None
        uc = [(a,b,ws[lab] if j<16 else inf_w[i]) for i,(a,b,ws) in enumerate(ld['u_cancel'])]
        ul = ld['u_lin_cols_by_p'][lab] if j<16 else inf_l
        lin = [*ul,*ld['g_lin_cols']]
        for x,y in itertools.combinations_with_replacement(range(36),2):
            bits = (1<<x)|(1<<y)
            g = bits>>24
            p = (bits>>12)&4095
            v = (bits&4095)^M.mul(ld['pts'][j],p) if j<16 else p
            val = eval_terms(uc,bits) ^ eval_terms(ld['g_cancel'],g)
            val ^= eval_terms(ld['cross_terms'],v|(g<<12))
            for k in wave._bits(bits):
                val ^= lin[k]
            assert val==M.mul(v,g),(j,x,y)
            checked+=1
    return checked


def check(f,i):
    d,m = places[i].d,15-2*i
    it = iter(range(865))
    def words(n):
        return [[next(it) for _ in range(12)] for _ in range(n)]
    c = words(m+1)
    units = [words(2) for _ in range(3)]
    tails = [words(m) for _ in range(3)]
    rest = list(it)
    assert rest
    seed = SEED+i
    old,z = Builder(SHOTS,seed),Builder(SHOTS,seed)
    flat = f['flat']
    src = flat(c[:2])
    heads = [flat(w) for w in units]
    rng = Random(seed+100)
    for k in range(865):
        old.state[k]=rng.getrandbits(SHOTS)
    for k in src:
        old.state[k]&=~3
    for w in heads:
        for k in w:old.state[k]&=~5
    initial = old.state[:]
    z.state[:]=initial
    if m==7:
        for tail,unit in zip(tails,units):
            f['xform'](old,tail,unit,c,d,True)
    else:
        wave.xform3_polarized(old,tails[1:]+tails[:1],units[1:]+units[:1],c,d,True,f)
    f['native_place'](old,[c[:2],*units],d)
    prev_src, prev_units = old.lanes(src), [old.lanes(h) for h in heads]
    recs = [A.emit_prefix(old,src,h,2048) for h in heads]
    out = emit(f,wave,z,tails,units,c,d)
    f['native_place'](z,[c[:2],*units],d)
    assert old.state == z.state and old.masks==z.masks and old.phase==z.phase and old.phase
    neg = z.phase.bit_count()
    for b,records in [(old,recs),(z,out)]:
        for w,rec,prev in zip(heads,records,prev_units):
            after = b.lanes(w)
            assert after==[mul_tensor(A.tensor24(2048),x,y) for x,y in zip(prev_src,prev)]
            assert after[:3]==[0]*3
            b.put(w,prev)
            A.repay_product_input(b,w,rec)
            b.put(w,after)
        f['native_place'](b,[c[:2],*units],d)
        assert not b.phase
        assert all(initial[q]==b.state[q] for q in rest+flat(c))
        b.check()
    assert old.ccx_count == (95*m+240 if m>=9 else 126*m)+3*99
    assert z.ccx_count==95*(m+2)+240
    return dict(i=i,m=m,d=d,old_T=old.ccx_count,new_T=z.ccx_count,saved=old.ccx_count-z.ccx_count,
                overhead_CX=z.cx_count-old.cx_count,overhead_SWAP=z.swaps-old.swaps,
                negative_omit_sign=neg,hmr_bits=len(old.masks),Q=z.peak)


if __name__=='__main__':
    f = scope(NS(A=A))
    cols = anf()
    rows = [check(f,i) for i in range(5)]
    tot = sum(r['saved'] for r in rows)
    assert tot==512
    print(cols,rows)
    Path('joint.json').write_text(json.dumps(dict(VERIFIED_isolated=dict(
        layouts=rows,seed=SEED,shots=SHOTS,degree_1_2_columns=cols,errors=0,saved=tot)),indent=2)+'\n')
