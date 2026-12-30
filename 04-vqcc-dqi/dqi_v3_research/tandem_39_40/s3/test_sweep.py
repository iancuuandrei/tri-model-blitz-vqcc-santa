# SPDX-License-Identifier: Apache-2.0
"""Run from tandem_39_40 via python -I -B guard.py s3/test_sweep.py."""
from primitives76 import (A, M, NS, ROOT, BLOCK, OUTER, TERMS, Builder, Place,
                          digest, inverse, mv, places, scope, wave)
from sweep76 import Sweeps, plan
from random import Random
from pathlib import Path
import json

SEED = 403876
SHOTS = 256


def mul_tensor(terms, x, y):
    z = 0
    for a,b,w in terms:
        if (x&a).bit_count()%2 and (y&b).bit_count()%2:
            z ^= w
    return z


def exact_kernels():
    for i in range(12):
        for j in range(12):
            assert mul_tensor(TERMS, 1<<i,1<<j) == M.mul(1<<i,1<<j)
    p = Place(2048)
    for i in range(24):
        for j in range(24):
            x,y = 1<<i,1<<j
            lo,hi = p.reduce(M.pmul([x&4095,x>>12],[y&4095,y>>12]))
            assert mul_tensor(A.tensor24(2048),x,y)==lo|(hi<<12)


def check_plan(f,d,m):
    """Coefficient pairs form an F-bilinear basis. No field-unit condition."""
    weights, dens, ex = plan(f,d,m)
    chart = f['chart'](m+1,d)
    pts = [row[1] for row in f['ev'](m+2)]
    p = Place(d)
    checked = 0
    for k in range(m+1):
        chart_value = [row[k] for row in chart]
        co = [f['ext_evaluate'](m+1,d,i) for i in range(m)]+[row for _,row in ex]
        vals = mv(co,chart_value)
        for u in (0,1):
            got = mv(list(zip(*weights)), [M.mul(x,t if u else 1) for t,x in zip(pts,vals)])
            assert tuple(got)==p.reduce([0]*(k+u)+[1])
            checked += 1
    return checked


def test(f, d, m, joint, seed):
    total = 3 if joint else 1
    it = iter(range(865))
    def words(n):
        return [[next(it) for _ in range(12)] for _ in range(n)]
    other = words(m+1)
    units = [words(2) for _ in range(total)]
    tails = [words(m) for _ in range(total)]
    rest = list(it)
    assert rest
    # q, h0, h1 in prefix order. The polarized scheduler uses h0,h1,q.
    src = f['flat'](other[:2])
    tar = [f['flat'](w) for w in units]
    a = Builder(SHOTS,seed)
    z = Builder(SHOTS,seed)
    rng = Random(seed+10000)
    for j in range(865):
        a.state[j] = rng.getrandbits(SHOTS)
    # Include zero times arbitrary, arbitrary times zero and zero times zero.
    for j in src:
        a.state[j] &= ~3
    for j in tar[0]:
        a.state[j] &= ~5
    z.state[:] = a.state
    initial = a.state[:]
    orig = A.emit_prefix
    data = {}
    for mode,b in [('before',a),('after',z)]:
        def body():
            if joint:
                wave.xform3_polarized(b,tails[1:]+tails[:1],units[1:]+units[:1],other,d,True,f)
            else:
                f['xform'](b,tails[0],units[0],other,d,True)
        jobs = Sweeps(f)
        jobs.original = orig
        if mode=='before':
            body()
        else:
            jobs.defer(b,tails,units,other,d,body,'test')
        f['native_place'](b,[other[:2],*units],d)
        before_src = b.lanes(src)
        before_value = [b.lanes(t) for t in tar]
        out_masks = []
        neg = 0
        for t,old in zip(tar,before_value):
            r = jobs.consume(b,src,t,2048)
            assert not r.closed and not r.guarded and r.delta==2048
            mask = [b.state[j] for j in r.old_target_mask]
            out_masks += mask
            zz = b.lanes(t)
            assert zz==[mul_tensor(A.tensor24(2048),x,y) for x,y in zip(before_src,old)]
            if t==tar[0]:
                assert zz[:3]==[0,0,0]
            # Hold the old prefix sign at the actual interface, then give
            # repay_product_input the saved old test vector as an oracle.
            prev = b.lanes(t)
            recovered = []
            for x,y in zip(before_src,zz):
                if x:
                    lo,hi = Place(2048).quotient([y&4095,y>>12],[x&4095,x>>12])
                    recovered.append(lo|(hi<<12))
                else:
                    recovered.append(None)
            assert all(v is None or v==y for v,y in zip(recovered,old))
            neg ^= b.phase
            b.put(t,old)
            A.repay_product_input(b,t,r)
            assert b.phase == 0
            b.put(t, prev)
        f['native_place'](b,[other[:2],*units],d)
        b.check()
        assert not jobs.pending and all(initial[q]==b.state[q] for q in rest+f['flat'](other))
        data[mode] = (b.ccx_count,b.cx_count,b.swaps,neg.bit_count(),out_masks)
    before, after = data.values()
    assert a.state[:889] == z.state[:889] and before[3:] == after[3:] and before[3]>0
    expected = (95*m + 240 + 3*99) if joint else 42*m + 99
    assert before[0]==expected and after[0]==expected-15
    return dict(d=d, m=m, joint=joint, T0=before[0], T1=after[0],
                extra_CX=after[1]-before[1], extra_SWAP=after[2]-before[2],
                HMR_bits=len(after[-1]), negative_omit_sign=after[3], width=z.peak)


def main():
    exact_kernels()
    f = scope(NS(A=A))
    rows = []
    bcount = 0
    for i,p in enumerate(places[:8]):
        d = p.d
        m = 15-2*i
        for length, joint, fw, rv, label in [
            (m+1,False,1,1,'R'),
            (m,False,int(m>1),int(m>1 and m<9)+2*int(m<9),'plain_Q_or_H'),
            (m,True,0,int(m>=9),'joint_Q')]:
            if not (fw+rv):continue
            rec = test(f,d,length,joint,SEED+len(rows))
            bcount += check_plan(f,d,length)
            rows.append(dict(i=i,forward=fw,reverse=rv,group=label,**rec))
    def count(k):return sum(r[k] for r in rows)
    def weighted(k):return sum((r['forward']+r['reverse'])*r[k] for r in rows)
    assert (count('forward'),count('reverse'))==(15,23)
    out = {'VERIFIED_isolated':dict(seed=SEED, shots_per_layout=SHOTS,
            layouts=len(rows), kernel_binary_pairs=[144,576], field_pairs=bcount,
            local_errors=0, negative_sum=count('negative_omit_sign'), tests=rows),
           'PROJECTED':dict(forward=count('forward')*15, reverse=count('reverse')*15,
            T0=weighted('T0'), T1=weighted('T1'), extra_CX=weighted('extra_CX'),
            extra_SWAP=weighted('extra_SWAP'), Q=889, saved=weighted('T0')-weighted('T1')),
           'sha256':{str(k.relative_to(ROOT)):digest(k) for k in [
               ROOT/'polarized_gf16_kernels.py', ROOT/'tower_terms.json',
               ROOT/'vendor/dqi_source.zip', ROOT/'chart63.py',
               BLOCK/'emit_source.py', OUTER/'held_mask_timing.py',
               ROOT/'return_pass.py', ROOT/'apply_jet.py', ROOT/'cache11.py']}}
    assert out['PROJECTED']['saved']==570
    print(len(rows),bcount,count('negative_omit_sign'),out['PROJECTED'])
    Path('sweep.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__ == '__main__':
    main()
