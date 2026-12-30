# SPDX-License-Identifier: Apache-2.0
"""A family of legal, distinct nonzero error supports forcing division 1
at the first archived S3 place to be singular. Test a fixed change of chart.
Also exercise earlier high-gap examples, including degree 15."""
from squarefree import *
from orientation import tw,j,gap
from three_scan import moments
def loc(roots):
    return tw.locator(np.asarray(roots,dtype=np.int32).reshape(-1,1))
def hand(m,layers,delta):
    # The total degree is 35. There are 17 trace-one pairs and the last
    # singleton is zero (padding) for even m, 4095 (real root) otherwise.
    h=35-m;t=4095 if m%2 else 0
    known=[q for u in layers if (h>>(u['k']+1))&1 for q in u['quads']]
    n=m//2
    assert len(known)+n==17 and n>=2
    def rho(x):return A.M.mul(x,x)^x
    target=int(I[delta^rho(t)])
    for c in known:target^=int(I[delta^c])
    choices={int(I[delta^rho(x)]):x for x in range(2,4094,2)}
    assert len(choices)==2046
    firsts=list(choices)[:n-2]
    for v in firsts:target^=v
    for v in choices:
        u=v^target
        if u!=v and u in choices and v not in firsts and u not in firsts:
            roots=[x^j for z in firsts+[v,u] for x in [choices[z]] for j in (0,1)]
            if t:roots.append(t)
            assert len(roots)==len(set(roots))==m and 0 not in roots
            return roots
    raise AssertionError((m,delta))
def dilate(d,scale):
    assert scale
    return mul(d,np.array([A.gf_pow(scale,35-i) for i in range(len(d))],np.int32)[:,None])
def first_zero(d,scale=1):
    # Squared form of b(theta)=0, without taking any square roots.
    delta=A.S3_PLACES[0];z=A.M.mul(delta,delta)
    a=d[::2]^mul(d[1::2],mul(d[34],I[d[35]]))
    return ~A.poly_mod_quad_vec(a,z).any(axis=0)
def check_poly(d):
    err,why,_=A.s3_diagnose_and_convert(d,np.zeros_like(d[:-1]),False)
    eq(first_zero(d),np.array([w=='s3_div1_0' for w in why],bool))
    return why
def suite():
    layers=A.build_padding_family();delta=A.S3_PLACES[0]
    ex=[];ds=[];xs=[];ps=[]
    for m in range(28,36):
        roots=hand(m,layers,delta)
        r=np.array(roots,dtype=np.int32)[:,None];e=np.arange(1,m+1,dtype=np.int32)[:,None]
        raw=moments(I[r],e)
        d=loc(roots)
        p0=j.series(d[::-1],raw[::-1],70);assert not p0[35:].any()
        p=p0[:35][::-1]
        dp,npad,h,bits=A.apply_padding_words(d,p,layers)
        assert h[0]==35-m and first_zero(dp)[0]
        assert check_poly(dp)==['s3_div1_0']
        ex.append(dict(weight=m,reversed_roots=roots,original_points=I[r].ravel().tolist(),
                       amplitudes=e.ravel().tolist(),raw=raw.ravel().tolist(),first_failure='s3_div1_0'))
        ds.append(dp);ps.append(npad);xs.append(np.vstack((d,p)).T)
    block=np.hstack(ds);num=np.hstack(ps)
    lam=2
    other=dilate(block,lam)
    reasons=check_poly(other)
    bad,why,k=A.s3_diagnose_and_convert(other,mul(dilate(num,lam),int(I[lam])),True)
    assert why==reasons
    for i,rec in enumerate(ex):
        rec['other_chart']=why[i]
        if bad[i]:continue
        for z,a in zip(rec['reversed_roots'],rec['amplitudes']):
            y=A.M.mul(z,lam)
            def ev(c):
                v=0
                for u in c[::-1]:v=A.M.mul(v,y)^int(u)
                return v
            assert not ev(other[:,i])
            # Public M argument changes to y. z^70 still corrects the
            # original reversed support because p scales by lambda^34.
            M=ev(A.s3_tables()[1])
            assert A.M.mul(ev(k[:,i]),A.gf_pow(z,70))==A.M.mul(a,M)
    # Controls never see which samples are singular.
    phys=check(np.vstack(xs).astype(np.uint16),np.vstack((block,num)).T.astype(np.uint16),layers,876)
    inverse=np.arange(1,4096,dtype=np.int32)
    changed=mul(block[:,:,None],np.array([[A.gf_pow(lam,35-i) for lam in range(1,4096)] for i in range(36)],np.int32)[:,None,:])
    zero=first_zero(changed.reshape(36,-1)).reshape(8,-1)
    for i,r in enumerate(ex):
        r['bad_scalings_at_first_division']=inverse[zero[i]].tolist()
        assert 1<=int(zero[i].sum())<=8
    print('VERIFIED constructed',len(ex),reasons,zero.sum(axis=1).tolist(),flush=True)
    return dict(construction=ex,adapter=phys,default_failures=len(ex),public_scale=lam,
                singular_after_fixed_scale=int(bad.sum()),checked_scalings_per_case=len(inverse))
def prior():
    layers=A.build_padding_family()
    prev=load(LAB/'free_width_arch_25'/'receipts'/'holdout.json')['VERIFIED']
    rows,_=j.dw.data()
    counter=prev['constructed_counterexample']
    i=counter['source_directed_row']
    d=rows[14+i,:36].astype(np.int32)[:,None]
    raw=np.array(counter['raw_input'],np.int32)[:,None]
    assert not j.series(d[::-1],raw[::-1],70)[35:].any()
    assert int(gap(d)[0][0])==15
    a=[d]
    for ex in tw.old_cases()+[tw.find_b()]:a.append(loc(I[np.array(ex['roots'],np.int32)]))
    d=np.hstack(a)
    out=A.apply_padding_words(d,np.zeros_like(d[:-1]),layers)[0]
    r=check_poly(out)
    print('VERIFIED prior',i,r,flush=True)
    return dict(R25_directed_inverted=i,R25_gap=15,padded_outcomes=r,raw_d_sha=sha(d.astype(np.uint16)))
def main():
    v=suite();v['prior']=prior()
    finish('singular',v,scope='Explicit adversarial test cases for the public fixed error-correction benchmark. Scale is public and the second chart is a diagnostic only.')
if __name__=='__main__':main()
