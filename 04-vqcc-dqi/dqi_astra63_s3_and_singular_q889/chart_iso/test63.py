# SPDX-License-Identifier: Apache-2.0
"""Check reachable input promises for two terminal controlled transfers."""
import collections,itertools,random,sys,types,json
from pathlib import Path
import diagnose63 as d
from diagnose63 import M,v,src
from chart63 import places,schedule
def terminal(t,r):
    a0,Ae,r0=r[0]; b0,Be,r1=r[1]
    s=a0==0
    z=a0 or Ae
    inv=M.inv(z) if z else 0
    a=M.mul(Ae if not s else a0,inv)
    b=M.mul(M.mul(r0,inv),M.mul(r0,inv))
    n2=Be^M.mul(b,b0);d2=b0;e2=r1^M.mul(M.sqrt(a),b0)
    if s:n2,d2=d2,n2
    cm=not n2
    if cm:n2,d2=d2,n2
    assert n2
    if cm and not s:
        assert d2==0 and e2==0,(t,r)
    return int(s),int(cm)
def main():
    sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
    from extract_factor_order import _options
    d.order=schedule(_options())
    rng=random.Random(631889)
    # Exhaust both bit transformations including inactive branches.
    cnt=0
    for c,x,y,k in itertools.product(range(2),repeat=4):
        if c and x:continue
        X,Y,K=x,y,k
        X^=c&K;Y^=c&X;K^=c&X
        if c:X,Y=Y,X
        if c:x,y=y,x
        x^=y
        if c:y,k=k,y
        x^=y
        assert (X,Y,K)==(x,y,k)
        cnt+=1
    # Linear in all data at either flag value. Test all three basis banks.
    for h in range(2):
        for i in range(36):
            x,y,z=[((1<<i)>>(12*k))&4095 for k in range(3)]
            u=x^M.mul(2048,y);t=y^(z if h else 0)
            assert (u^M.mul(2048,t),t)==(x^(M.mul(2048,z) if h else 0),y^(z if h else 0))
    counts=collections.Counter();branch=collections.Counter()
    for t in range(17,36):
        for j in range(96):
            er,_,_=v.make(rng,t)
            _,y,g,f=v.data8(M.syndromes(er));p,fl,c=v.extractor_old(y)
            A=v.pass_e(p,g[0],1,v.e_init(1,*g,True),True)
            B=v.pass_e(p,f[0],1,v.e_init(1,*f,False),False)
            s,cm=terminal(t,(A,B))
            counts[t]+=1
            branch['swap'+str(s)+'_zero'+str(cm)]+=1
            n,q,flags,_,_=v.end_block(A,B)
            if flags[1] and p[18]==v.Z:assert p[17]==v.Z
    rep=dict(cases=sum(counts.values()),branches=dict(branch),weights=dict(counts),escrow_bit_tests=cnt,padding_basis_cases=72)
    print(rep,flush=True)
    (src/'receipts/test63.json').write_text(json.dumps(rep,indent=2))
if __name__=="__main__":main()
