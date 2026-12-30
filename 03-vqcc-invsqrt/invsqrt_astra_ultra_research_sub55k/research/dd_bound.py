# SPDX-License-Identifier: Apache-2.0
"""Rank witnesses for direct-divider corrections with a materialized 12-bit word."""
from dd2_emit import *
from time_span import Lin,pack
def bits(x,n):return [pack(x>>i&1)for i in range(n)]
def rank(cols):
    A=Lin(0)
    for t in cols:A.add(t)
    return len(A.b)
def check():
    cfg=rd('dd7code');h=golden(14,6,-5,1)
    vals,_=setup(cfg,h)
    rng=np.random.default_rng(430218)
    x=np.unique(np.r_[np.arange(1,1024),rng.integers(1,N+1,72000)])
    k,q,p,u,*_=vals(x)
    fixed=[(1<<len(x))-1]+bits(q,7)+bits(np.minimum(k,7),3)
    T=p>>7;L=p&127
    S=fixed+bits(T,12)
    C=(u>>8)-T
    ct=cubic()
    table=np.array([(ct[j]-7)//3+2 for j in range(64)],I)
    coeff=table[(T>>6)&63]
    V=L*171%512
    spans=[]
    def add(k,B):
        assert len(B)<=37
        if spans:
            a=spans[-1]['columns'];r=rank(a+B)
            gain=r-rank(a);back=r-rank(B)
        else:gain=back=0
        spans.append(dict(name=k,wires_excluding_constant=len(B)-1,rank=rank(B)-1,fwd=gain,rev=back,columns=B))
    add('P',S+bits(L,7))
    add('third',S+bits(V,9))
    H=bits(coeff>>3,3)
    add('cubic_high',S+bits(V,9)+H)
    V=(V+(coeff>>3))%512
    add('high_added',S+bits(V,9)+H)
    add('unload_high',S+bits(V,9))
    A=8*V+(coeff&7)
    add('cubic_low',S+bits(A,12))
    for i in range(6,0,-1):
        for j in range(i+1,min(12,14-i)+1):
            t=((T>>(12-i))^(T>>(12-j)))&1
            A+=(1 if i==1 else -1)*(t<<(14-i-j))
        A&=4095
        add('row'+str(i),S+bits(A,12))
    W=((3*A+1)>>3)&511
    assert np.all(W==(((u>>1)-(T<<7))&511))
    add('rescale',S+bits(W,9))
    HH=bits(C>>2,3)
    add('high_carries',S+bits(W,9)+HH)
    add('lift',fixed+bits(u>>8,12)+bits(W,9)+HH)
    add('holds',fixed+bits(u>>8,12)+bits(W,9))
    add('U',fixed+bits(u,20))
    for v in spans:del v['columns']
    q=rd('dd64_q36_v1')
    rest=sum(a+b for key,_,_,a,b in q['emitter']['stages'] if not key.startswith('DD_') or key=='DD_SCALE')
    price=q['measured']['rotation_eq']+q['measured']['direct_T']/4
    low=sum(z['fwd']+z['rev'] for z in spans)
    sq=sum(z['fwd']+z['rev'] for z in spans if z['name'].startswith('row'))
    print('rank witnesses',[(w['name'],w['fwd'],w['rev'])for w in spans])
    print('correction',low,sq,'rest',rest,price,flush=True)
    write('dd64_rank',dict(sample=len(x),seed=430218,rows_sha256=digest(x.tobytes()),cuts=spans,DD2_correction_lower=low,triangle=sq,
        fixed_products=rest,phase=price,held_lower=36*(rest+low+price),triangle_only_lower=36*(rest+sq+price),
        scope='Same carried physical interfaces in both traversals, no additional data on unused lines at the cuts. Cost outside DD correction and the phase price held fixed.'))
if __name__=='__main__':check()
