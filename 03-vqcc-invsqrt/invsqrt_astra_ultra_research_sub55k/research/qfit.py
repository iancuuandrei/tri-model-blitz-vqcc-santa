# SPDX-License-Identifier: Apache-2.0
"""Find low-rank phase selectors on legal hardware cuts. GF(2) linear operations are free.
Study the signed-pair representation using #69's physical frames."""
from time_span import *
from words import *
from foldphase import pattern
from itertools import combinations
def eprofile(x):
    w=get()[x-1]
    H=(w['W'].view(I)>>30)&7
    k=w['k'].astype(I);y=w['Y'].astype(I)
    inputs={}
    for i in range(1,8):inputs[f'h{i}']=pack((H==i).astype(np.uint8))
    fl=[]
    for mode in ('obs','near','exact','inflight'):
        a,b,c,d,z=pattern(w['W'].view(I),k,y,mode)
        fl.extend([pack((a*(k<5)).astype(np.uint8)),pack((c*(k<5)).astype(np.uint8))])
    return list(inputs.values()),fl
def linear2(q,M):
    """Two tiers of elimination. Keep nulls to permit lower rank realizations."""
    b={}; vecs=[];null=[]
    def add(x,ex):
        j=len(vecs)
        vecs.append(ex)
        m=1<<j
        while x:
            k=x.bit_length();z=b.get(k)
            if z is None:b[k]=(x,m);return
            x^=z[0];m^=z[1]
        null.append(m)
    add(M,())
    ids=[]
    for i,a in enumerate(q):
        if not a:continue
        n=len(b);add(a,(i,))
        if len(b)>n:ids.append(i)
        else:null.pop();vecs.pop()
    D=len(vecs)
    for i,j in combinations(ids,2):add(q[i]&q[j],(i,j))
    def solve(x):
        m=y=0
        while x:
            k=x.bit_length();z=b.get(k)
            if z is None:y^=1<<(k-1);x^=1<<(k-1);continue
            x^=z[0];m^=z[1]
        return y,m
    return solve,vecs,null,D
def r2(s,v,D):
    r=[0]*36
    s>>=D
    while s:
        i=(s&-s).bit_length()-1;s^=1<<i
        a,b=v[i+D];r[a]^=1<<b;r[b]^=1<<a
    t={}
    for x in r:
        while x:
            k=x.bit_length()
            if k not in t:t[k]=x;break
            x^=t[k]
    return len(t)//2
def survey():
    x=np.r_[np.arange(1,4097,dtype=I),sample(4096,33117)]
    lines=source()
    pos=set(i for i,s in enumerate(lines) if s.startswith('Z_POW'))
    tr=Trace(lines,x,pos)
    print('phases',sorted(pos),flush=True)
    H,F=eprofile(x);M=tr.one
    def cases():
        for i in range(1,128):
            a=0
            for j in range(7):
                if i>>j&1:a^=H[j]
            yield (i,-1),a
            for j,f in enumerate(F):yield (i,j),a^f
        for j,f in enumerate(F):yield (0,j),f
    # zero key K at H=0, K bits 0..6 indicate H=1..7.
    targets=list(cases())
    initial={};used={}
    for i in sorted(tr.states):
        if i<6950 or i>7870:continue
        sol,vs,null,D=linear2(tr.states[i],M)
        vec=[sol(a) for a in H+F]
        forms=[(0,0)]
        for a,b in vec[:7]:forms+=[(v^a,w^b) for v,w in forms]
        for (f,l),val in targets:
            a,b=forms[f]
            if l>=0:
                u,v=vec[7+l];a^=u;b^=v
            if a:continue
            k=r2(b,vs,D)
            key=f'{f}.{l}'
            if k<2 or key not in initial or initial[key][0]>=k:
                if k:
                    for mask in null:
                        q=r2(b^mask,vs,D)
                        if q<k:k=q;b^=mask
                if key not in initial or k<initial[key][0]:
                    initial[key]=[k,i,[vs[j] for j in members(b)]]
                if k<=2:used.setdefault(key,[]).append([i,k])
    for key in ('85','106','72','125','102','120','15','124','86','31','112','96','64'):
        print(key,[(i,initial.get(f'{key}.{i}',(99,0))[:2]) for i in (-1,0,1,2,3)])
    print('counts',len(initial),Counter(v[0] for v in initial.values()),flush=True)
    write('selector_survey',dict(solutions=initial,cuts=used,rows=len(x)))
def members(x):
    while x:
        k=x&-x;yield k.bit_length()-1;x^=k
if __name__=='__main__':survey()
