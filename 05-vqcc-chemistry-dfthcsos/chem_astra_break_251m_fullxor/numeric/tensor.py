# SPDX-License-Identifier: Apache-2.0
"""Optional mathematical donor arm. Learn a span and plane factors, discarding
wire assignments, scheduling, original fanouts, linear layer and cleanup.
The donor text in Jake's repository is netlist-derived. This arm is
reported separately from synthesis that has no netlist-derived inputs.
"""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,'inherited')
from synth import *
ADDR=[pack((np.arange(A)>>i)&1) for i in range(11)]
def mon(m):return pack((np.arange(A)&m)==m)
def targets(W,k):
    return wordcols(W[:,5*k:5*k+5]^(W[:,5*(k-1):5*k] if k else 0))
def read(p):
    z={**dict(enumerate(ADDR)),128:ALL}
    for j,m in enumerate([3,5,6,9,10]):z[17+7*j]=mon(m)
    P=[];U=[]
    for line in p.read_text().splitlines():
        if line.startswith('s '):
            v=line.split()
            def ev(a):return reduce(xor,(z[128 if token=='~' else int(token)] for token in a))
            a=ev(v[3:v.index('*')]);b=ev(v[v.index('*')+1:v.index('>') if '>' in v else len(v)])
            q=int(v[1])
            if q>=46:
                U.append((a,b));z[q]=a&b
            else:
                P.append((a,b))
    return U,P
def lift(h):return sum(65535<<(16*i) for i in bits(h))&ALL
def bank(f):return sum(((f>>(16*i))&1)<<i for i in range(77))
def norm(x):return x^(ALL if x&1 else 0)
def canonical(rows):
    S=span(map(norm,rows));ans=[]
    for i in sorted(S):
        x=S[i][0]
        for j,y in zip(sorted(S),ans):
            if (x>>j)&1:x^=y
        ans.append(x)
    return ans
def report(root):
    w=np.load('inherited/guarded.npz')['angle_words']
    b=np.load('inherited/plans/factor.npz')['angle_words']
    z=np.load('inherited/seed/plans/factor.npz')['angle_words']
    tensors={}
    for k in CODED:
        p=Path(root)/f'angle_k_{k}.plan'
        U,P=read(p)
        d=[a&b for a,b in U]
        hi=[x for x in d if lift(bank(x))==x]
        mixed=[x for x in d[6:] if x not in hi]
        lo=[mon(m) for m in range(1,16) if m&(m-1)]
        V=[ALL,*ADDR,*lo,*hi,*mixed]
        T=[a&b for a,b in P]
        S=span(V+T)
        H=span(V)
        assert len(H)==99
        assert all(solve(H,x)!=None for pair in P for x in pair)
        errors=[]
        for W in [w,b,z]:
            miss=[x for x in targets(W,k) if solve(S,x)==None]
            errors.append(len(miss))
        print(k,'H',len(hi),'M',len(mixed),'P',len(P),'rank',len(S),'target miss',errors,'masks',[(i,hex(y&65535)) for i,(x,y) in enumerate(U) if i>=74])
        tensors[k]=dict(donor_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),high=[hex(bank(x)) for x in canonical(hi+ADDR[4:])],merged=sorted([[hex(norm(x)),hex(norm(y))] for x,y in U[6+len(hi):74]]),points=sorted(hex(x) for x in d[74:]),planes=sorted([list(map(hex,canonical(pair))) for pair in P]))
    Path('tensor.json').write_text(json.dumps(tensors,indent=1)+'\n')
if __name__=='__main__':report(sys.argv[1])
