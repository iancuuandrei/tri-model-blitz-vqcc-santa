# SPDX-License-Identifier: Apache-2.0
"""Scan-only operation census, exact direct incremental walk counts, FFT view counts."""
from pathlib import Path
import numpy as np
import sys,json
from functools import cache
from trace_plan import mul
from provision import sha
r=Path(__file__).resolve().parent
def census(p):
    data=json.loads(p.with_suffix('.resources.json').read_text())
    assert sha(p)==data['sha256']
    h=next(v for v in data['stages'] if v['stage']=='chien')
    with p.open('rb') as f:
        f.seek(16)
        version,q,b,n=np.fromfile(f,'<u4',4)
        counts=np.fromfile(f,'<u8',9)
        assert version==2 and q==889
        for _ in range(int(n)):
            f.seek(16,1)
            ln,lw=np.fromfile(f,'<u4',2)
            f.seek(int(ln)+4*int(lw),1)
        packet,size=np.fromfile(f,'<u8',2)
        assert packet==1 and size==counts[0]
        f.seek(h['start'],1)
        ops=np.fromfile(f,'u1',h['ops'])
    def cnt(code):return int(np.count_nonzero(ops==code))
    return dict(sha=data['sha256'],operations=len(ops),CX=cnt(33)+cnt(161),SWAP=cnt(34)+cnt(162),
                X=cnt(17)+cnt(145),CZ=cnt(32)+cnt(160),classical_XOR=cnt(194),
                CCX=cnt(49)+cnt(177),CCZ=cnt(48)+cnt(176),HMR=cnt(80)+cnt(208))
ex=[1]
for _ in range(4094):ex.append(mul(ex[-1],2))
exp=np.array(ex,dtype=np.int32)
lg=np.zeros(4096,dtype=np.int32)
lg[exp]=np.arange(4095)
@cache
def weight(x):return sum(mul(x,1<<i).bit_count() for i in range(12))
def incremental(m):
    # Coefficient 0 holds the previous evaluation. Advance with public
    # differences of powers and restore the constant at the end.
    logs=np.arange(4095//m)[:,None]+(4095//m)*np.arange(m)
    logs=logs.reshape(-1)
    logs=logs[exp[logs]>=70]
    assert len(logs)==4026
    cols=exp[(logs[:,None]*np.arange(1,36))%4095]
    padded=np.pad(cols,((1,1),(0,0)))
    w=np.array([weight(i) for i in range(4096)],dtype=np.int64)[padded[:-1]^padded[1:]]
    return int(w.sum()+w[:,:34].sum())

def fft():
    # Normalized subspace polynomials, triangular basis and the recursive
    # 32-point views, using the emitter's same fixed control conventions.
    def ev(c,x):
        a=0
        for b in reversed(c):a=mul(a,x)^b
        return a
    def inv(x):return ex[(-int(lg[x]))%4095]
    def scalar(x):
        if x==1:return (0,0)
        assert x
        col=[mul(x,1<<i) for i in range(12)]
        rows=[sum(((a>>j)&1)<<i for i,a in enumerate(col)) for j in range(12)]
        cn=sw=0
        for i in range(12):
            p=next(j for j in range(i,12) if (rows[j]>>i)&1)
            if p!=i:sw+=1;rows[i],rows[p]=rows[p],rows[i]
            for j in range(12):
                if i!=j and (rows[j]>>i)&1:cn+=1;rows[j]^=rows[i]
        return cn,sw
    phi=[]
    a=[0,1]
    for k in range(6):
        b=ev(a,1<<k);phi.append([mul(v,inv(b)) for v in a])
        t=[0]*(2*len(a)-1)
        for i,x in enumerate(a):t[2*i]^=mul(x,x);t[i]^=mul(x,b)
        a=t
    basis=[[1]]
    for i in range(1,36):
        k=i.bit_length()-1;t=[0]*(1+i)
        for j,x in enumerate(basis[i^(1<<k)]):
            for l,y in enumerate(phi[k]):t[j+l]^=mul(x,y)
        basis.append(t)
    cn=sw=0
    for M in (35,36):
        for v in basis[:M]:
            cn+=2*sum(weight(x) for x in v[:-1])
            for t in (v[-1],inv(v[-1])):
                c,s=scalar(t);cn+=c;sw+=s
        for offset in range(0,4096,32):
            cn+=2*(M-32)*weight(ev(phi[5],offset))
            for k in range(5):
                for a in range(offset,offset+32,2<<k):cn+=2*(1<<k)*(12+weight(ev(phi[k],a)))
    return dict(CX=cn,SWAP=sw)
if __name__=='__main__':
    data=dict(circuit=census(r/'dqi.kmb'),fft_both_directions=fft(),
              direct_CX={m:incremental(m) for m in (4095,117,195,273,315,455)})
    if len(sys.argv)>1:data['reference']=census(Path(sys.argv[1]))
    print(json.dumps(data,indent=2))
    (r/'receipts/linear.json').write_text(json.dumps(data,indent=2))

