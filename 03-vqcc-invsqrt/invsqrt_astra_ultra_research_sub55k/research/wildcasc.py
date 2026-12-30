# SPDX-License-Identifier: Apache-2.0
"""Attach the propagated phase words to a rigorous dual bound on a subset.
A positive relaxed value is never assigned to a candidate circuit."""
from wildduo import *
from fractions import Fraction
import subprocess
TS=np.dtype([('x','<i4'),('P','<i4'),('D','<i4'),('ctl','<u4'),('W0','<u8'),('W1','<u8'),('s0','<i8'),('s1','<i8'),('U','<i4'),('q','<u1'),('k','<u1'),('oct','<i1'),('pad','<i1')])
def pp(a,b,flip=0,dr=None,pr=None):
    if dr is None:dr={}
    if pr is None:pr={}
    return [int(a)|1024,int(b),int(flip)]+[int(dr.get(j,0))for j in range(7,18)]+[int(pr.get(j,0))for j in range(12,19)]
def prep(name,opts,cut=190000000):
    f=BASE/f'scratch/{name}_request.txt'
    data=''.join(' '.join(map(str,[j]+v))+'\n'for j,v in opts.items())
    if f.exists():
        assert f.read_text()==data
    else:
        f.write_text(data,newline='\n')
    assert all(not (BASE/f'scratch/wca{j}.bin').exists()for j in opts)
    cmd=[str(BASE/'scratch/wildcascade.exe'),'scratch/wild_key11.bin',str(f),str(cut)]
    s=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,text=True)
    (BASE/f'receipts/{name}.log').write_text(s.stdout,newline='\n')
    print(s.stdout[:1150],flush=True)
def terms(code):
    f=BASE/f'scratch/wca{code}.bin'
    assert f.exists()and f.stat().st_size%TS.itemsize==0
    return np.memmap(f,mode='r',dtype=TS)
def vars0(z):
    x=z['x'].astype(I);v=refs()[x-1]
    A=z['W0'];B=z['W1'];g=(z['oct'].astype(U)<<61)-v[:,0]
    return A,B,(g+(A<<28)).view(I),(g+(B<<28)).view(I),v[:,1].view(I)
def probe(code):
    z=terms(code)
    A,B,E,F,T=vars0(z);k=np.flatnonzero(A==B)
    r=solve_lp(A[k],E[k],T[k],33,True)
    obs=[(int(z['x'][k[j]]),q,y)for j,q,y in r['dual']]
    sub=solve_lp(A[k],E[k],T[k],33)
    print(code,len(k),int(r['upper']),flush=True)
    return dict(words=len(A),immutable=len(k),upper=r['bound'],upper_int=int(r['upper']),dual=obs,mods=r['mods'].tolist())
def examples():
    more=[(0,0),(512,0),(768,0),(896,0),(960,0),(992,0),(1008,0),(1023,0),(0,64),(0,96),(0,112),(896,96),(0,1),(1023,127)]
    opts={i:pp(a,b) for i,(a,b)in enumerate(more)}
    prep('wc_initial',opts)
    results={j:probe(j)for j in opts}
    write('wc_initial',dict(candidates=opts,results=results))
if __name__=='__main__':examples()
