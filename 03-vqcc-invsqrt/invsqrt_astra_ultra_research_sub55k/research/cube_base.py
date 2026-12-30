# SPDX-License-Identifier: Apache-2.0
"""Combine a cheaper low cubic bit with a freely retimed terminal parity."""
from box import *
from words import DT
def variant(m):
    for (bit,k),v,o in variants():
        if bit==0 and k==m:return v
    raise KeyError(m)
def make(m):
    h=variant(m)
    flag=model(h);assert not flag,(m,flag)
    f=BASE/f'scratch/C{m}.bin'
    dt=np.dtype([('W0','<u8'),('W1','<u8'),('s0','<i8'),('s1','<i8'),('U','<i4'),('q','<u1'),('k','<u1'),('oct','<i1')])
    delta=delta0()
    if not f.exists():
        a=f.with_suffix('.tmp')
        with a.open('wb') as out:
            for w,x,q,k,p,u in coeffs(h):
                z=w[x-1];t=np.empty(len(x),dtype=dt)
                t['U']=u;t['q']=q;t['k']=k;t['oct']=z['oct']
                t['W0'],t['W1']=fields(w,z,u)
                for j in ('0','1'):
                    W=t['W'+j]
                    err=((W<<28)+(z['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
                    t['s'+j]=refs()[x-1,1].view(I)-np.abs(err+subset_sum(W,delta))
                t.tofile(out)
        a.replace(f)
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def compute(m):
    t=make(m)
    z=t['s0'];fit=[]
    for side in ('old','optimistic'):
        if side=='optimistic':z=np.maximum(t['s0'],t['s1'])
        indices=np.r_[np.arange(255),worst_rows(z,250)]
        choose=(t['s0']<t['s1']) if side=='optimistic' else np.zeros(len(t),bool)
        r=full_response(t,t,choose,indices)
        print(m,side,r['min_margin'],r['min_x'],r['failures'],flush=True)
        fit.append(r)
    samples={}
    for i,d in enumerate([delta0()]+[r['mods'] for r in fit]):
        for n in (0,25,40,45,50,52,55,60,65):
            if n==0:a,b=domains(t,t,d)
            v=(a<n*1e6);u=(b<n*1e6);s=int(np.sum(v&u))
            f=int(np.sum(v^u));one=int(np.sum(v&~u))
            samples[f'{i}_{n}']=[s,f,one]
            if n in [0,45,55]:print(i,n,s,f,one,flush=True)
    write(f'cbase{m}',dict(m=m,N=N,control='affine',fits=fit,events=samples))
if __name__=='__main__':compute(int(sys.argv[1]))
