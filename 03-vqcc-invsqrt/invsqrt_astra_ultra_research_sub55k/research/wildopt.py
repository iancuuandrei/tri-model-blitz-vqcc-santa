# SPDX-License-Identifier: Apache-2.0
"""Search a linked slope/rounding/phase solution on a propagated support.
Each record is only a screen until the full priced binary is independently checked."""
from wildcasc import *
from soft65 import soft,slacks
from itertools import chain
def relax(A,B,E,F,T,d,stop=0):
    # Union of two equal-width scalar intervals. Only used as a proposal,
    # because the order of the two predicted phases can change after a fit.
    z0=E+subset_sum(A,d);z1=F+subset_sum(B,d)
    sel=(z0<z1)
    n=len(A)
    W=np.r_[np.where(sel,A,B),np.where(sel,B,A)]
    X=np.column_stack([((W[:,None]>>np.arange(33,dtype=U))&1).astype(float),np.ones(n*2)])
    X[n:,:33]*=-1
    rr=np.r_[T-np.where(sel,E,F),T+np.where(sel,F,E)]/SCALE
    h=highspy.Highs()
    h.setOptionValue('output_flag',False);h.setOptionValue('threads',1);h.setOptionValue('parallel','off')
    h.setOptionValue('solver','simplex');h.setOptionValue('presolve','off');h.setOptionValue('primal_feasibility_tolerance',1e-8)
    h.addCols(34,np.r_[np.zeros(33),1.],np.full(34,-1.e4),np.full(34,1.e4),0,np.zeros(35,np.int32),np.empty(0,np.int32),np.empty(0,float))
    h.setMaximize()
    nz,ix=np.nonzero(X)
    h.addRows(2*n,np.full(2*n,-highspy.kHighsInf),rr,len(ix),np.searchsorted(nz,np.arange(2*n+1)).astype(np.int32),ix.astype(np.int32),X[nz,ix])
    h.run();assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal
    p=np.asarray(h.getSolution().col_value)*SCALE
    return np.rint(p[:33]).astype(I),int(p[33])
def optimize(code,name,seed=42,search=8):
    z=terms(code);x=z['x'].astype(I)
    keys=trunc();d0=np.array(read('key11_basis')['model']['fit']['mods'],I)
    D=vars0(z);A,B,E,F,T=D
    ideal,m=relax(*D,d0)
    a,b=slacks(D,ideal)
    mx=np.maximum(a,b)
    print('relax',m,mx.min(),'force',[(k,int(np.sum(np.minimum(a,b)<k*1e6))) for k in (0,10,20,30,40)],flush=True)
    mask=np.flatnonzero((np.minimum(z['s0'],z['s1'])<=100000000)|(np.minimum(a,b)<=103000000)|(x<=255))
    data=[c[mask]for c in D]
    m0=boolmat(z,mask+1,keys)
    rng=np.random.default_rng(seed)
    a0,b0,e0,f0,t0=data
    seen=set();high=-1.e14;report=None
    indices=np.flatnonzero(a0!=b0);updates=[]
    assert len(indices)>160
    goal0=min(51e6,max(0,int(np.max([m-1e6,0]))))
    for it in range(search):
        bias=1e6*[2,5,8,2,6,9,1,3][it%8]
        target=min(m-1e5,goal0-1e6*[3,6,12,16,19,10,5,15][it%8])
        d=ideal.copy()if it%4!=3 else d0.copy()
        weights=np.exp(rng.normal(0,(it%5)*.24,len(mask)))
        for j in range(7):
            a,b=slacks(data,d);w=np.minimum(a,b)
            if j:
                obj=weights/(1+np.maximum(0,(target+bias-w)/1.e6))**(1.7 if j<4 else 2.2)
                dl=soft(data,b>a,target,target+bias,obj)
                if dl is None:break
                d=dl;a,b=slacks(data,d);w=np.minimum(a,b)
            for k in range(5):
                order=indices[np.argsort(w[indices]+rng.normal(0,k*1.35e6,len(indices)))]
                v,r=choices(m0,order)
                sign=b[v]>a[v];q=linear(r,sign)
                if q in seen:continue
                seen.add(q);bits=m0@mvector(q,len(keys))&1
                S=np.where(bits,b,a)
                ids=worst_rows(S,110)
                if high>0 and S.min()<high-50000000:continue
                steep=solve_lp(np.where(bits[ids],b0[ids],a0[ids]),np.where(bits[ids],f0[ids],e0[ids]),t0[ids],33)
                if steep['upper']<high:continue
                crit=solve_lp(np.where(bits,b0,a0),np.where(bits,f0,e0),t0,33)
                if crit['upper']<high:continue
                taps=[t for k,t in enumerate(keys) if q>>k&1]
                vec=express(z,taps)
                ABC=solve_lp(np.where(vec,B,A),np.where(vec,F,E),T,33,True)
                if ABC['upper']<=high:continue
                high=ABC['upper']
                report=dict(taps=taps,mask=hex(q),upper=float(high),bound=ABC['bound'],mods=ABC['mods'].tolist(),indices=x[ABC['active']].tolist())
                updates.append([it,j,k,round(high)])
                print('best',it,j,k,round(high),len(taps),flush=True)
    print('result',len(seen),high,flush=True)
    write(name,dict(id=code,support=len(z),relaxed=m,records=updates,tested=len(seen),winner=report))
if __name__=='__main__':optimize(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
