"""Exact nearest-lattice audit and exact dual certificate for a 32-angle
drop on the real Lane1 mask set, allowing an arbitrary independent bias."""
from r2_env import *
import highspy as hi
sys.path.insert(0,str(LS))
import core,angles
grid=1<<61
def dual(rows):
    # variables z: 32 angle deltas, free intercept, minimum margin
    base=np.array([(int(m)>>np.arange(1,33))&1 for _,m,e,t in rows],dtype=I)
    mat=np.column_stack([base,np.ones(len(rows),dtype=I)])
    e=np.array([v[2] for v in rows],dtype=I)
    tol=np.array([v[3] for v in rows],dtype=I)
    mat=np.column_stack([np.r_[mat,-mat],np.ones(2*len(rows),dtype=I)])
    rhs=np.r_[tol-e,tol+e]
    D=mat.shape[1];M=len(rhs)
    s=hi.Highs()
    s.setOptionValue('output_flag',False);s.setOptionValue('threads',1);s.setOptionValue('solver','simplex')
    s.addVars(M,np.zeros(M),np.full(M,hi.kHighsInf))
    s.changeColsCost(M,np.arange(M,dtype=np.int32),rhs/(1<<27))
    for j in range(D):
        ids=np.flatnonzero(mat[:,j]);t=int(j==D-1)
        s.addRow(t,t,len(ids),ids.astype(np.int32),mat[ids,j].astype(float))
    s.run();assert s.getModelStatus()==hi.HighsModelStatus.kOptimal
    weights=np.array(s.getSolution().col_value)
    active=np.flatnonzero(weights>1.e-10)
    R=[[Fraction(int(k)) for k in r]+[Fraction(j==D-1)] for j,r in enumerate(mat[active].T)]
    for j in range(len(active)):
        idx=next(i for i in range(j,D) if R[i][j]!=0)
        R[j],R[idx]=R[idx],R[j]
        b=R[j][j];R[j]=[k/b for k in R[j]]
        for i in range(D):
            if i==j:continue
            u=R[i][j]
            if u:R[i]=[p-u*q for p,q in zip(R[i],R[j])]
    vals=[R[j][-1] for j in range(len(active))]
    assert min(vals)>0 and sum(vals)==1
    assert all(sum(a*int(b) for a,b in zip(vals,t))==0 for t in mat[active,:-1].T)
    exact=sum(f*int(b) for f,b in zip(vals,rhs[active]))
    return dict(bound=float(exact),exact=str(exact),support=[(int(rows[j%len(rows)][0]),1 if j<len(rows) else -1,str(f)) for j,f in zip(active,vals)])
def lattice(alpha,fine,delta,c):
    starts=[round(grid*c)%grid]
    for v in alpha:
        s=round(grid*v)
        starts.extend([(j+s)%grid for j in starts])
    starts=np.array(sorted(starts),I)
    return np.concatenate([starts-grid,starts,starts+grid]),fine,round(grid*delta)
def family(L,f):
    w=1/3**L
    delta=w/2**f
    # Replace the last negative weight by positive on a complemented
    # selector. Its native offset is exactly 3^-L by construction.
    a=[t for i in range(1,L+1) for t in (-1/3**i,1/3**i+delta/2**i)]
    return lattice(a,f,delta,w if L==5 else 0)
def nearest(target,params):
    starts,f,d=params
    W=((1<<f)-1)*d
    t=target.view(I)&(grid-1)
    lo=np.searchsorted(starts,t-W);hi=np.searchsorted(starts,t,side='right')
    # Include endpoints of BOTH adjacent ribbons even when another ribbon covers t.
    a=starts[hi]-t;b=starts[lo-1]+W-t
    diff=np.where(a< -b,a,b)
    for k in range(int(np.max(hi-lo))):
        ix=np.flatnonzero(hi-lo>k)
        u=t[ix]-starts[lo[ix]+k]
        e=((u+(d//2))//d)*d-u
        diff[ix]=np.where(np.abs(e)<np.abs(diff[ix]),e,diff[ix])
    return target+diff.astype(U)
def main():
    npth=PEER/'scripts_neon/m8_exp2_results.json'
    nr=load(npth)['verified_3m']
    cases={'L2_31':family(2,27),'L3_30':family(3,24),'L5_29_offsetless':family(5,19)}
    for nm,row in [('peer_L5_29',nr[0]),('peer_L5_28',nr[1])]:
        cases[nm]=lattice(row['alphas'],row['f_fine'],row['delta'],row['y0'])
    out={};pool={};witness=set(angles.WITNESS)
    coeff=angles.fit();vec=np.array(coeff['delta'],I)
    for x in chunks(24576):
        B,e,t=angles.features(x)
        ref=reference(x)
        assert np.array_equal(t,ref[1])
        theta=ref[0]+(e+B@vec).astype(U)
        check(out,'calibrated',x,theta,ref)
        for label,par in cases.items():
            check(out,label+'_ideal',x,nearest(ref[0],par),ref)
            check(out,label+'_on_lane',x,nearest(theta,par),ref)
        bad=(theta-ref[0]).view(I)-B[:,0]*coeff['angles'][0]
        v=t-np.abs(bad)
        take=np.unique(np.r_[np.argpartition(v,24)[:24],np.flatnonzero(v<0),
                            np.array([a-x[0] for a in witness if x[0]<=a<=x[-1]],dtype=I)])
        for k in take:
            i=int(x[k]);m=sum(int(b)<<j for j,b in enumerate(B[k]))
            pool[i]=(i,m,int(e[k]-B[k,0]*(1<<28)),int(t[k]))
    for key,v in out.items():
        R=33 if key=='calibrated' else int(key.split('_ideal')[0].split('_on_lane')[0].split('_offsetless')[0].split('_')[-1])
        v['T_eq']=price(v['margin'],R,2 if key=='calibrated' else 1)
    cert=dual(list(pool.values()))
    print(out,cert['bound'],len(cert['support']),flush=True)
    assert cert['bound']<0
    report('angles',dict(phase=out,certificate=cert,LP_rows=len(pool)),[npth,LS/'angles.py',LS/'exception.py',LS/'router.py'])
if __name__=='__main__':main()
