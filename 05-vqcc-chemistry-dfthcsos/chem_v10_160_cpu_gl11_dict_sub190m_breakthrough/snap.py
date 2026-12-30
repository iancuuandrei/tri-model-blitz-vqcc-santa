# SPDX-License-Identifier: Apache-2.0
"""Finite table experiments. Reordered projectors, Schur-weighted integer Lloyd updates and assignment."""
from start import *
from measure import prepare,chart156,decode156,make_car5_rows,choices,optimal
from mapping import address
from refit import fit_w,fit_offset,basis,mat,xy,evaluate,update,ref,raw
from scipy.optimize import linear_sum_assignment
import types,gc
sys.path.insert(0,str(F))
sys.path.insert(1,str(w.parent/'chem_v10_146_rtx5050_r9_r8_lowA_sub243m'))
os.environ['COUPLED_GPU']='0'
import coupled as co
from joint_tree_1body import solve_one
from shared_residue import plan
cap()
def permute_B(x,h,idx,k,first):
    ids=idx[76:].reshape(11,127)
    z=x[:,first:];wt=h[:,first:].copy()
    # Protect H1 exactly, even when its empirical stiffness was very small.
    perm=np.arange(len(x))
    def centers():
        left=np.zeros((1<<k,z.shape[1]));right=np.zeros_like(left)
        np.add.at(left,idx,wt[perm]*z[perm])
        np.add.at(right,idx,wt[perm])
        means=np.rint(left/right.clip(1e-32)).clip(-32,31)
        means[idx[:76]]=z[:76]
        return means
    history=[]
    for it in range(10):
        mu=centers()
        history.append(float(np.sum(wt[perm]*(z[perm]-mu[idx])**2)))
        if it and history[-1]>=history[-2]-1e-13:break
        for j,G in enumerate(ids):
            sl=slice(76+j*127,76+(j+1)*127)
            cost=wt[sl]@(mu[G]**2).T-2*(wt[sl]*z[sl])@mu[G].T
            perm[sl]=linear_sum_assignment(cost.T)[1]+sl.start
    return perm,centers()[idx],history
def permute_C(x,h,m,n,ex):
    first=75-5*n
    p=np.zeros(75,int)
    p[first:]=np.tile((30-m+4-np.arange(5))//5,n)
    # The boundary intersects only 52 rows of group zero. Select the heaviest legal 52.
    perm=np.arange(len(x));stop=16*ex
    score=(h[76:203,first:]@(4.**p[first:]-1))
    perm[76:203]=76+np.argsort(-score)
    hist=[]
    # Shared prefixes for adjacent constrained batches. Exempt rows have zero penalty.
    for t in range(7):
        wt=h[perm].copy();wt[:stop]=0
        H,z=optimal(x[perm],wt,p,shared=True);z[:stop]=x[perm[:stop]]
        hist.append(float(np.sum(wt*(z-x[perm])**2)))
        if t and hist[-1]>=hist[-2]-1e-12:break
        for j in range(11):
            a=max(76+127*j,stop);b=76+127*(j+1)
            rows=perm[a:b].copy();banks=np.arange(a,b)//16
            cost=np.zeros((b-a,b-a))
            for ell in range(first,75):
                q=x[rows,ell,None];res=H[banks,ell][None,:]
                cost+=h[rows,ell,None]*(q-choices(q,1<<p[ell],res))**2
            perm[a:b]=rows[linear_sum_assignment(cost.T)[1]]
    H,z=optimal(x[perm],np.where(np.arange(len(x))[:,None]<stop,0.,h[perm]),p,shared=True)
    z[:stop]=x[perm[:stop]]
    return perm,z[:,first:],hist,p
def trial(name,version,n,mode,ex=0):
    tag=f'{version}_{name}_{n}_{mode}_{ex}'
    path=Path('chem/'+tag+'.json')
    if path.exists():return
    start=time.monotonic();first=75-n*5
    def log(*args):print(tag,round(time.monotonic()-start,1),cap(),*args,flush=True)
    f,car,x,mid,h,order,sha=prepare('11_127_'+name)
    e=f['tree_edges'];A=len(x);orig=decode156(f['angle_words'],e)
    # A common zero carrier keeps the suffix literally constant and is a valid 7-bit gauge.
    car[:]=0
    x,mid=chart156(orig,e,car);x=np.rint(x)
    data=dict(input_sha=sha,order=order)
    if version=='B':
        ids,ops=address(1<<mode,A)
        perm,tail,hist=permute_B(x,h,ids,mode,first)
        data.update(CX=ops,cosets=len(set(ids)),H1_distinct=len(set(ids[:76])))
    else:
        perm,tail,hist,p=permute_C(x,h,mode,n,ex)
        data.update(p=p,exempt_H2=16*ex-76,exempt_H1=76)
    inds=(perm[76:]-76).reshape(11,127)
    assert np.array_equal(np.sort(inds,axis=1),np.arange(1397).reshape(11,127))
    W,o,S,beta,base=basis(f)
    W=W.reshape(-1,W.shape[-1])[inds]
    q=(x[perm]%128).astype('u1')
    warm=decode156(q,e)
    delta=float(np.max(abs(abs(np.sum(warm*orig[perm],axis=1))-1)))
    assert delta<1e-12
    before=xy(orig,f['W']);after=xy(warm,W)
    delta_y=float(np.linalg.norm(before-after))
    assert delta_y<1e-12
    del before,after
    q[:,first:]=(tail%128).astype('u1')
    def assert_contract():
        if version=='B':
            assert np.array_equal(q[:,first:],q[np.unique(ids,return_index=True)[1][ids],first:])
        else:
            assert not np.any((q[16*ex:]^q[::16][np.arange(16*ex,A)//16])&((1<<p)-1))
            for j in range(15-n+1,15):
                assert not np.any((q[16*ex:,5*j:5*j+5]^q[16*ex:,5*j-5:5*j])&((1<<p[-5:])-1))
    assert_contract()
    data.update(perm=perm,loss=hist,projector_overlap_error=delta,Y_drift=delta_y)
    z=update(f,angle_words=q,W=W,H2_I=o.reshape(11,-1)+W.sum(1))
    data['snap']=evaluate(z)
    log('snap',data['snap']['e1_mHa'],data['snap']['e2_mHa'])
    z,wi=fit_w(z,75 if n==1 else 36)
    W,o,S,beta,base=basis(z);o=o.reshape(11,-1);y=xy(decode156(q,e),W)
    model=types.SimpleNamespace(e=e,base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta))
    H=base-mat(o.ravel()@y)
    cand,oc,rec=solve_one(H,e,car[:76].astype(int),plan(0,levels=[]),W,o,y,model.g0,bits=7,seed=160,rounds=10,limit=46.99998)
    protect=np.zeros(75,bool)
    if version=='B':protect[first:]=True;cand[:,first:]=q[:76,first:]
    def refine(a,b):
        aa,rows,loss=co.polish_one(base-mat(b.ravel()@y),a,e,rounds=2,protected=protect)
        oo=co.absorb_one(model,y,W,b,rows,cut=.0185)
        return float(np.linalg.norm(co.matched(base-mat(oo.ravel()@y),rows)[0])),aa,oo
    opts=[refine(q[:76],o),refine(cand,oc)]
    err,q[:76],o=min(opts,key=lambda x:x[0])
    del y
    assert_contract()
    z=update(z,angle_words=q,H2_I=o+W.sum(1))
    z,oi=fit_offset(z,10)
    data.update(post=evaluate(z),one_trials_mHa=[v[0]*1000 for v in opts],W_refit=wi,offset=oi,seconds=time.monotonic()-start,peak=cap())
    np.savez(path.with_suffix('.npz'),**z)
    g.safe_dump_json(path,data);log('final',data['post'])
if __name__=='__main__':
    for job in sys.argv[1:]:
        v,name=job[0],job[1:]
        tasks=[(1,16,8),(1,16,5),(1,14,8),(1,14,5),(3,16,8),(3,16,5),(3,14,8),(3,14,5)] if v=='C' else [(n,k,0) for n in (1,3,7,10) for k in (9,8)]
        for n,m,ex in tasks:
            trial(name,v,n,m,ex);gc.collect()


