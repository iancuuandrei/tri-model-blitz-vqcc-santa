# SPDX-License-Identifier: Apache-2.0
"""Exact offset elimination and alternating one-body projector/word fitting."""
from gate import *
from scipy.linalg import solve
from topology import decode_on
def correct(W,O,A0,Y,G,gap=3.914901):
    # This changes only the one direction in each copy space parallel to o_r.
    O=O.reshape(W.shape[0],W.shape[2])
    H=A0-unpack(O.ravel()@Y)
    d=np.linalg.eigvalsh(H)
    z=gap-G-np.sum(abs(d)-d)
    if z<=0:raise ValueError('infeasible projected gap')
    s=np.sqrt(.5*np.sum(O**2)/z)
    p=O/np.maximum(np.linalg.norm(O,axis=1,keepdims=True),1.e-30)
    R=W+(s-1)*(W@p[...,None])*p[:,None,:]
    assert np.max(abs((R@(O/s)[...,None])-(W@O[...,None])))<1e-12
    return R,O/s,H
def pow2(M):
    return M[...,i]*M[...,j]*fac
def offsets(A,Y,o,V,base,ridge=.00025):
    # For F=H-V^T Lambda(H) V, dF=(I-Pv^T Pe)dH where rows
    # of Pe encode exact spectral projectors in the isometric packing.
    H=A-unpack(o@Y)
    d,Q=np.linalg.eigh(H)
    rows,idx=linear_sum_assignment(-np.abs(V@Q))
    Pv=pow2(V[rows[np.argsort(idx)]])
    Pe=pow2(Q.T)
    J=Y-(Y@Pe.T)@Pv
    F=pack(H)-d@Pv
    Hn=J@J.T
    Hn.flat[::len(Hn)+1]+=ridge
    direction=solve(Hn,J@F-ridge*(o-base),assume_a='pos',check_finite=False)
    best=(np.linalg.norm(F),o)
    for scale in [1.,.6,.25,.1,.04]:
        cand=o+scale*direction
        err=assignment(A-unpack(cand@Y),V)
        if err<best[0]:best=(err,cand)
    return best
def fit_one(A,Y,o0,b,nrounds=9,seed=192):
    h=A-unpack(o0@Y)
    d,V=np.linalg.eigh(h)
    ow=words(encode(V.T),b)
    o=o0.copy()
    start=assignment(h,from_words(ow,b))
    ow,e1=polish(h,ow,b,steps=35,seed=seed)
    print('one',start,e1,flush=True)
    records=[dict(round=-1,e1=float(e1),delta=0.)]
    for k in range(nrounds):
        v=from_words(ow,b)
        err,o=offsets(A,Y,o,v,o0,ridge=.00032 if k<5 else .00009)
        h=A-unpack(o@Y)
        ow,e1=polish(h,ow,b,steps=13,seed=seed+k+1)
        records.append(dict(round=k,e1=float(e1),delta=float(np.linalg.norm(o-o0))))
        print('one gn',k,err,e1,np.linalg.norm(o-o0),flush=True)
        if e1<.0193:break
    return o,ow,records
def tilted_offset(A,Y,den,price,steps=125):
    # The dual interval for |h|-h+price*max(h,0) is [-price,2].
    x=den.copy();prev=x.copy()
    for k in range(steps):
        H=A+unpack((Y@x)@Y)
        d,Q=np.linalg.eigh(unpack(x)-H/7.5)
        nx=pack((Q*np.clip(d,-price,2.))@Q.T)
        x=nx+k/(k+3)*(nx-prev)
        prev=nx
    return -Y@prev
def process(name,dst=None,rounds=11,price=0.,alias=None):
    f=np.load(name+'.npz',allow_pickle=False)
    b=int(f['bits']);assert b==7
    edges[:]=f['tree_edges']
    z=f['angle_words'].astype(np.int64)
    U=from_words(z,b)
    W=f['w'].astype(float)
    refv=np.load('reference.npz')
    M=refv['v'];A=refv['a'];G=float(refv['g0'])
    D=pack(np.load('density.npy'))
    Y=makeY(U,W)
    o0=tilted_offset(A,Y,D,price) if price else -Y@D
    name=alias or name
    o,oq,rec=fit_one(A,Y,o0,b,rounds)
    # Choose the better of two exact gap eliminations using the true Frobenius cost.
    R,O,H=correct(W,o,A,Y,G)
    S,T,_=projected(A,G,M,Y,W,o)
    def score(w,o):
        y=makeY(U,w)
        return metrics(A-unpack(o.ravel()@y),G,w,o,from_words(oq,b),np.linalg.norm(y.T@y-M))
    rank1=score(R,O)
    scales=score(S,T)
    print('rank one',rank1,'column scales',scales,flush=True)
    if (rank1['error_2'],rank1['lambda_eff'])>(scales['error_2'],scales['lambda_eff']):R,O=S,T
    allq=np.concatenate((oq,z.reshape(-1,n-1)))
    gauge=canonical(allq,b)
    rows=from_words(gauge,b)
    original=from_words(allq,b)
    align=np.sign((rows*original).sum(1))
    deviation=float(np.max(abs(rows-align[:,None]*original)))
    assert deviation<2.e-13
    U=rows[n:].reshape(U.shape)
    Y=makeY(U,R)
    h=A-unpack(O.ravel()@Y)
    result=metrics(h,G,R,O,rows[:n],np.linalg.norm(Y.T@Y-M))
    r,nb,c=R.shape
    cost=SpinFreeData_V1(r,nb,c,n,10,b)
    outer,inner=cost.outer_state_prep_qubit_cost(),cost.inner_state_prep_qubit_cost()
    Q=outer['persistent']+inner['persistent']+5*b+max(outer['temporary'],inner['temporary'],128-(len(gauge)-1).bit_length()-5*b)
    T=cost.outer_state_prep()+cost.inner_state_prep()+cost.givens_rotations()
    result.update(name=name,shape=R.shape,brot=b,ranks=ranks(gauge,b),Q=int(Q),T_heur=int(T),positive_price=price,
        rank_one=rank1,scales=scales,gauge_error=deviation,onebody=rec,addresses=len(gauge))
    path=Path(name+'-measured.npz')
    np.savez(path,U=U,W=R,H2_I=O+R.sum(1),**ref.load_fixed_shifts(),tree_edges=edges,angle_words=gauge,brot=b)
    result['npz_sha256']=sha256(path.read_bytes()).hexdigest()
    if dst:
        if not result['pass_metrics']:raise ValueError('not eligible to package')
        p=Path(dst);p.mkdir(exist_ok=True)
        (p/'submission.npz').write_bytes(path.read_bytes())
    print('MEASURE',name,result,flush=True)
    Path(name+'-measured.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':
    for job in sys.argv[1:]:process(*job.split('='))
