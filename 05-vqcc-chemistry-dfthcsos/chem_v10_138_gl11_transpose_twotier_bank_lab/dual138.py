# SPDX-License-Identifier: Apache-2.0
"""Numerical lower bounds for fixed two-body words using a larger linear model.

D = target - sum_i P_i.T @ Z_i @ P_i.
F(Z)_i = sum_j G_ij Z_j G_ij.T, G = P P.T.
The normal residual is R_i = P_i D P_i.T. Distance squared to the
entire linear subspace is ||D||² - <R,F^-1 R>, bounded below using
F >= lambda_min(G) I for block-orthonormal rows. Double precision diagnostics, not interval proofs.
"""
from projection import *
lib()
from lambda_floor_polish import I,J,SCALE
from onebody_residue import decode
def ip(x,y):return np.sum(x*y)
def project(q,e,shape):
    r,b,c=shape
    u=decode(q[76:],e)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    P=np.empty((r,b,len(I)))
    for i,ui in enumerate(np.split(u,r)):
        h=ui[:,I]*ui[:,J]*SCALE
        d,V=np.linalg.eigh(h@h.T)
        if d.min()<1.e-10:return dict(skipped='rank deficient group')
        P[i]=(V.T@h)/np.sqrt(d[:,None])
    M=np.load(VROOT/'M.npy',mmap_mode='r')
    m2=sum(ip(M[k:k+128],M[k:k+128]) for k in range(0,len(M),128))
    C=np.stack([(a@M)@a.T for a in P])
    del M
    G=(P.reshape(r*b,-1)@P.reshape(r*b,-1).T)
    del P
    eig=float(np.linalg.eigvalsh(G).min())
    mu=eig-1.e-9
    if mu<=1.e-9:return dict(skipped='ill-conditioned full span',eig=eig)
    GG=G.reshape(r,b,r,b).transpose(0,2,1,3).copy()
    def F(z):
        ans=np.empty_like(z)
        for i in range(r):
            ans[i]=(GG[i]@z).transpose(1,0,2).reshape(b,-1)@G[i*b:(i+1)*b].T
        return ans
    z=np.zeros_like(C)
    R=C.copy();p=R.copy();s=ip(R,R)
    avg=np.zeros_like(z);weight=0
    for it in range(1,601):
        w=F(p)
        alpha=s/ip(p,w)
        z+=alpha*p;R-=alpha*w
        ss=ip(R,R)
        avg+=z/max(ss,1.e-40)
        weight+=1/max(ss,1.e-40)
        if it%50==0:
            zbar=avg/weight
            Hz=F(zbar)
            rr=C-Hz
            if ip(rr,rr)<.00015*mu:break
        p=R+(ss/s)*p;s=ss
    z=avg/weight
    H=F(z)
    resid=C-H
    err2=float(m2-2*ip(z,C)+ip(z,H))
    # For any block-diagonal X, <X,GXG> >= mu * tr(X.T X G).
    # In the whitened chart tr(X.T X G) = ||X||^2. Independently
    # construct a feasible correction P.T G^-1 diag(R) P and bound
    # its squared Frobenius norm. Both bounds control the same loss.
    lower_ii=min(np.linalg.eigvalsh(GG[i,i])[0] for i in range(r))
    cond_bound=float(ip(resid,resid)/(mu*(lower_ii-1.e-9)))
    Ginv=np.linalg.inv(G)
    Hinv=Ginv.reshape(r,b,r,b).transpose(0,2,1,3)
    correction2=0.
    for i in range(r):
        v=(Hinv[i]@resid).transpose(1,0,2).reshape(b,-1)@G[i*b:(i+1)*b].T
        correction2+=ip(resid[i],v)
    assert correction2>0
    correction=min(cond_bound,float(correction2))
    return dict(iterations=it,min_eig_G=eig,cond_bound=cond_bound,direct_norm=float(correction2),residual_sq=err2,normal_correction_cap=correction,
        relaxed_floor_mHa=1000*max(0.,err2-correction-1e-9)**.5,
        relaxed_candidate_mHa=1000*max(0.,err2)**.5)
VROOT=V
if __name__=='__main__':
    assert sha(VROOT/'M.npy')==json.loads(Path('raw_pins.json').read_text())['packed']
    pins=json.loads((VROOT/'inputs.json').read_text())
    assert pins['cache']['source']==json.loads(Path('raw_pins.json').read_text())['inputs']['FCIDUMP']
    results={}
    keys=sorted(Path('deep').glob('*.json'),key=lambda f:('n7_mode1' not in f.stem,'n7_mode2' not in f.stem,f.stem))
    for f in keys[:4]:
        d=json.loads(f.read_text());k=f.stem
        rec=json.loads((Path('raw')/f.name).read_text());tab=Table(rec['r'])
        q,_=tab.make(rec['fi'],rec['nj'],rec['m'],rec['L'])
        assert hashlib.sha256(q.tobytes()).hexdigest()==d['qhash']
        e=tab.z['e']
        t=time.time()
        ans=project(q,e,tab.z['W'].shape)
        assert ans.get('relaxed_floor_mHa',0)<=1000*d['error_2']+.0001
        results[k]=dict(**ans,raw_refit_mHa=1000*d['error_2'],peak_bytes=peak(),seconds=time.time()-t)
        save('dual.json',results)
        print(k,results[k],flush=True)
