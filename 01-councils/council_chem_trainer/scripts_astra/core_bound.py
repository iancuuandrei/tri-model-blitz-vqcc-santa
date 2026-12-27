"""Strengthen the rotation-invariant mixed-sign floor using a PSD witness on abs(WW^T).
Independent verification of the offset witness and final bound. No numerical fitting."""
from ledger import *
m=3.914898
def core(W):
    G=W@W.transpose(0,2,1); X=abs(G)
    a=np.maximum(-G,0).sum()
    delta=0.; norms=[];eig=[];entries=[]
    for A in X:
        d,V=np.linalg.eigh(A)
        Y=V[:,d<-1.e-10]
        B=Y@Y.T
        B/=max(np.max(B-np.diag(np.diag(B))),1.e-8)*(1.+1.e-9)
        # Factor form gives PSD. The diagonal is unconstrained.
        f=np.max(B-np.diag(np.diag(B)))
        assert f<=1.
        reward=-.5*np.vdot(A,B); delta+=max(0.,reward)
        norms.append(np.linalg.norm(B));eig.append(d.min());entries.append(f)
    return dict(entry=a,psd=delta,total=a+delta,min_abs_eig=min(eig),max_dual_norm=max(norms),max_off=max(entries))
if __name__=='__main__':
    data=json.loads((HERE/'ledger.json').read_text())['data']
    dual=json.loads((HERE/'dual.json').read_text())['results']
    assert len(dual)==len(samples)
    M,A,g0=official_packed();del M
    f=np.load(HERE/'dual_witness.npz',allow_pickle=False)
    i,j=np.tril_indices(76);scale=np.sqrt(1.+(i!=j))
    out={}
    for name,p in samples.items():
        z=np.load(p,allow_pickle=False);W=z['W']
        assert sha(p)==data[name]['sha']
        u=decode(z['angle_words'].astype(int),z['tree_edges'])[0][76:].reshape(*W.shape[:2],76)
        B=core(W); D=f[name];t=float(f[name+'_tau']);eig=np.linalg.eigvalsh(D)
        assert np.allclose(D,D.T) and eig.min()>=-2 and eig.max()<=2/t and 0<t<=(-g0+B['total'])/m
        # The same dual evaluated without a packed tensor or packed products.
        yD=np.concatenate([w.T@np.sum((v@D)*v,axis=1) for w,v in zip(W,u)])
        eta=t*(g0-m+np.vdot(D,A)-.5*np.vdot(yD,yD))
        assert abs(eta-dual[name]['best']['dual'])<1.e-8
        fixed=data[name]
        bound=np.sqrt(m*(-g0+B['total']+eta))
        rot=np.sqrt(fixed['gap']*(-g0+B['total']+fixed['spectrum']+fixed['offset_lower']))
        assert rot<=fixed['leff']+1.e-8 and bound<=fixed['leff']+1.e-8
        out[name]=dict(**B,tau=t,eta=eta,any_offset=bound,rotation=rot)
        print(name,out[name],flush=True)
    save('core_bound.json',dict(results=out,peak=peak()))
