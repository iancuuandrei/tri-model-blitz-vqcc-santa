"""Exact local variable projection on a deterministic set of one-/two-word and projector exchange moves.
Diagnostic only. Other groups fixed. No offset/gap/one-body/LCU constraints or file writes."""
from geometry import *
from scipy.linalg import qr,eigvalsh
def measure(path,M,ns=9):
    with np.load(path) as a:
        w=a['W']; r,b,c=w.shape; e=a['tree_edges'].astype(int)
        q=a['angle_words'][n:].astype(int)
    u=decode(q,e)
    Y=build(u,w)
    e0=loss(Y,M)
    print(path.name,'e0',e0,flush=True)
    # Choose one mu quantile from each group. All single live steps. Short aligned pairs.
    rng=np.random.default_rng(8731)
    results=[]
    for g in range(ns):
        sl=slice(g*b,(g+1)*b);yg=Y[g*c:(g+1)*c]
        mu=np.linalg.norm(w[g]@yg,axis=1)
        idx=mu.argsort()[round((b-1)*((g+.5)/ns))]
        a=g*b+idx
        def apply(Z):
            return M@Z-Y.T@(Y@Z)+yg.T@(yg@Z)
        P=rows(u[sl])
        Q=qr(np.delete(P,idx,axis=0).T,mode='economic')[0]
        NQ=apply(Q);Z=Q.T@NQ
        # A nonorthogonal projection chart introduces no linearization error.
        def proj(V):
            D=rows(V).T
            D-=Q@(Q.T@D)
            lengths=np.linalg.norm(D,axis=0)
            assert lengths.min()>1e-8
            return D/lengths
        # Anchor cost ||N||^2 = ||Y'Y-M||^2 + 2 <N,yg'yg> - ||yg'yg||^2.
        n2=(e0*1e-3)**2+2*np.sum(yg.T*apply(yg.T))-np.sum((yg@yg.T)**2)
        def trial(V):
            h=proj(V)
            nh=apply(h)
            G=Q.T@nh;d=(h*nh).sum(axis=0)
            block=np.empty((b,b))
            block[:-1,:-1]=Z
            out=[]
            for x,t in zip(G.T,d):
                block[:-1,-1]=block[-1,:-1]=x;block[-1,-1]=t
                ev=eigvalsh(block,check_finite=False,driver="evd")
                out.append(np.sqrt(max(0,n2-np.sum(np.maximum(ev[-c:],0)**2)))*1e3)
            return np.array(out)
        d=np.eye(75,dtype=int)
        steps=np.vstack([d,-d])
        v=decode((q[a]+steps)%128,e)
        live=1-np.abs(v@u[a])>1e-13
        steps=steps[live];v=v[live]
        singles=trial(np.vstack([u[a],v]))
        # 16 most promising single steps, then all distinct-column pairs of these.
        take=steps[np.argsort(singles[1:])[:16]]
        l,h=np.triu_indices(len(take),1)
        moves=(take[l]+take[h])[np.sum(take[l]*take[h],axis=1)==0]
        pair=trial(decode((q[a]+moves)%128,e))
        # Also test the best of 32 foreign projectors correlated to this leave-out direction.
        h=proj(u[a:a+1])
        ids=np.delete(np.arange(len(u)),np.arange(g*b,(g+1)*b))
        rel=np.abs(np.einsum('ki,ij,kj->k',u[ids],unpack(h.T)[0],u[ids]))
        ext=trial(u[ids[np.argsort(rel)[-32:]]])
        z=singles[0];ds=singles[1:]-z; dp=pair-z; de=ext-z
        print('g,row,mu,refit,single,pair,foreign',g,idx,mu[idx],z,ds.min(),dp.min(),de.min(),flush=True)
        results.append((z,len(ds),len(dp),len(de),sum(ds< -1e-7),sum(dp< -1e-7),sum(de< -1e-7),min(0.,ds.min(),dp.min(),de.min())))
    print('sums [baseline, #1, #2, #foreign, #wins1, #wins2, #winsF, sum of best delta per row]',np.sum(results,axis=0))
    peak()
if __name__=='__main__':
    M,A,g0=raw()
    measure(b7/'q7tight-measured.npz',M)
