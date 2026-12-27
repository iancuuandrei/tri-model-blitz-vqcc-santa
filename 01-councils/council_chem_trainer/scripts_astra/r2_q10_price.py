"""Full 1024-row truth-table test of each fresh shear fixture. Recheck e2 on the exact new rows and refills."""
from r2_price import *
def exact(U,W,M,tie):
    i,j=np.tril_indices(76);s=np.sqrt(1.+(i!=j))
    Y=np.vstack([w.T@((U[g][:,i]*U[g][:,j])*s) for w,g in zip(W,tie)])
    val=0.
    for a in range(0,len(i),64):
        e=Y[:,a:a+64].T@Y-M[a:a+64]
        val+=np.vdot(e,e)
    return 1000*np.sqrt(val)
if __name__=='__main__':
    M,A,g0=official_packed()
    z=np.load(HERE/'r2_shear_fit.npz')
    t=z['tie'];fit=exact(z['U'],z['W'],M,t)
    assert np.array_equal(addr(26)[0][76:].reshape(26,127)-76,t)
    out={}
    for pct in map(int,sys.argv[1:]):
        z=np.load(HERE/f'r2_shear_{pct}.npz');E=z['edges'];w=z['w'];k=z['k']
        q=canonical(z['words'].astype(int),E);u=decode(q,E)[0]
        e=exact(u[76:],w,M,t)
        stem={}
        for masked in (False,True):
            stats,words=compile_cost(q,k,'55',masked)
            v=decode(words,E)[0]
            e2=exact(v[76:],w,M,t)
            per=stats['paid']
            stem['refill' if masked else 'fixed']=dict(**stats,e=e2)
            print(pct,masked,stats['CCX'],e,e2,sum(stats['contradictions']),stats['bit_changes'],peak(),flush=True)
        out[pct]=stem;save('r2_q10_price.json',dict(fit=fit,data=out,peak=peak()))
