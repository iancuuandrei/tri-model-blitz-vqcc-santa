# SPDX-License-Identifier: Apache-2.0
"""Cross one-body rematching discontinuities with a restricted W correction."""
from layout import *
from boost import boost
def bridge(x,q,w,o,limit=.01976):
    # v_i=W_i.o. On a fixed eigensystem branch the packed derivative
    # of the one-body reconstruction is P2 - (P2.Pideal) P1.
    U=co.decode(q[N:],x.e)
    V=co.decode(q[:N],x.e)
    P=co.proj(U);A=co.proj(V)
    def err(z):
        d=(z@o[:,:,None]).reshape(-1)
        return co.matched(x.base-full(d@P),V)
    initial=err(w)
    loss=np.linalg.norm(initial[0])
    if loss<=limit:return w,o
    for it in range(4):
        E,ev,R,vals,order=err(w)
        M=P-(P@co.proj(R.T[order]).T)@A
        G=M@M.T
        rhs=M@pack(E)
        best=loss,w
        for ridge in (2.,.35,.05,.005):
            z=np.linalg.solve(G+ridge*np.eye(len(P)),rhs)
            dw=z.reshape(*w.shape[:2],1)*(o/np.sum(o**2,axis=1,keepdims=True))[:,None,:]
            scale=min(1.,.006/(np.linalg.norm(dw)+1e-18))
            for fraction in (1.,.55,.18):
                trial=w-fraction*scale*dw
                val=np.linalg.norm(err(trial)[0])
                if val<best[0]:best=val,trial
            if best[0]<limit:break
        if best[0]>=loss-1e-9:break
        loss,w=best
        if loss<=limit:break
    y=co.tensor(U,w)
    w,o=co.gap_retract(x,y,w,o)
    log('bridge',initial=float(np.linalg.norm(initial[0])*1000),**re.screen(x,q,x.e,w,o))
    return w,o
def main():
    os.environ['COUPLED_GPU']='1'
    p=Problem()
    f.plan=plan
    old=re.tune
    def patched(raw,q,w,o,name,cut,compressed):
        w,o=bridge(raw,q,w,o)
        return old(raw,q,w,o,name,cut,compressed)
    re.tune=patched
    for arg in sys.argv[1:]:
        if arg.startswith('boost:'):
            boost(*arg.split(':')[1:])
        else:
            src,name,spec,seed=arg.split(',')
            layout={int(j):int(m) for j,m in (pair.split('-') for pair in spec.split('+'))}
            f.reorder=lambda q,e,g,h:rearrange(q,e,g,h,layout,int(seed),1750)
            f.encode(p,src,name,layout,int(seed))
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
