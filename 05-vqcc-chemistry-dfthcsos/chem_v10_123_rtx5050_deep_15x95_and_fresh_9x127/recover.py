# Modified #123 to share the read-only matrix.
# SPDX-License-Identifier: Apache-2.0
"""Sequential CPU one-body annealing, joint gap retraction and weighted refit."""
from chemistry import *
from table import *
import coupled as co
import onebody_residue as ob
def screen(raw,q,e,w,o):
    Y=tensor(co.decode(q[N:],e).reshape(*w.shape[:2],N),w)
    info,H=co.summary(raw,Y,w,o,co.decode(q[:N],e))
    info['e2_mHa']=1000*np.linalg.norm(Y.T@Y-raw.M)
    return {k:float(v) for k,v in info.items()}
def onebody(raw,grid,w,e,kappa=.115,rounds=190,seed=606):
    U=co.decode(grid,e).reshape(*w.shape[:2],N)
    y=tensor(U,w)
    d=density(raw.base,lambda z:(y@z)@y,raw.d,n=2300)
    o=-(y@d).reshape(len(w),-1)
    o=co.soften(raw,y,o,kappa)
    wh,oh=co.gap_retract(raw,y,w,o)
    yh=tensor(U,wh)
    H=raw.base-full(oh.ravel()@yh)
    q=co.one_grid(H,e,share=.058,inner=56)
    q=gauge(q,e)
    pattern=np.zeros((N,5),int)
    levels=ob.plan(0)
    loss=ob.evaluate(q,e,H)[0]
    log('one-start',e1=1000*loss,kappa=kappa)
    for j,temp in enumerate((0.,2.8e-7,1.1e-7)):
        a,_,_=ob.anneal(q,e,pattern,levels,H,rounds if temp else 35,30,temp,temp*.007,seed+j)
        a,v,_=ob.anneal(a,e,pattern,levels,H,42,90,seed=seed+j+20)
        if v<loss:q,loss=a.astype('u1'),v
    rows=co.decode(q,e)
    if loss>.0191:oh=co.absorb_one(raw,yh,wh,oh,rows,cut=.0191)
    O=co.active_offsets(raw,yh,wh,oh,rows,cut=.01925)
    wf,of=co.gap_retract(raw,yh,wh,O)
    wf,of=rotate(wf,of,n=165)
    H=raw.base-full(of.ravel()@tensor(U,wf))
    a,v,_=ob.anneal(q,e,pattern,levels,H,52,75,seed=seed+55)
    if v<ob.evaluate(q,e,H)[0]:q=a.astype('u1')
    return np.vstack([q,grid]),wf,of
def tune(raw,q,w,o,name,cut=.01936,compressed=False,fast=False):
    recs=[]
    e=raw.e
    L=.01998 if len(w)==24 or compressed else .01995
    def mark(i):
        m=screen(raw,q,e,w,o)
        flag=strict(len(w),m,compressed)
        key=(not flag,max(0.,max(m['e1_mHa'],m['e2_mHa'])-1000*L)+25*max(0,m['lambda_eff']-(46.98 if len(w)==24 else 46.96)),m['e2_mHa']+1.6*max(0,m['lambda_eff']-46.92))
        path=export(name+'_'+str(i),q,e,w,o)
        recs.append(dict(file=path.name,metrics=m,pass_gate=flag,order=key,sha256=sha(path)))
        log('screen',name=path.name,passed=flag,**m)
        if peak()>=850000000:raise MemoryError()
        return flag,m
    mark('start')
    for j,(alpha,eta,bound,n) in enumerate([(4.,8e-7,cut,310),(7.,3e-7,cut+.00011,350),(14.,1.4e-7,min(L-.00011,cut+.00035),405),(20.,7e-7,L-.00007,395),(21.,1.8e-6,L-.000045,460)]):
        if len(w)==24 and j>2:eta*=3.2
        w,o,st=co.fit(raw,q,w,o,n if not fast else n//2,alpha,eta,bound)
        ok,m=mark(j)
        if ok and (j>1 or m['e2_mHa']<19.35) and m['lambda_eff']<46.928:break
        if j==1 and m['e2_mHa']>21.5 and m['e1_mHa']<20 and m['lambda_eff']<46.98:break
        if fast and j>=2:break
    best=min(recs,key=lambda z:z['order'])
    save(ROOT/'checks'/f'{name}.json',dict(trials=recs,best=best,rank=audit(q)))
    return best
def rawmodel(e):
    raw=Chemistry()
    raw.M=np.load(ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'M.npy',mmap_mode='r')
    raw.e=e
    return raw
def run(tag,name,kappa=.115):
    with np.load(ROOT/'runs'/f'{tag}.npz') as z:
        e,w=z['edges'],z['w']
        if 'theta' in z:
            assert not z['active'].any()
            q=co.words(z['theta'])
        else:q=z['q']
    raw=rawmodel(e)
    q=gauge(q,e)
    Q,W,O=onebody(raw,q,w,e,kappa)
    assert audit(Q)['pure_columns']==75
    return tune(raw,Q,W,O,name)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    print(run(*sys.argv[1:3],float(sys.argv[3])))


