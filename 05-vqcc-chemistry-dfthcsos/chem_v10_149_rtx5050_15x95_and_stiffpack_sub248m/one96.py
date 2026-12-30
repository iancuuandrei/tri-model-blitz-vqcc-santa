# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# Astra 98. See adapt98.py and NOTICE for changes.
# SPDX-License-Identifier: Apache-2.0
"""Fresh constrained one-body solutions. Only the first four full 16-row banks may be relabelled."""
from project96 import *
from axis96 import adjust,target
from physics import one_grid,polish_one,absorb_one,active_offsets,rotate,gap_retract,soften,STEP,summary
from grouped import y_of
def rematch(q,grid,H,e,spec,rng,path):
    g,h=prices1(grid,H,e)
    high=[];regular=[];omega=[];local=[]
    post=frame(grid,e,OFF[:76])[0]
    for ch in spec:
        lo,hi,m=ch['start'],ch['stop'],ch['mode']
        s=slice(5*lo,5*hi)
        if type(m)==int:
            regular.append((ch,regular_price(grid,g,h,e,ch,path),np.array(ch['tags'][:76],'u2')))
        else:
            prev=q[:76,s].reshape(76,2,5)
            delta=np.ascontiguousarray((prev[:,0]^prev[:,1])&63,'i4')
            p=post[:,s].reshape(76,2,5)
            costs=conditional(p,h[:,s].reshape(76,2,5))
            if m=='omega':
                rank=bank.prices(costs,GP,False)[0].astype('f4')
                omega.append((p,costs,rank,delta))
            else:local.append((costs,delta))
    if omega:
        P=np.stack([r[0] for r in omega],1)
        diff=np.ascontiguousarray((P[:,:,0]^P[:,:,1])&63,'i4')
        costs=np.ascontiguousarray(np.stack([v for _,v,_,_ in omega],1),'f4')
        quad=ct.CDLL(str(HERE/'quad96.dll')).quad93;quad.restype=ct.c_double
    order=np.ascontiguousarray(np.argsort(-np.abs(matched(H,decode(post,e))[3])),'i4')
    best=None
    for it in range(7):
        M=np.zeros((76,76))
        for ch,pr,T in regular:tag_prices(pr,T,30-ch['mode'],M)
        for cost,delta in local:
            delta[:64]=local_delta(cost,order,8)[:64]
            for a in range(5):M+=cost[:,a][:,delta[:,a]].T
        for p,cost,rank,delta in omega:
            for i in range(0,64,16):
                besttag=rank[order[i:i+16]].sum(0).argmin()
                M[i:i+16]+=rank[:,besttag]
            for a in range(5):M[64:]+=cost[:,a][:,delta[64:,a]].T
        if it==0 or not omega:order[:]=linear_sum_assignment(M)[1]
        z=0.
        if omega:
            ranks=np.ascontiguousarray(M,'f4')
            z=quad(76,5*len(omega),B144,4,int(rng.integers(1<<28)),ptr(order),ptr(diff),ptr(costs),ptr(ranks))
        z+=M[np.arange(76),order].sum()
        if best is None or z<best[0]:best=z,order.copy(),[T.copy() for _,_,T in regular]
        if it>0 and z==prev:break
        prev=z
        for ch,pp,T in regular:
            _,ids,A=pp[0]
            block=np.ascontiguousarray(A[ids,order])
            S=1<<(30-ch['mode']);ar=np.arange(S)
            for j in rng.permutation(T.shape[1]):
                if T.shape[1]==1:v=block[:64,0]
                else:
                    v=np.empty((64,S))
                    chain.dll.tag_costs(64,T.shape[1],S,0,T.shape[1],int(j),block.ctypes.data,T.ctypes.data,v.ctypes.data)
                xyz=v.reshape(4,16,S)
                low=T[:16,j]^T[0,j]
                byhigh=sum(xyz[:,i,ar^f] for i,f in enumerate(low))
                T[:64,j]=(byhigh.argmin(1)[:,None]^low[None,:]).ravel()
    _,order,tags=best
    out,d,_=frame(grid[order],e,OFF[:76])
    for (ch,_,_),T in zip(regular,tags):
        ch['tags'][:76]=T.tolist()
        s=slice(5*ch['start'],5*ch['stop'])
        out[:,s]=project_regular(out[:,s]^OFF[:76,s],(g[order]*d)[:,s],h[order,s],ch,T)^OFF[:76,s]
    for ch in spec:
        if type(ch['mode'])==int:continue
        s=slice(5*ch['start'],5*ch['stop'])
        src=out[:,s].reshape(76,2,5); hh=h[order,s].reshape(76,2,5)
        old=q[:76,s].reshape(76,2,5)
        delta=np.ascontiguousarray((old[:,0]^old[:,1])&63,'i4')
        if ch['mode']=='omega':delta[:64]=omega_delta(src[:64],hh[:64],32,6)
        else:delta[:64]=local_delta(conditional(src[:64],hh[:64]),np.arange(64),14)
        ys=local_finish(bank.signed(src),hh,delta)
        out[:,s]=bank.physical(ys.reshape(76,-1),out[:,s])
    return out
def fresh(raw,path,q,w,spec,kappa,seed):
    from polish96 import one
    q=q.copy()
    y=y_of(decode(q[76:],raw.e),w)
    o=soften(raw,y,raw.offsets(y,w)[0],kappa)
    wh,oh=gap_retract(raw,y,w,o)
    y=y_of(decode(q[76:],raw.e),wh)
    H=raw.base-unpack(oh.ravel()@y)
    grid=one_grid(H,raw.e,share=.057 if kappa==.10 else .068,inner=55)
    grid,_,err=polish_one(H,grid,raw.e,rounds=10)
    with TemporaryDirectory(dir=path,prefix='one',ignore_cleanup_errors=True) as tmp:
        q[:76]=rematch(q,grid,H,raw.e,spec,np.random.default_rng(seed),Path(tmp))
    verify_partition(q,spec)
    q[:76],pre=one(q[:76],H,raw.e,spec,16)
    rows=decode(q[:76],raw.e)
    if pre>.01938:oh=absorb_one(raw,y,wh,oh,rows,cut=.01938)
    oh=active_offsets(raw,y,wh,oh,rows,cut=.01950)
    wh,oh=gap_retract(raw,y,wh,oh)
    wh,oh=rotate(wh,oh,230)
    def refine(ww,oo):
        y=y_of(decode(q[76:],raw.e),ww)
        H=raw.base-unpack(oo.ravel()@y)
        q[:76],est=one(q[:76],H,raw.e,spec,10)
        return y,est
    y,est=refine(wh,oh)
    info('fresh',kappa,err*1000,pre*1000,est*1000)
    if est>.01968:
        wh,oh,_=target(raw,y,wh,oh,decode(q[:76],raw.e),46.93630,.01924,.004)
        wh,oh=rotate(wh,oh,180)
        y,est=refine(wh,oh)
        info('offset',est*1000)
    if est>.01966:
        wh,oh,_=adjust(raw,raw.e,q,wh,oh,46.9354,.01933,.0006,.18)
        wh,oh=rotate(wh,oh,180)
        _,est=refine(wh,oh)
        info('axis',est*1000)
    verify_partition(q,spec)
    return q,wh,oh
if __name__=='__main__':
    checkenv()
    from polish96 import loadq,save_result
    path=HERE/'pilot'/sys.argv[1]
    raw=Raw();raw.dual()
    z=path/'greedy.npz';raw.e=np.load(z)['tree_edges']
    cfg=json.loads((path/'config.json').read_text())
    q,w,o=loadq(z)
    spec=cfg['chains']
    q,w,o=fresh(raw,path,q,w,spec,.10,696)
    save_result(raw,path,'new',q,w,o,{},load())
    savejson(path/'rematched.json',cfg)

