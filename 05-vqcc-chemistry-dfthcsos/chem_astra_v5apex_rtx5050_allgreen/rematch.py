# SPDX-License-Identifier: Apache-2.0
"""After local relaxation, update assignments and high labels with exact hard acceptance."""
from working_set import limit_rss,peak_rss
limit_rss(358)
from transition import (sys,np,HERE,json,Raw,STEMS,digest,N,decode,y_of,refine,derivatives,
                        LogCPU,savejson,check,solve,assignment)
from screen_books import exact
import states

def optimize(name,tag,raw):
    prev=HERE/'runs'/name/tag
    info=json.loads((prev/'report.json').read_text())
    assert digest(prev/'grid'/'state.json')==info['state']
    assert digest(prev/'plans.json')==info['plan_sha256']
    meta=json.loads((prev/'plans.json').read_text())
    assert digest(HERE/('submission_'+STEMS[name]+'.npz'))==meta['parent']==info['parent']
    p=states.read(prev/'grid')
    tree,w,o,one,q=(p[k] for k in ('tree','w','o','one','q'))
    plans=meta['plans']
    log=LogCPU(prev.parent/('rematch'+tag))
    r,b,c=w.shape
    n=r*b
    z=np.arange(n)
    slot=z.reshape(r,b).repeat(b,axis=0)
    total=0
    for it in range(8):
        u,y,e,g,h=derivatives(raw,q,w,tree)
        old=np.linalg.norm(e)*1000
        del e,u,y
        safety=[1.007,.985,1.025,.965][it%4]
        bill=np.zeros((n,b));labels=[];prices=[]
        for plan in plans:
            a=plan['idx']
            price=solve(q[:,a],g[:,a],safety*h[:,a],np.asarray(plan['P']),plan['k'],radius=63,floor=-1)
            lab=np.array(plan['labels'],dtype='u2',copy=True)
            labels.append(lab)
            prices.append(price)
        order=z.copy()
        for turn in range(4):
            bill.fill(0.)
            for lab,price in zip(labels,prices):
                if turn>0 and it%2:
                    # Keep all one-body labels, including the boundary bank.
                    # At a fixed low assignment, each remaining G is independent.
                    start=(N+15)//16*16
                    t=lab[start:]
                    cand=price[order[start-N:]]
                    v=np.zeros(((len(t)+15)//16*16,price.shape[1]))
                    ar=np.arange(price.shape[1])
                    v[:len(t)]=cand[np.arange(len(t))[:,None],t[:,None]^ar]
                    high=v.reshape(-1,16,len(ar)).sum(1).argmin(1)
                    t^=np.repeat(high,16)[:len(t)].astype('u2')
                bill+=price[z[:,None],lab[N:][slot]]
            _,order=assignment(bill,b)
        assert np.all(order//b==z//b)
        candidate=q[order].copy()
        for plan,lab in zip(plans,labels):
            a=plan['idx']
            candidate[:,a],_=solve(q[order[:,None],a],g[order[:,None],a],safety*h[order[:,None],a],
                                    np.asarray(plan['P']),plan['k'],lab[N:],63,-1)
        ww=w.reshape(-1,c)[order].reshape(w.shape)
        f=exact(y_of(decode(candidate,tree),ww),raw.target)
        moved=int((order!=z).sum())
        log('assignment',it=it,old=old,proposed=f,moved=moved,safety=safety)
        if f<old-1.e-7:
            for plan,lab in zip(plans,labels):
                plan['labels']=lab;plan['G']=lab[::16]
                assert np.all((lab[::16,None]^np.asarray(plan['L'])).ravel()[:len(lab)]==lab)
            total+=moved
            meta['order']=np.r_[meta['order'][:N],np.asarray(meta['order'][N:])[order]]
            q,w=candidate,ww
            check(np.vstack((one,q)),plans,0)
        elif it>=3 and not moved: break
        check(np.vstack((one,q)),plans,0)
    initial=q.copy()
    e0=exact(y_of(decode(q,tree),w),raw.M)
    q=refine(raw,q,w,tree,plans,log,rounds=20)
    e1=exact(y_of(decode(q,tree),w),raw.M)
    check(np.vstack((one,q)),plans,0)
    state=states.save(log.path/'grid',tree=tree,w=w,o=o,one=one,init=initial,q=q)
    savejson(log.path/'plans.json',meta)
    info.update(state=state,plan_sha256=digest(log.path/'plans.json'),start_mHa=e0,polished_mHa=e1,
                source=tag,swaps=total,peak_bytes=peak_rss())
    savejson(log.path/'report.json',info)
    log('done',**info)
if __name__=='__main__':
    raw=Raw();raw.dual()
    for tag in sys.argv[2:]:optimize(sys.argv[1],tag,raw)
