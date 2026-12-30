"""Does the scale code transfer to fusion36 unchanged? Numerical only."""
from scale_probe import solve, np, main, reference, observable, N, HERE, json, ft
import oracle,angles,idle
from exception import offset
cfg=angles.fit()
def keys(k,q,u):
    y,r=main(q,u);f=np.minimum(k,7)&3
    return ((f*128+(q&127))<<20)+(u&1048575),(((f*8+(q&7))<<25)+(y&33554431))*4+(r&3)
def phase(x,y,k):
    w=observable(y,k)
    ta,to=reference(x)
    z=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-ta).view(np.int64)
    return w,z,to
def direct(w,z,to):
    e=z+cfg['bias']+((w[:,None]>>np.arange(33))&1)@np.array(cfg['delta'])
    return to-np.abs(e)
def fit_affine(v,q,f,err):
    must=err.any(axis=0)
    cols={f'{z}{i}':(a>>i)&1 for z,a,b in [('u',v,20),('q',q,7),('f',f,2)] for i in range(b)}
    cols['one']=np.ones_like(v)
    sol=solve([a[must] for a in cols.values()],err[0,must])
    if sol is None:return [],None
    names=[col for i,col in enumerate(cols) if (sol>>i)&1]
    sel=sum([cols[z] for z in names],np.zeros_like(v))&1
    return names,sel
def run():
    x=np.arange(1,16384,dtype=np.int64)
    k,q,p,u,y,r=oracle.words(x,'root')
    f=np.minimum(k,7)&3
    u0=u^idle.folded_bit(q,u,k)
    assert np.array_equal(main(q,u0)[0],y)
    out={}
    for name in ['before','after']:
        def shifted(v):return idle.adjusted(q,u+v,k)[0] if name=='before' else main(q,u0+v)[0]
        def evalv(v):return direct(*phase(x,shifted(v),k))
        m=np.stack([evalv(-1),evalv(1)])
        err=m<cfg['margin']
        vv=evalv(2*(f&1)-1)
        out[name]=dict(errors_f0=int((vv<=0).sum()),errors_minus_plus=(m<=0).sum(axis=1).tolist(),impossible_x=x[(m<=0).all(axis=0)].tolist())
        if not err.all(axis=0).any():
            for variable in (u0,u):
                names,sel=fit_affine(variable,q,f,err)
                if sel is not None:
                    print('solution',name,names,flush=True)
                    out[name].update(affine_plus=names,affine_word='pre' if variable is u else 'post',min_slack=int(evalv(2*sel-1).min()))
                    break
        print(out[name],flush=True)
    names,sel=fit_affine(u0 if out['after'].get('affine_word')=='post' else u,q,f,err)
    if sel is not None:
        proto=u0+2*sel-1
        high=keys(k,q,proto)
        out['after'].update(invalid=int(((proto<-(1<<19))|(proto>=(1<<19))|((proto^p)<0)).sum()))
    low1=np.empty(N-len(x),np.int64);low2=np.empty_like(low1)
    w=np.empty(N,np.int64);e=np.empty_like(w);tol=np.empty_like(w)
    w[:len(x)],e[:len(x)],tol[:len(x)]=phase(x,idle.adjusted(q,u+2*(f&1)-1,k)[0],k)
    for j in range(16384,N+1,65536):
        xx=np.arange(j,min(j+65536,N+1),dtype=np.int64)
        kk,qq,pp,uu,yy,rr=oracle.words(xx,'root')
        adjusted=uu^idle.folded_bit(qq,uu,kk)
        l1,l2=keys(kk,qq,adjusted)
        low1[j-16384:j-16384+len(xx)]=l1
        low2[j-16384:j-16384+len(xx)]=l2
        w[j-1:j-1+len(xx)],e[j-1:j-1+len(xx)],tol[j-1:j-1+len(xx)]=phase(xx,yy,kk)
    if sel is not None:
        out['after'].update(duplicates_U=int(N-len(np.unique(np.r_[low1,high[0]]))),duplicates_YR=int(N-len(np.unique(np.r_[low2,high[1]]))))
        print('after',out['after'],flush=True)
    cand=[keys(k,q,u0+z) for z in (-1,1)]
    blockers=np.zeros_like(err)
    for j,lo in enumerate((low1,low2)):
        lo.sort()
        for i in range(2):
            v=cand[i][j]
            blockers[i]|=lo[np.searchsorted(lo,v).clip(0,len(lo)-1)]==v
    needed=blockers|err
    np.savez_compressed(HERE/'control_constraints.npz',needed=needed)
    report=dict(colliding_choices=blockers.sum(axis=1).tolist(),impossible_x=x[needed.all(axis=0)].tolist())
    if not needed.all(axis=0).any():
        for variable in (u0,u,p):
            names,sv=fit_affine(variable,q,f,needed)
            if sv is not None:
                up=u0+2*sv-1
                assert not needed[sv,np.arange(len(x))].any()
                key1,key2=keys(k,q,up)
                report.update(affine_plus=names,affine_word='post' if variable is u0 else 'pre' if variable is u else 'P',min_slack=int(evalv(2*sv-1).min()),duplicates_U=int(N-len(np.unique(np.r_[low1,key1]))),duplicates_YR=int(N-len(np.unique(np.r_[low2,key2]))),invalid=int(((up<-(1<<19))|(up>=(1<<19))|((up^p)<0)).sum()))
                break
    out['after']['joint']=report
    print('joint',report,flush=True)
    del low1,low2
    (HERE/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
    fit=ft.fit(w,e,tol,mask=sum(int(m)<<i for i,m in enumerate(cfg['mask'])))
    out['before']['refit_f0']={z:fit[z] for z in ['min_slack','actual_failed','worst_x','charge','lp_upper_estimate']}
    print(out['before']['refit_f0'])
    (HERE/'transfer.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
