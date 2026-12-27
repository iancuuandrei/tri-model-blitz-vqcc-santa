"""Identical tied checkpoint, balanced chart, block-Kronecker optimizer and single-thread CPU-time caps.
The peer M5 proposal and strided-coset routines are used unchanged on the reduced chemistry tensor."""
from r2_fit import *
from discrete import search
m02=importlib.import_module('02_quantization_arena_m24')
m06=importlib.import_module('06_strided_babai_inloop_piggyback_and_iterated_obq')
assert np.array_equal(m02.make_tie_map('S2_6_40_15')[-1],ids)
Zmd=m02.TiedDFTHC(M,I,J,scale,R,B,C,ids)
edges=T.balanced_tree(N);chart=T.Chart(edges,7);clk=time.process_time
FRACS=[.025,.055,.10,.16,.24,.35,.50,.68,.85,1.]
def abstree(U,W):
    tree=Tree(U,W);tree.ed=list(map(tuple,edges));cover=np.eye(N);sub=[]
    for p,r in reversed(tree.ed):
        cover[p]+=cover[r];sub.append(cover[p].copy())
    tree.sub=np.stack(sub[::-1]);tree.depth=tree.sub.sum(0)
    return tree
class Integrated(T.ProbTheta):
    """Use the derivative of BOTH the summed row response and subtree mass (not frozen stiffness)."""
    def fg(self,x):
        a,w=self.split(x)
        f,g,state=fg(a,w,self.tree,pen=(self.h,64.,0.))
        u,z,y,A,ctx,e=state
        ph=8*dots(A,A)*ctx[2]**2*self.h
        mc=(None,z,y.reshape(-1,P),-e)
        self.md.evals+=1
        return 4*f,4*g,(mc,u,None,ctx[2],ph,dot(e,e))
def dc_plan(a,w,frac,rngseed=2033):
    *_,raw,sch=Zmd.tied_response_and_stiffness(a,w,edges)
    if frac=='eps05':k,_=m06.fable_waterfill_dc_bits(raw,7,.05)
    else:
        costs=np.concatenate([3*4**j*raw.ravel() for j in range(5)])
        take=round(float(frac)*a.size*6)
        k=np.bincount(np.argsort(costs,kind='stable')[:take]%a.size,minlength=a.size).reshape(a.shape)
    strides=1<<k
    fills=np.random.default_rng(rngseed).integers(0,32,size=a.shape)%strides
    return strides,fills,k.sum()/a.size/6,(raw*(strides**2-1)).sum()/raw.sum()
def work(a,w,tree,kind,deadline,st,offset):
    md=T.Model(M,ids,C);n=a.size
    qa=kind=='periodic'
    par=Integrated(md,chart) if qa else T.ProbTheta(md,chart)
    par.tree=tree
    x=par.join(a,w);stats=[];lock=np.zeros(n,bool);start0=clk();chunkcost=0.
    if qa:
        fr=np.r_[np.geomspace(.94,.048,50,endpoint=False),np.geomspace(.048,.0007,46),.00025,.0001,.00004]
    elif kind.startswith('shl'):
        fr=np.geomspace(.003,1.,int(kind[3:]))
    else:fr=FRACS
    count=0;k32=0;lllcalls=0
    for i,lev in enumerate(fr):
        a,w=par.split(x)
        u,ctx=tree.decode(a);z,y,e=model(u,w);A=add(w@y)
        h=dots(A,A)*ctx[2]**2
        if qa:
            par.h=np.clip(.008*np.minimum(15.,np.sqrt(h)/lev)**8,1.e-8,2.)
            if i>=96:par.h.fill([2.,12.,72.][i-96])
        else:
            t=clk()
            shl=kind.startswith('shl')
            if not shl:
                h=Zmd.tied_response_and_stiffness(a,w,edges)[-1]
            score=(h*st**2).ravel()
            todo=round(lev*n)-int(lock.sum())
            if todo<=0:continue
            sel=np.argsort(np.where(lock,np.inf,-score))[:todo]
            af=a.ravel();sf=st.ravel();of=offset.ravel()
            if shl or kind=='nearest10':
                af[sel]=(of[sel]+sf[sel]*np.rint((af[sel]/step-of[sel])/sf[sel]))*step
            else:
                early=lev<=.36;batch=32 if early else 64
                res=Zmd.eval_and_grad_angles(a,w,edges)[-1]
                for j0 in range(0,todo,batch):
                    j=sel[j0:j0+batch];pairs=[divmod(int(k),N-1) for k in j]
                    H,g=m06.build_schur_coupled_hessian(Zmd,a,w,edges,pairs,res,schur_project=False)
                    q=m06.strided_babai_cvp_solve(H,g,af[j],step,sf[j],of[j],use_lll=early)
                    af[j]=q*step
                    k32+=1;lllcalls+=int(early)
                    if early and j0+batch<todo:res=Zmd.eval_and_grad_angles(a,w,edges)[-1]
            lock[sel]=True;par.free=~lock;chunkcost+=clk()-t
        if not qa and lock.all():break
        to=start0+(deadline-start0)*(i+1)/(len(fr) if qa else len(fr)-1)
        if to>clk():
            hist=[]
            x,_=T.plbfgs(par,x,10**6,update=40,tmax=to-clk(),hist=hist)
            count+=len(hist)
        if i in (0,3,len(fr)//2,len(fr)-2):
            th,ww=par.split(x);stats.append([i,clk()-start0,err(tree.decode(th)[0],ww)])
    a,w=par.split(x);a=np.rint(a/step)*step
    assert (qa or lock.all()) and np.all(np.rint(a/step).astype(int)%st==offset)
    return a,w,dict(evals=md.evals,it=count,stages=len(fr),proposal_cpu=chunkcost,blocks=k32,lll=lllcalls,trace=stats)
def arrow(Uold,Unew,w,changes):
    """Exact conditional top-C update via replacement of one border per affected group."""
    z,y,e=model(Unew,w);old=pack(Uold);steps=0
    for ind in changes:
        for index in order[ind]:
            r,b=divmod(index,B)
            H=y[r].T@y[r]-e
            keep=np.arange(B)!=b;Q=np.linalg.qr(z[r,keep].T)[0]
            vals,V=np.linalg.eigh(Q.T@H@Q);V=Q@V
            def border(p):
                d=p-Q@(Q.T@p);d/=np.linalg.norm(d)
                h=H@d
                A=np.diag(np.r_[vals,d@h]);A[-1,:-1]=A[:-1,-1]=V.T@h
                return A,d
            oldb,_=border(old[ind]);newb,d=border(z[r,b])
            assert np.linalg.matrix_rank(newb-oldb,tol=1e-10)<=2
            val,B0=np.linalg.eigh(newb);M0=np.column_stack([V,d])
            wr=np.linalg.solve(M0.T@z[r].T,B0[:,-C:]*np.sqrt(np.maximum(val[-C:],0)))
            if np.linalg.norm(wr)>1.e4:continue
            yr=wr.T@z[r];ern=yr.T@yr-H
            if dot(ern,ern)<dot(e,e):
                w[r]=wr;y[r]=yr;e=ern;steps+=1
    return w,steps
def weights(tree,a,w,end):
    md=T.Model(M,ids,C);u=tree.decode(a)[0]
    prev=err(u,w);ns=0
    while clk()<end:
        w2,f,l=md.w_solve(u,w,sweeps=6,tol=1.e-13);ns+=l
        val=err(u,w2)
        if val>=prev:break
        w=w2
        if prev-val<1.e-9:break
        prev=val
    return w,ns
def follow(tree,a,w,seconds,pair):
    tic=clk();end=tic+seconds;rng=np.random.default_rng(5507)
    a=a.copy();w=w.copy();count=steps=edits=pairs=uphill=ns=0;defect=0.
    if pair:
        while clk()<end-.15:
            if count%6==0:seq=rng.permutation(D).reshape(6,20)
            cand,ww,(n,up,d)=search(tree,a,w,seq[count%6],pair=True)
            defect=max(defect,d)
            if n:
                u=tree.decode(a)[0];un=tree.decode(cand)[0]
                ww,n_step=arrow(u,un,ww,np.flatnonzero(np.any(cand!=a,axis=1)))
                assert err(un,ww)<err(u,w)+1.e-9
                a,w=cand,ww;edits+=n;steps+=n_step;pairs+=int(n==2);uphill+=up
            count+=1
            if count%6==0:w,ns0=weights(tree,a,w,min(end,clk()+.025));ns+=ns0
    w,n1=weights(tree,a,w,end);ns+=n1
    u=tree.decode(a)[0]
    return a,w,dict(e=err(u,w),cpu=clk()-tic,out=floor(u),edits=edits,pairs=pairs,uphill=uphill,
                    packets=count,arrows=steps,max_defect=defect,sweeps=ns)
def record(key,a,w,st,off):
    q=np.rint(a/step).astype(np.int64)%128
    assert np.all(q%st==off)
    name=HERE/('r2_'+key+'.npz')
    np.savez(name,q=q.astype(np.uint8),w=w,edges=edges,st=st.astype(np.uint8),off=off.astype(np.uint8))
    return sha(name)
def trial(tag,kind,frac,tot,cp):
    U,w,digest=checkpoint(cp);tree=abstree(U,w);a=chart.encode(U)
    assert np.max(abs(U-tree.decode(a)[0]))<1.e-12
    st,off,drop,eps=dc_plan(a,w,frac)
    initial=err(U,w);wall=time.perf_counter();tic=clk()
    if kind=='native':
        q,w,e=m06.run_strided_babai_obq(Zmd,a,w,edges,7,st,off,schur_project=False,iter_relax=False)
        a=q*step;stats=dict(native=1000*e)
    else:a,w,stats=work(a,w,tree,kind,tic+tot-4.5,st,off)
    raw=err(tree.decode(a)[0],w)
    w,ns=weights(tree,a,w,clk()+.5 if kind=='native' else tic+tot-4.)
    head=clk()-tic;pre=err(tree.decode(a)[0],w)
    result=dict(tag=tag,kind=kind,cp=cp,sha=digest,requested=tot,e0=initial,head_cpu=head,raw=raw,
                head_wall=time.perf_counter()-wall,refit=pre,head_sweeps=ns,frac=drop,eps=eps,**stats)
    for usepair in ([False,True] if frac==0 and kind not in ['native','nearest10'] else [False]):
        key=tag+('_pair' if usepair else '')
        aq,wq,met=follow(tree,a,w,4.,usepair)
        met['q']=np.sqrt(max(0.,met['e']**2-initial**2))
        met['sha']=record(key,aq,wq,st,off)
        met['total_cpu']=head+met['cpu']
        result['polish' if usepair else 'base']=met
    return result
if __name__=='__main__':
    duration=int(sys.argv[1]);stem=sys.argv[2];cp=sys.argv[3]
    results=[]
    for label in sys.argv[4:]:
        kind,_,lev=label.partition('_')
        frac=lev if lev=='eps05' else float(lev or '0')/100
        out=trial(stem+'_'+label,kind,frac,duration,cp)
        results.append(out)
        save('r2_'+stem+'.json',dict(trials=results,peak=peak()))
        print(label,out['e0'],out['head_cpu'],out['raw'],out['base']['e'],out.get('polish',{}).get('e'),out['frac'],peak(),flush=True)
