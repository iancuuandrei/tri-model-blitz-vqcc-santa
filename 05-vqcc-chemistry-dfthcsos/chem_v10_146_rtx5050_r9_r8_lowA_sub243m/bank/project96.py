# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0
# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# Astra 98. See adapt98.py and NOTICE for changes.
# SPDX-License-Identifier: Apache-2.0
"""Astra 96. Joint row assignment with separate prices for disjoint components."""
from receipt92 import *
from arms96 import ARMS
from hybrid96 import *
from orientation import planted_shift,pure,frame,shift,colors
from topology import order_tree
from grouped import prices1,matched
from transition import derivatives,labels
from codes import parity
from ten96 import solve
from fit96 import store
import chain,copy,gc
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from shape144 import R144,B144,C144,A144
OFF=planted_shift(A144)
V=colors(A144)[np.arange(A144)//8]
N=A144
def info(*args):print(round(time.monotonic(),1),*args,'peak',peak_rss(),flush=True)
def arrangement(q,w,e,h,cfg):
    spec=cfg['chains']
    special=[a for a in spec if isinstance(a['mode'],str)]
    regular=[a for a in spec if isinstance(a['mode'],int)]
    idx=np.arange(75)
    if special:
        assert [a['start'] for a in special]==list(range(15-2*len(special),15,2))
        idx=schedule(e,h,len(special),cfg.get('variant',1),'hybrid')
        if cfg.get('improve'):
            from improve98 import soften_order
            idx=soften_order(e,h,idx,spec,cfg)
    if regular:
        z,_=order_tree(decode(q[76:],e),w,e[idx],regular,cfg['seed'],fixed=10*len(special))
        idx=idx[z]
        if cfg.get('waterfill'):
            from layout96 import improve
            idx=improve(e,h,idx,regular,10*len(special),cfg['seed'])
    if cfg.get('improve'):
        from improve98 import soften_order
        idx=soften_order(e,h,idx,spec,cfg)
    assert np.max(abs(decode(q[:,idx],e[idx])-decode(q,e)))<1.e-12
    return idx
def regular_price(src,g,h,e,ch,folder):
    start,stop,m=ch['start'],ch['stop'],ch['mode']
    k=30-m;S=1<<k;P=np.array(ch['P'],'u2')
    nodes=stop-start
    width=1 if nodes==2 else nodes
    assert width==1 or (width in (3,4) and k<=12)
    if nodes==2:P=np.vstack((P,P))
    groups=[]
    for first,last in bounds(len(src)):
        sl=slice(first,last);n=last-first
        col,idx=np.unique(V[sl],return_inverse=True)
        a=np.memmap(folder/f'p{start}_{first}.bin',mode='w+',dtype='f4',shape=(len(col),n,width,S))
        cache={}
        for i,v in enumerate(col):
            off=shift([v]);z,d,_=frame(src[sl],e,off);x=z^off
            for j in range(width):
                seg=slice(5*start,5*stop) if nodes==2 else slice((start+j)*5,(start+j+1)*5)
                key=(j,d[:,seg].tobytes())
                if key in cache:
                    a[i,:,j]=a[cache[key],:,j]
                else:
                    kj=ch.get('first_k',k) if j==0 else k
                    val=solve(x[:,seg],(d*g[sl])[:,seg],h[sl,seg],P&((1<<kj)-1),kj,radius=63,floor=.02)
                    a[i,:,j]=val if kj==k else np.tile(val,(1,1<<(k-kj)))
                    cache[key]=i
        a.flush()
        groups.append((sl,np.ascontiguousarray(idx,'i4'),a))
    return groups
def tag_prices(groups,T,k,mat):
    s=1<<k
    for sl,idx,A in groups:
        d=sl.stop-sl.start
        z=np.zeros((d,d))
        if T.shape[1]==1:
            z[:]=A[idx[None,:],np.arange(d)[:,None],0,T[sl,0][None,:]]
        else:
            assert T.shape[1] in (3,4) and s<=4096 and T.flags.c_contiguous
            chain.dll.assign_chains(d,T.shape[1],s,0,T.shape[1],A.ctypes.data,idx.ctypes.data,T[sl].ctypes.data,z.ctypes.data)
        mat[sl,sl]+=z.T
def retag(groups,T,k,order,rng):
    width=T.shape[1]
    sel=np.empty((N,width,1<<k),'f4')
    for sl,idx,A in groups:sel[sl]=A[idx,order[sl]-sl.start]
    if width==1:T[:,0]=labels(sel[:,0],T[:16,0]^T[0,0],3)
    else:chain.optimize_labels(sel,T,[dict(start=15-width,stop=15,k=k)],rng)
def project_regular(x,g,h,ch,T,floor=.02):
    # For single links use the exact ten-word law. Two links eliminate the common free syndrome.
    k=30-ch['mode'];P=np.array(ch['P'],'u2')
    if T.shape[1]==1:return solve(x,g,h,np.vstack([P,P]),k,goals=T[:,0],radius=63,floor=floor)[0]
    assert T.shape[1] in (3,4) and k<=12
    n=len(x);s=1<<k
    if len(x)>256 and k>10:
        return np.concatenate([project_regular(x[i:i+256],g[i:i+256],h[i:i+256],ch,T[i:i+256],floor) for i in range(0,n,256)])
    a=np.arange(n)
    bills=np.zeros((n,s))
    for j in range(T.shape[1]):
        kj=ch.get('first_k',k) if j==0 else k
        mask=(1<<kj)-1
        part=slice(5*j,5*j+5)
        cur=solve(x[:,part],g[:,part],h[:,part],P&mask,kj,radius=63,floor=floor)
        bills+=cur[a[:,None],(T[:,j,None]^np.arange(s))&mask]
    anchor=bills.argmin(1)
    out=x.copy()
    for j in range(T.shape[1]):
        kj=ch.get('first_k',k) if j==0 else k
        mask=(1<<kj)-1
        part=slice(5*j,5*j+5)
        out[:,part]=solve(x[:,part],g[:,part],h[:,part],P&mask,kj,(anchor^T[:,j])&mask,63,floor)[0]
    return out
def local_delta(cost,order,turns=10):
    mask=masks(80,8)
    delta=np.zeros((len(cost),5),'i4')
    order=np.ascontiguousarray(order,'i4')
    lib=ct.CDLL(str(HERE/'local92.dll'))
    for t in range(turns):lib.optimize(len(cost),1,ptr(cost),ptr(order),ptr(mask),ptr(delta),t)
    return delta
GP=bank.output_basis(16,87)
def omega_delta(inp,h,shortlist=40,options=8):
    if len(inp)%16:
        pad=(-len(inp))%16
        ans=omega_delta(np.pad(inp,((0,pad),(0,0),(0,0))),np.pad(h,((0,pad),(0,0),(0,0))),shortlist,options)[:len(inp)]
        bank.materialize(bank.pack5(ans),GP,12)
        return ans
    H=bank.null(GP); pp=[np.flatnonzero(row & (H.sum(0)==1))[0] for row in H]
    leader=combos(1<<np.array(pp))
    codes=combos(GP.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4')))
    assert np.array_equal(bank.syndrome(bank.unpack5(leader),GP),np.arange(len(leader)))
    cost=conditional(inp,h)
    lib=ct.CDLL(str(HERE/'coset93.dll'));lib.coset93.restype=ct.c_double
    delta=np.zeros((len(cost),5),'i4')
    for i in range(0,len(cost)-1,16):
        sl=slice(i,i+16)
        mat=bank.prices(cost[sl],GP,False)[0]
        pick=np.ascontiguousarray(leader[np.argsort(mat.sum(0))[:options]])
        dst=np.zeros(16,'u4')
        z=lib.coset93(len(pick),shortlist,ptr(cost[sl]),ptr(codes),ptr(pick),ptr(dst))
        delta[sl]=bank.unpack5(dst)
        assert np.isclose(z,cost[sl][np.arange(16)[:,None],np.arange(5),delta[sl]].sum(dtype=float),rtol=3e-6,atol=1.e-13)
    if len(inp)%16:delta[-1]=(inp[-1,0]^inp[-1,1])&63
    bank.materialize(bank.pack5(delta),GP,12)
    return delta
def assign(q,e,g,h,spec,seed,folder,rounds,tries,quad_iters=4):
    rng=np.random.default_rng(seed)
    reg=[];ome=[];local=[]
    post=frame(q,e,OFF)[0]
    for ch in spec:
        lo,hi,mode=ch['start'],ch['stop'],ch['mode']
        if type(mode)==int:
            ch['P']=chain.basis(seed+lo,30-mode).tolist()
            if ch.get('screen'):
                from masks96 import sample
                part=slice(5*lo,5*hi)
                _,deriv,_=frame(q,e,OFF)
                P,stats=sample(ch,np.array(ch['P'],'u2'),30-mode,(post^OFF)[:,part],(g*deriv)[:,part],h[:,part],seed+lo)
                ch.update(P=P.tolist(),price_screen=stats)
                info('screen',stats)
            prices=regular_price(q,g,h,e,ch,folder)
            reg.append((ch,prices))
        else:
            pair=post[:,5*lo:5*hi].reshape(N,2,5)
            cost=conditional(pair,h[:,5*lo:5*hi].reshape(N,2,5))
            if mode=='omega':
                rank=np.memmap(folder/f'o{lo}.bin',mode='w+',dtype='f4',shape=(N,16384))
                for i in range(0,N,64):rank[i:i+64]=bank.prices(cost[i:i+64],GP,False)[0]
                rank.flush()
                ome.append((pair,cost,rank))
            else:
                local.append(cost)
                local_y=bank.signed(pair)[:,None]
                local_h=h[:,5*lo:5*hi].reshape(N,1,2,5)
        info('priced',lo,hi,mode)
    if ome:
        pairs=np.stack([a for a,_,_ in ome],1)
        costs=np.ascontiguousarray(np.stack([v for _,v,_ in ome],1),'f4')
        diff=np.ascontiguousarray((pairs[:,:,0]^pairs[:,:,1])&63,'i4')
        quad=ct.CDLL(str(HERE/'quad96.dll')).quad93;quad.restype=ct.c_double
    best=None
    for t in range(tries):
        tags=[]
        for ch,groups in reg:
            s=1<<(30-ch['mode']);width=groups[0][2].shape[2]
            hi=rng.integers(s,size=((N+15)//16,width),dtype='u2')
            lo=rng.integers(s,size=(16,width),dtype='u2')
            tags.append(np.ascontiguousarray(hi[np.arange(N)//16]^lo[np.arange(N)%16]))
        order=np.arange(N,dtype='i4')
        if t:
            for i,j in bounds(N):rng.shuffle(order[i:j])
        if local and t>0:
            local_perm(local_y,local_h,np.stack(local,1),order,masks(80,8),rng,t-1)
        trace=[]
        for it in range(rounds+1):
            mat=np.zeros((N,N),'f8')
            for (ch,groups),T in zip(reg,tags):tag_prices(groups,T,30-ch['mode'],mat)
            for cost in local:
                delta=local_delta(cost,order,9)
                for i,j in bounds(N):
                    for a in range(5):mat[i:j,i:j]+=cost[i:j,a][:,delta[i:j,a]].T
            for _,_,rank in ome:
                for i in range(0,N,16):
                    s=rank[order[i:i+16]].sum(0).argmin()
                    a=0 if i<76 else 76+(i-76)//B144*B144
                    b=76 if i+16<=76 else min(N,76+((i+15-76)//B144+1)*B144)
                    mat[i:i+16,a:b]+=rank[a:b,s]
            quadcost=0.
            if not ome or it==0:
                for i,j in bounds(N):order[i:j]=i+linear_sum_assignment(mat[i:j,i:j])[1]
            if ome:
                rates=np.ascontiguousarray(mat,'f4')
                quadcost=quad(N,5*len(ome),B144,quad_iters,int(rng.integers(1<<28)),ptr(order),ptr(diff),ptr(costs),ptr(rates))
            loss=mat[np.arange(N),order].sum()+quadcost
            trace.append(loss)
            if best is None or loss<best[0]:best=loss,order.copy(),copy.deepcopy(tags),list(trace)
            if it==rounds or (it>=3 and abs(trace[-1]-trace[-2])<1e-12):break
            for (ch,groups),T in zip(reg,tags):retag(groups,T,30-ch['mode'],order,rng)
        info('matching',t,trace)
    loss,order,tags,trace=best
    for (ch,_),T in zip(reg,tags):ch['tags']=T.tolist()
    return order,trace
def verify_partition(q,spec):
    pure(q)
    for ch in spec:
        lo,hi,m=ch['start'],ch['stop'],ch['mode']
        z=q[:,5*lo:5*hi].reshape(N,hi-lo,5)
        if m=='omega':bank.materialize(bank.pack5(z[:,0]^z[:,1]),GP,12)
        elif m=='local':localproof(z[:,0],z[:,1],dict(masks=masks(80,8).tolist(),d=80,L=8))
        else:
            T=np.array(ch['tags'],'u2')
            a=np.arange(N)
            assert not np.any(T^T[a%16]^T[a//16*16]^T[0])
            for j in range(1,hi-lo):
                tags=parity(z[:,j-1]^z[:,j],np.array(ch['P'],'u2'))
                mask=(1<<ch.get('first_k',30-m))-1 if j==1 else (1<<(30-m))-1
                assert np.array_equal(tags&mask,(T[:,0] if hi-lo==2 else T[:,j]^T[:,j-1])&mask)
def project(raw,path,base,cfg,rounds=6,tries=1):
    original=dict(np.load(base));w=original['W'];o=original['H2_I']-w.sum(1)
    q=original['angle_words'];e=original['tree_edges']
    u,y,res,g,h=derivatives(raw,q[76:],w,e);del res,u
    H=raw.base-unpack(o.ravel()@y);del y
    g1,h1=prices1(q[:76],H,e)
    h=np.vstack([.45*h1,h]);g=np.vstack([.45*g1,g])
    perm=arrangement(q,w,e,h,cfg)
    cfg.update(edge_order=perm.tolist(),source=digest(base))
    q,e,g,h=q[:,perm],e[perm],g[:,perm],h[:,perm]
    spec=cfg['chains']
    if cfg.get('screen'):
        for ch in spec:ch['screen']=True
    with TemporaryDirectory(dir=path,prefix='prices',ignore_cleanup_errors=True) as tmp:
        order,trace=assign(q,e,g,h,spec,cfg['seed'],Path(tmp),rounds,tries,cfg.get('quad',4))
        gc.collect()
    for i,j in bounds(N):assert np.array_equal(np.sort(order[i:j]),np.arange(i,j))
    post,d,_=frame(q[order],e,OFF)
    x=post^OFF;g=g[order]*d;h=h[order]
    w=w.reshape(-1,C144)[order[76:]-76].reshape(R144,B144,C144)
    for ch in spec:
        lo,hi,mode=ch['start'],ch['stop'],ch['mode'];s=slice(5*lo,5*hi)
        if type(mode)==int:
            x[:,s]=project_regular(x[:,s],g[:,s],h[:,s],ch,np.array(ch['tags'],'u2'))
        else:
            inp=post[:,s].reshape(N,2,5)
            hh=h[:,s].reshape(N,2,5)
            delta=omega_delta(inp,hh) if mode=='omega' else local_delta(conditional(inp,hh),np.arange(N),14)
            ys=local_finish(bank.signed(inp),hh,delta)
            x[:,s]=bank.physical(ys.reshape(N,-1),post[:,s])^OFF[:,s]
        move=bank.signed(x[:,s])-bank.signed(post[:,s])
        ch['proxy_mHa2']=float((h[:,s]*move**2+g[:,s]*move).sum()*4*(np.pi/64)**2*1.e6)
        info('projected',lo,hi,mode,ch['proxy_mHa2'])
    q=x^OFF
    verify_partition(q,spec)
    raw.e=e
    store(raw,q,w,o,path/'projected.npz')
    cfg.update(order=order.tolist(),trace=trace,initial=digest(path/'projected.npz'),process=cpu_info())
    savejson(path/'config.json',cfg)
    return q,w,o
if __name__=='__main__':
    checkenv()
    arm=sys.argv[1]
    cfg=copy.deepcopy(ARMS[arm])
    path=HERE/'arms'/arm;path.mkdir(parents=True)
    raw=Raw();raw.dual()
    base=HERE/'runs/endgame/base.npz'
    assert digest(base)==json.loads(base.with_suffix('.cpu.json').read_text())['sha256']
    project(raw,path,base,cfg)


