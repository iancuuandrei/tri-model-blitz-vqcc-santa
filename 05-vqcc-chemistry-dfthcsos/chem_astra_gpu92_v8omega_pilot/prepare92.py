# SPDX-License-Identifier: Apache-2.0
"""Set identical continuous bases and commuting leaf orders before all arms."""
import sys,os,time,itertools
from working_set import limit_rss,peak_rss
limit_rss(1040)
from receipt92 import sources
from weights92 import *
from codes92 import project,prove,om,gauge
import states
def order_tree(e,H):
    # Choose fifteen commuting terminal splits in five triples. Pair price proxies
    # conflict when two directions are simultaneously stiff at the same address.
    leaves=np.array([i for i,(a,b) in enumerate(e) if not np.isin([a,b],e[i+1:]).any()])
    assert len(leaves)>=15
    a=H[:,leaves]
    conflict=np.minimum(a[:,:,None],a[:,None,:]).sum(0)
    # Symmetric sum over three pairs, with extra emphasis on the terminal pair.
    scores=[]
    for i,j,k in itertools.combinations(range(len(leaves)),3):
        triple=[i,j,k]
        s=sum(conflict[i0,j0] for i0,j0 in itertools.combinations(triple,2))
        left,right=min(itertools.combinations(triple,2),key=lambda p:conflict[p])
        center=next(v for v in triple if v not in (left,right))
        scores.append((s+conflict[left,right],(center,left,right)))
    chosen=[];seen=set()
    for s,t in sorted(scores):
        if not set(t)&seen:
            seen.update(t);chosen.append(leaves[list(t)])
            if len(chosen)==5:break
    end=np.array(chosen).T.ravel()
    return np.r_[np.setdiff1d(np.arange(75),end),end]
def prepare(c,kind,d,L,dep,name,orig=False):
    begin=time.monotonic()
    work=HERE/'prep'/name
    work.mkdir(parents=True,exist_ok=False)
    root,path=sources()[c]
    v=states.read(root/'continuous/gap_corrected')
    with np.load(path) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        o=z['H2_I']-w.sum(1)
    raw=Raw()
    base=raw.base-unpack(o.ravel()@tensor(decode(q[76:],e),w))
    _,_,_,vals,_=matched(base,decode(q[:76],e))
    H=bank.curvature(q,e,w,vals)
    H[:76]*=.28
    z=(w@o[:,:,None]).reshape(-1)
    H[76:]+=.035*2*step**2*(z[:,None]**2)*((decode(q[76:],e)**2)@support(e).T)
    # Price from both the continuous and discrete solver state.
    warm=v['u'];wt=v['w']
    alpha=(wt@tensor(warm,wt).reshape(len(w),c,-1)).reshape(len(warm),-1)
    warm_H=(4*step**2*(alpha*alpha).sum(1)[:,None])*(warm**2@support(e).T)
    H[76:]=.96*H[76:]+.04*warm_H
    order=order_tree(e,H) if not orig else np.arange(75)
    old=decode(q,e)
    e=e[order];q=q[:,order];H=H[:,order]
    assert np.max(abs(decode(q,e)-old))<1e-12
    t=time.monotonic()
    words,perm,info=project(q,e,w,H,dep,kind,d,L,accelerated=name.endswith('_swap'))
    dt=time.monotonic()-t
    g=gauge(len(q))
    baseq=om.replant(q[perm],e,g)
    assert np.max(1-abs((decode(baseq,e)*old[perm]).sum(1)))<1e-12
    assert np.array_equal(baseq[:,:70-5*dep],words[:,:70-5*dep])
    tp=perm[76:]-76
    guide=w.reshape(-1,c)[tp].reshape(w.shape)
    U=warm[tp];W=wt.reshape(-1,c)[tp].reshape(w.shape)
    # The reference D/C coordinates are handed off in the gauge of the new tree.
    meta=dict(name=name,c=c,kind=kind,d=d,L=L,depth=dep,edge_order=order,code=info,original_edge_order=orig,
        shape=w.shape,projection_s=dt,teacher_sha256=digest(path),
        continuous_sha256=digest(root/'continuous/gap_corrected/state.json'),
        address_changes=int((perm!=np.arange(len(q))).sum()),mixed_bank_patch_ccx=0)
    meta['diff_proxy_mHa']=float(1e3*np.sqrt((H[perm]*(bank.signed(baseq)-bank.signed(words))**2).sum()))
    assert np.all(((words>>6)^((words>>5)&1))==g[:,np.arange(75)%5])
    assert np.max(abs(np.linalg.norm(U,axis=1)-1))<1e-12
    np.savez(work/'seed.npz',u=U,w=W,o=v['o'],e=e,perm=perm,q=words,baseq=baseq,guide=guide,go=o,H=H[perm])
    meta['seed_sha256']=digest(work/'seed.npz')
    savejson(work/'meta.json',meta)
    meta['initial_proof']=prove(words,meta,work)
    meta.update(peak_host_bytes=peak_rss(),wall_s=time.monotonic()-begin)
    savejson(work/'meta.json',meta)
    print(name,meta['diff_proxy_mHa'],[r['ccx'] for r in meta['initial_proof']],meta['wall_s'],peak_rss(),flush=True)
def config(name):
    kind,C,d,L,n,*variant=name.split('_')
    return int(C),kind,int(d),int(L),int(n),name,'orig' in variant
if __name__=='__main__':
    for name in sys.argv[1:]:prepare(*config(name))

