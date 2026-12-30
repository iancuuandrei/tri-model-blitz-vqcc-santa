# SPDX-License-Identifier: Apache-2.0
"""Specialized L8 compiler plus real #80 gate emission and reachable-state replay."""
from chains80 import narrow
from fusion80 import *
from leaders import compile_leader_38
from trace80 import record,recheck
from score82 import GA,G,hasharr
from cost80 import costs
from v7_tools80 import modes

class Eight(BankBuilder):
    def open_low(self,mons,vec,lo_anf):
        mons=[1,2,4,8,3,12,5,10]
        assert all(not x&~sum(1<<b for b in [0]+mons) for x in lo_anf)
        super().open_low(mons,vec,lo_anf)
def eight(prev,post,seed):
    # All low products have one factor contained in the other, so each
    # induced pure-low correction is itself one of the four quadratics.
    n,j=prev.shape
    D,phys,g,E=relabel(prev,post,0,4,False,True)
    lo,hi,X,idx,fan,L=decompose(D,16,j)
    assert L==8
    mons=[1,2,4,8,3,12,5,10]
    C={k:packed((np.arange(16)&k)==k) for k in mons}
    pairs=[]
    for b,s in enumerate(fan):
        Z=(X>>b)&1
        for a,k in [(1,5),(2,3),(4,12),(8,10)]:
            f=packed(Z[:,a]);d=packed(Z[:,k]^Z[:,a]^Z[:,k^a])
            if f or d:pairs.append((s,C[a],C[k],f,d))
    x,y=bilinear(lo,hi,pairs,j)
    cb=Eight(n,j,16,g,phys,0,0,seed,True)
    cb.limit+=7
    cb.compile([pairs],x,y)
    return cb.ops,dict(A=n,J=j,m=len(idx),L=L,H=len(g),low=cb.low_cost,high=cb.high_cost,
        writes=len(pairs),ccx=cb.cc,solver='eight',evictions=cb.ev,seed=seed)
def first(post):
    # #80 actual80.leader0, using the locally copied primitive API
    n,j=post.shape;prev=np.zeros_like(post)
    lo,hi,pairs,orig,m,ed,m2=active_input(prev,post,G,np.zeros_like(post,bool),16,False,80,10)
    assert np.array_equal(post,orig) and ed==0
    x,y=bilinear(lo,hi,pairs,j);y.extend(packed(G[:,i]) for i in range(j))
    cb=Builder(n,j,16,G,80,list(range(j)));cb.low_setup();cb.emit(pairs);cb.finish(x,y)
    return cb.ops,dict(A=n,J=j,m=m,L=modes(prev,post)[1],ccx=cb.cc,high=cb.high_cost,low=cb.low_cost,writes=len(pairs),solver='leader79')
def leader(q,k):
    masks=[packed(g) for g in GA[::8].T]
    for seed in [77,6174,80,81]:
        try:
            ops,s=compile_leader_38(q,k,masks,d_target_list=[18,16,14,12],seed=seed,n_threads=1)
            return ops,dict(s,A=len(q),J=5,m=30,L=7,solver='leader38',seed=seed)
        except (ValueError,AssertionError):continue
    return first(q[:,:5]) if k==0 else compile80(q[:,5*k-5:5*k],q[:,5*k:5*k+5],seed=82)
def emit(q,k,gauge=True,beam=8,fast=False):
    post=q[:,5*k:5*k+5];prev=q[:,5*k-5:5*k] if k else np.zeros_like(post)
    assert np.array_equal((post>>6)^((post>>5)&1),GA)
    m,L=modes(prev,post)
    key=hasharr(np.hstack((prev,post)))[:32]+f'_{int(gauge)}_{beam}_{int(fast)}'
    dest=Path('proof/'+key+'.json')
    if dest.exists():
        r=json.loads(dest.read_text());assert sha(r['trace'])==r['trace_sha256']
        return r
    st=time.time()
    if L==6:ops,s=narrow(prev,post,G,82,use_gauge=gauge)
    elif L==8:ops,s=eight(prev,post,82)
    elif m==30 and not fast:ops,s=leader(q,k)
    elif k==0:ops,s=first(post)
    else:ops,s=compile80(prev,post,beam=beam,seed=82,use_gauge=gauge)
    r=record(key,ops,prev,post,dict(s,k=k,m16=m,L16=L,use_gauge=gauge,post=hasharr(post),prev=hasharr(prev)))
    save(dest,r)
    print(k,m,L,s['solver'],r['ccx'],r['nq'],round(time.time()-st,3),r['peak'],flush=True)
    return r
def compile_file(name,full=False,beam=8,fast=False):
    path='tables/'+name+'.npz'
    q=np.load(path)['angle_words'];kset=range(15) if full else [14]
    rows=[emit(q,k,beam=beam,fast=fast) for k in kset]
    alt=None
    if rows[-1]['L16']==6:alt=emit(q,14,gauge=False,beam=beam,fast=fast)
    stats=dict(name=name,archive_sha256=sha(path),rows=rows,alternative_no_gauge=alt,ccx=sum(r['ccx'] for r in rows),
               max_q=max(r['nq'] for r in rows),mutations=sum(r['killed'] for r in rows),peak=check())
    save('results/'+name+('_pass' if full else '_angle')+'.json',stats)
    return stats
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name.startswith('pass_'):compile_file(name[5:],True)
        elif name.startswith('fast_'):compile_file(name[5:],True,0,True)
        else:compile_file(name)
