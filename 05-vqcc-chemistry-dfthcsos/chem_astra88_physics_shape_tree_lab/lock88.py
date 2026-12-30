# SPDX-License-Identifier: Apache-2.0
"""Frozen-table product-code tests and deterministic lower bounds.
The Apache #85 projection library is invoked in place as a read-only dependency.
"""
from geometry88 import *
OMEGA=SOTA/'chem_astra85_omega_coupled_cotrain'
sys.path.insert(0,str(OMEGA))
import omega_cotrain85 as om
import bank_solver82 as bank
def gauge(n):
    rng=np.random.default_rng(6174)
    rows=np.r_[0,rng.integers(1,32,(n+15)//16-1)]
    return ((rows[np.arange(n)//16,None]>>np.arange(5))&1).astype('u1')
def balanced_order(t,weights):
    # Predecessors in the split DAG. A newly split wire can be touched
    # only after the previous split which gave it its amplitude.
    prev=np.full(N,-1);parent=[]
    for j,(p,c) in enumerate(t):
        parent.append(prev[p]);prev[p]=prev[c]=j
    taken={-1};answer=[];tail=sum(sorted(weights)[:60])
    for step in range(75):
        pool=[k for k in range(75) if k not in taken and parent[k] in taken]
        if step<15:j=max(pool,key=lambda k:weights[k])
        else:
            # Front load high-weight splits with many remaining descendants.
            # Use low-weight terminal splits to equalize the current batch.
            if step%5==0:spent=0.
            limit=(tail/((75-step+step%5)/5)-spent)/(5-step%5)
            if step%5==0:j=max(pool,key=lambda k:weights[k])
            else:j=min(pool,key=lambda k:abs(weights[k]-limit))
            spent+=weights[j]
            if step%5==4:tail-=spent
        answer.append(j);taken.add(j)
    return answer
def terminal(t,MH,n):
    # Pair terminals in each lane by complementary row sensitivities.
    # A branch with a subsequent split cannot be extracted.
    leaves=[i for i in range(75) if not np.isin(t[i],t[i+1:]).any()]
    L=min(5*(n+1),len(leaves)//5*5)
    anchors=sorted(leaves,key=lambda k:np.sqrt(MH[:,k]).sum())[:L]
    rng=np.random.default_rng(88+n);p=np.array(anchors).reshape(-1,5)
    def bill(d):
        x=MH[:,d]
        cost=np.minimum(x[:,1:],x[:,:-1])
        return (np.sqrt(cost+1e-22)).sum()+.3*np.sqrt(np.maximum(0,x.sum(1)-x.max(1))).sum()
    s=bill(p)
    for it in range(350):
        i,j=rng.choice(L,2,replace=False)
        p.flat[i],p.flat[j]=p.flat[j],p.flat[i]
        u=bill(p)
        if u<s:s=u
        else:p.flat[i],p.flat[j]=p.flat[j],p.flat[i]
    left=[i for i in range(75) if i not in anchors]
    return left+p.ravel().tolist()
def prefix_floor(t,q,w,n):
    # Any continuation is invisible under these orthonormal measurements:
    # subtree identity projectors and off-diagonal pairs of final singletons.
    first=5*(14-n)
    groups=np.eye(N)
    for i in range(74,first-1,-1):
        p,c=t[i];groups[p]+=groups[c];groups[c]=0
    groups=groups[groups.sum(1)>0]
    assert len(groups)==first+1 and np.all(groups.sum(0)==1)
    singles=np.flatnonzero(groups[groups.sum(1)==1].sum(0)>0)
    off=np.flatnonzero((ii!=jj)&np.isin(ii,singles)&np.isin(jj,singles))
    diag=np.flatnonzero(ii==jj)
    B=groups/np.sqrt(groups.sum(1)[:,None])
    v=decode(q[N:],t)
    P=(v*v)@B.T
    if len(off):
        P=np.column_stack([P,np.sqrt(2)*v[:,ii[off]]*v[:,jj[off]]])
    Y=(w.transpose(0,2,1)@P.reshape(11,127,-1)).reshape(-1,P.shape[1])
    M=target()
    Tdiag=B@M[np.ix_(diag,diag)]@B.T
    cross=B@M[np.ix_(diag,off)]
    T=np.block([[Tdiag,cross],[cross.T,M[np.ix_(off,off)]]])
    return float(np.linalg.norm(Y.T@Y-T)*1e3),len(singles),len(T)
def init(c,name,n=1):
    t,q,w,o=from_archive(base(c))
    a=decode(q,t);g=gauge(len(q))
    if name in ['commute','terminal']:
        val=values(hprime(a[N:],w,o),a[:N])
        H=bank.curvature(q,t,w,val);H[:N]*=.12
        j=balanced_order(t,H[N:].sum(0)) if name=='commute' else terminal(t,H,n)
        t=t[j];q=q[:,j]
    elif name!='native':
        t=np.load(TREE) if name=='tree79' else np.load('optimal_'+name+'_tree.npy')
        q=words(a,t)
    q=om.replant(q,t,g);u=decode(q,t)
    err=np.max(abs(u-a*np.sign((u*a).sum(1))[:,None]))
    if name in ['native','commute','terminal']:assert err<1e-14
    val=values(hprime(u[N:],w,o),u[:N])
    H=bank.curvature(q,t,w,val);H[:N]*=.12
    return t,q,w,o,g,err,H
def compute(c,name,t,q,w,o,H,err,m,L,n,ref,perm=None):
    original=q.copy();rng=888
    if n:
        first=5*(14-n)
        if perm:
            q=perm['q'].copy();w=perm['W'];H=perm['H']
            order=perm['order']
        else:order=np.arange(len(q))
        p=bank.output_basis(m,82)
        src=q[:,first:].reshape(len(q),n+1,5)
        h=H[:,first:].reshape(src.shape)
        z=om.grid_recover(src,h,passes=2) if (m,L,n)==(30,6,1) and name=='terminal' else om.project_chain(src,h,p,L,trials=(3 if name=='terminal' else 1),seed=rng)
        q[:,first:]=z['words'].reshape(len(q),-1)
        facs=om.validate_chain(q[:,first:].reshape(src.shape),p,L)
        assert len(facs)==n
        assert np.array_equal((q>>6)^((q>>5)&1),gauge(len(q))[:,np.arange(75)%5])
        diff=np.count_nonzero(q!=om.replant(original[order],t,gauge(len(q))))
        loss=z['loss'];delta_sha=hashlib.sha256((q[:,first+5:]^q[:,first:-5]).tobytes()).hexdigest()
    else:
        p=np.zeros((0,30),'u1');order=np.arange(len(q));diff=0;loss=0.;delta_sha=''
    key=f'{name}_{c}_{n}_{m}_{L}'
    outfile=Path('lock_tables')/(key+'.npz')
    np.savez_compressed(outfile,q=q,t=t,order=order,P=p)
    result=metric(t,q,w,o,7,ref)
    res=dict(chart=name,C=c,locks=n,m=m,L=L,nominal_CCX={(16,12):183,(22,6):149,(30,6):173}.get((m,L),''),safe=check(t)[0],chart_max_delta=err,order_moves=int(np.count_nonzero(order!=np.arange(len(order)))),edits=diff,loss=loss,e1_mHa=1000*result['error_1'],e2_mHa=1000*result['error_2'],passes=result['chemistry_pass'],lambda_eff=result['lambda_eff'],E_gap=result['E_gap'],Lambda=result['Lambda'],path=str(outfile),sha=sha(outfile),delta_sha=delta_sha)
    dump(Path('lock_tables')/(key+'.json'),dict(row=res,metrics=result,peak=peak()))
    print(key,res['e1_mHa'],res['e2_mHa'],res['passes'],flush=True)
    return res
def run():
    Path('lock_tables').mkdir(exist_ok=True)
    ref=reference();out=[];floors=[];summary={}
    def submit(c,name,t,q,w,o,H,err,m,L,n,perm=None):
        path=Path('lock_tables')/(f'{name}_{c}_{n}_{m}_{L}.json')
        if path.exists():res=read(path)['row']
        else:res=compute(c,name,t,q.copy(),w,o,H,err,m,L,n,ref,perm)
        out.append(res);rows('tree_lock_showdown.csv',out)
    for c in [42,37]:
        for name in ['tree79','stiffness','lowquant','commute','native']:
            t,q,w,o,g,err,H=init(c,name)
            for n in range(1,13):
                bound,sing,num=prefix_floor(t,q,w,n)
                floors.append(dict(C=c,chart=name,locks=n,unchanged_edges=(14-n)*5,restriction_dim=num,singletons=sing,e2_lower_mHa=bound,excludes_all_suffix=bound>20.000001))
            summary[f'{name}_{c}']=dict(share=formula(H[N:]),delta=err,edges=t.tolist(),safe=check(t)[0])
            rows('prefix_bounds.csv',floors);dump('schedule.json',summary)
    for c in [42,37]:
        for name in ['commute','tree79','stiffness','lowquant']:
            t,q,w,o,g,err,H=init(c,name)
            submit(c,name,t,q,w,o,H,err,0,0,0)
    for c in [42,37]:
        for name in ['stiffness','tree79']:
            t,q,w,o,g,err,H=init(c,name)
            for n,m,L in [(1,22,6),(1,30,6),(2,16,12),(4,16,12),(4,22,6),(4,30,6),(8,16,12)]:
                submit(c,name,t,q,w,o,H,err,m,L,n)
    for c in [42,37]:
        for n in [1,2,4]:
            t,q,w,o,g,err,H=init(c,'terminal',n)
            for L in ([6,12] if n!=2 else [12]):
                perm=om.joint_order(q,t,w,H,g,n,L,sweeps=2,seed=888)
                for m in ([22,30] if L==6 else [16]):
                    submit(c,'terminal',t,q,w,o,H,err,m,L,n,perm)
    rows('tree_lock_showdown.csv',out)
if __name__=='__main__':run()
