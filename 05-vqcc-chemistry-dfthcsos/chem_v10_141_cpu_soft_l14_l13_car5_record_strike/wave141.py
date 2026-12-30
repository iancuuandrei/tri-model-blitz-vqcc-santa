# SPDX-License-Identifier: Apache-2.0
from core141 import *
from snap132 import snap_h2i_manifold
import chem_feasibility_140 as f
from shared_residue import parity
os.environ['TITAN_OUTPUT']=str(root)
def chart(q,e,car):
    # Back-propagate desired row coordinate signs through each split. At -pi/2 the
    # surviving parent is zero and the child's sign selects the incoming sign.
    old=parity(q).astype(int)
    target=car[:,np.arange(75)%5].astype(int)
    flip=np.zeros((len(q),76),int)
    x=((q.astype(int)&63)^32)-32
    z=np.empty_like(q)
    for k in reversed(range(75)):
        p,c=e[k]
        inv=flip[:,p]^flip[:,c]
        special=x[:,k]==-32
        z[:,k]=((np.where(inv.astype(bool)&~special,-x[:,k],x[:,k])+64*target[:,k])%128).astype('u1')
        flip[:,p]=np.where(special,flip[:,c],flip[:,p])^old[:,k]^target[:,k]
    assert np.array_equal(parity(z),target)
    assert np.max(np.abs(f.decode(q,e)-f.decode(z,e)*(1-2*flip[:,0:1])))<1e-12
    return z
def prepare(src):
    q,e,w,o=load(cases[src])
    car=parity(q[:,:5]).copy()
    if src=='123':
        # Five independent bank functions modulo the affine address span.
        car[16*84:16*89]=np.eye(5,dtype='u1').repeat(16,axis=0)
    q=chart(q,e,car)
    g,h=f.compute_exact_gh_cpu(q,e,w,o)
    q,e,_,_=f.reorder_commuting_tree(q,e,g,h)
    q=chart(q,e,car)
    return q,e,w,o
def maskfor(locks):
    mask=np.zeros(75,bool)
    for k in locks:mask[5*k-5:5*k+5]=True
    return mask
def refit(t,locks):
    q,e,w,o=t
    mask=maskfor(locks)
    q1,w1,o1,fit=f.full_cpu_refit(q,e,w,o,mask,None,lam_limit=47.0)
    assert np.array_equal(q1[:,mask],q[:,mask])
    u=f.decode(q1,e)
    o2,sn=snap_h2i_manifold(u[:76],u[76:].reshape(*w.shape[:2],76),w1,o1,f.BASE_H,f.G0_BASE,max_iter=14,delta_lambda_budget=.007)
    if sn['end_e1_mHa']<fit['e1_mHa'] or fit['E_gap']<=3.914898:o1=o2
    return (q1,e,w1,o1),dict(full_refit=fit,snap=sn)
def log(name,t,records,extra):
    p=export(name,t)
    lm=f.eval_exact_lowmem(*load(p))
    v=official(inp,p)
    assert max(abs(1000*v['error_'+str(i)]-lm['e%d_mHa'%i]) for i in [1,2])<1e-7
    rec=dict(name=name,packed=lm,official=v,**extra)
    records.append(rec)
    gd.safe_dump_json(jfile,records)
    print(name,round(1000*v['error_1'],7),round(1000*v['error_2'],7),v['lambda_eff'],v['pass_all'],v['peak'],round(time.monotonic()-start,1),flush=True)
    return v['pass_all']
def proj(t,k,m,L,locks,gh,perm):
    q,e,w,o=t
    g,h=(x.copy() for x in gh)
    mask=maskfor(locks)
    g[:,mask]=0;h[:,mask]=1e15
    # Restrict first Hungarian permutation to rows with equal sign carriers.
    orig=f._permute_within_blocks
    def same(pr,y,blocks,ap,n):
        c=parity(q[:,:5]).astype(int)@(1<<np.arange(5))
        return orig(pr,y,[j[c[j]==cc] for b in blocks for j in [np.arange(n)[b]] for cc in np.unique(c[j])],ap,n)
    f._permute_within_blocks=same
    try:
        if m==22:
            from m22 import project22
            q1,w1=project22(q,w,g,h,[k],22,L,allow_perm=perm)
        else:
            q1,w1=f.project_coset_dp_suite(q,w,g,h,[k],m,L,allow_perm=perm)
    finally:f._permute_within_blocks=orig
    assert np.array_equal(q[:,mask],q1[:,mask]) and np.array_equal(parity(q),parity(q1))
    return q1,e,w1,o
def run(src,order,choices):
    t=prepare(src)
    name=src+'_start'
    assert log(name,t,records,dict(parent=src,kind='gauge_reorder'))
    locks=[]
    for k in order:
        gh=f.compute_exact_gh_cpu(*t)
        for m,L in choices:
            key=f'{src}_B{k}_m{m}_L{L}'
            pp=proj(t,k,m,L,locks,gh,not locks)
            rec=dict(parent=name,kind='coset',attempt=[k,m,L],locked=locks.copy(),projected=f.eval_exact_lowmem(*pp),structure=f.verify_structure(pp[0],locks+[k]))
            print('proj',key,rec['structure']['B%d'%k],rec['projected'],flush=True)
            tt,info=refit(pp,locks+[k])
            if log(key,tt,records,dict(**rec,**info)):
                locks.append(k);t=tt;name=key;break
if __name__=='__main__':
    jfile='waves.json'
    records=[]
    start=time.monotonic()
    inp=rawinit()
    run('98',[14,12,10],[(16,13),(16,14),(20,14)])
    # The broader sparse-carrier search continues in ladder141.py.

