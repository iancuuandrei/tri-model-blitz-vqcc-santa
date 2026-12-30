# SPDX-License-Identifier: Apache-2.0
from schedule import *
from chem150 import basis,vectors,evaluate,mat,shape,raw,ref
import types,gc
from raw156 import F
sys.path.insert(1,str(next(w.parent.glob("chem_v10_146_*"))))
os.environ['COUPLED_GPU']='0'
import coupled as co
from joint_tree_1body import solve_one
from shared_residue import plan
from t_hyperplane import detect_invariant_controls
from t_hyperplane import contract_general
g.assert_cap()
from scipy.optimize import linear_sum_assignment
class BlockTarget:
    """Subtract the packed 68MB target in-place, without mapping a second large working set."""
    __array_priority__=1001
    def __init__(self):
        a=np.load(F/'M.npy',mmap_mode='r')
        assert a.flags.c_contiguous and a.dtype==np.float64 and a.shape==(2926,2926)
        self.offset=a.offset
    def __rsub__(self,src):
        with open(F/'M.npy','rb') as fp:
            fp.seek(self.offset)
            for i in range(0,len(src),64):
                part=src[i:i+64]
                part-=np.fromfile(fp,dtype=np.float64,count=part.size).reshape(part.shape)
        return src
def pm(q):return (((q>>5)^(q>>6))&1)
def one_locked(q,H,e,p,shared,car,mid):
    original=q.copy()
    rows=decode156(q[:76],e)
    ev,V=np.linalg.eigh(H);ev=ev[linear_sum_assignment(-abs(rows@V))[1]]
    wt=np.zeros((76,75))
    for k in reversed(range(75)):
        a,b=e[k];rows[:,a]=np.hypot(rows[:,a],rows[:,b])
        wt[:,k]=2*(ev*rows[:,a])**2
    x=((q[:76].astype(int)-mid[:76]+64)%128-64)
    assert np.array_equal(pm(q[:76]),car[:76,None,:].repeat(15,axis=1).reshape(76,75))
    # Solve H1 independently in complete H1 banks. H2 fixes the mixed 64..79 boundary bank.
    hh,t=optimal(x,wt,p,shared)
    mm=1<<p
    t[64:]=choices(x[64:],mm,q[76].astype(int)%mm)
    q[:76]=((t+mid[:76])%128).astype('u1')
    assert np.array_equal(q[76:],original[76:])
    check_planes(q,car,p,shared)
    return q
def h1err(q,e,H):
    return float(np.linalg.norm(co.matched(H,decode156(q[:76],e))[0])*1e3)
def one_fit(rawmodel,q,W,o,p,shared,car,mid,rounds):
    e=rawmodel.e;v=decode156(q[76:],e)
    Y=co.tensor(v,W)
    H=rawmodel.base-mat(o.ravel()@Y)
    init=h1err(q,e,H)
    solved,osolve,rec=solve_one(H,e,car[:76].astype(int),plan(0,levels=[]),W,o,Y,rawmodel.g0,bits=7,seed=401,rounds=rounds,limit=46.99998)
    cand=q.copy();cand[:76]=solved
    Hsol=rawmodel.base-mat(osolve.ravel()@Y)
    cand=one_locked(cand,Hsol,e,p,shared,car,mid)
    after=h1err(cand,e,Hsol)
    if after<init:q,H,o=cand,Hsol,osolve
    protected=q[:,p>0].copy()
    q[:76],rows,err=co.polish_one(H,q[:76],e,rounds=2,protected=p>0)
    ob=co.absorb_one(rawmodel,Y,W,o,rows,cut=.0191)
    final=h1err(q,e,rawmodel.base-mat(ob.ravel()@Y))
    assert np.array_equal(protected,q[:,p>0])
    check_planes(q,car,p,shared)
    return q,ob,dict(warm=init,solve_one_unlocked=rec['e1_mHa'],locked=after,polish=1000*err,absorbed=final)
def repair(q,W,rm,p,budget=50):
    # Rank-two move on H2: E' = E + b d' + d b' + (c'c) d d',
    # where b=Y'c, c the row of W embedded in copy space, d=P(new)-P(old).
    rows=decode156(q[76:],rm.e)
    Y=co.tensor(rows,W);E=Y.T@Y-rm.M
    before=np.linalg.norm(E)
    G=4*(Y@E);support=co.splitmass(rm.e)
    unlocked=np.flatnonzero(p==0)
    # Exact gradient and tangent mass prefilter, then exact rank-two tests against current residual.
    candidates=[];ng,nb,nc=W.shape
    for i,wi in enumerate(W):
        sl=slice(i*nb,(i+1)*nb)
        M=mat(wi@G[i*nc:(i+1)*nc])
        a=rows[sl];b=wi@Y[i*nc:(i+1)*nc];mass=(b*b).sum(1)
        z=q[76+i*nb:76+(i+1)*nb]
        V=np.zeros_like(a);V[:,0]=1;J=np.zeros((len(a),75,76))
        for k,(u,v) in enumerate(rm.e):
            sn=np.sin(z[:,k]*STEP156);cs=np.cos(z[:,k]*STEP156)
            V[:,v]=V[:,u]*sn;V[:,u]*=cs
            J[:,:k,v]=J[:,:k,u]*sn[:,None];J[:,:k,u]*=cs[:,None]
            J[:,k,u]=-V[:,v];J[:,k,v]=V[:,u]
        grad=2*(J@(M@a[:,:,None]))[:,:,0]
        d=4*mass[:,None]*(a*a@support.T)*STEP156**2-abs(grad)*STEP156
        d[:,p>0]=np.inf
        take=np.argpartition(d.ravel(),budget)[:budget]
        for j,k in zip(*np.unravel_index(take,d.shape)):
            turn=-int(np.sign(grad[j,k]));trial=(int(z[j,k])+turn)%128
            if turn and pm(trial)==pm(int(z[j,k])):candidates.append((float(d[j,k]),i*nb+j,k,trial))
    del G,J
    chosen=[];seen=set()
    for val,i,k,t in sorted(candidates):
        if i in seen:continue
        chosen.append((i,k,t));seen.add(i)
        if len(chosen)==budget:break
    if not chosen:return dict(before=1000*before,accepted=0)
    ii,kk,tt=np.array(chosen).T
    trial=q[ii+76].copy();trial[np.arange(len(ii)),kk]=tt
    D=shape(decode156(trial,rm.e))-shape(rows[ii])
    # Compute D E in a single BLAS call, then update all remaining products cheaply.
    DE=D@E
    B=np.stack([W[i//nb,i%nb]@Y[(i//nb)*nc:(1+i//nb)*nc] for i in ii])
    del E
    score=before**2;accepted=[]
    for j,(i,k,t) in enumerate(chosen):
        gi=i//nb;c=W[gi,i%nb];b=B[j];d=D[j];sq=c@c;z=b@d;dn=d@d
        change=4*DE[j]@b+2*sq*(DE[j]@d)+2*(b@b)*dn+2*z*z+4*sq*z*dn+sq*sq*dn*dn
        if change>=-1e-14:continue
        q[i+76,k]=t;accepted.append([int(i+76),int(k),int(t),float(change)])
        score+=change
        DE+=np.outer(D@d,b)+np.outer(D@b+sq*(D@d),d)
        same=ii//nb==gi
        B[same]+=np.outer(W[gi,ii[same]%nb]@c,d)
    del DE,B
    Y=co.tensor(decode156(q[76:],rm.e),W)
    after=np.linalg.norm(Y.T@Y-rm.M)
    assert abs(after**2-score)<1e-10
    return dict(before=1000*before,after=1000*after,accepted=len(accepted),prefix=sum(k<20 for _,k,_,_ in accepted),moves=accepted)
def trial(name,title,shared,forced=False,inter=False,folder="chem"):
    key=name+'_'+title+('_S' if shared else '_I')+('_forced' if forced else '_inter' if inter else '')
    out=Path(folder)/(key+'.json')
    if out.exists():return
    start=time.monotonic()
    def log(*a):print(key,round(time.monotonic()-start,2),g.peak_rss_bytes(),*a,flush=True)
    stats=json.loads(Path('runs/'+name+'_7bit.json').read_text())
    rows=stats['layouts'][title]
    def eligible(k):
        if rows[k]['shared']!=shared:return False
        if inter and not k.startswith(('mild','water')):return False
        if forced:return 'profile0' in k and k.startswith('water')
        if not (shared or title.startswith('B14')):return 'dp_compatible' in k
        return ('dp_' in k or 'profile' in k) and not k.startswith('measured')
    record=min((k for k in rows if eligible(k)),key=lambda k:rows[k]['actual_ratio'])
    design=rows[record];p=np.array(design['p']).ravel()
    order=np.array(stats['orders'][design['order']]['order']);z=source(name)
    x,h,_=reorder(z,order);ed=z['ed'][order];car=z['car'];mid=z['mid'];f=z['f']
    assert np.max(abs(x-x.round()))<1e-12
    W,o,S,beta,base=basis(f);o=o.reshape(len(W),-1)
    rm=types.SimpleNamespace(e=ed,base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta),M=BlockTarget())
    orig=((mid+x)%128).astype('u1')
    H,t=optimal(x,h,p,shared)
    q=((t+mid)%128).astype('u1')
    assert abs(np.sum(h*(t-x)**2)*12/h.sum()-design['actual_ratio'])<1e-10
    q[:76]=orig[:76]
    HH=base-mat(o.ravel()@co.tensor(decode156(q[76:],ed),W))
    q=one_locked(q,HH,ed,p,shared,car,mid)
    proof=check_planes(q,car,p,shared)
    q0=q.copy()
    del z,h,x,H,t,rows,stats
    def state(q,W,o):
        return {**f,'tree_edges':ed,'angle_words':q,'W':W,'H2_I':o+W.sum(1),'U':decode156(q[76:],ed).reshape(*W.shape[:2],76)}
    pre=evaluate(state(q,W,o));log('SNAP',record,pre['e1_mHa'],pre['e2_mHa'])
    q,o,one=one_fit(rm,q,W,o,p,shared,car,mid,18)
    assert np.array_equal(q[76:],q0[76:])
    q0=q.copy()
    log('H1',one)
    deep=title=='B14m20' and not forced and not inter
    W,o,fit1=co.fit(rm,q,W,o,70 if deep else 16,2.,1e-7,.01965)
    log('FIT',fit1)
    rep=repair(q,W,rm,p,150 if deep else 48)
    log('REPAIR',rep['accepted'],rep.get('after'))
    Y=co.tensor(decode156(q[76:],ed),W)
    q[:76],r,loss=co.polish_one(base-mat(o.ravel()@Y),q[:76],ed,rounds=3 if deep else 1,protected=p>0)
    o=co.absorb_one(rm,Y,W,o,r,cut=.0192)
    del Y
    W,o,fit2=co.fit(rm,q,W,o,140 if deep else 20,5.,1e-7,.01965)
    assert np.array_equal(q[:,p>0],q0[:,p>0])
    proof=check_planes(q,car,p,shared)
    final=state(q,W,o);post=evaluate(final)
    np.savez(out.with_suffix('.npz'),**final)
    ranks=[]
    for j in range(16-len(LAY[title]),15):
        a,b=q[:,5*j-5:5*j],q[:,5*j:5*j+5]
        high=len(detect_invariant_controls(a,b)['planted_high_masks'])
        mixed=len(contract_general(a^b,low_bits=4)[1])
        ranks.append(dict(batch=j,invariant=high,mixed=mixed,target=LAY[title][j-15]))
    info=dict(name=name,title=title,record=record,shared=shared,forced=forced,p=p,order=order,pre=pre,post=post,one=one,first_fit=fit1,
        repair=rep,second_fit=fit2,proof=proof,ranks=ranks,peak=g.peak_rss_bytes(),seconds=time.monotonic()-start)
    g.safe_dump_json(out,info)
    log('FINAL',post['e1_mHa'],post['e2_mHa'],post['E_gap'])
if __name__=='__main__':
    for title in ['B14m20','B14m16','B14m14','B14m12','S2','S3','S5','P7','P9','P11']:
        for name in sys.argv[1:] or NAMES:
            for sh in ([False] if title.startswith('B14') else [False,True]):
                trial(name,title,sh);gc.collect()
    for name in sys.argv[1:] or NAMES:
        trial(name,'B14m20',False,True)






