# SPDX-License-Identifier: Apache-2.0
"""Joint 7-bit training with row-specific but shared per-slot low-bit residues."""
from codefit import *
from moves import improve
from parity import incoming
from measure import evaluate

def allocation(U,W,E,J,lsbs,seconds,thirds):
    # The derivative in column j is supported in its subtree. Weight that
    # incoming norm by the actual response of this projector in Y^T Y.
    sens=sensitivity(U,W,E)
    score=np.linalg.norm(sens.reshape(-1,75),axis=0)
    order=np.argsort(score,kind='stable')
    stride=np.ones(75,dtype=np.int64)
    assert 0<=thirds<=seconds<=lsbs<=75
    for cnt in (lsbs,seconds,thirds):stride[order[:cnt]]*=2
    for slot in range(J):
        v=stride[slot::J]
        for width in (8,4,2):
            if (v>=width).sum()==1:v[v>=width]//=2
    return stride,dict(order=order.tolist(),sensitivity=score.tolist(),stride=stride.tolist(),
                       removed=sum(int(np.log2(x)) for x in stride)-sum(int(np.log2(stride[j::J].max())) for j in range(J)))
def project_grid(raw,mass,J,stride):
    shape=raw.shape
    x=raw.reshape(-1,75); wt=mass.reshape(-1,75)**2
    q=np.rint(x)
    for j in range(J):
        ids=np.flatnonzero((stride>1)&(np.arange(75)%J==j))
        if not len(ids):continue
        s=stride[ids]
        y=x[:,ids];cost=wt[:,ids]
        shifts=np.arange(s.max())[:,None]
        options=np.rint((y[:,None,:]-shifts)/s)*s+shifts
        penalty=((options-y[:,None,:])**2*cost[:,None,:]).sum(2)
        q[:,ids]=options[np.arange(len(y)),penalty.argmin(1)]
    return q.astype(np.int64).reshape(shape)%128
def verify_grid(q,J,stride):
    for j in range(J):
        for bit in (1,2,4):
            x=q[...,j::J][...,stride[j::J]>bit]
            if x.shape[-1]:assert np.all((x&bit)==(x[...,:1]&bit))
def fit_one_grid(tag,dst,J,stride,rounds=42):
    M,A,G,D=reference()
    q,W,E=load_grid(tag);edges[:]=E
    U=decode_on(q,E);Y=makeY(U,W)
    verify_grid(q,J,stride)
    records=[];best=None
    for price in (.08,.21,.03,.16,.32,0.):
        o0=signed_offsets(A,Y,D,W,price)
        H=A-unpack(o0@Y);d,V=np.linalg.eigh(H);a=encode_on(V.T,E)
        u=np.abs(V.T.copy());amp=np.empty_like(a)
        for k in reversed(range(75)):
            p,c=E[k];u[:,p]=np.hypot(u[:,p],u[:,c]);amp[:,k]=u[:,p]
        ow=project_grid(a/unit,amp,J,stride)
        ow,e=polish(H,ow,7,steps=49,seed=192,stride=stride,slots=J)
        trace=[float(e)];o=o0.copy()
        for k in range(rounds):
            if e<.01952:break
            _,o=offsets(A,Y,o,from_words(ow,7),o0,ridge=.0004 if k<5 else .00008)
            H=A-unpack(o@Y)
            ow,e=polish(H,ow,7,steps=13,seed=193+k,stride=stride,slots=J)
            trace.append(float(e))
            if k>=10 and e>.023:break
        verify_grid(ow,J,stride)
        R,O,H=correct(W,o,A,Y,G);y=makeY(U,R)
        row=metrics(A-unpack(O.ravel()@y),G,R,O,from_words(ow,7),np.linalg.norm(y.T@y-M))
        row.update(tilt=price,shape=R.shape,J=J,one_trace=trace)
        records.append(row)
        print(dst,price,e*1000,row['error_2']*1000,row['lambda_eff'],flush=True)
        key=(max(0.,row['error_1']-.01993),max(0.,row['error_2']-.01994),row['lambda_eff'])
        if best is None or key<best[0]:best=key,row,R,O,ow
        if e<.01993 or (row['error_2']>.0205 and len(records)>=2) or (e>.025 and len(records)>=2):break
    _,row,R,O,ow=best
    path=Path(dst+'.npz')
    np.savez(path,U=U,W=R,H2_I=O+R.sum(1),tree_edges=E,angle_words=np.concatenate([ow,q.reshape(-1,75)]),brot=7,**ref.load_fixed_shifts())
    Path(dst+'.json').write_text(json.dumps(dict(**row,sha256=sha256(path.read_bytes()).hexdigest(),trials=records),indent=2))
    return row

def train(src,dst,J,lsbs,seconds,thirds,count=96,inner=209,price=4.2e-7,top='hub'):
    M,A,G,D=reference();Dn=D/np.linalg.norm(D)
    U,W=loadvw(src)
    E=hub(U,W,top)
    stride,info=allocation(U,W,E,J,lsbs,seconds,thirds)
    print(dst,'plan',info,flush=True)
    Path(dst+'.allocation.json').write_text(json.dumps(info,indent=2))
    F=Code(M+.0021*np.outer(Dn,Dn),W.shape,E,price,J,0,0)
    F.grid.copy_(gpu(64./stride))
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    fn=solver(F,x,hist=15,eps=.000105)
    x=fn(x,550)
    start=time.monotonic();rec=[]
    ramp=np.r_[np.geomspace(.94,.048,int(count*.53),endpoint=False),np.geomspace(.048,.0007,count-int(count*.53)),.00025,.0001,.00004]
    for k,tau in enumerate(ramp):
        a,w=F.split(x)
        _,_,mass,mu=F.stiffness(x)
        sen=mass*mu.sqrt()
        ratio=(sen/tau).clamp(max=15)
        h=(.008*ratio**8).clamp(min=1e-8,max=2.)
        if k>=count:h.fill_([2.,12.,72.][k-count])
        raw=cpu(a).astype(float)/unit
        q=project_grid(raw,cpu(mass).astype(float),J,stride)
        F.origin.copy_(gpu((q%stride)*unit))
        F.h.copy_(h);F.penalty_set(h,sen)
        x=fn(x,inner)
        if k%10==0 or k==count+2:
            block=adjust(x,F,M,A,G,D,E)
            a,w=F.split(x)
            val=float(F.value_grad(x)[2].sqrt()*1000)
            rec.append(dict(k=k,objective=val,joint=block,seconds=round(time.monotonic()-start,1)))
            print(dst,rec[-1],flush=True)
    a,w=F.split(x)
    q=project_grid(cpu(a).astype(float)/unit,cpu(F.stiffness(x)[2]).astype(float),J,stride)
    verify_grid(q,J,stride)
    W=cpu(w).astype(float)
    grid_save(dst+'raw',q,W,E,M,steps=rec)
    W=refit(q,W,E,M+.0021*np.outer(Dn,Dn),2200,price)
    grid_save(dst,q,W,E,M,steps=rec)
    return stride
def full(job):
    src,dst,*cfg=job.split(':')
    cfg=list(map(int,cfg))
    J=cfg[0]
    init()
    stride=train(src,dst,*cfg)
    clear()
    improve(dst,dst+'beam',8,3.8e-7,5,stride)
    clear()
    fit_one_grid(dst+'beam',dst+'joint',J,stride)
if __name__=='__main__':
    for job in sys.argv[1:]:full(job)

