# SPDX-License-Identifier: Apache-2.0
"""Single-threaded CPU companion to polish102. FP64 lower-bound ranking and exact acceptance."""
from screen102 import *
from refit102 import audit_refit
from scipy.linalg.blas import dgemm
def screen(cur,e,old,a,g,s,norm):
    def rough(q):
        v=decode(q,e)
        d=v-old
        h=v+old
        zz=.5*np.einsum('ij,ij->i',d,d)*np.einsum('ij,ij->i',h,h)
        def project(vec):return np.einsum('ij,ij->i',d@unpack(vec),h)
        za=project(a)
        bound=4*project(g)+2*((a@a)-s*norm)*zz+2*za**2+4*s*za*zz+s**2*zz**2
        bound[zz<1e-23]=np.inf
        return bound,v
    one=neighborhoods(cur,e)
    val,u=rough(one)
    dirs=val.reshape(4,75).argmin(0)
    idx=val.reshape(4,75).min(0).argsort()[:16]
    pairs=one[dirs[idx]*75+idx].astype(int)
    i,j=np.triu_indices(16,1)
    two=((pairs[i]+pairs[j]-cur)%128).astype('u1')
    cost,v=rough(two)
    take=val.argsort()[:3];pair=cost.argsort()[:3]
    return np.vstack((one[take],two[pair])),np.vstack((u[take],v[pair]))
def step(raw,q,w,e):
    r,b,c=w.shape
    u=decode(q,e)
    P=pmat(u).reshape(r,b,-1)
    Y=w.transpose(0,2,1)@P
    E=(Y.reshape(r*c,-1).T@Y.reshape(r*c,-1)-raw.M).T
    norm=np.linalg.norm(E)
    a=w@Y
    impact=(a.reshape(r*b,-1)@E).reshape(a.shape)
    order=(-np.einsum('ijk,ijk->ij',impact,impact)*np.linalg.norm(a,axis=2)).argsort(axis=1)
    del impact,a
    out=q.copy()
    accepted=[]
    rr=np.arange(r)
    for it in range(b):
        ix=order[:,it]
        flat=rr*b+ix
        wr=w[rr,ix]
        A=np.einsum('ij,ijk->ik',wr,Y)
        G=A@E
        s=np.einsum('ij,ij->i',wr,wr)
        cand=[];vec=[]
        for j,i in enumerate(flat):
            z,v=screen(q[i],e,u[i],A[j],G[j],s[j],norm)
            cand.append(z);vec.append(v)
        Z=(pmat(np.vstack(vec)).reshape(r,6,-1)-P[rr,ix][:,None,:])
        V=(A[:,None,:]+.5*s[:,None,None]*Z).reshape(r*6,-1)
        Z=Z.reshape(r*6,-1)
        zz=Z@Z.T;vv=V@V.T;vz=V@Z.T
        costs=4*np.einsum('ij,ij->i',V@E,Z)+2*(vv.diagonal()*zz.diagonal()+vz.diagonal()**2)
        cross=4*(vv*zz+vz*vz.T)
        delta=costs.reshape(r,6)
        take=[]
        for row in np.argsort(delta.min(1)):
            k=int(delta[row].argmin())
            if delta[row,k]<-2e-18:
                idx=row*6+k
                take.append(idx)
                accepted.append((float(delta[row,k]*1.e6),k>=3))
                out[flat[row]]=cand[row][k]
                delta+=cross[idx].reshape(r,6)
        if take:
            rows=np.array(take)//6
            E=dgemm(1.,V[take].T,Z[take],beta=1.,c=E,overwrite_c=1)
            E=dgemm(1.,Z[take].T,V[take],beta=1.,c=E,overwrite_c=1)
            Y[rows]+=wr[rows,:,None]*Z[take,None,:]
    after=np.linalg.norm(E)
    gain=(norm**2-after**2)*1e6
    balance=abs(gain+sum(x[0] for x in accepted))
    assert balance<1e-6 and gain>=-1.e-7
    return out,dict(before_mHa=norm*1000,after_mHa=after*1000,gain_mHa2=gain,balance_mHa2=balance,visits=r*b,
        screened_singles=r*b*300,screened_pairs=r*b*120,exact_trials=r*b*6,accepted=len(accepted),
        pairs=sum(x[1] for x in accepted),changed=int((q!=out).sum()),max_delta_mHa2=max((x[0] for x in accepted),default=None),word_count=q.size)
def run(name,source,sweeps):
    checkenv()
    raw=Raw()
    path=HERE/'runs'/name
    path.mkdir()
    if source=='SHL':
        f=HERE/'inputs/shl9.npz'
        assert digest(f)==json.loads((HERE/'pins.json').read_text())['inputs']['shl9.npz']['sha256']
        z=np.load(f)
        q,w,e=z['q'],z['w'],z['e']
    else:
        f=HERE/'runs'/source/'table.npz'
        assert digest(f)==json.loads(f.with_name('cpu.json').read_text())['sha256']
        z=np.load(f)
        q,w,e=z['angle_words'][76:],z['W'],z['tree_edges']
    init=q.copy()
    start=time.monotonic()
    ledger=[]
    for i in range(sweeps):
        q,m=step(raw,q,w,e)
        gc.collect()
        w,fit=audit_refit(decode(q,e),w,raw.M,3)
        assert abs(m['after_mHa']-fit['before_mHa'])<1.e-7
        rec=dict(iteration=i,move=m,fit=fit,from_initial=int((q!=init).sum()),process=cpu_info(),seconds=time.monotonic()-start)
        ledger.append(rec)
        print(name,json.dumps(rec,default=lambda v:v.item()),flush=True)
        np.savez(path/'snap.npz',q=q,e=e,w=w)
        savejson(path/'report.json',dict(method='C_cpu',source=source,input_sha256=digest(f),sweeps=sweeps,ledger=ledger,snap_mHa=fit['after_mHa'],sha256=digest(path/'snap.npz')))
        if i>=2 and m['gain_mHa2']<.002:break
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

