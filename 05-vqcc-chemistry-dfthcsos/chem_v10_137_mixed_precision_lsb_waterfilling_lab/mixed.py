# SPDX-License-Identifier: Apache-2.0
# Adaptation of #113 joint_tree_1body.solve_one and onebody_residue.anneal.
# #137 supplies per-edge steps, exact zero-frame conversion and fixed residues.
from lab import *
cap(151000000)
lib()
from joint_tree_1body import bend_packed
from lambda_floor_polish import context,hprime,read,factors,metrics,I,J,SCALE
from shared_residue import validate,chart,parity
from onebody_residue import decode,match,evaluate
from orientation import frame
from common import density,fixed
from chemistry import rotate
from table import audit
from scipy.linalg import solve_triangular
base,g0=context()
seed=np.load(V/'context.npz')['d']
def snap(rows,e,b):
    # Round in a full chart, then sign-rewrite exactly. Unlike positive
    # endpoint clipping this preserves symmetric rounding on every lane.
    x=chart(rows,e)[0]
    step=1<<(7-np.asarray(b))
    q=(step*np.rint(x/step).astype(int)%128).astype('u1')
    y,_,sign=frame(q,e,0)
    assert not parity(y).any() and not (y%step).any()
    assert abs(decode(y,e)-sign[:,None]*decode(q,e)).max()<1.e-12
    return y
def exact_blocks(u,w,sweeps=10):
    # FP64 rank-C PSD conditional minima, whitening on the occupied span.
    # Same subproblem as #113 coupled.exact_refit, blocked for a small RSS.
    r,b,c=w.shape
    M=np.load(V/'M.npy',mmap_mode='r')
    gram=(u.reshape(-1,76)@u.reshape(-1,76).T)**2
    gram=gram.reshape(r,b,r,b).transpose(0,2,1,3)
    target=[];white=[]
    for i,ui in enumerate(u):
        d,v=np.linalg.eigh(gram[i,i])
        keep=d>d.max()*1.e-11
        white.append(v[:,keep]/np.sqrt(d[keep]))
        p=ui[:,I]*ui[:,J]*SCALE
        target.append((p@M)@p.T)
    del M
    w=w.copy()
    for _ in range(sweeps):
        for j in range(r):
            A=white[j]
            X=gram[j]@w
            X[j]=0
            X=X.transpose(1,0,2).reshape(b,r*c)
            mat=A.T@(target[j]-X@X.T)@A
            d,v=np.linalg.eigh((mat+mat.T)*.5)
            z=A@(v[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if z.shape[1]<c:z=np.pad(z,((0,0),(0,c-z.shape[1])))
            L,_,Rt=np.linalg.svd(z.T@gram[j,j]@w[j])
            w[j]=z@(L@Rt)
    return w
def offset(u,w):
    y=factors(u,w)
    d=density(base,lambda x:(y@x)@y,seed,n=145)
    o=-(y@d).reshape(len(w),-1)
    H=hprime(y,o,base)
    v=np.linalg.eigvalsh(H)
    gap0=g0-2*v[v<0].sum()
    # Respect the gap with a pure offset move when below the floor.
    if gap0+.5*np.sum(o*o)<3.914912:
        a,b=1.,1.02
        for _ in range(32):
            m=(a+b)/2
            if metrics(hprime(y,m*o,base),w,m*o,g0)['E_gap']>=3.914912:b=m
            else:a=m
        o=o*b
    w,o=rotate(w,o,n=65)
    y=factors(u,w)
    return hprime(y,o,base),y,w,o
def rotate_pairs(H,e,b):
    val,V=np.linalg.eigh(H)
    q=snap(V.T,e,b)
    taken=set();pairs=[]
    for i in np.argsort(np.diff(val)):
        if val[i+1]-val[i]>.012 or val[i]*val[i+1]<=0 or i in taken or i+1 in taken:continue
        pairs.append([i,i+1]);taken.update((i,i+1))
    if not pairs:return q
    pairs=np.asarray(pairs)
    vec=V.T[pairs];ev=val[pairs]
    t=np.arange(-15,16)*np.pi/64
    rot=np.stack((np.cos(t),-np.sin(t),np.sin(t),np.cos(t)),1).reshape(-1,2,2)
    trial=rot[:,None]@vec[None]
    words=snap(trial.reshape(-1,76),e,b).reshape(*trial.shape[:-1],75)
    v=decode(words.reshape(-1,75),e).reshape(trial.shape)
    cost=(((v@v.swapaxes(-1,-2))**2-2*(v@vec.swapaxes(-1,-2))**2)*ev[:,:,None]*ev[:,None,:]).sum((-2,-1))
    q[pairs]=words[cost.argmin(0),np.arange(len(pairs))]
    return q
dll=ct.CDLL(str(W/'moves137.dll'))
fn=dll.anneal
fn.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_uint64,ct.c_int]
def solve_one(H,e,b,w,o,y,rounds=48,seed=137):
    q=rotate_pairs(H,e,b)
    d=np.ascontiguousarray(7-b,np.int32)
    edges=np.ascontiguousarray(validate(e),np.int32)
    step=1<<d
    n=0
    def run(q,count,pairs,temp=0.):
        nonlocal n
        n+=1
        ev=np.ascontiguousarray(match(decode(q,e),H)[0],np.float64)
        target=np.ascontiguousarray(H,np.float64)
        words=np.ascontiguousarray((q.astype(int)+32)%128-32,np.int32)
        assert not (words%step).any()
        fn(*(x.ctypes.data for x in (words,edges,d,ev,target)),count,pairs,temp,temp*.008,seed+n,7)
        q=(words%128).astype('u1')
        assert not parity(q).any() and not (q%step).any()
        return q,evaluate(q,e,H)[0]
    q,loss=run(q,18,40)
    for t in (4.e-7,1.3e-7):
        a,_=run(q,rounds,12,t)
        a,l=run(a,19,55)
        if l<loss:q,loss=a,l
    for _ in range(4):
        H,o,norm=bend_packed(decode(q,e),H,w,o,y,g0,float('inf'))
        if not norm:break
        q,loss=run(q,14,48)
    return q,o
def fit(k,kind,tag,b,e):
    dest=W/'fits'
    dest.mkdir(exist_ok=True)
    label=f'{k}_{kind}_{tag}'
    p=dest/(label+'.npz')
    if p.exists() and p.with_suffix('.json').exists():return
    start=time.time()
    z,u,w,o,one=read(inputs[k])
    q=snap(u.reshape(-1,76),e,b)
    uq=decode(q,e).reshape(u.shape)
    uq/=np.linalg.norm(uq,axis=-1,keepdims=True)
    t0=time.time()
    w=exact_blocks(uq,w)
    t1=time.time()
    H,y,w,o=offset(uq,w)
    t2=time.time()
    q1,o=solve_one(H,e,b,w,o,y)
    q=np.vstack((q1,q))
    assert not parity(q).any() and not (q%(1<<(7-b))).any()
    info=audit(q)
    assert np.all(np.array(info['M16'])<=cost(b))
    fix=fixed()[0]
    np.savez(p,angle_words=q,tree_edges=e,brot=7,W=w,H2_I=o+w.sum(1),U=uq,**fix)
    elapsed=time.time()-start
    save(p.with_suffix('.json'),dict(label=label,source=sha(inputs[k]),sha256=sha(p),widths=b,transition=cost(b),nominal=int((b-1).sum()),rank=info,peak_bytes=peak(),seconds=elapsed))
    print(label,int(cost(b).sum()),sum(info['M16']),np.round([t1-t0,t2-t1,time.time()-t2,elapsed],2),peak(),flush=True)
def cases(k):
    study=json.loads((W/'waterfilling_trees'/f'{k}.json').read_text())
    for name in ['native','skew']+(['T212'] if k=='22' else []):
        r=study[name]
        e=np.array(r['edges'])
        for tag in ('uniform','cons','aggr'):
            yield name,tag,np.repeat(list(map(int,sched[tag])),5),e
        for mode,m in [('batch',335),('lane',335),('batch',200)]:
            yield name,mode+str(m),np.array(r[mode][str(m)]['b']),e
        if name=='native':
            yield name,'original_aggr',np.repeat(list(map(int,sched['aggr'])),5),np.array(r['original'])
            yield name,'any335',np.array(r['any']['335']['b']),e
if __name__=='__main__':
    pins=json.loads((V/'inputs.json').read_text())
    assert sha(V/'M.npy')==pins['packed_sha256'] and sha(V/'context.npz')==pins['context_sha256']
    for k in ('24','22','11','15'):
        for name,tag,b,e in cases(k):
            fit(k,name,tag,b,e)
            if 'smoke' in sys.argv:sys.exit(0)
    save('fit_peak.json',dict(peak_bytes=peak()))

