# SPDX-License-Identifier: Apache-2.0
"""Packed FP64 replay with exact conditional W updates, unitary sign gauge unchanged."""
from safe127 import *
import gc,time
from dfthcsos.scoreinfra import dfthc_math as dm
pins=json.loads((D/'inputs.json').read_text())
assert sha(D/'M.npy')==pins['packed_sha256'] and sha(D/'context.npz')==pins['context_sha256']
with np.load(D/'context.npz') as z:base=z['base'];g0=float(z['g0'])
ii,jj=np.tril_indices(76)
sc=np.where(ii==jj,1.,np.sqrt(2.))
n=len(ii)
def to_matrix(x):
    z=np.empty((76,76))
    z[ii,jj]=z[jj,ii]=x/sc
    return z
def packed(u):
    v=u/np.linalg.norm(u,axis=1,keepdims=True)
    return (v[:,ii]*v[:,jj]*sc).copy(order='C')
def vectors(w,t):
    v=dm.reconstruct_u_vectors(w/64.,t)
    return v/np.linalg.norm(v,axis=1,keepdims=True)
def tensor(u,w):
    r,b,c=w.shape
    x=np.empty((r,c,n))
    for j in range(r):
        x[j]=w[j].T@packed(u[76+j*b:76+(j+1)*b])
    return x.reshape(-1,n)
def metrics(u,w,o):
    x=tensor(u,w)
    h=base-to_matrix(o.ravel()@x)
    e,v=np.linalg.eigh(h)
    a,b=dm.linear_sum_assignment(-np.abs(u[:76]@v))
    matched=np.empty(76);matched[a]=e[b]
    e1=np.linalg.norm((u[:76].T*matched)@u[:76]-h)
    lam=abs(e).sum()+dm.lambda_h2(w,o)
    g=g0-2*np.minimum(e,0).sum()+.5*np.sum(o*o)
    M=np.load(D/'M.npy',mmap_mode='r')
    s=0.
    for t in range(0,n,112):
        z=x[:,t:t+112].T@x-M[t:t+112]
        s+=float(np.sum(z*z))
    del M
    return dict(e1=1000*float(e1),e2=1000*s**.5,gap=float(g),Lambda=float(lam),lambda_eff=float(np.sqrt(g*(2*lam-g))) if 0<g<=2*lam else None,peak=peak())
def solve(u,w,ref,steps):
    # Rows of Q span within-group projectors. Update rank-C PSD coefficients exactly, one group at a time.
    r,b,c=w.shape
    q=np.empty((r,b,n));inv=np.empty((r,b,b));z=np.empty((r,b,c));tar=np.empty((r,b,b))
    ranks=[]
    M=np.load(D/'M.npy',mmap_mode='r')
    for j in range(r):
        p=packed(u[76+j*b:76+(j+1)*b])
        h,v=np.linalg.eigh(p@p.T)
        good=h>max(h)*1e-12
        ranks.append(int(good.sum()))
        inv[j]=v*np.where(good,1/np.sqrt(h.clip(1e-20)),0)
        q[j]=inv[j].T@p
        z[j]=q[j]@(p.T@w[j])
        tar[j]=(q[j]@M)@q[j].T
    del M,p
    xx=q.reshape(-1,n)
    cr=(xx@xx.T).reshape(r,b,r,b).transpose(0,2,1,3)
    del xx,q
    # Off-diagonal block contribution cache. No R-by-B-by-D copy lives here.
    ap=cr@z[None,...]
    for j in range(r):ap[j,j]=0.
    gains=[]
    for epoch in range(steps):
        gain=0.
        for j in range(r):
            y=ap[j].transpose(1,0,2).reshape(b,r*c)
            mat=tar[j]-y@y.T
            h,v=np.linalg.eigh(mat)
            new=v[:,-c:]*np.sqrt(h[-c:].clip(0))
            gain+=np.sum((mat-z[j]@z[j].T)**2)-np.sum((mat-new@new.T)**2)
            z[j]=new
            ap[:,j]=cr[:,j]@new
            ap[j,j]=0
        gains.append(float(gain))
        if gain<1e-11:break
    del ap,cr
    out=inv@z
    # Fit the offset to preserve the original H1' in Frobenius norm. This does not optimize the score.
    x=tensor(u,out)
    gram=x@x.T
    o=np.linalg.lstsq(gram,x@ref,rcond=1e-12)[0].reshape(r,c)
    return out,o,dict(gains=gains,min_block_rank=min(ranks),peak=peak())
def get(a):
    s=load(a)
    w=s['angle_words'].astype('u1')
    u=vectors(w,s['tree_edges'])
    assert np.max(np.abs(1-np.abs((u[76:]*s['U'].reshape(-1,76)).sum(axis=1))))<1e-10
    return w,s,(s['H2_I']-s['W'].sum(1)).ravel()@tensor(u,s['W'])
def inputs(a,w):
    yield 'baseline',w,0
    for name in ['rm3','150','165','180','rm2']:
        fit=np.load(f'fits/{a}_{name}.npy')
        for bits in ([2,3,4,6] if name=='rm3' else [6]):
            mask=(1<<(6-bits))-1
            yield f'{name}_top{bits}',(fit&(127-mask))|(w&mask),8
        if name in ['rm3','180']:
            for j in range(15):
                f=w.copy();f[:,5*j:5*j+5]=fit[:,5*j:5*j+5]
                yield f'{name}_batch{j:02}',f,6
def run(a,key,words,steps,s,ref):
    t=time.perf_counter()
    u=vectors(words,s['tree_edges'])
    W=s['W'];o=s['H2_I']-W.sum(1)
    before=metrics(u,W,o)
    status={}
    if steps:W,o,status=solve(u,W,ref,steps)
    post=metrics(u,W,o) if steps else before
    trace=dict(A=a,case=key,steps=steps,original_W=before,refit=post,word_hash=digest(words.tobytes()),**status)
    if steps:
        p=Path(f'chem/{a}_{key}.npz')
        np.savez(p,angle_words=words,W=W,H2_I=o+W.sum(1))
        trace['artifact_sha']=sha(p)
    trace.update(seconds=time.perf_counter()-t,rss=peak())
    save(f'chem/{a}_{key}.json',trace)
    print(a,key,'%.8f %.8f -> %.8f %.8f'%(before['e1'],before['e2'],post['e1'],post['e2']),round(trace['seconds'],2),peak(),flush=True)
    gc.collect()
if __name__=='__main__':
    Path('chem').mkdir(exist_ok=True)
    for a in [1588,1501,1219]:
        w,s,ref=get(a)
        for key,words,steps in inputs(a,w):
            if len(sys.argv)>1 and not any(sel in f'{a}_{key}' for sel in sys.argv[1:]): continue
            run(a,key,words,steps,s,ref)
