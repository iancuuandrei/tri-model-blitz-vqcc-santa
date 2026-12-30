# SPDX-License-Identifier: Apache-2.0
from scaling import *
def bounds():
    g=np.load('gram.npy',mmap_mode='r')
    records=[]
    seen=set()
    for r in (120,144,168):
        d=json.loads(Path(f'peel{r}.json').read_text())
        for s in d['steps']:
            if s['n'] not in (15,20,25):continue
            key=tuple(sorted(s['orbitals']))
            if key in seen:continue
            seen.add(key)
            ix=np.flatnonzero(np.isin(I,key)|np.isin(J,key))
            z=g[np.ix_(ix,ix)]*2
            m=np.load(MP,mmap_mode='r')
            part=m[np.ix_(ix,ix)]
            del m
            z-=part@part.T
            del part
            v=np.linalg.eigvalsh(z)
            sym=[float(1000*np.sqrt(v[:-k].sum())) for k in (120,144,168)]
            records.append(dict(n=len(key),plain=s['tails'],weighted=sym,periph=list(key)))
            del z
    emit('bounds',dict(records=records))
    return records

def constrained(rec,k):
    n=rec['n']
    pp=np.array(rec['periph'])
    x,q,e,w,o=read('24')
    u=decode(x[76:],e).reshape(*w.shape[:2],76)
    # Choose the full groups by non-core contribution before truncation.
    off=np.flatnonzero(np.isin(I,pp)|np.isin(J,pp))
    y=factors(u,w).reshape(len(w),w.shape[2],D)
    v=[float(np.sum((g[:,off]@g[:,off].T)*(g@g.T))) for g in y]
    del y
    ix=np.argsort(v)[::-1]
    u,w=u[ix],w[ix]
    u[k:,:,pp]=0
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    # A continuous support fit is more permissive than a legal all-zero
    # suffix. With 0 peripheral, rotate to a core root by pi/2 first.
    core=[i for i in range(76) if i not in pp]
    root=core[0]
    edges=([(0,root)] if root else [])+[(root,j) for j in core[1:]]+[(root,int(j)) for j in pp if j]
    e=validate(np.array(edges))
    x,m=encode(np.vstack((np.eye(76),u.reshape(-1,76))),e)
    locked=np.zeros(x[76:].shape,bool)
    locked[k*63:,len(core)-1+int(root!=0):]=True
    if root:locked[k*63:,0]=True
    x[76:][locked]=0.
    if root:x[76+k*63:,0]=32
    assert np.max(abs(decode(x[76+k*63:],e)[:,pp]))<1e-14
    init=score(x,e,w)
    trace=[]
    for epoch in range(3):
        v=decode(x[76:],e).reshape(*w.shape[:2],76)
        w=psd(v,w,6)
        mass=stiffness(x,e,w)
        x,steps=refit(x,e,w,mass,locked,6)
        trace.append(steps)
    v=decode(x[76:],e).reshape(*w.shape[:2],76)
    w=psd(v,w,10)
    final=score(x,e,w)
    emit(f'nested_{n}_{k}',dict(n=n,k=k,init=init,e2=final,trace=trace,orb=pp.tolist(),full_groups=ix[:k].tolist(),
         max_leak=float(np.max(abs(v[k:,:,pp]))),weighted_bound=rec['weighted'][k-5],two_body_rows=k*63,with_one_body=k*63+76))
if __name__=='__main__':
    data=bounds() if sys.argv[1]=='bounds' else json.loads(Path('bounds.json').read_text())['records']
    if sys.argv[1]!='bounds':
        n=int(sys.argv[1])
        for k in (6,5):
            best=min((v for v in data if v['n']==n),key=lambda v:v['weighted'][k-5])
            constrained(best,k)
