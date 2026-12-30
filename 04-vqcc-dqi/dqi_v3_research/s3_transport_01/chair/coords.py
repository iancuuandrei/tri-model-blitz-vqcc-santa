# SPDX-License-Identifier: Apache-2.0
"""Rank of the actual four-level interpolation coordinates and their
fixed coordinate deletions. Source labels are never circuit controls."""
from pathlib import Path
import hashlib,sys,json
HOME=Path(__file__).resolve().parents[1]
S33=HOME.parent/'s3_scalar_02'
for fn,sha256 in {
    'response33':'99d715d2e41c58f28887752962743c3f8a4623461aa0e31e4aaE4ac403faedce',
    'transport33':'5abc007e5905162c3e5a0386d2f9de7880ab5a5487f5beb9c3cd5d972734cfc0',
    'echo33':'fa1ab53c2f486515dcbfd4e93b9a8c7557a6508580639c10063dfb9ce9a1784c'}.items():
    assert hashlib.sha256((S33/'chair'/(fn+'.py')).read_bytes()).hexdigest()==sha256.lower(),fn
sys.path.insert(0,str(S33/'chair'))
from response33 import *
def result(name,data,proj=None):
    if '--fast' in sys.argv:return
    q=HOME/'receipts'/(name+'.json')
    doc=dict(VERIFIED=data,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**(proj or {})))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(q)==json.loads(b)
    else:q.write_text(b+'\n',encoding='utf-8')
    print('VERIFIED',name,digest(q),flush=True)
def row_kernel(M):
    # Echelonize the eleven observations retaining their expressions.
    # For rank ten, the last row of the transform is the unique relation.
    nr,nc,b=M.shape
    assert (nr,nc)==(11,10)
    ident=np.broadcast_to(np.eye(nr,dtype=F.Z)[:,:,None],(nr,nr,b))
    a=np.concatenate((M,ident),axis=1).transpose(2,0,1).copy()
    ids=np.arange(b)
    for i in range(10):
        w=a[:,i:,i]!=0
        assert w.any(axis=1).all()
        piv=np.argmax(w,axis=1)+i
        a[ids,piv],a[:,i]=a[:,i],a[ids,piv]
        m=mul(a[:,i],iv[a[:,i,i]][:,None])
        v=a[:,:,i].copy();v[:,i]=0
        a[:,i]=m
        a^=mul(v[:,:,None],m[:,None,:])
    assert not a[:,10,:10].any()
    L=a[:,10,10:].T
    assert L.any(axis=0).all()
    assert not np.bitwise_xor.reduce(mul(L[:,None,:],M),axis=0).any()
    return L
def cost_table(fast):
    info={}
    for name,i,x in chunks(fast):
        q=info.setdefault(name,dict(loaded=0,passed=0,drop_fails=[0]*11,vanishing=Counter(),
                first=[None]*11))
        reason,d,n,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[j for j,z in enumerate(reason) if not z]
        q['loaded']+=len(x)
        if not ok:continue
        good,_,_,_,a,b,*_=Z.split_source(d[:,ok],n[:,ok],Counter())
        assert len(good)==len(ok)
        q['passed']+=len(ok)
        M=projection(a,b)
        L=row_kernel(M)
        q['vanishing'].update(map(int,np.count_nonzero(L==0,axis=0)))
        for j in range(11):
            ids=np.flatnonzero(L[j]==0)
            q['drop_fails'][j]+=len(ids)
            if len(ids) and q['first'][j] is None:
                k=int(ids[0]);q['first'][j]=int(i+ok[k])
                assert Z.rank(np.delete(M[:,:,k],j,axis=0))==9
            k=int(np.flatnonzero(L[j]!=0)[0])
            assert Z.rank(np.delete(M[:,:,k],j,axis=0))==10
        if not i%20480:print('VERIFIED',name,i,q['drop_fails'],flush=True)
    return info
if __name__=='__main__':
    data=cost_table('--fast' in sys.argv)
    print('VERIFIED projection census',data)
    result('coordinates',dict(groups=data,order=['X0.lo','X0.hi','X1.lo','X1.hi','X2.lo','X2.hi','Y0.lo','Y0.hi','Y1.lo','Y1.hi','sigma']),
       dict(scope='Deletion of one fixed coordinate. Singular square matrices in this chart do not diagnose failures of #76.'))
