# SPDX-License-Identifier: Apache-2.0
"""Materialize projected shape witnesses and verify the actual vectors
after additional conditional PSD block solves."""
from shapeplus88 import anchor
from two88 import *
def material(tag,c,frozen,ref):
    if frozen:
        tree,q,w,o=from_archive(base(37));u=decode(q[N:],tree)
    else:
        u,w=anchor(tag)
        o=np.load(SRC/'runs'/tag/'continuous/gap_corrected/o.npy')
    r,b,_=w.shape
    y=tensor(u,w).reshape(r,w.shape[-1],D)
    K=y@y.transpose(0,2,1)
    d,V=np.linalg.eigh(K)
    select=V[:,:,::-1][:,:,:c]
    v=w@select;off=(o[:,None]@select)[:,0]
    key=f'{r}_{b}_{c}'+('_frozen' if frozen else '')
    initial=error(u,v)
    if not frozen:
        bound=float(np.load('capacity_'+tag+'.npy')[b,r,c])
        assert abs(bound-initial)<1.e-6
    v,tr=refit(u,v,12)
    assert tr[-1][1]<=initial+.0001
    off,stat=newoffsets(u,v,off)
    h=hprime(u,v,off)
    name='probe_'+key+'.npz'
    if not frozen:
        allrows=np.vstack([np.linalg.eigh(h)[1].T,u])
        np.savez(name,U=u.reshape(r,b,N),W=v,H2_I=off+v.sum(1),**fixed)
        z=rr.load_factorization(name)
        met=dm.evaluate_dfthc_vectors(allrows,z['W'],z['H2_I']-z['W'].sum(1),S,beta,ref,energy_upper=rr.UPPER_ENERGY)
    else:
        one=One(h,tree,7);qx,_=one.shl(23,18,.24)
        q[:N],_=one.polish(qx,12)
        np.savez(name,angle_words=q,tree_edges=tree,U=u.reshape(r,b,N),W=v,H2_I=off+v.sum(1),**fixed)
        met=metric(*from_archive(name),7,ref)
    assert abs(met['error_2']*1000-tr[-1][1])<1e-6
    print(key,initial,tr[-1],met,flush=True)
    return dict(shape=[r,b,c],frozen=frozen,source=tag,SVD=initial,refit=tr,offset=stat,metrics=met,archive=name,sha=sha(name))
if __name__=='__main__':
    data=[];ref=reference()
    for tag,c,frozen in [('B',43,False),('D',35,False),('C',48,False),('C',45,False),('D',36,False),('D',36,True),('D',35,True)]:
        data.append(material(tag,c,frozen,ref));dump('probes88.json',data)
