# SPDX-License-Identifier: Apache-2.0
from geometry88 import *
def verify_sign(name,c,ref):
    t=np.load('optimal_'+name+'_tree.npy')
    ok,root=check(t);assert ok
    orig,q,w,o=from_archive(base(c))
    z=decode(q,orig)
    Q=chart0(words(z,t),t)
    bins=np.arange(-32,32)[:,None]
    probes=np.vstack([Q,(np.broadcast_to(bins,(64,75))%128).astype('u1'),np.zeros((1,75),'u1')])
    gold=decode(probes,t)
    key='sign_'+name+'_'+str(c)
    np.save(key+'.npy',Q)
    records=[];mx=0
    for m in range(32):
        toggled=probes^((((m>>(np.arange(75)%5))&1)*64).astype('u1'))
        v=decode(toggled,t)
        sign=(-1)**((root&m).bit_count())
        delta=np.max(np.abs(v-sign*gold));mx=max(mx,delta)
        assert delta<=1e-14 and ((toggled^probes)&63).max()==0
        met=metric(t,toggled[:len(Q)],w,o,ref=ref)
        if m==0:g=met
        diffs={k:abs(float(met[k])-float(g[k])) for k in met}
        assert max(diffs.values())<=3e-10
        records.append(dict(mask=m,root_sign=sign,max_vec_err=delta,metrics=met,drift=diffs,sha256=hashlib.sha256(toggled[:len(Q)].tobytes()).hexdigest()))
        dump(key+'.json',dict(name=name,copy_count=c,source=sha(base(c)),tree=sha('optimal_'+name+'_tree.npy'),words=sha(key+'.npy'),signed_rows=len(probes),root_mask=root,max_vec_err=mx,records=records,peak=peak()))
        if m%8==7:print(key,m,mx,peak(),flush=True)
def main():
    ref=reference()
    for name,c in [('stiffness',42),('lowquant',37)]:
        verify_sign(name,c,ref)
if __name__=='__main__':main()
