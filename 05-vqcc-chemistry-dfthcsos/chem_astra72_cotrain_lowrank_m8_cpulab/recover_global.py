# SPDX-License-Identifier: Apache-2.0
"""Refresh the angle eigenvectors on the assigned global binary subspace."""
from global_fit import *
def syndromes(q,H,base):
    z=bits(q)
    m=np.column_stack((z,np.ones(len(q),'u1'),np.arange(base,base+len(q))[:,None]>>np.arange(11)&1)).astype('u1')
    return m@H.T&1
def align(one,t,A,meta):
    H=np.asarray(meta['global_H'],'u1');local=check_columns(meta['plans']);d=len(H)
    g,h=prices1(one,A,t)
    p=bits(one).reshape(len(one),75,6)
    jump=(1.-2.*p)*np.array([1.,2.,4.,8.,16.,-32.])
    base=h[:,:,None]*jump*jump
    price=np.maximum(.07*base,base+g[:,:,None]*jump).reshape(len(one),450)
    order=np.argsort(price,axis=1,kind='stable')
    data=vectors(H[:,:450]);rhs=vectors(syndromes(one,H,0).T)
    z=bits(one);rng=np.random.default_rng(433)
    for i,arr in enumerate(order):
        if not rhs[i]:continue
        best=float('inf')
        for it in range(10):
            if it:arr=np.argsort(price[i]*np.exp(rng.normal(0,.6,450)))
            ld={};s={};cod=[];cycles=[]
            for j in arr:
                m=add(ld,local[j],1<<int(j))
                if m is None:continue
                u=0;p=0.
                for k in move_idx(m):u^=data[k];p+=price[i,k]
                cod.append((p,u,m))
                if len(cod)>=d+45:break
            for p,u,m in sorted(cod):
                cy=add(s,u,m)
                if cy is not None:cycles.append(cy)
            if len(s)<d:continue
            rem=rhs[i];edit=0
            while rem:
                u,m=s[rem.bit_length()-1];rem^=u;edit^=m
            for _ in range(2):
                for cy in cycles:
                    if sum(price[i,k]*(1-2*((edit>>k)&1)) for k in move_idx(cy))<0:edit^=cy
            bill=sum(price[i,k] for k in move_idx(edit))
            if bill<best:best=bill;keep=edit
        assert np.isfinite(best)
        for k in move_idx(keep):z[i,k]^=1
    out=(z.reshape(len(one),75,6)@(1<<np.arange(6))).astype('u1')
    out|=(out>>5)<<6
    check(out,meta['plans'],0)
    assert not syndromes(out,H,0).any()
    return out
def rerun(tag,ks):
    z,w,o,t,old,meta=from_screen(tag)
    u=decode(z,t)
    for kappa in ks:
        wf,of,one,ot,s=recover(z,w,o,t,meta['plans'],kappa)
        y=y_of(u,wf);A=raw.base-unpack(of.ravel()@y)
        one=align(one,t,A,meta)
        assert not syndromes(np.vstack((one,z)),np.asarray(meta['global_H'],'u1'),0).any()
        oh=absorb_one(raw,y,wf,of,decode(one,t),cut=.01945)
        oh=active_offsets(raw,y,wf,oh,decode(one,t),cut=.01953)
        ww,oo=gap_retract(raw,y,wf,oh)
        ww,oo=rotate(ww,oo,iters=100)
        s=energy(u,ww,oo,one,t)
        meta.update(order1=ot,final=s)
        print(tag,kappa,s,flush=True)
        store_screen(tag+'h'+str(round(kappa*1000)),z,ww,oo,t,one,meta)
        if s['e1_mHa']<19.94 and s['lambda_eff']<46.935:break
if __name__=="__main__":
    for tag in sys.argv[1:]:rerun(tag,[.093,.111])