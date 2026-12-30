# SPDX-License-Identifier: Apache-2.0
from campaign84 import *
def decompose_u(x,y,u):
    val=(np.bitwise_count((payload(x)^payload(y))&u)&1).astype('u1')
    B={}
    for m in range(16):lead._add(B,tt(m),1<<m)
    lo=lead._solve(B,pack(val[:16]));hi=pack(val[::16]^val[0])
    assert np.array_equal(val,val[::16][np.arange(len(x))//16]^val[np.arange(len(x))%16]^val[0])
    return val,lo,hi
def masked(case,k):
    if case=='toyL':
        x,y,c=planted(24,'mixed')
        u=c[0][1];y[:,4]^=(np.arange(1473)%2).astype('u1')
    else:
        x,y=ends(table(case)[0],k)
        s=invariants(x,y)
        for mask in range(1,1<<s['additive_delta']):
            u=xor(s['separable_masks'],mask);_,lo,hi=decompose_u(x,y,u)
            if all(j.bit_count()<=2 for j in bits(lo)):break
        else:raise ValueError(case)
    val,lo,hi=decompose_u(x,y,u)
    _,_,fans=coeffs(x,y)
    target=next(f for f in fans if f&u)
    w=(np.bitwise_count(payload(x)&u)&1).astype('u1')
    t=w&(val^1)
    assert np.array_equal(t,(w^val)&(val^1))
    # Recompile the residual tensor. The selected mask lies in ker(u),
    # and thus does not change the stored value of the syndrome.
    mod=words(payload(y)^(t.astype('u8')*target),gd(y))
    assert np.array_equal(payload(mod)^payload(y),t.astype('u8')*target)
    p=search(x,mod,G555,seed=84,bw=16,tries=3)
    tag=f'mask_{case}_{k}'
    save('runs/'+tag+'_planes.json',p)
    assert all(not ((z[0]&u).bit_count()%2) for g in p for z in g['pairs'])
    raw,st=assemble(x,mod,p,k,84,case in ('77','toyL'),label='masked_'+case,special=(u,target,lo,hi))
    record(tag,raw,st,x,y,dict(u=u,output=target,low_anf=lo,high_truth=hi,changed_addresses=int(val.sum()),mask_ones=int(t.sum()),ungated_disagreement=int(val.sum())))
def direct(case,k):
    x,y=ends(table(case)[0],k)
    _,_,fan=coeffs(x,y);s=fan[0]
    w=gd(x[:,0])
    assert np.array_equal(w,gd(y[:,0])) and mixes(w,16).any()
    mod=words(payload(y)^(w.astype('u8')*s),gd(y))
    p=search(x,mod,G555,seed=84,bw=16,tries=3)
    raw,st=assemble(x,mod,p,k,84,False,label='mixed_gauge_cx')
    nq,nb,ops=km.decode_kmb(raw);ops[-5:-5]=[('CX',17,wire(i)) for i in bits(s)]
    tag=f'cx_{case}_{k}';save('runs/'+tag+'_planes.json',p)
    record(tag,km.encode_kmb(ops),st,x,y,dict(gauge_linear_write=s,mask_ones=int(w.sum())))
if __name__=='__main__':
    for c,k in [('77',14),('77',12),('f10',14),('f12',14),('toyL',1)]:
        if not Path(f'runs/mask_{c}_{k}.json').exists():masked(c,k)
    for c in ('f10','f12'):
        if not Path(f'runs/cx_{c}_14.json').exists():direct(c,14)
    print(rss())

