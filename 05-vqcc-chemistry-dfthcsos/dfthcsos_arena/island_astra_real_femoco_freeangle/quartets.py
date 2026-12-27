# SPDX-License-Identifier: Apache-2.0
"""Four-face Gray-code tables with signed, modular Givens elimination."""
from search import *
from scipy.optimize import linear_sum_assignment

def indices():
    x=np.arange(1024)
    # Reverse the lower bits on the last cube face so that missing data
    # falls opposite the high-weight one-body rows.
    return np.stack((x,1024+x,2048+x,3072+(x^1023)),axis=1)

def signed(u,e,bits,mod=1,anchor=None):
    """Integer representatives modulo a half turn. Track the signs upward."""
    v=u.copy().reshape(-1,76)
    z=np.empty((len(v),75),dtype=np.int32)
    full=1<<bits
    half=full//2
    for t in range(74,-1,-1):
        p,c=e[t]
        theta=np.arctan2(v[:,c],v[:,p])*(full/(2*np.pi))
        r=0 if anchor is None else anchor[:,t]%mod
        code=np.rint((theta-r)/mod).astype(int)*mod+r
        z[:,t]=code%half
        v[:,p]=np.hypot(v[:,p],v[:,c])*np.where((code&half)==0,1,-1)
    return z

def initial(u,w,e,q=(0,1,3,4),bits=12,style=0):
    _,cp=leverages(u,w)
    amp=np.linalg.norm(cp,axis=1)
    order=np.argsort(-amp)
    # Split by leverage into four consecutive ranges and balance neighbours
    # across paired faces. Rigid 60-row group boundaries are preserved.
    if style&1:
        order[16:33]=order[16:33][::-1]
    if style&2:
        order[33:50]=order[33:50][::-1]
    if style&4:
        order[50:]=order[50:][::-1]
    groups=order
    rows=np.argsort(-cp[groups],axis=1)
    z=signed(u,e,bits).reshape(65,60,75)[groups]
    cp=cp[groups]
    codes=np.zeros((4096,75),int)
    weights=np.zeros(4096)
    codes[76:3976]=z[np.arange(65)[:,None],rows].reshape(-1,75)
    weights[76:3976]=cp[np.arange(65)[:,None],rows].ravel()
    lut=indices()
    reverse=np.zeros_like(lut.T.ravel())
    reverse[lut.T.ravel()]=np.tile(np.arange(1024),4)
    for face in (1,2,3):
        mod=1<<q[face]
        for g in range(65):
            addr=76+60*g
            i=np.arange(60)
            i=i[(addr+i)//1024==face]
            if len(i)<2:continue
            base=reverse[addr+i]
            # Keep one-body anchor rows relatively cheap by cost.
            wa=np.where(base<76,.07,weights[base])
            high=rows[g,i]
            wb=cp[g,high]
            diff=(codes[base,None]-z[g,high][None])&(mod-1)
            dist=(np.minimum(diff,mod-diff)**2).sum(2)
            wt=1./(1./wa[:,None]**2+1./wb[None]**2)
            loss=(dist+1)*wt
            _,perm=linear_sum_assignment(loss)
            rows[g,i]=high[perm]
    return groups,rows

def quantize(u,cp,e,bits,q,one=None):
    lut=indices()
    v=np.zeros((4096,76))
    v[76:3976]=u.reshape(-1,76)
    wt=np.zeros(4096)
    wt[76:3976]=cp.reshape(-1)**2
    if one is not None:
        v[:76]=one
        wt[:76]=.05**2
    v=v[lut]
    wt=wt[lut]
    full=1<<bits
    half=full//2
    mod=(1<<np.array((max(q),*q[1:]),int))[None,:,None]
    r=np.arange(1<<max(q))[None,None]
    z=np.zeros((4096,75),dtype=np.int32)
    for t in range(74,-1,-1):
        p,c=e[t]
        theta=np.arctan2(v[:,:,c],v[:,:,p])*(full/(2*np.pi))
        amp=v[:,:,c]**2+v[:,:,p]**2
        codes=np.rint((theta[:,:,None]-r)/mod)*mod+r
        loss=(codes-theta[:,:,None])**2*(wt*amp)[:,:,None]
        j=loss.sum(1).argmin(1)
        final=codes[np.arange(1024),:,j].astype(np.int32)
        z[lut,t]=final%half
        v[:,:,p]=np.sqrt(amp)*np.where((final&half)==0,1,-1)
    return z[:3976].copy()

def survey():
    data=get_data()
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    for b,q,style in [(12,(0,1,3,4),1),(12,(0,2,2,4),1),(12,(0,1,3,4),6),
                      (12,(0,1,2,4),1),(12,(0,1,2,3),1),(12,(0,1,3,5),1)]:
        g,r=initial(u,w,e,q,b,style)
        uq,wq=apply_plan(u,g,r),apply_plan(w,g,r)
        _,cp=leverages(uq,wq)
        z=quantize(uq,cp,e,b,q)
        allu=unit(decode(z[76:],e,b)).reshape(uq.shape)
        x=factors(allu,wq)
        err=float(np.linalg.norm(residual(data,x)))
        h,ev,vec=one(data,x,o[g])
        m=1<<q[2]
        anch=z[2048:2048+76]
        table=signed(np.repeat(vec,76,axis=0),e,b,m,np.tile(anch,(76,1))).reshape(76,76,75)
        dec=decode(table.reshape(-1,75),e,b).reshape(76,76,76)
        cost=(1-np.einsum("ijk,ik->ij",dec,vec)**2)*ev[:,None]**2
        i,j=linear_sum_assignment(cost)
        z[j]=table[i,j]
        er1=error1(z[:76],e,b,h,ev,vec)
        lens=indices()
        for j in range(1,len(q)):
            ids=lens[:,j]<len(z)
            assert not np.any((z[lens[ids,0]]^z[lens[ids,j]])&((1<<q[j])-1))
        print("quartet",b,q,style,err,er1,flush=True)
if __name__=="__main__":
    survey()
