# SPDX-License-Identifier: Apache-2.0
"""Conditional domains under online affine constraints with partial bank exceptions."""
import numpy as np
from locks94 import Lock,STEP
from lookahead94 import choose,affine,basis_image
from codes95 import chosen
LEGAL=np.asarray([[sum(1<<j for j in range(8) if ((j&v).bit_count()&1)==b) for b in (0,1)] for v in range(8)]).tolist()
def domain(T,forms):
    piv=[];legal=255
    for j,z in enumerate(forms):
        t=1<<j
        while z>1:
            b=z.bit_length()
            if b in T:z^=T[b];continue
            for h,v,m in piv:
                if b==h:z^=v;t^=m;break
            else:
                piv.append((b,z,t));break
        if z<=1:legal&=LEGAL[t][z]
    return legal
def envelope(lock,th,mask,h,threshold):
    # Recompute after each batch, conditioning only on exact decisions.
    # Limit work to the active stiffness band plus the soft tail from wave 300.
    rank=np.full(mask.shape,3,dtype='i1'); center=th/STEP
    ij=np.argwhere((~mask)&(h>.04*threshold))
    if not len(ij):return center,rank
    i,j=ij.T
    aa=(i+76).tolist()
    d=np.fromiter((domain(lock.bank[a>>4],lock.forms[a&15][k]) for a,k in zip(aa,j.tolist())),dtype='u1',count=len(i))
    assert d.all()
    m=d!=255;i,j,d=i[m],j[m],d[m]
    x=center[i,j]-lock.g[76+i,j]
    turns=np.arange(8)
    q=turns+8*np.rint((x[:,None]-turns)/8).clip(-4,3)
    diff=np.where((d[:,None]>>turns)&1,abs(q-x[:,None]),np.inf)
    hit=diff.argmin(1)
    center[i,j]=q[np.arange(len(i)),hit]+lock.g[76+i,j]
    rank[i,j]=np.log2(np.bitwise_count(d)).astype('i1')
    return center,rank
class Flexible:
    """Bank-local relaxations. A free edge splits each affected affine chain."""
    def __init__(self,widths,plant,checks,patch):
        self.widths=widths;self.plant=plant;self.checks=checks
        self.patch=set(patch)
        self.normal=Lock(widths,plant,2041,checks)
        short=[0 if k in self.patch else r for k,r in enumerate(widths)]
        self.relaxed=Lock(short,plant,2041,checks)
        self.g=self.normal.g
    def at(self,i):return self.relaxed if i<32 else self.normal
    def add(self,i,k,x,exact=False):return self.at(i).add(i,k,x,exact)
    def check(self,q):
        self.relaxed.check(q[:32],0)
        self.normal.check(q[32:],32)
    def prime(self,q2):self.normal.fill(q2[:4],76)
def baseline_test():
    from physics import angles,splitmass,dm,words
    from layout95 import SPECS,SOURCE,states,HERE,PIN,json
    from locks94 import chart
    from time import perf_counter
    assert states.digest(SOURCE/'state.json')==PIN
    z=states.read(SOURCE);u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    for tag in list(SPECS)[:4]:
        t0=perf_counter()
        cfg=json.loads((HERE/'layouts95.json').read_text())[tag]
        widths=cfg['widths'];p=cfg['plant'];C=chosen(max(widths))
        perm=cfg['perm'];et=e[perm]
        assert np.array_equal(splitmass(e)[perm],splitmass(et))
        th,s=chart(angles(u,et),et,76)
        assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,et)-(1-2*s[:,None])*u))<1e-12
        h=(u*u@splitmass(et).T)
        lock=Lock(widths,p,2041,C)
        mask=np.zeros_like(th,dtype=bool)
        for jj,ii in enumerate(np.argsort(-h.ravel())):
            i,k=divmod(int(ii),75)
            if jj%119==0:
                off,basis=affine(lock,76+i,k//5)
                legal=set((basis_image(basis)[:,k%5]^(off>>(3*(k%5))&7)).tolist())
                assert sum(1<<x for x in legal)==domain(lock.bank[(i+76)>>4],lock.forms[(76+i)&15][k])
            th[i,k]=choose(lock,76+i,k,th[i],h[i])*STEP
            mask[i,k]=True
            if jj==50000:envelope(lock,th,mask,h,0.)
        lock.check(words(th),76)
        print(tag,lock.hist,lock.nonnearest,lock.clips,round(perf_counter()-t0,2),flush=True)
if __name__=='__main__':baseline_test()
