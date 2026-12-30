# SPDX-License-Identifier: Apache-2.0
# Derived from #158 strike.py
from snap import *
from chem150 import shape
from grid156 import STEP156
class BlockTarget:
    """Subtract the packed 68MB target in-place, without mapping a second large working set."""
    __array_priority__=1001
    def __init__(self):
        a=np.load(F/'M.npy',mmap_mode='r')
        assert a.flags.c_contiguous and a.dtype==np.float64 and a.shape==(2926,2926)
        self.offset=a.offset
    def __rsub__(self,src):
        with open(F/'M.npy','rb') as fp:
            fp.seek(self.offset)
            for i in range(0,len(src),64):
                part=src[i:i+64]
                part-=np.fromfile(fp,dtype=np.float64,count=part.size).reshape(part.shape)
        return src
def pm(q):return (((q>>5)^(q>>6))&1)

def repair(q,W,rm,p,budget=50):
    # Rank-two move on H2: E' = E + b d' + d b' + (c'c) d d',
    # where b=Y'c, c the row of W embedded in copy space, d=P(new)-P(old).
    rows=decode156(q[76:],rm.e)
    Y=co.tensor(rows,W);E=Y.T@Y-rm.M
    before=np.linalg.norm(E)
    G=4*(Y@E);support=co.splitmass(rm.e)
    unlocked=np.flatnonzero(p==0)
    # Exact gradient and tangent mass prefilter, then exact rank-two tests against current residual.
    candidates=[];ng,nb,nc=W.shape
    for i,wi in enumerate(W):
        sl=slice(i*nb,(i+1)*nb)
        M=mat(wi@G[i*nc:(i+1)*nc])
        a=rows[sl];b=wi@Y[i*nc:(i+1)*nc];mass=(b*b).sum(1)
        z=q[76+i*nb:76+(i+1)*nb]
        V=np.zeros_like(a);V[:,0]=1;J=np.zeros((len(a),75,76))
        for k,(u,v) in enumerate(rm.e):
            sn=np.sin(z[:,k]*STEP156);cs=np.cos(z[:,k]*STEP156)
            V[:,v]=V[:,u]*sn;V[:,u]*=cs
            J[:,:k,v]=J[:,:k,u]*sn[:,None];J[:,:k,u]*=cs[:,None]
            J[:,k,u]=-V[:,v];J[:,k,v]=V[:,u]
        grad=2*(J@(M@a[:,:,None]))[:,:,0]
        d=4*mass[:,None]*(a*a@support.T)*STEP156**2-abs(grad)*STEP156
        d[:,p>0]=np.inf
        take=np.argpartition(d.ravel(),budget)[:budget]
        for j,k in zip(*np.unravel_index(take,d.shape)):
            turn=-int(np.sign(grad[j,k]));trial=(int(z[j,k])+turn)%128
            if turn and pm(trial)==pm(int(z[j,k])):candidates.append((float(d[j,k]),i*nb+j,k,trial))
    del G,J
    chosen=[];seen=set()
    for val,i,k,t in sorted(candidates):
        if i in seen:continue
        chosen.append((i,k,t));seen.add(i)
        if len(chosen)==budget:break
    if not chosen:return dict(before=1000*before,accepted=0)
    ii,kk,tt=np.array(chosen).T
    trial=q[ii+76].copy();trial[np.arange(len(ii)),kk]=tt
    D=shape(decode156(trial,rm.e))-shape(rows[ii])
    # Compute D E in a single BLAS call, then update all remaining products cheaply.
    DE=D@E
    B=np.stack([W[i//nb,i%nb]@Y[(i//nb)*nc:(1+i//nb)*nc] for i in ii])
    del E
    score=before**2;accepted=[]
    for j,(i,k,t) in enumerate(chosen):
        gi=i//nb;c=W[gi,i%nb];b=B[j];d=D[j];sq=c@c;z=b@d;dn=d@d
        change=4*DE[j]@b+2*sq*(DE[j]@d)+2*(b@b)*dn+2*z*z+4*sq*z*dn+sq*sq*dn*dn
        if change>=-1e-14:continue
        q[i+76,k]=t;accepted.append([int(i+76),int(k),int(t),float(change)])
        score+=change
        DE+=np.outer(D@d,b)+np.outer(D@b+sq*(D@d),d)
        same=ii//nb==gi
        B[same]+=np.outer(W[gi,ii[same]%nb]@c,d)
    del DE,B
    Y=co.tensor(decode156(q[76:],rm.e),W)
    after=np.linalg.norm(Y.T@Y-rm.M)
    assert abs(after**2-score)<1e-10
    return dict(before=1000*before,after=1000*after,accepted=len(accepted),prefix=sum(k<20 for _,k,_,_ in accepted),moves=accepted)

