# SPDX-License-Identifier: Apache-2.0
"""Apply a delayed two-row polynomial action by cyclic sampling and a
local carry correction. Uses the inverse identity, not a saved old carry."""
from common import *
from strips import apply,det_inverse,lift_rows,lower_rows,test
from functools import cache
PLAN=(22,26,29,32,35)
@cache
def twiddles(k,inv=False):
    assert 4095%k==0 and k%2
    i=np.arange(k,dtype=np.int32)
    return p.E[((-1 if inv else 1)*(4095//k)*np.outer(i,i))%4095]
def transform(x,k,inv=False):
    fs=twiddles(k,inv)
    assert len(x)<=k
    # k is odd, so normalization by k in F_4096 is the identity.
    out=blank(k,x.shape[1])
    for i,xi in enumerate(x):out^=mul(fs[:,i,None],xi)
    return out
def shear(X,Y,W,k,back=False):
    t=len(W[0])-1
    val=twiddles(k,True)[:,t,None]
    a,b,c,d=[mul(transform(w,k),val) for w in W]
    assert np.all((mul(a,d)^mul(b,c))==1)
    # Normalize each 2x2 determinant to 1. When c=0, (a,b) is a valid
    # auxiliary row to add to (c,d). The extra shear is exactly involutive.
    mark=c==0
    z=np.where(mark,a,c)
    assert z.all()
    l=mul(a^1,I[z]);r=mul(d^np.where(mark,b,0)^1,I[z])
    x=transform(X,k);y=transform(Y,k)
    if back:y^=np.where(mark,x,0)
    x^=mul(r if not back else l,y)
    y^=mul(z,x)
    x^=mul(l if not back else r,y)
    if not back:y^=np.where(mark,x,0)
    return transform(x,k,True),transform(y,k,True),mark
def wrap(W,H,G):
    # With det W=z^(2t), and W X=L+z^t H, adj(W)L is a multiple of z^t
    # and has degree <2t. Hence R=adj(W)H (mod z^t) and W R=z^t L.
    t=len(W[0])-1
    r,s=apply(det_inverse(W),H[:t],G[:t])
    x,y=apply(W,r[:t],s[:t])
    assert not x[:t].any() and not y[:t].any()
    return x[t:],y[t:]
class Cyclic:
    def __init__(self):self.stats=collections.Counter();self.by_size=collections.Counter()
    def skip(self,m,t):
        return max([0]+[k for k in range(2*t,m-2*t+2) if 4095%k==0])
    def action(self,D,Q,k,W,back):
        t=len(W[0])-1;d=len(Q)-k-t
        assert k>=2*t and d>=2*t-1
        # The following reference uses the word arrays solely for checking.
        ans=(lower_rows if back else lift_rows)(D.copy(),Q.copy(),k,W)
        X=D[-k:];Y=Q[-k:]
        def correct():
            left,right=wrap(W,X,Y)
            D[d+1:d+t+1]^=left;Q[d:d+t]^=right
            X[k-t:]^=left;Y[k-t:]^=right
        if back:correct()
        x,y,c=shear(X,Y,W,k,back)
        if not back:
            self.stats['point_actions']+=c.size
            self.stats['zero_pivots']+=pop(c)
            self.stats['blocks_with_zero']+=pop(c.any(axis=0))
            self.by_size[str((k,t))]+=X.shape[1]
        X[:]=x;Y[:]=y
        if not back:correct()
        eq(D,ans[0]);eq(Q,ans[1])
        return D,Q
def cohort(src):
    operator=Cyclic()
    a=test(src,PLAN,operator)
    assert sum(operator.by_size.values())==a['stats']['deferred_blocks']
    a['evaluation']=dict(operator.stats)
    a['blocks_by_width_and_order']=dict(operator.by_size)
    print('VERIFIED cyclic',len(src),dict(operator.stats),flush=True)
    return a
def main():
    src=source()
    x=cohort(extras());y=cohort(small(src))
    if '--fast' in sys.argv:return
    g=receipt('sweep')['VERIFIED']
    for key,a in [('local',y),('designed',x)]:
        for i in ('rows','frame_sha','final_DQ_sha'):assert a[i]==g[key][i]
    done3('cyclic',dict(scope='Both senses, including corrections for aliased coefficients and zero pivots. Matrices and shear factors computed in classical storage.',
        plan=PLAN,weighted=102400,historical=14,source_hash=sha(src),local=y,designed=x),
        dict(peak_Q=None,charged_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
