# SPDX-License-Identifier: Apache-2.0
"""Spend extra basis directions on the most sensitive rows before rounding."""
from quantize import *
from gate import make
def split(src,B):
    M=np.load('reference.npz')['v']
    u,w=loadvw(src)
    R,B0,C=w.shape
    delta=B-B0
    assert 0<delta<B0
    y=makeY(u,w).reshape(R,C,-1)
    # First-order error of a row scales with its contracted Gram vector.
    energy=(w@(y@y.transpose(0,2,1))*w).sum(-1)
    top=np.argsort(-energy,axis=1)[:,:delta]
    groups=np.arange(R)[:,None]
    ori=u[groups,top]
    old=w[groups,top]
    rng=np.random.default_rng(4137)
    a=rng.uniform(.36,.64,size=(R,delta,1))
    v=rng.normal(size=ori.shape)*.00065
    v-=ori*(ori*v).sum(-1,keepdims=True)
    u[groups,top]=ori+(1-a)*v
    w[groups,top]=a*old
    u=np.concatenate([u,ori-a*v],axis=1)
    w=np.concatenate([w,(1-a)*old],axis=1)
    return savevw('twinned'+str(B),u,w,M)
def run_split(B):
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    u,w=split('polished2',B)
    M=np.load('reference.npz')['v']
    from fresh import cone_step
    tag='split'+str(B)
    cone_step(M,u,w,4000,tag)
    run(tag,8,tag+'q','std')
    make(tag+'q',tag+'file')
if __name__=='__main__':run_split(int(sys.argv[1]))
