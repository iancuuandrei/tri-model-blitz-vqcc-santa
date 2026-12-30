# SPDX-License-Identifier: Apache-2.0
"""A local quadratic diagnostic on the current V6 continuous trajectory, never training input."""
import numpy as np
from physics import HERE,words,angles,gauge,STEP,savejson,decode
from geometry import skew_tree,row_mass,splitmass
from topology import order_tree
from endgame import LogCPU
import chain,states,sys

def evaluate(name,phase,specs):
    log=LogCPU(HERE/'tests'/('proxy'+name+phase))
    z=states.read(HERE/'runs'/name/'continuous'/('phase'+phase))
    u,w,tree=z['u'],z['w'],z['edges']
    # The current continuous tree is a proxy. No e2 prediction is a readback.
    q=gauge(words(angles(u,tree)),tree)[0]
    h=row_mass(u,w)[:,None]*(decode(q,tree)**2@splitmass(tree).T)
    q=np.vstack((np.zeros((76,75),'u1'),q))
    h=np.vstack((np.zeros((76,75),'f8'),h))
    for arg in specs:
        f,seed,style=map(int,arg.split('/'))
        ch=chain.make_book(f,seed,style=style)
        order,stats=order_tree(u,w,tree,ch,seed)
        x,ww,meta=chain.design(q[:,order],np.zeros_like(h),h[:,order],tree[order],w,ch,seed,rounds=5,tries=1)
        cost=meta['trace'][-1]*4.e6*STEP**2
        log('proxy',followers=f,style=style,seed=seed,ordering=stats,trace=meta['trace'],bill_mHa_squared=cost,
            headroom_required_at_20=20-np.sqrt(max(0,400-cost)))
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2],sys.argv[3:])
