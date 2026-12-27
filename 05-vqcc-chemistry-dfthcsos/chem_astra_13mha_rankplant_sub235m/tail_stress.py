# SPDX-License-Identifier: Apache-2.0
"""Extra rank points at fixed first two blocks. They must pass chemistry independently."""
from joint import *
def stress():
    t.backends.cuda.matmul.allow_tf32=False
    v,a,g0=load()
    base=np.load('boost_127_48_uncoded/submission.npz')
    other=np.load('boost_127_48_p2/submission.npz')
    w,o=base['W'],base['H2_I']-base['W'].sum(1)
    z0=base['angle_words'].copy()
    y=makeY(base['U'],w)
    anchor=o.ravel()@y
    ev,E=np.linalg.eigh(a-unpack(anchor))
    ids,cols0=linear_sum_assignment(-np.abs(from_words(z0[:76],7)@E))
    th=((z0+64)%128-64).astype(float)
    th[:,:10]=(other['angle_words'][:,:10]+64)%128-64
    wt=node_cost(th,stiffness(w,o,base['U'],ev[cols0]))
    wt[:,:10]=1.e8
    counts=[0,0,9,10,10,11,11,12,12,13,13,14,14,15,15]
    z,level=plant(th,wt,counts)
    assert np.array_equal(z[:,:10],other['angle_words'][:,:10])
    rank=mixed_rank(z)
    print('ranks',rank,sum(rank),flush=True)
    wt,ot,met=refit(v,a,g0,z,w,anchor,it=330)
    save_submission('tail_stress',z,7,wt,ot)
    met.update(sum_r=sum(rank),ranks=rank,levels=level.tolist(),pass_numeric=allowed(met['calibrated']))
    print(met['calibrated'],flush=True)
    Path('tail_stress.json').write_text(json.dumps(met,indent=2)+'\n')
if __name__=='__main__':stress()
