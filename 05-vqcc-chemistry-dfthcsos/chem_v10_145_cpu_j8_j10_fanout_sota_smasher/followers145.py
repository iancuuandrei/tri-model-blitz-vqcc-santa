# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic follower probes. No asserted connection to chemistry."""
from run145 import *
def fixture(A,J,L):
    m=round(6*J*(20 if L==15 else 16)/30)
    rng=np.random.default_rng(145000+A*1000+100*J+L)
    prev=rng.integers(0,64,(A,J),'u1')
    prev^=((prev&32)<<1)^(make_carJ_rows(A,J)<<6)
    H=(A+15)//16
    anf=np.zeros((H,16,m),'u1')
    labels=[0]+LSET[L]
    anf[:,labels]=rng.integers(0,2,(H,len(labels),m),'u1')
    for bit in (1,2,4,8):
        for i in range(16):
            if bit&i:anf[:,i]^=anf[:,i^bit]
    delta=np.zeros((A,J,7),'u1')
    for i,c in enumerate(anf.reshape(-1,m)[:A].T):delta[:,i%J,5-i//J]=c
    delta[:,:,6]=delta[:,:,5]
    y=prev^pack_bits_35(delta.reshape(A,7*J),J)
    X,fan,hi,lo,active=contract(prev^y,4)
    assert len(fan)==m and active==LSET[L]
    return prev,y
def run(A,J,L):
    folder=W/'followers'/f'A{A}_J{J}_L{L}'
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'angle_k_0.json').exists():return
    x,y=fixture(A,J,L)
    np.savez(folder/'synthetic.npz',prev=x,nxt=y)
    raw,cm=compile145(x,y,4,1450+J*L,slack=5)
    assert cm['carriers']==J
    save(folder,0,x,y,raw,cm)
if __name__=='__main__':
    for j in map(int,sys.argv[1:]):
        for a in (1408,1311,1406,1473):
            for l in (12,15,13):
                try:run(a,j,l)
                except Exception:
                    print('FAIL',a,j,l)
                    traceback.print_exc()

