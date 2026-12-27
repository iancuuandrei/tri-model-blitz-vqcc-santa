# SPDX-License-Identifier: Apache-2.0
"""Look outside the local CCX support for an extra live control that lowers the rank."""
from quadratic import *
def expand(path):
    ops,hdr,xq=B.parse_kmx(path)
    n=39
    rr=np.unique(np.r_[np.arange(1,513),np.random.default_rng(16).integers(1,B.MAX_X+1,6144)])
    sim=B.BitSim(ops,num_qubits=n,x_qubits=xq,rows=rr)
    hits=[]
    for i,j in [(6814,6826),(6841,6853),(6983,6997),(9350,9352),(9377,9381),(9888,9916),(9989,10001),(13582,13610),(14280,14297)]:
        t,src,count=controls(ops,i,j)
        sim.run(stop=i)
        x=np.unpackbits(sim.q.view(np.uint8),axis=1,bitorder='little')[:,:sim.n]
        sim.run(stop=j)
        y=B.unpack_bits(sim.q[t],sim.n)^x[t]
        active=[k for k in range(n) if k!=t and k not in src and x[k].any()]
        extras=[[k] for k in active]
        if len(src)<=8: extras.extend([list(z) for z in itertools.combinations([p for p in active if p>=14],2)])
        print(i,j,src,len(extras),flush=True)
        for add in extras:
            choice=src+add
            key=np.zeros(sim.n,dtype=np.uint32)
            for v in x[choice]:key=key*2+v
            ks=np.flatnonzero(np.bincount(key*2+y))
            X=np.array([(ks>>(len(choice)-w))&1 for w in range(len(choice))],np.uint8)
            yy=(ks&1).astype(np.uint8)
            res,nullity,r=fit_quad(X,yy,count,max_space=11)
            if res is not None and r is not None and r<count:
                print('possible',i,j,choice,count,res,nullity,r,flush=True)
                hits.append((i,j,choice,count,res))
    (ROOT/'analysis/expanded.json').write_text(json.dumps(hits,indent=2))
if __name__=='__main__':expand(ROOT/'analysis/narrow.kmx')
