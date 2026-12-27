"""M7. Six extra products correct the four small-input recodings.
Saturated exponent controls, plus two unchanged bits of d. Exact XOR target."""
from inverse import *
def patch_graph():
    # Place the extra three input wires after all nonlinear nodes of the
    # already compiled graph by relabeling parity masks; avoids recompilation.
    g,out=graph(3,[26,19,12])
    b=(1<<35)-1
    def move(z):return (z&b)|((z&~b)<<3)
    g.gates=[(move(l),move(r)) for l,r in g.gates]
    g.ins.extend([1<<j for j in (35,36,37)])
    g.memo.clear()
    out=[move(t) for t in out]
    a,h=g.ins[2],g.ins[5] # d[3], d[6]
    k0,k1,k2=g.ins[-3:]
    e=g.prod(g.prod(k0,k1),g.prod(k2,out[0]^out[9]))
    ea=g.prod(e,a);eh=g.prod(e,h);eah=g.prod(ea,h)
    logical=[eah,e^ea^eh^eah,ea^eah,eh^eah]
    for j,(z,t) in enumerate(zip([4194302,1527887,1600561,1864135],[1<<20,2<<20,3<<20,1<<20])):
        for i in range(22):
            if (z^t)>>i&1:out[i]^=logical[j]
    return g,out
def main():
    g,out=patch_graph()
    stats=g.budget(out,22)
    print(stats,flush=True)
    sm={}
    for xs in chunks():
        n,k=norm(xs)
        kr,d,P,D,u,y,v=cr(xs)
        sat=np.minimum(7,kr)
        z=poly(d,y,3,[26,19,12])
        flag=(sat==7)&(((z^(z>>9))&1)!=0)
        assert np.all(flag==(xs<=4))
        for j,t in enumerate([3,0,1,2],1):
            assert np.all((flag&((((d>>3)&1)|((d>>5)&2))==t))==(xs==j))
        if xs[0]==1:
            for t in range(255):
                sm.setdefault((int(d[t]),int(y[t])),[]).append(t+1)
        # Re-evaluate the six new gates on the measured base word.
        flags=np.where(flag,np.array([1527887^(2<<20),1600561^(3<<20),1864135^(1<<20),4194302^(1<<20)])[((d>>3)&1)|((d>>5)&2)],0)
        assert np.array_equal(n,z^flags)
    stats.update(extra_CCX=stats['CCX']-load(HERE/'inverse.json')['gate_model']['[26, 19, 12]']['CCX'],count=N,
        mismatch=0,ambiguous_small_keys=[v for v in sm.values() if len(v)>1],special=['x1','x2','x3','x4'])
    print(stats)
    dump('special',stats,[HERE/'inverse.py',HERE/'inverse.json',HERE/'xag.py'])
if __name__=='__main__':main()
