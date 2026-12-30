# SPDX-License-Identifier: Apache-2.0
from search import *
from audit111 import proof
def test():
    q,e,w,o=read()
    rng=np.random.default_rng(42)
    q=q[:48]
    h=np.exp(rng.normal(size=q.shape))
    g=rng.normal(size=q.shape)*h*.2
    for m in [16,20,22,24,26]:
        Z=cost(q,g,h)
        c=Part(1,3,m,234,Z,False)
        take=rngs(len(q))
        c.seed(q,take,rng)
        c.retag(take,rng)
        d,v=c.trace(take)
        P=np.tile(c.P,(2,1));sl=c.sl
        codes0,z=codes.solve(q[:,sl],g[:,sl],h[:,sl],P,c.k,cpu(c.T[0]),radius=63,floor=.08)
        assert np.allclose(v,z,atol=1.e-6,rtol=2.e-6),(v,z)
        assert np.array_equal(codes.parity(d,P),cpu(c.T[0]))
        if m==16:
            c.terminal=True;c.seed(q,take,rng)
            c.retag(take,rng)
            d,v=c.trace(take)
            a=q.copy();a[:,sl]=d
            assert proof(a)[2]['all_raw_zero']
            assert np.array_equal(codes.parity(d,P),cpu(c.T[0]))
        log('trellis_test',m=m)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        compiled();test()
        if len(sys.argv)>1:batch(Problem(),sys.argv[1:])
    finally:finish()
