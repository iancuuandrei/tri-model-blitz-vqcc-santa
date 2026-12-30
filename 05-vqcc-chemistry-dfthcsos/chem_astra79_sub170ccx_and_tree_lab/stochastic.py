from expect import *
def brute_test():
    e=np.load('tree_max_followers.npy')
    rng=np.random.default_rng(411)
    q=rng.integers(10,22,(3,75)).astype('f8')
    frac=np.array([.22,.81,.41,.69])
    ix=(np.array([0,0,1,2]),np.array([0,2,1,33]))
    q[ix]+=frac
    u=decode(q,e)
    w=rng.normal(size=(1,3,4))*.47
    m=rng.normal(size=(2,len(I)))*.001;M=m.T@m
    z=expectation(u,w,e,M,model='stochastic')
    exact=0.
    for i in range(16):
        up=(i>>np.arange(4))&1
        v=q.copy();v[ix]=np.floor(v[ix])+up
        y=tensor(decode(v,e),w)
        cost=np.vdot(y@y.T,y@y.T)-2*np.vdot(y@M,y)+np.vdot(M,M)
        exact+=np.prod(np.where(up,frac,1-frac))*cost
    gap=abs(exact-z['expected_e2_sq_Ha2'])
    print('stochastic quadrature',exact,z,gap,flush=True)
    assert gap<1e-10
    save('results/stochastic_test.json',dict(analytic=z,bruteforce=exact,absolute_gap=gap))
if __name__=='__main__':
    brute_test()
    M=np.load('cache/M.npy',mmap_mode='r')
    records={}
    for c in ['R11B','B28']:
        u,w,o,*_=loadcase(c)
        ec=e2(u,w)/1000.
        for tag in ['tree_max_followers','tree_min_q','balanced','skew','huffman']:
            e=np.load('trees/'+c+'_'+tag+'.npy')
            z=expectation(u,w,e,M,model='stochastic')
            z['increase_Ha2']=z['expected_e2_sq_Ha2']-ec**2
            z['extra_rms_mHa']=1000*np.sqrt(z['increase_Ha2'])
            records[c+'_'+tag]=z
            print(c,tag,z,flush=True)
            save('expectations_stochastic.json',records)
            check()
