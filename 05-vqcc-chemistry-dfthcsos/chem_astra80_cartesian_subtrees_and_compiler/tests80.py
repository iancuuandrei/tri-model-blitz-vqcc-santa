# SPDX-License-Identifier: Apache-2.0
from cartesian import *
from frontier import fixture80
import v7_tools80 as v7
from measure import strict
def test():
    z,m,q,e,w,o,y=strict()
    assert [v7.modes(y[:,i*5-5:i*5],y[:,i*5:i*5+5],16,True)[0] for i in range(1,15)]==m['post_sign_m16'][1:]
    rng=np.random.default_rng(8149)
    record={}
    for case in ['B28','R11B']:
        for cl in [False,True]:
            e=v7.tree(case,cl)
            raw=np.tile((rng.integers(-32,32,(96,75))%128).astype('u1'),(32,1))
            for k in range(32):raw[96*k:96*k+64]=((np.arange(-32,32)[:,None]+32)%64-32)%128
            g=((np.arange(32).repeat(96)[:,None]>>np.arange(5))&1).astype('u1')
            out=plant(raw,e,g)
            assert not np.any((out^raw)&63)
            record[case+str(cl)]=dict(all_32=True,vertices=len(raw),payload_edits=int(np.count_nonzero((out^raw)&63)))
    # Small directional derivative of the same packed objective and 76-orbital chart.
    u,w,o,e=source('R11B');u=u[:16];w=w[:1,:16,:6]
    ch=Chart(u,w,e,'T2');M=np.load('cache/M.npy',mmap_mode='r')
    t=ch.x[ch.id];d=rng.normal(size=ch.sz);d/=np.linalg.norm(d)
    f,g=loss(t,e,w,M,0.)
    h=2.e-5
    val=(loss(t+h*d[ch.id],e,w,M,0.)[0]-loss(t-h*d[ch.id],e,w,M,0.)[0])/(2*h)
    analytic=d@ch.pull(g)
    assert abs(val-analytic)<1.e-8*max(abs(val),1)
    w2=exact_refit(forward(t,e)[0],w,M)
    assert loss(t,e,w2,M,0.)[0]<=f+1.e-10
    record['gradient']=dict(finite=val,analytic=analytic,difference=abs(val-analytic),refit_nonincrease=True)
    lo,hi=v7.signed_bin_limits(np.arange(128),3);assert np.all(hi-lo==7)
    assert len(np.unique(v7.low_features(),axis=0))==16
    assert np.array_equal(v7.parameter_ids(1397,12),group_indices(1397,12))
    x,z=fixture80(1473,5,16,0,False,6,3)
    assert not v7.check_syndromes(x,z).any() and v7.modes(x,z)==(16,12)
    record['bridge']=[]
    for t,b in [(0,6),(1,6),(2,6),(3,6),(2,5)]:
        x,z=fixture80(1473,5,24,t,bool(t),b,0)
        record['bridge'].append(v7.compile_transition(x,z,t,b))
    import gzip
    z=json.loads(gzip.decompress(Path('proof/anchor_22_4.json.gz').read_bytes()))
    record['narrow']=v7.compile_transition(np.array(z['prev']),np.array(z['post']),use_gauge=False,narrow=True)
    assert record['narrow']['ccx']==154
    record['peak']=check()
    save('results/tests80.json',record)
if __name__=='__main__':test()


