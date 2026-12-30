# SPDX-License-Identifier: Apache-2.0
"""A single persistent stop flag at the fixed quadratic place.
The code certifies local reversible controls. The F-valued Euclidean division
between two visits to these controls is checked on words only.
"""
from place import *
from functools import cache
@cache
def param(m):
    # Initial constant coordinate in the public Q basis.
    return suffix(m)[0][-1]

def mark(s,m,lead,B0,C0,C1,F,up):
    z=s.alloc(1)
    def event():
        zero(s,C0+C1,z)
    def change():
        s.cx(z,F)
        cadd(s,z,lead,C0)
    def hit():
        def tilt():
            axpy(s,lead,C0,1^M.mul(2,param(m)))
            axpy(s,B0,C0,2)
        tilt();zero(s,C0,z,F);tilt()
    if not up:event();change();hit()
    else:hit();change();event()
    s.release(z)

def validate_m(s,m,trace):
    # Denominators in any subsequent row are multiples by lambda of these
    # public initial unit-scale values. Check the entire family explicitly.
    w=np.arange(1,4096,dtype=np.int32)
    a=trace[s]
    k,lead,c0,c1,b0=a[s-m]
    assert k==m
    v=mul(w[:,None],np.array([lead,c0,c1,b0],dtype=np.int32))
    test=v[:,1]^v[:,0]^mul(2,v[:,3]^mul(param(m),v[:,0]))
    assert ((test==0)==(s==m)).all() and (v[:,1:3].any(axis=1)).all()
    return len(w)

def binary(m,x):
    # x is [lead, B0, C0, C1, F_in, hit]. The hit column is only a target.
    start=pack(x.T[:4]);n=len(x)
    def plane(bits):return int.from_bytes(np.packbits(bits.astype(np.uint8),bitorder='little').tobytes(),'little')
    flag=plane(x[:,4])
    state=start+[0]*(852-len(start))+[flag]
    sim=g.ExactGateSim(state,n,36,853);before=sim.v.copy()
    lead,b0,c0,c1=[list(range(12*i,12*(i+1))) for i in range(4)]
    if m==1:c1=[]
    f=852
    mark(sim,m,lead,b0,c0,c1,f,False)
    want=x[:,:4].copy()
    want[:,2]^=np.where(x[:,5],x[:,0],0).astype(np.uint16)
    equal(sim,[lead,b0,c0,list(range(36,48))],want.T)
    assert sim.v[f]==flag^plane(x[:,5]) and sim.live==853
    sim.check_clean()
    a=sim.t_count();mid=sim.next_mid
    sim.z_ext(f,sim.one);sim.cz(f,c0[0]);phase=sim.phase
    assert phase==sim.v[f]^(sim.v[f]&sim.v[c0[0]])
    mark(sim,m,lead,b0,c0,c1,f,True)
    assert sim.v==before and sim.phase==phase and sim.live==853
    sim.check_clean()
    assert sim.t_count()==2*a and a==(35 if m==1 else 47)
    assert sim.hmr_checked_lanes==sim.next_mid*n and sim.next_mid==2*mid
    return dict(rows=n,forward_T=a,return_T=a,peak_Q=sim.peak,sign_lane_pairs=sim.hmr_checked_lanes,
                HMR_per_direction=mid,source_sha=sha(x),faults=0)

def fill(d,stack):
    x=ref.sqrt_table[d];a=x[::2];b=x[1::2]
    c=rem(a,b);n=d.shape[1]
    b=mp.const('grid',b,False,False);c=mp.const('grid',c,False,False)
    flag=np.zeros(n,bool);real=first(d)//2
    for m in range(17,0,-1):
        cw=mp.qdigit(c);fire=~cw.any(axis=0)
        assert not (fire&c.any(axis=0)).any() and not (fire&flag).any()
        assert np.array_equal(fire,real==m)
        if fire.any():
            original=mp.const('grid',b[:,fire],True,True)
            assert not original[:-1].any() and original[-1].all()
        stack[m-1]=np.vstack((b[-1],b[0],cw,flag,fire)).T
        c[0,fire]^=b[-1,fire];flag^=fire
        test=c[0]^b[-1]^mul(2,b[0]^mul(param(m),b[-1]))
        assert np.array_equal((test==0)&flag,fire)
        if m==1:break
        q=mp.ext(mp.reciprocal(c[:2]),b[:2])
        low=b[2:].copy();mp.tails(q,q,c,low,blank(2*m-3,n),False,False,Counter())
        b,c=c,low
    eq(flag,real>0)

def main():
    check7();quick='--fast' in sys.argv
    trace,u,v=search();assert (u,v)==(0,2)
    tests=sum(validate_m(s,m,trace) for s in range(1,18) for m in range(1,s+1))
    rows,_=dw.data()
    n=1750 if quick else len(rows);store=np.empty((17,n,6),np.uint16)
    for pos in range(0,n,2048):
        sl=slice(pos,min(pos+2048,n))
        fill(rows[sl,:36].T.astype(np.int32),store[:,sl])
    costs={str(m):binary(m,store[m-1]) for m in range(1,18)}
    both=sum(r['forward_T']+r['return_T'] for r in costs.values())
    signs=sum(r['sign_lane_pairs'] for r in costs.values())
    peak=max(r['peak_Q'] for r in costs.values())
    assert both==1574 and peak<=879
    weights=[int(v[:,5].sum()) for v in store]
    print('VERIFIED',n,tests,weighted_count(n),both,peak,signs,weights,flush=True)
    finish12('marker',dict(scope='One persistent flag across 17 separate control calls. Numerical predecessor data supplied at the test boundary.',
            sample_rows=n,weighted_rows=weighted_count(n),tests_over_all_nonzero_scales=tests,suffix_states=trace,
            label_counts=weights,per_clock=costs,both_T_per_solve=both,peak_Q=peak,sign_lane_pairs=signs,failed=0),
            dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['nonzero multiples of Q in Exceptional branch','physical division and two combined traversals','input from moments and qualification']))
def weighted_count(n):return max(0,n-678)
if __name__=='__main__':main()
