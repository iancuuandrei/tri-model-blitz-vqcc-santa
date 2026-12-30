# SPDX-License-Identifier: Apache-2.0
"""A separate exact simulation for each regular length. The other
coordinates are inactive spectators. Frame and branch gates are not
included. No degree or active bit enters a quantum operation.
"""
from ratio import *
from first_column import fixture as input_tape

def capture(quick):
    sample=m.j.data6()[m.j.COHORTS['weighted']]
    tape=input_tape(False)[-102400:,:70]
    if quick:sample=sample[::79];tape=tape[::79]
    count=len(sample)
    series={n:np.zeros((n,2,count),np.uint16) for n in range(32,0,-4)}
    active=Counter()
    for start in range(0,count,2048):
        sl=slice(start,start+2048)
        x=m.linear(m.inputs()[0],sample[sl,:70].T.astype(np.int32)).reshape(35,2,-1)
        ref=tape[sl].T.reshape(35,2,-1)
        live=np.arange(x.shape[-1])
        for i in range(0,32,4):
            n=32-i
            take=np.flatnonzero(ref[i+3,:,live].any(axis=1))
            if not len(take):break
            live=live[take];x=x[...,take]
            d=m.trial(x[:3]);assert d.any(axis=1).all()
            equal(d,ref[i:i+3,:,live])
            a,b,c,e=m.polynomials(x[:3],d)
            w=m.prod(a,x[3:])[:n];w[:len(b)]^=b
            z=m.prod(c,x[3:])[:n];z[:len(e)]^=e
            assert z[0].any(0).all()
            zi=inv(z[0])
            r=times(zi,z);r[0]=zi
            series[n][:,:,live+start]=r
            active[n]+=len(live)
            # Direct triangular word division supplies the next independent
            # test frame. It never uses the measured gate outputs.
            u=np.empty_like(w)
            for k in range(n):
                y=w[k].copy()
                if k:y^=np.bitwise_xor.reduce(times(z[1:k+1],u[:k][::-1]),axis=0)
                u[k]=times(zi,y)
            equal(u[0],ref[i+3,:,live].T)
            u[1]^=rev(u[0]);x=u[1:]
        if start==0:print('VERIFIED normalized first batch',len(ref[0,0]),flush=True)
    return series,active

def run(block):
    n=len(block);rows=block.shape[-1]
    src=np.zeros((70,rows),np.uint16)
    src[-2*n:]=block.reshape(2*n,-1)
    target=src.copy()
    for k in range(0,rows,2048):
        sl=slice(k,k+2048)
        target[-2*n:,sl]=invert_reference(block[:,:,sl].astype(np.int32)).reshape(2*n,-1)
    s=g.ExactGateSim(pack(src),rows,0,840);before=s.v.copy()
    wires=[list(range(i*12,i*12+12)) for i in range(70)]
    words=[wires[i]+wires[i+1] for i in range(70-2*n,70,2)]
    inverse(s,words)
    gate_equal(s,wires,target)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    ph=ag.phase_probe(s,840);after=s.ops.copy()
    inverse(s,words,True)
    rec=ag.measurement(s,before,ph,ops,mid,rows,a,s.t_count()-a,after)
    assert rec['peak_Q']==840 and rec['sign_lane_pairs']==0
    assert a==rec['return_T']==pricing(n)[0]
    rec.update(input_sha=m.digest(src),output_sha=m.digest(target))
    print('VERIFIED length',n,'rows',rows,'both',2*a,flush=True)
    return rec

def main():
    q='--fast' in sys.argv
    data,counts=capture(q);expected=0
    result={}
    for n in range(32,0,-4):
        rec=run(data.pop(n))
        expected+=rec['forward_T']+rec['return_T']
        result[n]=dict(active=counts[n],zero_spectators=rec['rows']-counts[n],gates=rec)
    assert expected==135828
    if not q:assert sum(counts.values())==757078
    finish('windows',dict(lengths=result,both_T_across_separate_runs=expected,
        active_across_windows=sum(counts.values()),
        scope='Eight independent gate simulations. Each uses 102400 weighted slots. Unused rows are zero tests. Activity is checked from a word reference before the test and never supplied to a gate.'),
        dict(build=False,new_score=None,net_saving=None,exact_Q=None,exact_T=None,
          missing=['normalize the actual frames on gates','coherent bypass and odd jumps','terminal operations','global verification']))
if __name__=='__main__':main()
