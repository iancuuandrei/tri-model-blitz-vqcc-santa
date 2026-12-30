# SPDX-License-Identifier: Apache-2.0
"""A local lower-complexity test: ONLY the homogeneous part of the 14-word root.
Grant the old denominator as pre-existing inputs and grant the masked current
reciprocal as a protected 12-bit word. This is not a global layout claim."""
from local4 import *
from live import live
from chart import pack,equal
from astra_pivot import check as pa
def test(n):
    field=14
    # Slot packing for a mathematical interface. The old d occupies
    # existing nominal data positions. No implicit reads of missing words.
    arr=np.zeros((n,72),np.uint16)
    expect=arr.copy();flags=np.zeros(n,np.uint16)
    for pos,z in pieces(live(18)[:n],4096):
        sl=slice(pos,pos+z.shape[1])
        d,q,e=ag.decode(z,18)
        arr[sl,:71]=z.T
        arr[sl,14:28]=d[:14].T
        arr[sl,28:42]=e[20:34].T
        ix=np.flatnonzero(fixture(18)[sl,0])
        a,b,v=d[:,ix],q[:,ix],e[:,ix]
        for j in range(10):
            ok=v[0]!=0
            ix=ix[ok]
            if not len(ix):break
            a,b,v=ag.forward(a[:,ok],b[:,ok],v[:,ok],1)
        if not len(ix):
            expect[sl]=arr[sl];continue
        d28,_,_=ag.decode(live(28)[pos+ix].T,28)
        eq(a,d28)
        assert (d[0,ix]==1).all()
        arr[pos+ix,:14]=a[:14].T
        arr[pos+ix,71]=I[a[0]]
        flags[pos+ix]=1
        expect[sl]=arr[sl]
        t=e[20:34,ix]
        y=ag.solve(prod(a[:14],t)[:14],d[:14,ix],14)
        eq(ag.solve(prod(d[:14,ix],y)[:14],a[:14],14),t)
        expect[pos+ix,28:42]=y.T
    flag=int.from_bytes(np.packbits(flags,bitorder='little').tobytes(),'little')
    # c occupies 852; protected v occupies 853..864. Only 24 extra bits.
    data=pack(arr[:,:71].T)+[flag]+pack(arr[:,71:].T)
    sim=pa.g.ExactGateSim(data,n,24,865)
    words=[list(range(12*k,12*(k+1))) for k in range(71)]+[list(range(853,865))]
    a,d,x=words[:14],words[14:28],words[28:42]
    t=words[-1];before=sim.v.copy()
    def core(back):
        start=sim.t_count()
        if back:pa.transform(sim,d,None,None,None,x,True)
        pa.transform(sim,a,d[1:],t,None,x,not back)
        if not back:pa.transform(sim,d,None,None,None,x,False)
        sim.check_clean()
        assert sim.v[852]==flag
        return sim.t_count()-start
    fw=core(False)
    equal(sim,words,expect.T)
    ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,865);after=sim.ops.copy()
    rev=core(True)
    r=ag.measurement(sim,before,phase,ops,mids,n,fw,rev,after)
    assert fw==rev==12+42*14+96*ag.crossings(14)
    assert sim.peak==889
    r.update(active=pop(flags>0),inactive=pop(flags==0),input_sha=sha(arr),output_sha=sha(expect),flag_sha=sha(flags),
          cohorts={k:pop(flags[s]>0) for k,s in COHORTS.items() if k!='all'})
    print('VERIFIED',r['active'],fw,r['peak_Q'],r['sign_lane_pairs'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    r=test(512 if fast else 103078)
    if fast:return
    plan=read(HERE4/'astra_pivot'/'receipt.json')['PROJECTED']['carried_across_tree']
    target,=[v for v in plan['longs'] if v['k']==28 and v['i']==18]
    model=target['prior_each_T']+target['access_charge_increase_each_T']
    assert model==3185
    new=90822+2*(r['forward_T']-model)
    print('PROJECTED',new,whole3(new))
    done4('rootcore',dict(local=r,scope='Only homogeneous root action, both polynomials and reciprocal supplied. 29 parked words, with the old denominator substituted for otherwise occupied data. No additive correction.'),
      dict(granted_T_each=model,substituted_T=new,whole_B=whole3(new),margin=budget3()-new,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
