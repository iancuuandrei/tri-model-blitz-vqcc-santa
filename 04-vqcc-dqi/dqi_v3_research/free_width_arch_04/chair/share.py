# SPDX-License-Identifier: Apache-2.0
"""Astra packet on the actual full 71-word snapshots with the original
alternating physical layout. Compare every final wire to chain.py."""
from local4 import *
from live import live
from chain import layout,reference
from chart import pack,equal
from astra_pivot import check as pa
assert Path(pa.__file__).resolve()==HERE4/'astra_pivot'/'check.py'
def test(m,n):
    control=fixture(m)[:n,0]
    z=live(m)[:n]
    words,steps=layout(m)
    flag=int.from_bytes(np.packbits(control,bitorder='little').tobytes(),'little')
    sim=pa.g.ExactGateSim(pack(z.T)+[flag],n,36,853);before=sim.v.copy()
    target=reference(m,z,control,steps,8)
    def run(back):
        start=sim.t_count()
        out=None;ledger={}
        for i in ([2,1,0] if back else [0,1,2]):
            d,q,e=steps[i]
            out,fees=pa.step(sim,d,q,e[:8-2*i],out,m+i==18,i==2,back)
            ledger[str(m+i)]=dict(fees)
        if out is not None:
            assert back and m==28
            prev=sim.t_count()
            pa.unrcpt(sim,steps[0][0][0],out)
            ledger[str(m)]['drop']+=sim.t_count()-prev
        sim.check_clean();assert not sim.hmr_targets
        assert sum(sum(p.values()) for p in ledger.values())==sim.t_count()-start
        return ledger,sim.t_count()-start
    lf,fw=run(False)
    equal(sim,words,target.T);assert sim.v[ag.CONTROL]==flag
    ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    lb,bw=run(True)
    r=ag.measurement(sim,before,phase,ops,mids,n,fw,bw,after)
    assert sim.peak==889
    r.update(active=pop(control>0),inactive=pop(control==0),input_sha=sha(z),output_sha=sha(target),
        control_sha=sha(control),ledger_forward=lf,ledger_return=lb)
    a=read(HERE4/'astra_pivot'/'receipt.json')['VERIFIED']['sites'][str(m)]
    for k in ('forward_T','return_T','peak_Q','ledger_forward','ledger_return'):assert r[k]==a[k],k
    if n==103078:
        ref=rec4('chain')['VERIFIED']['sites'][str(m)]['8']
        for k in ('input_sha','output_sha','control_sha','active','inactive','peak_Q'):assert r[k]==ref[k]
    print('VERIFIED',m,n,fw,bw,r['sign_lane_pairs'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    sites={str(m):test(m,256 if fast else 103078) for m in (18,28)}
    if fast:return
    ops=['forward_T','return_T']
    fee=sum(r[k] for r in sites.values() for k in ops)
    ctrl=rec4('chain')['VERIFIED']['sites']
    base=sum(v['6'][k] for v in ctrl.values() for k in ops)
    ext=sum(v['8'][k] for v in ctrl.values() for k in ops)
    price=fee-base
    assert (price,ext-fee)==(5994,2958)
    done4('share',dict(sites=sites,all_signs=sum(v['sign_lane_pairs'] for v in sites.values()),
        sites_T=fee,base_T=base,other_extension_T=ext,increase_above_base_T=price,saving_vs_chain_T=ext-fee,
        scope='Supplied controls. Original 71-word input and output, no zero-filling of high terms on active inputs.'),
        dict(extension_T=price,whole_B=project4(price),margin=room4()-price,full_Q=None,new_score=None,
        net_saving=None,build=False))
if __name__=='__main__':main()
