"""Recheck both finalists at their physical widths, then issue the old parity HO as a control."""
from r3_numeric import *
import r2_verify as packed
import inspect
from r3_binary import block
from core import Tape
import oracle,polynomial_dd,lift,random
def recheck():
    src=inspect.getsource(packed.verify_one).replace("M=pack(z['u'].astype(np.int64)+cfg.get('bias',0),tag,k,L,ps,'center',amp,True)","M=(9<<25)+n4(z['p'].astype(np.int64),k,6,2)[0]")
    ns=dict(vars(packed),n4=n4)
    exec(src,ns)
    fit=json.loads(Path('r3_fits.json').read_text())['4p6L2']
    item=json.loads(Path('r2_amp.json').read_text())['d4L2p2']
    item.update(angles=fit['angles'],results=fit['lp'])
    out={'A_suffix':ns['verify_one'](item,19,34)}
    print(out,flush=True)
    exec(inspect.getsource(packed.checkfront).replace('Q=34','Q=35'),ns)
    out['B_front']=ns['checkfront'](6)
    print(out['B_front'],flush=True)
    return out
def legacy(mid=10,verify=True):
    cfg,tab=oracle.correction(60)
    spec=polynomial_dd.plan(dict(cfg),mid)
    if not spec:return dict(mid=mid,fail='predictors')
    c=Tape(35);c.alloc(8);c.tag('HO_pre')
    out=lift.emit(c,list(range(20)),spec)
    inv=c.rev(c.ops)
    ans=dict(mid=mid,stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(inv))
    if not verify:return ans
    rng=random.Random(58232)
    data=load('d6')
    for x in chunks():
        I=idx(x);z=data[I];p=z['p'].astype(np.int64);d=z['d'].astype(np.int64);k=main_k(x,'d6')
        sim=packed.Sim(len(x),35,rng)
        sim.load(range(20),p);sim.load(range(20,26),d>>1);sim.load(range(26,30),k)
        orig=sim.q.copy()
        sim.run(c.ops);sim.test(out,n6(z,k,'old'))
        sim.test(range(20,26),d>>1);sim.test(range(26,30),k)
        assert not any(sim.q[u] for u in c.free)
        sim.run(inv);assert not sim.sign and sim.q==orig
    ans.update(n=N,peak=peak())
    return ans
if __name__=='__main__':
    out=recheck()
    path=Path('r3_replay.json');path.write_text(json.dumps(out,indent=2)+'\n')
    out['B_control_ho']=legacy();print(out['B_control_ho'],flush=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
    out['B_control_tail']=block('6old33',replay=True)
    path.write_text(json.dumps(out,indent=2)+'\n')
