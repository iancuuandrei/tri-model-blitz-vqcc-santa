# SPDX-License-Identifier: Apache-2.0
"""Same physical ports as borrow.py. Compare against a sequential
kernel with one first-pivot packet serving four fresh coefficients."""
from common import *
from fusion import pivot,ag,mask,g,pack,equal,xorprod,cswap,cross,triangular_nonunit
from unit import triangle
from borrow import prepare
def cycle(sim,steps,back):
    d,q,e=steps[0];A,B,Y=steps[2]
    control=ag.CONTROL
    H=e[:4];T=e[4:6]
    tally=collections.Counter()
    def bill(name,fn,*args):
        t=sim.t_count()
        val=fn(*args);tally[name]+=sim.t_count()-t
        return val
    def third(rev):
        if rev:
            ag.high_gate(sim,control,A,B,Y[0],Y[1],False)
            pivot(sim,control,Y[0],Y[1])
        else:
            pivot(sim,control,Y[0],Y[1])
            ag.high_gate(sim,control,A,B,Y[0],Y[1],False)
    def second():
        # Two remaining residual words. The previous scale is now variable.
        a,b,v=steps[1]
        args=[('pivot2',pivot,(sim,control,v[0],v[1])),
          ('high2',ag.high_gate,(sim,control,a,b,v[0],v[1],False)),
          ('product2',ag.triangular_gate,(sim,control,A,T,not back,True)),
          ('division2',ag.triangular_gate,(sim,control,a,T,back,False))]
        for name,f,ar in (reversed(args) if back else args):bill(name,f,*ar)
    def initial():
        x,y=e[:2];U=e[2:6];M=steps[1][0]
        F=control;old_y=d[0]
        sim.x(old_y[0])
        old_x=bill('inverse1',ag.reciprocal,sim,x,F)
        bill('square1',ag.times_square,sim,old_x,y,old_y)
        def swap():
            cswap(sim,F,x,old_x);cswap(sim,F,y,old_y)
        def apply_first():
            diag,done=mask(sim,F,x)
            def unit():
                sim.x(F);sim.cx(F,diag[0]);sim.cx(F,old_x[0]);sim.x(F)
            unit()
            triangular_nonunit(sim,F,M[1:4],diag,old_x,U,not back)
            unit();done()
        args=[('swap1',swap,()),('high1',ag.high_gate,(sim,F,d,q,x,y,True)),
              ('product1',apply_first,()),('carry1',cross,(sim,M[1:6],[old_x,old_y],U)),
              ('division1',triangle,(sim,F,d[1:4],U,not back))]
        for name,f,ar in (reversed(args) if back else args):bill(name,f,*ar)
        ms=sim.hmr(old_y,release=False)
        ag.times_square(sim,old_x,y,ms,True);sim.settle(ms)
        sim.x(old_y[0])
        bill('inverse1',ag.reciprocal,sim,x,F,old_x)
        sim.check_clean()
    if back:
        bill('third',third,True);second();initial()
    else:
        initial();second();sim.check_clean()
        yield True
        bill('third',third,False)
    sim.check_clean()
    yield dict(tally)
def check(src):
    z,x,y,flag=prepare(src)
    N=len(flag);active=flag!=0
    bit=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=g.ExactGateSim(pack(z)+[bit],N,36,853);before=sim.v.copy()
    w,steps,_=ag.gates_layout()
    def compare(i,target):
        D,Q,E=steps[i]
        reg=[D[0]]+[r for pair in zip(D[1:],Q) for r in pair]+E
        physical=z.copy()
        for src0,dst in zip(target,reg):
            physical[dst[0]//12,active]=src0[active]
        equal(sim,w,physical);assert sim.v[ag.CONTROL]==bit
        return fingerprint(physical)
    run=cycle(sim,steps,False);assert next(run) is True
    mid_hash=compare(2,x)
    ledger=next(run);out_hash=compare(3,y)
    charge=sim.t_count();ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    ret=next(cycle(sim,steps,True))
    assert ret==ledger and sim.t_count()==2*charge
    r=ag.measurement(sim,before,phase,ops,mids,N,charge,charge,after)
    assert sim.peak==889 and charge==sum(ledger.values())
    assert ledger['third']==147+240+42*21
    r.update(active=pop(active),inactive=pop(~active),ledger=ledger,
        first_sha=mid_hash,final_sha=out_hash,selected_sha=sha(flag),input_sha=fingerprint(z))
    return r
def main():
    src=source();table={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        t=check(x);table[name]=t
        print('VERIFIED cascade',name,t['active'],t['forward_T'],t['ledger'],t['sign_lane_pairs'],flush=True)
    if '--fast' in sys.argv:return
    plan=rec3('gauge_tree')['PROJECTED']
    assert [(r['i'],r['k'],r['b']) for r in plan['schedule'][:2]]==[(18,19,20),(18,20,21)]
    before=2*147+864+1080+plan['schedule'][0]['tariff']*42+plan['schedule'][1]['tariff']*42+147+240+42*21
    charge=2*(t['forward_T']-before)
    T=plan['new_pivot']['T']+charge
    ref=rec3('borrow')['VERIFIED']
    for name,row in table.items():
        for key in ('active','inactive','first_sha','final_sha','selected_sha','input_sha'):
            assert row[key]==ref['cohorts'][name][key]
    done3('cascade',dict(source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        total_HMR=sum(a['sign_lane_pairs'] for a in table.values()),prior_model_each=before,
        scope='Sequential replacement at the same two-node interface. Supplied three-step normal activity. Off branch returns identity. No charge inferred for other nodes.'),
        dict(price_before=plan['new_pivot']['T'],extra_T_both=charge,model_T=T,model_B=whole3(T),room_290_T=budget3(889,290)-T,room_300_T=budget3(889,300)-T,
             full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
