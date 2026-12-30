# SPDX-License-Identifier: Apache-2.0
"""A joined first pivot and transfer. The fixed scale d0=1 is made zero
temporarily and serves as a target for the second activated coordinate."""
from common import *
from connected import gather,ag,mask,g,pack,equal,xorprod
from pivot_scale import pivot
from pair import cswap
from chart import cross
from opening import triangular_nonunit
def fused(sim,left,right,back):
    d,q,e=left;d2,q2,e2=right;F=ag.CONTROL
    assert len(d) in (6,19) and len(d)==len(q)+1 and d2==[e[0],e[1]]+q and q2==d
    tally=collections.Counter()
    def bill(name,fn,*args):
        t=sim.t_count()
        val=fn(*args);tally[name]+=sim.t_count()-t
        return val
    def second():
        if back:
            bill('high2',ag.high_gate,sim,F,d2,q2,e2[0],e2[1],False)
            bill('pivot2',pivot,sim,F,e2[0],e2[1])
        else:
            bill('pivot2',pivot,sim,F,e2[0],e2[1])
            bill('high2',ag.high_gate,sim,F,d2,q2,e2[0],e2[1],False)
    def unit():
        y,done=mask(sim,F,d[1])
        xorprod(sim,y,e[2],e[3]);done()
    if back:second()
    a,b=e[:2]
    # The leading word of the original m=18 row is exactly 1, also off.
    # This wire is not accessed by the initial high-row interpolation.
    Y=d[0]
    assert sim.v[Y[0]]==sim.one and not any(sim.v[i] for i in Y[1:])
    sim.x(Y[0])
    X=bill('reciprocal',ag.reciprocal,sim,a,F)
    bill('quadratic',ag.times_square,sim,X,b,Y)
    def exchange():
        cswap(sim,F,a,X);cswap(sim,F,b,Y)
    def ordinary():
        diag,release=mask(sim,F,a)
        def one_off():
            sim.x(F);sim.cx(F,diag[0]);sim.cx(F,X[0]);sim.x(F)
        one_off()
        triangular_nonunit(sim,F,[b],diag,X,e[2:4],not back)
        one_off()
        release()
    def carry():cross(sim,d2[1:4],[X,Y],e[2:4])
    if not back:
        bill('exchange',exchange)
        bill('high1',ag.high_gate,sim,F,d,q,a,b,True)
        bill('ordinary',ordinary)
        bill('carry',carry)
        bill('denominator',unit)
    else:
        bill('denominator',unit)
        bill('carry',carry)
        bill('ordinary',ordinary)
        bill('high1',ag.high_gate,sim,F,d,q,a,b,True)
        bill('exchange',exchange)
    # X is now c/a and Y=b X^2, where a,b name the current data. Y
    # belongs to the original live scale and must never be released.
    ms=sim.hmr(Y,release=False)
    ag.times_square(sim,X,b,ms,True);sim.settle(ms)
    sim.x(Y[0])
    bill('reciprocal',ag.reciprocal,sim,a,F,X)
    sim.check_clean()
    if not back:
        yield True
        second()
    sim.check_clean()
    yield dict(tally)
def verify(src):
    z,x,y,flag,stats=gather(src)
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
    run=fused(sim,*steps[:2],False);assert next(run) is True
    mid_hash=compare(1,x)
    ledger=next(run);out_hash=compare(2,y)
    charge=sim.t_count();ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    ret=next(fused(sim,*steps[:2],True))
    assert ret==ledger and sim.t_count()==2*charge
    r=ag.measurement(sim,before,phase,ops,mids,N,charge,charge,after)
    assert sim.peak==889 and charge==sum(ledger.values())==2601
    r.update(active=pop(active),inactive=pop(~active),exclusions=stats,ledger=ledger,
        first_sha=mid_hash,final_sha=out_hash,selected_sha=sha(flag),input_sha=fingerprint(z))
    return r
def main():
    src=source();table={}
    earlier=rec3('connected')['VERIFIED']
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        t=verify(x);table[name]=t
        print('VERIFIED fused',name,t['active'],t['forward_T'],t['ledger'],t['sign_lane_pairs'],flush=True)
        if '--fast' in sys.argv and name=='weighted':continue
        for key in ('active','inactive','exclusions','first_sha','final_sha','selected_sha','input_sha'):
            assert earlier['cohorts'][name][key]==t[key],key
    if '--fast' in sys.argv:return
    charge=2*(2601-(864+1080+2*147+252))
    assert charge==222
    base=rec3('gauge_tree')['PROJECTED']['new_pivot']['T']
    done3('fusion',dict(source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        total_HMR=sum(a['sign_lane_pairs'] for a in table.values()),prior_T_each=2724,now_T_each=2601,
        exact_local_delta_both=-246,scope='First two ordinary steps only. Initial d0=1 is borrowed and restored. Supplied activity bit, disabled branch identity.'),
        dict(price_before=base,extra_T_both=charge,model_T=base+charge,model_B=whole3(base+charge),room_290_T=budget3(889,290)-base-charge,
             full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
