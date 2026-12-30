# SPDX-License-Identifier: Apache-2.0
"""Physical first internal node of the reciprocal-scale tree. Processes
exactly four residual slots and both polynomial rows, not any future slot.
Only the supplied active branch m=18,h1=h2=1. All other inputs unchanged."""
from common import *
from pivot_scale import pivot,ag
from pivot import g,xorprod
from unit import mask
from chart import pack,equal
def gather(src):
    z=blank(71,len(src)).astype(np.uint16)
    y=z.copy();x=z.copy()
    flag=np.zeros(len(src),np.uint16)
    stats=collections.Counter()
    for pos,s in pieces(src,4096):
        for ids,_,D,_,Q,E in packets(s):
            m=len(Q);orig=ag.encode(D,Q,E)
            J=pos+ids;z[:,J]=orig;y[:,J]=orig;x[:,J]=orig
            if m!=18:stats['other_cut']+=len(ids);continue
            u=np.flatnonzero(E[0]!=0);stats['bad_first']+=len(ids)-len(u)
            if not len(u):continue
            a,b,v=push(D[:,u],Q[:,u],E[:4,u],1)
            w=np.flatnonzero(v[0]!=0);stats['bad_second']+=len(u)-len(w)
            if not len(w):continue
            I0=J[u[w]];flag[I0]=1
            r=I[E[0,u[w]]]
            # t' is reciprocal of the scaled current pivot. Use the
            # independent original-chart update to check both checkpoints.
            x[:41,I0]=ag.encode(mul(a[:,w],r),mul(b[:,w],I[r]),mul(v[:,w],r))
            c,f,n=push(a[:,w],b[:,w],v[:,w],1)
            r2=I[mul(v[0,w],r)]
            y[:41,I0]=ag.encode(mul(c,r2),mul(f,I[r2]),n)
    return z,x,y,flag,dict(stats)
def act(sim,left,right,back):
    d,q,e=left;d2,q2,e2=right;F=ag.CONTROL
    assert len(d)==19 and d2==[e[0],e[1]]+q and q2==d
    def unit():
        y,done=mask(sim,F,d[1])
        xorprod(sim,y,e[2],e[3]);done()
    steps=[
        ('pivot1',pivot,(sim,F,e[0],e[1])),
        ('high1',ag.high_gate,(sim,F,d,q,e[0],e[1],True)),
        ('numerator_carry',ag.triangular_gate,(sim,F,d2,e[2:4],not back,True)),
        ('denominator',unit,()),
        ('pivot2',pivot,(sim,F,e2[0],e2[1])),
        ('high2',ag.high_gate,(sim,F,d2,q2,e2[0],e2[1],False))]
    tally={};total=sim.t_count()
    for key,fn,args in (reversed(steps) if back else steps):
        t=sim.t_count();fn(*args);tally[key]=sim.t_count()-t
        sim.check_clean()
        if not back and key=='denominator':yield True
    assert sum(tally.values())==sim.t_count()-total
    yield tally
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
    run=act(sim,*steps[:2],False);assert next(run) is True
    mid_hash=compare(1,x)
    ledger=next(run);out_hash=compare(2,y)
    assert ledger['pivot1']==ledger['pivot2']==147
    assert ledger['denominator']==54
    charge=sim.t_count();ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    ret=next(act(sim,*steps[:2],True))
    assert ret==ledger and sim.t_count()==2*charge
    r=ag.measurement(sim,before,phase,ops,mids,N,charge,charge,after)
    assert sim.peak==889
    r.update(active=pop(active),inactive=pop(~active),exclusions=stats,ledger=ledger,
        first_sha=mid_hash,final_sha=out_hash,selected_sha=sha(flag),input_sha=fingerprint(z))
    return r
def main():
    src=source();table={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        t=verify(x);table[name]=t
        print('VERIFIED connected',name,t['active'],t['exclusions'],t['forward_T'],t['ledger'],t['sign_lane_pairs'],flush=True)
    if '--fast' in sys.argv:return
    g=table['weighted']['ledger']
    fee=g['denominator']+g['numerator_carry']
    extra=2*(fee-42*6)
    done3('connected',dict(source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        total_HMR=sum(a['sign_lane_pairs'] for a in table.values()),transport_each=fee,
        scope='Supplied branch bit. First two ordinary steps and just two positions of internal transfer. Outer layout depends on selection.'),
        dict(price_before=252,extra_T_both=extra,full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
