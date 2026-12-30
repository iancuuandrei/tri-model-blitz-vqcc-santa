# SPDX-License-Identifier: Apache-2.0
"""An actual left-child-of-size-two transfer in 889 Q. The input and
output are occupied data on both branches. Four high residual words are
borrowed. Only five initial row coefficients enter the short recomputation."""
from common import *
from fusion import fused,pivot,ag,mask,g,pack,equal,xorprod
from pivot import add
from unit import couple
def prepare(src):
    z=np.empty((71,len(src)),np.uint16)
    first=np.empty_like(z);last=np.empty_like(z);on=np.zeros(len(src),np.uint16)
    for pos,s in pieces(src,4096):
        for ids,_,D,_,Q,E in packets(s):
            m=len(Q);orig=ag.encode(D,Q,E);J=pos+ids
            z[:,J]=orig;first[:,J]=orig;last[:,J]=orig
            if m!=18:continue
            u=np.flatnonzero(E[0]!=0)
            if not len(u):continue
            a,b,v=push(D[:,u],Q[:,u],E[:6,u],1)
            w=np.flatnonzero(v[0]!=0)
            if not len(w):continue
            c,f,h=push(a[:,w],b[:,w],v[:,w],1)
            p=np.flatnonzero(h[0]!=0)
            if not len(p):continue
            r=I[mul(v[0,w[p]],I[E[0,u[w[p]]]])]
            good=J[u[w[p]]];on[good]=1
            first[:43,good]=ag.encode(mul(c[:,p],r),mul(f[:,p],I[r]),mul(h[:,p],r))
            l,t,e=push(c[:,p],f[:,p],h[:,p],1)
            r=I[mul(h[0,p],r)]
            last[:43,good]=ag.encode(mul(l,r),mul(t,I[r]),e)
    return z,first,last,on
def cycle(sim,steps,back):
    d,q,e=steps[0];A,B,Y=steps[2]
    control=ag.CONTROL
    H=e[:4];T=e[4:6];dirty=e[6:10]
    # The first six entries of the true A are already correct when only
    # the initial degree-five prefixes undergo the two row transitions.
    l=d[:6],q[:5],e
    r=e[:2]+q[:5],d[:6],e[2:]
    assert A[:6]==e[2:4]+d[:4]
    def short(rev):
        for _ in fused(sim,l,r,rev):pass
    def full(rev):
        for _ in fused(sim,*steps[:2],rev):pass
    def borrow():
        for src,target in zip(H,dirty):add(sim,src,target)
    def apply():
        ag.triangular_gate(sim,control,A[:6],T,not back,False)
    def offset():couple(sim,control,A[1:6],dirty,T)
    def divisor():
        p,undo=mask(sim,control,d[1])
        xorprod(sim,p,T[0],T[1]);undo()
    def third(rev):
        if rev:
            ag.high_gate(sim,control,A,B,Y[0],Y[1],False)
            pivot(sim,control,Y[0],Y[1])
        else:
            pivot(sim,control,Y[0],Y[1])
            ag.high_gate(sim,control,A,B,Y[0],Y[1],False)
    # Reverse exactly the same order. No data are supplied for the four
    # dirty registers. 'short' always begins or ends on the original rows.
    actions=[('borrow',borrow,()),('short',short,(False,)),('multiply',apply,()),
        ('offset',offset,()),('short',short,(True,)),('borrow',borrow,()),
        ('short',short,(False,)),('offset',offset,()),('short',short,(True,)),
        ('divide',divisor,()),('left',full,(False,)),('third',third,(False,))]
    counts=collections.Counter()
    for tag,fn,args in (reversed(actions) if back else actions):
        t=sim.t_count()
        fn(*(tuple(not x for x in args) if back else args))
        counts[tag]+=sim.t_count()-t
        sim.check_clean()
        if not back and tag=='left':yield True
    yield dict(counts)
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
    assert ledger['left']==2601 and ledger['third']==147+240+42*21
    r.update(active=pop(active),inactive=pop(~active),ledger=ledger,
        first_sha=mid_hash,final_sha=out_hash,selected_sha=sha(flag),input_sha=fingerprint(z))
    return r
def main():
    src=source();table={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        t=check(x);table[name]=t
        print('VERIFIED borrowed transfer',name,t['active'],t['forward_T'],t['ledger'],t['sign_lane_pairs'],flush=True)
    if '--fast' in sys.argv:return
    plan=rec3('gauge_tree')['PROJECTED']
    assert [(r['i'],r['k'],r['b']) for r in plan['schedule'][:2]]==[(18,19,20),(18,20,21)]
    before=2*147+864+1080+plan['schedule'][0]['tariff']*42+plan['schedule'][1]['tariff']*42+147+240+42*21
    charge=2*(t['forward_T']-before)
    T=plan['new_pivot']['T']+charge
    done3('borrow',dict(source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        total_HMR=sum(a['sign_lane_pairs'] for a in table.values()),prior_model_each=before,
        scope='Actual two-first-node joint circuit. Supplied three-step normal activity. Off branch returns identity. No charge inferred for other nodes.'),
        dict(price_before=plan['new_pivot']['T'],extra_T_both=charge,model_T=T,model_B=whole3(T),room_290_T=budget3(889,290)-T,
             full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
