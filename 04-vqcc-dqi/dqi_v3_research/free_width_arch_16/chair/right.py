# SPDX-License-Identifier: Apache-2.0
"""Right-column direction with unmarked zero padding, including the inverse.
Only a q tape on the simple-pivot domain enters the physical test.
"""
from pathlib import Path
import sys
ROOT16=Path(__file__).resolve().parents[1]
R15=ROOT16.parent/'free_width_arch_15'
sys.path.insert(0,str(ROOT16.parent/'free_width_arch_13'/'chair'))
from first_column import *
import first_column as fc
from odd import all_digits,decode,marks,strip,reverse_order,divide_q,special

def finish16(tag,v,p):
    assert not p['build'] and p['net_saving'] is None and p['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT16/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def advance(s,d,B,G):
    a=s.alloc(24);A=[a[:12],a[12:]]+G
    split(s,A,True)
    evalmul(s,d,B,A,False)
    s.swap(a,both(d));return s.hmr(a)

def retreat(s,d,B,G,debt):
    # Before padding F mod q != 0. If it vanishes during padding,
    # d and the new remainder are both 0, including the input
    # to every norm scale. The total zero extension suffices.
    m=len(G);A=d+G
    split(s,B);unit=B[:2]
    split(s,A)
    for row,t in zip(adjustment(m),G,strict=True):
        for v,x in zip(row,d,strict=True):
            if v:axpy(s,x,t,v)
    h=mul_digit(s,unit,d,True)
    pt.narrow(s,unit,[(d,(h[:12],h[12:]),False,True)],False)
    pt.pay(s,debt,both(d))
    split(s,B,True)
    evalmul(s,d,B,G,True)

def right(s,regs):
    start=len(s.hmr_targets);t=s.t_count()
    e=s.alloc(12);s.x(e[0])
    # Clock 1 maps (1,0) to (d0,1) by relabelling only.
    B=regs[:2];G=[e];debt=[]
    for m in range(1,35):
        d=regs[2*m:2*m+2]
        h=advance(s,d,B,G)
        debt.append((d,B,G,h));B,G=d+G,B
        no_scratch(s)
    assert len(B)==36 and len(G)==35
    assert len(s.hmr_targets)==start+34*24
    assert s.t_count()-t==42*sum(m+2 for m in range(1,35))
    return B+G,(e,debt)

def unright(s,book):
    t=s.t_count();e,debt=book
    for d,B,G,h in reversed(debt):
        retreat(s,d,B,G,h);no_scratch(s)
    s.x(e[0]);s.release(e)
    assert s.t_count()-t==sum(42*m+372 for m in range(1,35))

def gates(t,y):
    n=len(t);s=g.ExactGateSim(pack(t.T),n,37,840);before=s.v.copy()
    regs=[list(range(i*12,i*12+12)) for i in range(70)]
    out,stash=right(s,regs);equal(s,out,y.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    unright(s,stash)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(input_sha=sha(t),output_sha=sha(y),pending_at_phase=pending)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],pending,flush=True)
    return rec

def pair_word(t):
    n=t.shape[1];F=br.unit(n);G=blank(0,n)
    for i in range(35):
        a,b=t[2*i:2*i+2]
        H=br.timesq(G)
        H[:-1]^=mul(a,F);H[1:]^=mul(b,F)
        F,G=H,F
    return np.vstack((F,G))

def blank_test(quick):
    rng=np.random.default_rng(763013)
    n=2 if quick else 128
    t=blank(70,n*36)
    for m in range(1,36):
        values=rng.integers(1,1<<24,(m,n),dtype=np.int32)
        values[:,0]=1;values[:,1]=4096
        t[:2*m:2,m*n:(m+1)*n]=values&4095
        t[1:2*m:2,m*n:(m+1)*n]=values>>12
    return gates(t.T.astype(np.uint16),pair_word(t).T.astype(np.uint16))

def main():
    check7();quick='--fast' in sys.argv
    syn=blank_test(quick)
    data=fc.fixture(quick);t=data[:,:70]
    y=np.empty((len(t),71),dtype=np.uint16)
    for i in range(0,len(t),2048):
        sl=slice(i,i+2048);y[sl]=pair_word(t[sl].T.astype(np.int32)).T
    r=gates(t,y)
    for k in ('peak_Q','forward_T','return_T','forward_ops','return_ops','pending_at_phase'):
        assert syn[k]==r[k]
    if quick:return
    old=read(ROOT13/'receipts'/'first_column.json')['VERIFIED']['physical']
    assert old['input_sha']==r['input_sha'] and r['rows']==102944
    delta=sum(old[k]-r[k] for k in ('forward_T','return_T'))
    assert delta==3196
    finish16('right',dict(synthetic=syn,physical=r,difference_from_first_column_T=delta,
        scope='Same input simple q digits, different output, natural order including every zero at the end. Isolated phase probe, not the weighted readout.'),
        dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
        missing=['raw input and odd jumps','direct amplitude readout from these two polynomials','global costs and testing']))
if __name__=='__main__':main()
