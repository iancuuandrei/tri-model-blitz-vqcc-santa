# SPDX-License-Identifier: Apache-2.0
"""A reversible, single rank completion. Based on R11/max_weave's separate clocks.
The four-bit address is computed from the current three leading coefficients.
No individual position is hardwired to a sample. The phase debt is discharged
using the address and the address itself is uncomputed with the original rows.
"""
from opposite import *
from lift import actual,solve
from orientation import root,tw,zeros
mw=lw.mw
base,shift,bill,stage=mw.base,mw.shift,mw.bill,mw.stage
zero,cadd,cswap=mw.zero,mw.cadd,mw.cswap
N=17
def completion(s,a,c,j,up,z,addr,saved):
    k=len(c)
    if k<=3:return shift.front(s,a,c,j,up,z)
    key=[bit for i,bit in enumerate(addr) if (k-3)>>i&1]
    def zero_pair():
        zero(s,c[0],j)
        zero(s,c[1],z,j)
    def predicate():
        s.cx(z,x)
        zero(s,c[2],x,z)
    def complete():
        # On this domain B(0)=0. Inject the vector B/X into C.
        for u,v in zip(a[:-1],c,strict=True):cadd(s,x,u,v)
        s.cx(x,j);s.cx(x,z)
    def record():
        for b in key:s.cx(x,b)
    def select():
        for b in key:s.x(b)
        zero(s,addr,x)
        for b in key:s.x(b)
    x=s.alloc(1)
    if not up:
        zero_pair();predicate()
        assert all(not(s.v[x]&s.v[b]) for b in addr),('multiple repairs',k)
        assert not any(s.v[x]&s.v[b] for b in a[-1]),('nonzero constant',k)
        record();complete()
        saved[k]=s.hmr(x)
        cswap(s,z,a[0],c[0]);cadd(s,j,c[1],c[0])
    else:
        cadd(s,j,c[1],c[0]);cswap(s,z,a[0],c[0])
        select()
        base.settle_mask(s,saved.pop(k),[x])
        complete();record();predicate();s.release(x)
        zero(s,c[1],z,j);zero(s,c[0],j)
        s.release(z);s.release(j)
def repaired(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=base.arrange(w)
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],False)
    held,debts=[],{}
    hist={};addr=s.alloc(4);t=None
    shift.HOLD=5
    def front(i,j,z,up):
        a,c,_=steps[i]
        bill(s,price,'rank_and_control',completion,a,c,j,up,z,addr,hist)
    def visit(i,j,t,up):
        stage(s,steps[i],rows,None,j,t,False,up,reverse,price,True)
    for i in range(N):
        j,z = s.alloc(1),s.alloc(1)
        front(i,j,z,False)
        debts[i] = dict(stop=s.hmr(z))
        visit(i,j,t,False)
        if i<shift.HOLD:
            held.append(j)
        if i>shift.HOLD:
            debts[i]['tag'] = s.hmr(t)
        t = j
    bill(s,price,'in_control',zero,steps[-1][0][0],t)
    s.release(t)
    shift.diagonal(s,steps,rows,reverse,price,False,held)
    j = s.alloc(1)
    bill(s,price,'in_control',zero,steps[-1][0][0],j)
    z = s.alloc(1)
    s.cx(j,z)
    for i in range(N-1,-1,-1):
        note = debts.pop(i)
        if i>shift.HOLD:
            t = s.alloc(1)
            bill(s,price,'in_control',zero,steps[i][2][0],t)
            base.settle_mask(s,note.pop('tag'),[t])
        else:
            t = held[i-1] if i>0 else None
        base.settle_mask(s,note.pop('stop'),[z])
        assert not note
        visit(i,j,t,True)
        prev = None
        if i:
            prev = s.alloc(1)
            bill(s,price,'in_control',lambda s:s.ccx(t,j,prev))
        front(i,j,z,True)
        j,z = t,prev
    assert not hist
    s.release(addr)
    assert not debts and s.live==852
    bill(s,price,'prepare_both',base.four.initial,w[:36:2],w[1:36:2],True)
    assert sum(price.values()) == s.t_count()-begin
    assert old == (s.hmr_targets,s.hmr_paid)
    return dict(price)



def repaired_path(t,want,raw=None,roots=0):
    with_scan=raw is not None
    cap=889
    solver=repaired
    scanner=scan_short
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(t.T),n,cap-852,852)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    d=regs
    no_scratch(s)
    total_pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    p=order(d)
    charge('inlet',inlet,d,False)
    charge('common',solver,d,False)
    no_scratch(s)
    charge('outlet',outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots,cap-863)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0,closures=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',outlet,p,True)
    charge('undo_common',solver,d,True)
    assert not hasattr(s,'surviving_stop')
    no_scratch(s)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra['closures'],flush=True)
    return rec






def witness_data():
    d,p,k,repair,meta=actual()
    src=np.vstack((d,p)).T.astype(np.uint16);dst=np.vstack((d,k)).T.astype(np.uint16)
    return src,dst,repair
def main():
    q='--fast' in sys.argv
    src,dst,repair=witness_data()
    info=repaired_path(src,dst)
    print('VERIFIED five repairs',info['total_T'],flush=True)
    if q:return
    stats={'fresh':info,'repaired_degrees':repair.tolist()}
    for name,x,y,changed in inputs(q):
        if name=='other':stats[name]=repaired_path(x,y)
        else:
            oracle=reference(q)
            before,raw=gauge_phase(oracle,q)
            r=repaired_path(x,y,oracle,int(oracle[1].sum()))
            result=before^r.pop('phase_bits')
            raw['combined_phase_sha']=hashlib.sha256(result.to_bytes((len(x)+7)//8,'little')).hexdigest()
            raw['combined_phase_ones']=result.bit_count();r['opening']=raw
            stats[name]=r
            prev=read25('opposite')['weighted']
            for field in ('input_sha','output_sha','mask_sha','phase_sha','selector_lane_pairs','root_incidents','opening'):
                assert prev[field]==r[field],field
    finish('repair',stats,scope='One triple support at n>=4 with a spare common X factor and minimal B valuation. No general gap guarantee.')
if __name__=='__main__':main()
