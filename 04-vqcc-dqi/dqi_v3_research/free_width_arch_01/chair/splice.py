# SPDX-License-Identifier: Apache-2.0
"""Connect the monic D,N frame directly to packed slides and the exit half of J.
The gate schedule adapts astra_trace/check.py (Apache-2.0). No solver oracle,
no degree input, and no register substitution inside the reversible module."""
from core import *
import importlib.util
from chart import sqrt_words, triangular, equal, plan
from joint import coupled
from direct import locator, rewind, direct
MODULE=ROOT/'astra_trace'/'check.py'
member=read(MODULE.parent/'receipt.json')
assert digest(MODULE)==member['VERIFIED']['own_check_sha256']
decl=importlib.util.spec_from_file_location('packed_trace',MODULE)
tr=importlib.util.module_from_spec(decl);decl.loader.exec_module(tr)

def slides(sim,A,B,slots,back):
    # A and b (already reduced) ascending. Two rows start as Y0, Y1 ascending.
    # After the slide they contain v0, v1 in DESCENDING order.
    seed=sim.alloc(24)
    sim.x(seed[0]);sim.x(seed[12])
    u=B+[seed[:12]];v=A+[seed[12:]]
    flags=[None]+sim.alloc(17)
    edges=[(s,t) for s in range(17) for t in range(s+1,18)]
    for leave in (False,True):
        for s,t in (reversed(edges) if leave else edges):
            if not leave:tr.toggle_target(sim,flags,u,s,t)
            data_now=bool(back)==leave
            passive=t<17
            if passive or data_now:
                c=flags[t]
                if s:
                    c=sim.alloc(1)
                    sim.ccx(flags[s],flags[t],c)
                rows=(slots if data_now else [])+([v] if passive else [])
                if leave:
                    if passive:tr.fredkin(sim,c,sum(u,[]),sum(v,[]))
                    tr.gate_slide(sim,c,u[::-1],[row[::-1] for row in rows],s,17-t)
                else:
                    tr.gate_slide(sim,c,u,rows,17-t,s)
                    if passive:tr.fredkin(sim,c,sum(u,[]),sum(v,[]))
                if s:
                    ids=sim.hmr(c);sim.pay_cz(ids[0],flags[s],flags[t]);sim.settle(ids)
            if leave:tr.toggle_target(sim,flags,u,s,t)
        if not leave:
            route=tuple(sim.v[i] for i in flags[1:])
            assert route[-1]==sim.one
    sim.release(flags[1:]);sim.x(seed[0]);sim.x(seed[12]);sim.release(seed)
    sim.check_clean()
    return route

def splice(sim,back=False):
    q=[list(range(12*i,12*(i+1))) for i in range(70)]
    A=q[1:35:2];B=q[:34:2];G=q[34]
    Y=q[35:69:2];V=q[36:69:2];H=q[69]
    # Use the actual interchange network, not an implicit reindexing at the interface.
    order=[34]+[j for i in reversed(range(17)) for j in (2*i,2*i+1)]
    perm=list(range(35));swaps=[]
    for i,k in enumerate(order):
        j=perm.index(k)
        if i!=j:
            swaps.append((q[i+35],q[j+35]))
            perm[i],perm[j]=perm[j],perm[i]
    assert perm==order
    costs={}
    def step(tag,fn,*args):
        t=sim.t_count()
        val=fn(sim,*args)
        costs[tag]=sim.t_count()-t
        return val
    def move(back):
        for a,b in (reversed(swaps) if back else swaps):sim.swap(a,b)
    hh=q[0:35:2][::-1]
    sqrt_words(sim,q)
    if back:
        step('restore_B',triangular,A[::-1],hh,1,True)
        step('J',triangular,hh,q[35:][::-1],2,True)
        step('proper_to_tail',triangular,A[::-1],B[::-1],1)
        move(True)
    else:
        step('coupled_split',coupled,A,H,G,Y,B)
    edges=step('packed',slides,A,B,[Y,V],back)
    if back:
        step('coupled_split',coupled,A,H,G,Y,B)
    else:
        move(False)
        step('proper_to_tail',triangular,A[::-1],B[::-1],1,True)
        step('J',triangular,hh,q[35:][::-1],2)
        step('restore_B',triangular,A[::-1],hh,1)
    sqrt_words(sim,q,True)
    sim.check_clean()
    return costs,edges

def fixtures():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(src)==gold['raw_70_moments_sha256']
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::137][:700],src[-14:]])
    z=np.empty((70,len(src)),np.uint16)
    k=np.empty((35,len(src)),np.uint16)
    counts=0
    for i,b in batches(src,3072):
        a=b.T.astype(np.int32)
        d=locator(a)[0]
        num=prod(d[::-1],a[:35])[:35][::-1]
        out,_,skip=direct(d,a[:35])
        counts+=pop(skip)
        moments,test_n=rewind(d,out)
        assert np.array_equal(moments,a) and np.array_equal(num,test_n)
        z[:,i:i+len(b)]=np.vstack([d[:-1],num])
        k[:,i:i+len(b)]=out
    dn=sha(z.T);dk=sha(np.vstack([z[:35],k]).T)
    if not fast:
        assert dn==gold['monic_D_N_sha256'] and dk==gold['monic_D_K_sha256'] and counts==409
    return z,k,dn,dk,counts,src[:,:35].T

def numerator(sim,q,back=False):
    rhs=q[35:]
    def flip():
        for j in range(17):sim.swap(rhs[j],rhs[34-j])
    before=sim.t_count()
    if back:flip()
    triangular(sim,q[:35][::-1],rhs,1,back)
    if not back:flip()
    sim.check_clean()
    return sim.t_count()-before

def main():
    z,k,dn,dk,skips,low=fixtures()
    n=z.shape[1];sim=tr.GateReplay(np.vstack([z[:35],low]));outer=sim.v.copy()
    q=[list(range(12*i,12*(i+1))) for i in range(70)]
    conversion=numerator(sim,q)
    equal(sim,q,z)
    original=sim.v.copy();before=sim.ops.copy()
    costs,flags=splice(sim,False);fwd=dict(sim.ops-before);fee=sim.t_count()-conversion
    assert fee==sum(costs.values())
    equal(sim,q[:35],z[:35]);equal(sim,q[35:],k)
    assert sum(n-v.bit_count() for v in flags)==skips
    print('VERIFIED monic splice forward',n,fee,costs,sim.peak,flush=True)
    # Independent parity at the scan boundary. No scan or front credit.
    phase=0
    for bit in range(420,840,13):
        phase^=sim.v[bit]
        sim.z_ext(bit,sim.one)
    after=sim.ops.copy()
    inv,flags2=splice(sim,True)
    assert costs==inv and flags==flags2 and sim.v==original and sim.phase==phase
    assert sim.t_count()==2*fee+conversion and dict(sim.ops-after)==fwd
    assert conversion==numerator(sim,q,True)
    assert sim.v==outer and sim.phase==phase and sim.t_count()==2*(fee+conversion)
    sim.check_clean()
    assert sim.peak==936 and sim.next_mid==243408 and sim.hmr_checked_lanes==243408*n
    tariffs=member['PROJECTED']['tariff'];rates=tariffs['T_by_stage_each']
    assert costs['packed']==tariffs['middle_each_T']-rates['b_in_out']-rates['two_rhs_boundary']
    boundary=fee-costs['packed']
    assert boundary==1173+(54+129+59)*42
    # Compare IDENTICAL interfaces: L*mu is N in reverse order. Add this to the
    # D,N variant for a comparison against tr.gate_reduced + the whole chart.
    low_to_n=plan(35,1)[0]*42
    assert low_to_n==conversion
    total=tariffs['total_with_chart_T']
    delta=total-2*(fee+low_to_n)
    print('VERIFIED monic splice both',2*fee,'HMR',sim.hmr_checked_lanes,'VERIFIED same input delta',delta,flush=True)
    if '--fast' in sys.argv:return
    assert n==102414
    score_grid=list(csv.DictReader((ROOT/'receipts'/'screen.csv').open()))
    ceilings=[(limits(int(r['Q']))['DK']-int(r['front_T'])-2*boundary,int(r['Q'])) for r in score_grid]
    max_left,bq=max(ceilings)
    q936=ceilings[936-889][0]
    assert (bq,max_left>45696,max_left<88704)==(889,True,True)
    store('splice',dict(VERIFIED=dict(
        scope='Monic D,N to D,K and back, fixed gates, 840 persistent bits, standalone scan marker. No front or Chien gates.',
        weighted=102400,historical=14,sha_DN=dn,sha_DK=dk,missed_degrees=skips,peak_Q=sim.peak,
        parts_each=costs,boundary_both=2*boundary,T_both=2*fee,HMR_masks=sim.next_mid,HMR_coefficients=sim.hmr_checked_lanes,
        HMR_pending_peak=sim.hmr_peak,ops_each=fwd,value_errors=0,phase_errors=0,dirty_scratch=0,
        both_T_if_input_is_D_and_low_moments=2*(fee+low_to_n),triangular_low_to_n_T_each=low_to_n,
        same_input_prior_T=total,same_input_local_delta_T=delta,
        member_source=digest(MODULE),member_receipt=digest(MODULE.parent/'receipt.json')),
        PROJECTED=dict(
            tariff_scope='Separate generic low rows at 42 T with the same boundary and front model, normal path only. No universal exclusion.',
            best_slides_budget_exclusive=max_left,best_Q=bq,slides_budget_exclusive_Q936=q936,
            data_only_both_T=45696,with_generators_both_T=88704,net_saving=None,new_score=None,build=False)))
if __name__=='__main__':main()
