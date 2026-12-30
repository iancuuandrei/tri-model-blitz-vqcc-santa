# SPDX-License-Identifier: Apache-2.0
"""Single simulation of the optimized tape order, synthesis, shared solver and phase.
Adapted from free_width_arch_10/chair/full_path.py. No target data control the gates.
"""
from joint_shift import *
import short_tail as short
def program(t,want,raw,roots,with_scan,solver=shift.solve_gates,scanner=scan,source=short.synth,sink=short.undo_short,cap=889):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,cap-840,840)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    begin=s.t_count()
    d,stash,rotation=source(s,regs)
    no_scratch(s)
    parts['synthesis']=s.t_count()-begin
    total_pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    p=order(d)
    charge('inlet',inlet,d,False)
    charge('common',solver,d,False)
    charge('outlet',outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',outlet,p,True)
    charge('undo_common',solver,d,True)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    begin=s.t_count()
    sink(s,regs,stash)
    parts['undo_synthesis']=s.t_count()-begin
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra,flush=True)
    return rec

def execute(tag,solver,expected_T,dense,quick):
    x,y,v,stats,roots=cases(quick)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+47 and stats['weighted']['counts']['supported']==n
        print('SOURCE',n,roots,oracle[3],flush=True)
        ans=program(x[-n:],y[-n:],oracle,roots,True,solver,inspect_scan)
    else:
        ans=program(x,y,v,roots,'--probe' not in sys.argv,solver)
    if quick:return
    base=read(ROOT10/'receipts'/('dense_scan.json' if dense else 'joint_carry.json'))['VERIFIED']
    if dense:assert json.loads(json.dumps(stats['weighted']))==base['cohort']
    else:assert json.loads(json.dumps(stats))==base['cohorts']
    r=base['physical']
    for k in ('rows','input_sha','output_sha','nonzero_points','scan_T','phase_sha','phase_negative','root_incidents','scan_ops','peak_Q'):
        assert ans[k]==r[k],k
    if dense:
        for k in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==r[k],k
    for k,p in ans['parts'].items():
        if k not in ('common','undo_common','synthesis','undo_synthesis'):assert p==r['parts'][k]
    diff=r['total_T']-ans['total_T']
    assert diff>0 and ans['total_T']==expected_T
    finish11(tag,dict(cohorts=stats,physical=ans,local_drop_vs_carry_T=diff,
       scope='Same continuous paired tape to phase, new solver on all weighted data, before physical tape extraction.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','official masks and global qualification']))
if __name__=='__main__':
    check7()
    execute('joint_short',shift.solve_gates,276327,False,'--fast' in sys.argv)
