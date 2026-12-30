# SPDX-License-Identifier: Apache-2.0
"""Join the 24-bit reciprocal with the narrow synthesis, preserve K."""
from joint_quad import cases,program,reference,inspect_scan
from small_core import check7,sys,read,ROOT12,R11,finish12,solve_small
import narrow

def run(tag,solver,dense,cap,target,core_file):
    check7();quick='--fast' in sys.argv
    x,y,v,stats,hits=cases(quick)
    print('PORT',{k:a['counts'] for k,a in stats.items()},flush=True)
    opt=dict(solver=solver,source=narrow.synth,sink=narrow.undo,cap=cap)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+69 and stats['weighted']['counts']['supported']==n
        ans=program(x[-n:],y[-n:],oracle,roots,True,scanner=inspect_scan,**opt)
    else:
        ans=program(x,y,v,hits,'--probe' not in sys.argv,**opt)
    if quick:return
    q=read(ROOT12/'receipts'/(core_file+'.json'))['VERIFIED']['physical']
    for k in ('common','undo_common'):assert ans['parts'][k]==q['forward_T' if k=='common' else 'return_T']
    assert ans['peak_Q']==cap and ans['total_T']==target
    if dense:
        ref=read(R11/'receipts'/'narrow_dense.json')['VERIFIED']
    else:
        ref=read(ROOT12/'receipts'/'joint_quad.json')['VERIFIED']
        assert stats==ref['cohorts']
    r=ref['physical']
    for k in ('rows','input_sha','phase_sha','phase_negative','root_incidents','scan_ops','scan_T'):
        assert ans[k]==r[k],k
    if dense:
        for k in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==r[k],k
    else:assert ans['output_sha']==r['output_sha']
    assert ans['parts']['synthesis']==38847 and ans['parts']['undo_synthesis']==53288
    assert target*cap**2<261419*889**2
    finish12(tag,dict(cohorts=stats,physical=ans,
       scope='Same quadratic K, narrow synthesis, all 102400 weighted inputs. Additional 69 cases in the monomial scan.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','nonzero multiple of Q','longer synthesis gaps','official masks and global qualification']))
def small_run(dense):
    run('small_dense' if dense else 'joint_small',solve_small,dense,879,264936,'small_core')
if __name__=='__main__':small_run(False)
