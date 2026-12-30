# SPDX-License-Identifier: Apache-2.0
"""Width-aware joint simulation from the prepared 70 words to the dense output phase and back."""
from joint_short import *
from zero_core import solve_zero
import narrow

def run(tag,solver,package,cap,base_core,dense,quick):
    x,y,v,stats,hits=cases(quick)
    print('PORT',len(x),cap,flush=True)
    opt=dict(solver=solver,source=package.synth,sink=package.undo,cap=cap)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+47 and stats['weighted']['counts']['supported']==n
        ans=program(x[-n:],y[-n:],oracle,roots,True,scanner=inspect_scan,**opt)
    else:
        ans=program(x,y,v,hits,'--probe' not in sys.argv,**opt)
    if quick:return
    control=read(ROOT11/'receipts'/('short_dense.json' if dense else 'joint_short.json'))['VERIFIED']
    assert json.loads(json.dumps(stats))==control['cohorts']
    r=control['physical']
    for k in ('rows','input_sha','output_sha','nonzero_points','scan_T','phase_sha','phase_negative','root_incidents','scan_ops'):
        assert ans[k]==r[k],k
    if dense:
        for k in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):assert ans[k]==r[k],k
    assert ans['peak_Q']==cap
    assert ans['parts']['synthesis']==38847 and ans['parts']['undo_synthesis']==53288
    assert ans['parts']['common']==ans['parts']['undo_common']==base_core
    assert ans['total_T']==92135+18048+45045+2*base_core
    assert cap**2*ans['total_T']<889**2*r['total_T']
    finish11(tag,dict(cohorts=stats,physical=ans,extra_T_at_lower_width=ans['total_T']-r['total_T'],
            scope='Narrow continuous paired tape to phase, all weighted data, before physical tape extraction.'),
            dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','official masks and global qualification']))

if __name__=='__main__':
    check7()
    q=read(ROOT11/'receipts'/'zero_core.json')['VERIFIED']['modes']['0']['physical']
    run('joint_narrow',solve_zero,narrow,max(879,q['peak_Q']),q['forward_T'],False,'--fast' in sys.argv)
