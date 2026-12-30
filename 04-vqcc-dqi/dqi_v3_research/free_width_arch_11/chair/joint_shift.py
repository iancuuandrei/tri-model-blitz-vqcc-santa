# SPDX-License-Identifier: Apache-2.0
"""Admit an independently tested solver only with its original gate and evidence hashes."""
from fold import ROOT11,finish11
from full_path import *
from dense_scan import reference,inspect_scan
import importlib.util
def member_shift():
    path=ROOT10/'max_shift'/'check.py'
    tag=read(ROOT10/'COUNCIL.json')['max_shift']
    assert digest(path)==tag['script_sha256']
    assert digest(path.with_name('receipt.json'))==tag['receipt_sha256']
    info=read(path.with_name('receipt.json'))['VERIFIED']
    for k,h in info['sources_sha256'].items():assert digest(ROOT10/k)==h,k
    spec=importlib.util.spec_from_file_location('dqi_shift',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
shift=member_shift()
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
        if k not in ('common','undo_common'):assert p==r['parts'][k]
    diff=r['total_T']-ans['total_T']
    assert diff>0 and ans['total_T']==expected_T
    finish11(tag,dict(cohorts=stats,physical=ans,local_drop_vs_carry_T=diff,
       scope='Same continuous paired tape to phase, new solver on all weighted data, before physical tape extraction.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','official masks and global qualification']))
if __name__=='__main__':
    check7()
    execute('joint_shift',shift.solve_gates,285728,False,'--fast' in sys.argv)
