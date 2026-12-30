# SPDX-License-Identifier: Apache-2.0
"""Same paired data and identical 4095-point probe, cheaper solver with a carried diagonal scale."""
from full_path import *
from carry17 import solve_gates as optimized

def main():
    check7();quick='--fast' in sys.argv
    x,y,v,stats,roots=cases(quick)
    print('COVERAGE',{k:o['counts'] for k,o in stats.items()},flush=True)
    ans=program(x,y,v,roots,'--probe' not in sys.argv,optimized)
    if quick:return
    base=read(ROOT10/'receipts'/'full_path.json')['VERIFIED']
    assert json.loads(json.dumps(stats))==base['cohorts']
    for k in ('rows','input_sha','output_sha','nonzero_points','scan_T','phase_sha','phase_negative','root_incidents'):
        assert ans[k]==base['physical'][k],k
    drop=base['physical']['total_T']-ans['total_T']
    assert drop==49002 and ans['total_T']==296374
    finish10('joint_carry',dict(cohorts=stats,physical=ans,local_drop_T=drop,
       scope='Same continuous paired tape to phase, shared diagonal scales and marker recovery. Coefficient source excluded.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','longer internal gaps','official masks and global qualification']))
if __name__=='__main__':main()
