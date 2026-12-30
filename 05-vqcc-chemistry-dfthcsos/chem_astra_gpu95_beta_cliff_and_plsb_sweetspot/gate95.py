# SPDX-License-Identifier: Apache-2.0
"""Aggregate the signed fits, retaining projections as hypothetical fixed-pass costs."""
from working_set import limit_rss
limit_rss(1040)
import json,sys
from pathlib import Path
from states import digest
HERE=Path(__file__).parent
def read(p):return json.loads(Path(p).read_text())
def gate():
    rows=[];promote=[];runs=[]
    for r in (11,9,22):
        d=HERE/'runs'/f'signed{r}'
        run=read(d/'report.json')
        runs.append({k:v for k,v in run.items() if k!='records'})
        control=read(d/'b5'/'cpu.json')['e_c_mHa']
        vals=[]
        for i in [5,6,7,8,0]:
            f=d/f'b{i}';a=read(f/'cpu.json')
            assert a['steps']==15000 and not a['cone'] and not a['gamma']
            assert a['state_sha256']==digest(f/'state.json') and a['corrected_sha256']==digest(f/'corrected.npz')
            assert a['process']['CUDA_VISIBLE_DEVICES']=='-1' and not a['process']['torch_imported']
            a['receipt']=str((f/'cpu.json').relative_to(HERE)).replace('\\','/')
            a['shared_steps']=a.get('shared_steps',0)
            a['branch_steps']=a.get('branch_steps',a['steps'])
            a['delta_mHa']=control-a['e_c_mHa']
            a['promote']=bool(a['official']['lambda_eff']<=49 and (a['delta_mHa']>=1.5 or a['e_c_mHa']<=(11 if r==11 else 12.5)))
            if a['promote']:promote.append(a['receipt'])
            vals.append(a)
        for a in vals:
            a['pareto']=not any((b['e_c_mHa']<=a['e_c_mHa'] and b['official']['lambda_eff']<=a['official']['lambda_eff'] and
                (b['e_c_mHa']<a['e_c_mHa'] or b['official']['lambda_eff']<a['official']['lambda_eff'])) for b in vals)
            rows.append(a)
            print(r,a['beta'],round(a['e_c_mHa'],5),round(a['official']['lambda_eff'],6),round(a['copy_tax'],6),a['pareto'],a['promote'])
    out=dict(runs=runs,rows=rows,promote=promote,wall_s=sum(a['wall_s'] for a in runs),status_tag='VERIFIED',
        rule='At least 1.5 mHa below the matched beta 1e-5 control or the requested absolute threshold, lambda_eff at most 49.',
        projection='PROJECTED only. 3817 + 15*(H16-93) CCX per pass. No continuous vector state is a submitted angle table.')
    (HERE/'gate95.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('promote',promote,'trainer seconds',out['wall_s'])
    return out
if __name__=='__main__':gate()
