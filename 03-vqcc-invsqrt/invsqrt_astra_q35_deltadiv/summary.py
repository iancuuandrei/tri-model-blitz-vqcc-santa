# SPDX-License-Identifier: Apache-2.0
"""Aggregate only complete, hash-bound official reports and self-check all other evidence."""
from generator import ROOT,sha,ENGINE_SHA,VERIFIER_SHA
from pathlib import Path
import json,statistics,math
from datetime import datetime,timezone

def load(path):return json.loads(path.read_text())
def component(m):
    p=ROOT/f'output/m{m}'
    kmb=sha(p/'invsqrt.kmb')
    kmx=sha(p/'invsqrt.kmx')
    b=load(p/'build.json')
    assert b['Q']==29+m and b['kmx_sha256']==kmx and b['kmb_sha256']==kmb
    for name in ['invsqrt.kmb','invsqrt.kmx','parent.kmx']:
        assert sha(p/name)==sha(ROOT/'rebuild'/p.name/name)
    v=load(p/'validate_12.json')
    assert v['kmx_sha256']==kmx and v['n']==3133452 and v['violations']==v['dirty']==0 and v['x_restored'] and v['scratch_clean']
    a=load(p/'alloutcome.json')
    assert a['child']==kmx[:12] and a['parent']==sha(p/'parent.kmx')[:12]
    assert a['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and not a['uncovered_targets'] and not a['targets_skipped']
    proof=load(p/'measurement_proof.json')
    assert proof['kmx_sha256']==kmx and proof['domain']==3133452
    angles=load(ROOT/f'angles/m{m}.json')
    assert angles[0]['margin']==v['min_margin'] and angles[0]['worst_error']==v['worst_ratio']
    checks=[]
    for i in range(3):
        q=p/'official'/f'verify_{i}.json'
        if not q.is_file():continue
        row=load(q)
        cmd=load(q.with_name(f'command_{i}.json'))
        assert row['circuit_sha256']==cmd['circuit_sha256']==kmb and row['status']=='PASS'
        assert cmd['engine_sha256']==ENGINE_SHA and cmd['verifier_sha256']==VERIFIER_SHA
        assert row['verified_shots']==200540928 and row['num_qubits']==29+m and row['rotation_count']==33
        assert row['worst_error_over_tolerance']==v['worst_ratio'] and row['worst_x']==v['worst_x']
        assert math.isclose(row['score'],(29+m)*(row['toffoli_count']+row['t_count']/4+angles[0]['synth']),rel_tol=1e-13)
        assert cmd['returncode']==0 and '--seed' not in cmd['cmd'] and cmd['salt']==cmd['cmd'][-1]
        checks.append(dict(salt=cmd['salt'],score=row['score'],toffolis=row['toffoli_count'],shots=row['verified_shots'],seconds=cmd['elapsed']))
    assert len(set(q['salt'] for q in checks))==len(checks)
    complete=len(checks)==3
    costs=[q['score'] for q in checks]
    result=dict(m=m,Q=29+m,kmb_sha256=kmb,kmx_sha256=kmx,byte_identical=True,
          angles=[dict(n=33-i,margin=r['margin'],violations=r['failures'],worst=r['worst_error'],charge=r.get('synth')) for i,r in enumerate(angles)],
          qhdl=v,measurements=proof['measurements'],repair_intervals=proof['conditional_intervals'],alloutcome=a['verdict'],
          activation_targets=a['conditioned_targets'],official=checks,complete=complete)
    if complete:
        result.update(score_mean=statistics.mean(costs),worst_score=max(costs),mean_toffolis=statistics.mean(q['toffolis'] for q in checks),
               total_shots=sum(q['shots'] for q in checks),beats_58597_44=max(costs)<58597.44,beats_62994=max(costs)<62994)
    return result
if __name__=='__main__':
    data=[component(i) for i in (6,5)]
    out=dict(complete=all(v['complete'] for v in data),entries=data)
    (ROOT/'REPORT.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
