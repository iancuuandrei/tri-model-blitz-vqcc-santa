# SPDX-License-Identifier: Apache-2.0
"""Record the actual continuation decision and distinguish a negative control from an optimized table."""
from ledger90 import *
def write():
    stages=[]
    for i,steps in enumerate([11000,23500,34000,45500,55500],1):
        p=Path(f'results/diag_runs_C_continuous_phase{i}.json')
        if not p.exists():continue
        row=read(p)
        assert row['sha256']==sha(f'runs/C/continuous/phase{i}/state.json')
        stages.append(dict(phase=i,steps=steps,e2_mHa=row['e2_mHa'],sha256=row['sha256'],receipt=p.as_posix()))
    final=read('results/diag_runs_C_continuous_gap_corrected.json')
    r=read('runs/C/continuous/report.json')
    assert r['accepted']==55500 and r['shape']==[9,127,48]
    assert len(stages)==5 and r['sha256']==stages[-1]['sha256']
    ec=final['e2_mHa']
    assert abs(ec-r['gap_corrected']['e_c_mHa'])<1e-8
    enabled=ec<=14.5
    lines=['## R9 admission and remaining scope','',
           '9/127/48 started with seed 42, pivoted Cholesky and 600 PSD steps. The solver ran 7,600 positive warm-up steps and 55,500 signed Block-Kronecker L-BFGS steps. The five stages tapered the flatness penalty. Only the last 10,000 signed steps used zero base and zero tangent weight.','',
           '| Signed steps | Continuous e₂ (mHa) |','|---:|---:|']
    for z in stages:
        lines.append(f"| {z['steps']:,} | [{z['e2_mHa']:.9f}]({z['receipt']}) |")
    lines+=[f"| After gap correction | [{ec:.9f}](results/diag_runs_C_continuous_gap_corrected.json) |",'']
    scope=dict(shape=[9,127,48],seed=42,admit=enabled,screen_threshold_mHa=14.5,stages=stages,gap_corrected_e_c_mHa=ec,phase5_sha256=r['sha256'],initial_PSD_steps=600,positive_warmup=7600,signed=55500)
    if not enabled:
        p=Path('runs/C/screen/candidates/direct/dfthc_math.json')
        v=read(p)
        a=v['official']
        assert not v['gate'] and not Path('runs/K/continuous/report.json').exists()
        lines+=[f"**R9 screening miss.** The gap-corrected continuous value exceeded 14.5 mHa by {ec-14.5:.6f} mHa. This closed the 9/127/48 locking and 48→45 continuation gate. It does not exclude other R9 fits.",'',
                f"The [7-bit nearest-grid control]({p.as_posix()}) gave e₁ = {a['error_1']*1000:.9f} mHa, e₂ = {a['error_2']*1000:.9f} mHa, Λ = {a['Lambda']:.9f}, gap = {a['E_gap']:.12f}, and λ_eff = {a['lambda_eff']:.9f}. It used the native tree and dual offsets without SHL or an endgame. This negative control measures direct rounding only.",'']
        scope.update(nearest_grid_receipt=p.as_posix(),optimized_grid=False,continuation=False)
    else:
        lines+=['The independently read continuous value cleared the 14.5 mHa admission gate. See the continuation results below.','']
    lines+=['The optional 11/127/36 bridge was left unmeasured because the mandatory GPU work exhausted the target window. The preparation model gives T_nl of 6,341 at that shape versus 6,439 at 11/127/37. That difference is shape arithmetic only.','']
    scope.update(bridge_measured=False,paragraphs=lines)
    save('conclusion90.json',scope)
if __name__=='__main__':write()

