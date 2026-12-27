# SPDX-License-Identifier: Apache-2.0
"""Derive the human-readable report and chart only from saved receipts."""
from pathlib import Path
import math, json, statistics, hashlib, csv
from prepare import sha,ROOT

def load(rel):
    return json.loads((ROOT/rel).read_text())

def make():
    selection=load('selection.json')
    best=selection['selected']
    stem='receipts/'+best['name']+'/'
    official=load(stem+'official-0.json')
    raw=load('receipts/raw/smoke.json')
    wide=load('receipts/wide/smoke.json')
    salts=[load(stem+'engine-'+str(i)+'.json') for i in range(3)]
    ctrl=load(stem+'sweep.json')
    ref=load('receipts/reference.archived.json')
    rep=load('widths.json')
    score=official['score']
    q=official['num_qubits']
    m=official['toffoli_count']
    r=official['repetition_factor']
    speed=ref['score']/score
    h=sha(ROOT/'dqi.kmb')
    assert official['status']=='PASS' and official['verified_shots']==102400 and official['value_errors']==official['phase_errors']==0
    assert h==official['circuit_sha256']==ctrl['sha256']
    assert all(v['circuit_sha256']==h and v['verified_shots']==102400 for v in salts)
    assert all(official[k]==salts[0][k] for k in ('score','num_qubits','toffoli_count','value_errors','phase_errors','effective_error_rate','repetition_factor'))
    assert math.isclose(score,r*q*q*m,rel_tol=1e-14)
    stat=load(Path(best['file']).with_suffix('.resources.json'))
    assert stat['static_T']==official['max_toffoli_count']
    change=load('fusion/lowering.json')
    measured=best['name']=='measured'
    compare=[]
    for name in ('fusion59','measured'):
        a=load('receipts/'+name+'/engine-0.json')
        e=ROOT/'receipts'/name/'sweep.json'
        compare.append(dict(variant=name,mean_T=a['toffoli_count'],default_score=a['score'],
            default_errors=a['value_errors']+a['phase_errors'],three_draw_mean=load(e)['mean_cost'] if e.exists() else None))
    mean=ctrl['mean_cost']
    price=[x['score']for x in salts]
    errs=ctrl['errors']
    data=dict(verified=official,speedup_vs_archived_sample=speed,reference_score=ref['score'],
        multi_salt=ctrl,full_draw_stdev=statistics.stdev(price),low=min(price),high=max(price),
        alternatives=compare,post_pass=change,selected_artifact='dqi.kmb',
        strict_gates={str(s):score<s*1e9 for s in (317.51,304.51,290)},gap_T_to_304_51=m-rep['score_target_304510'],
        native_peak=stat['emitter_peak'],resources=stat,source_only=True,submitted=False)
    (ROOT/'results.json').write_text(json.dumps(data,indent=2))
    names=['Default','fusion-proof-A','fusion-proof-B']
    rows='\n'.join(f"| {n} | {x['value_errors']} | {x['phase_errors']} | {x['toffoli_count']:.9f} | {x['score']/1e9:.9f} |" for n,x in zip(names,salts))
    comp='\n'.join(f"| {x['variant']} | {x['default_errors']} | {x['default_score']/1e9:.9f} | "+(f"{x['three_draw_mean']/1e9:.9f}" if x['three_draw_mean'] is not None else 'Not eligible')+" |" for x in compare)
    doc=f"""# Local DQI verification for RS(4095, 4025)

The selected [decoder](dqi.kmb) scored **{score:,.3f}** on the unmodified [Google default verification]({stem}official-0.json). It beat 317.51B by {(317.51-score/1e9):.6f}B. It missed 304.51B by {(score/1e9-304.51):.6f}B and missed 290B. This is a local result. No leaderboard submission was made.

| Measurement | Result |
|---|---:|
| Q | {q} |
| Executed mean T | {m} |
| Static Toffoli-like gates | {stat['static_T']:,} |
| Repetition multiplier | {r} |
| Upper failure bound at δ = 2⁻¹²⁸ | {official['effective_error_rate']} |
| Value failures, including dirty ancillas | 0 / 102,400 |
| Phase failures | 0 / 102,400 |
| Resource ratio vs archived [sample receipt](receipts/reference.archived.json) | {speed:.9f}× |

SHA-256 `{h}`

The [verifier identity]({stem}verifier-run-0.json) records the exact Google Python file and Kickmix extension. Google checked all syndrome and ancilla qubits and the phase. The resource ratio divides {ref['score']:,.2f} by the measured score. It does not measure CPU time or a Kaggle competition score.

## Sensitivity to the draw

Each Rust prescreen used 102,400 shots. The Google and Rust default runs cover the same shots. The independent total therefore counts the default once.

| Draw | Value failures | Phase failures | Mean T | Score in billions |
|---|---:|---:|---:|---:|
{rows}

The [three-draw mean]({stem}sweep.json) was {mean/1e9:.9f}B, with {errs:,} observed failures in {ctrl['shots']:,} shots ({ctrl['observed_rate']:.9%}). The observed score range was {min(price)/1e9:.9f}B to {max(price)/1e9:.9f}B. These estimates are based on three draws. Exceptional pivot and low-weight cases remain possible.

## Selection

| Source variant | Default failures | Default cost in billions | Three-draw mean in billions |
|---|---:|---:|---:|
{comp}

Both variants retain 52 products, remove four more shared products, and specialize two converter calls to 59 gates. The measured variant also moves a terminal HMR and replaces one CCX by a conditioned CZ. The [selection record](selection.json) requires zero default failures, then prefers a lower three-draw mean. Only the winning file is copied to the root. The [Apache-2.0 source kit](source.zip) generates both variants. A fresh extraction passed the pre-emission checks and a post-compiler fixture. The extraction test stopped at the native launcher, so it did not confirm a second full build.

The [width study](widths.csv) gives a minimum at 889 for these schedules. The 895-qubit circuit cut {rep['static_889']-rep['static_895']} static gates against the 889-qubit control. Its [short check](receipts/wide/smoke.json) had {wide['phase_errors']+wide['value_errors']} failures in {wide['verified_shots']:,} shots. At 895 the width penalty requires {rep['rows'][6]['break_even_total']:,.1f} fewer mean gates at fixed R. Other budgets have planner estimates only. No global optimum is asserted.

The 59-gate reciprocal uses 24 helpers, 19 HMR measurements and 99 CZ operations. The 61-gate version uses 18 helpers, 15 HMR measurements and 90 CZ operations. Only the raw correction bits avoid measurements.

At Q = {q} and zero failures, beating 304.51B would require fewer than {rep['score_target_304510']:,.4f} gates per shot, a further reduction greater than {m-rep['score_target_304510']:,.4f}. The [method and rebuild notes](METHOD.md) describe all substitutions and exclusions, including the 948-qubit six-point interpolation schedule and the restricted trace products. The [evidence archive](evidence.zip) collects test receipts and source digests.
"""
    (ROOT/'README.md').write_text(doc,encoding='utf-8')
    from show import chart
    chart(data,rep)
    paths=['dqi.kmb','README.md','METHOD.md','results.json','selection.json','widths.csv','widths.json','resources.html','LICENSE','NOTICE','provenance.json',stem+'official-0.json',stem+'sweep.json']
    if (ROOT/'source.zip').exists():paths.append('source.zip')
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{sha(ROOT/p)}  {p}\n'for p in paths))
    print(score,speed,h)
if __name__=='__main__':make()
