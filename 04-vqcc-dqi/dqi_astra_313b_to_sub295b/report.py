# SPDX-License-Identifier: Apache-2.0
"""Generate the comparison, width-conditional accounting, chart, and release report."""
from pathlib import Path
import math,json,csv,hashlib,statistics,sys
ROOT=Path(__file__).resolve().parent
R=ROOT/'receipts'
D=R/'candidate'
F=ROOT/'fusion/local'
mean=statistics.mean
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,r):p.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def pct(x):return f'{100*x:.4f}%'
def b(x):return f'{x/1e9:,.6f}B'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def points():
    ds=[load(D/f'engine-{i}.json') for i in range(6)]
    official=[load(D/f'official-{i}.json') for i in range(3)]
    run=load(D/'verifier-run-0-1-2.json')
    res=load(ROOT/'dqi.resources.json')
    assert run['circuit_sha256']==res['sha256']==sha(ROOT/'dqi.kmb')
    assert run['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert run['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    assert len(set(m['salt']for m in ds))==6
    for i,r in enumerate(ds):
        assert r['status']=='PASS' and r['num_qubits']==889 and r['verified_shots']==102400
        assert r['circuit_sha256']==res['sha256']
        assert math.isclose(r['score'],r['repetition_factor']*889**2*r['toffoli_count'],abs_tol=1e-4,rel_tol=1e-15)
        if i<3:
            assert run['draws'][i]['salt']==r['salt']
            for key in ('status','verified_shots','score','value_errors','phase_errors','num_qubits','toffoli_count','repetition_factor','circuit_sha256'):
                assert official[i][key]==r[key],(i,key)
    return ds,official,res
def aggregate(rows):
    return dict(shots=sum(r['verified_shots']for r in rows),value=sum(r['value_errors']for r in rows),phase=sum(r['phase_errors']for r in rows),
                mean_T=mean(r['toffoli_count']for r in rows),mean_score=mean(r['score']for r in rows),mean_R=mean(r['repetition_factor']for r in rows))
def widths(ds,r0,stats):
    rows=[]
    for plan in load(F/'widths.json'):
        q=plan['Q'];s=plan['toffolis_saved']
        optimistic=s+(5*(stats['narrow_deferred']+stats['retained_narrow']) if q>=894 else 0)
        def price(j):return mean((r['toffoli_count']-j)*q*q*r['repetition_factor'] for r in ds)
        rows.append(dict(Q=q,retained=s,model_cost=price(s),optimistic_saving=optimistic,optimistic_cost=price(optimistic),
                  strict_zero_error_max_T_304_51=math.ceil(304.51e9/q**2/r0)-1,
                  strict_zero_error_max_T_295=math.ceil(295e9/q**2/r0)-1))
    assert [r['Q']for r in rows]==list(range(889,906))
    assert min(rows,key=lambda x:x['optimistic_cost'])['Q']==889
    with (ROOT/'widths.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    return rows
def chart(ds,ctrl,results,width):
    coords=[(s['salt']or'Default',s['score']/1e9)for s in ds]
    divs=''
    for i,(name,score) in enumerate(coords):
        d=(score-312.5)/2*100
        divs+=f'<div class="row"><span>{name}</span><div class="rail"><i style="width:{d:.3f}%;background:var(--chart-{1 if i<3 else 3})"></i></div><b>{score:.3f}</b></div>'
    ref=(ctrl['score']/1e9-312.5)/2*100
    html="""<!doctype html><html lang="en"><meta charset="UTF-8"><style>
    *{box-sizing:border-box}body{font-family:var(--font-sans);margin:0;color:var(--foreground)}
    header{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;font-size:14px}header b{font-size:20px;letter-spacing:-.03em}
    .row,.axis{display:grid;grid-template-columns:112px minmax(0,1fr) 65px;align-items:center;gap:8px;font-size:12px}
    .row{height:30px}.row b,.axis{text-align:right;font-family:var(--font-mono);font-size:12px;font-weight:500}
    .rail{height:12px;background:var(--secondary);position:relative;border-radius:3px}
    .rail:after{content:'';position:absolute;left:REF%;border-left:1.5px dashed var(--foreground);height:30px;top:-9px}
    .rail i{display:block;height:100%;border-radius:3px}.axis section{display:flex;justify-content:space-between}
    .axis{margin:12px 0 6px}.note,.axis,header span{color:var(--muted-foreground)}.note{font-size:12px;line-height:1.55;margin-top:12px}
    .key{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
    @media(max-width:480px){.row,.axis{grid-template-columns:92px minmax(0,1fr) 55px;gap:4px;font-size:11px}.row b{font-size:11px}}
    </style><header><b>Six independent draws</b><span>Cost in billions · lower is better</span></header>
    <div class="axis"><span></span><section><span>312.5</span><span>313.5</span><span>314.5</span></section></div>
    ROWS<div class="note"><span class="key" style="background:var(--chart-1)"></span>Google and engine &nbsp;&nbsp;
    <span class="key" style="background:var(--chart-3)"></span>Engine only &nbsp;&nbsp;┊ Hybrid default 313.778B<br>
    The sixth draw had one value failure. The six-draw mean is <strong>MEAN</strong>. Each draw used 102,400 shots. The separate 304.51B target falls below the plotted range.</div></html>"""
    (ROOT/'scores.html').write_text(html.replace('REF',str(ref)).replace('ROWS',divs).replace('MEAN',b(results['mean_score'])),encoding='utf-8')
def main():
    ds,off,res=points()
    old=load(R/'control.archived.json');ref=load(R/'reference.archived.json')
    sweep=load(D/'sweep.json');replay=load(D/'paired.json');stats=load(ROOT/'fusion/fusion_counts.json')
    assert old['value_errors']==old['phase_errors']==0
    assert replay['sha256']==res['sha256'] and replay['prior_bad_passed']
    assert replay['failures']==[52373]
    zero=old['repetition_factor'];q=889
    widths_data=widths(ds,zero,stats)
    ca,oa=aggregate(ds),aggregate(off)
    default=off[0]
    assert ca['shots']==sweep['shots'] and oa['shots']==307200
    orbits=load(R/'orbits.json')
    assert orbits['sha256']==res['sha256'] and len(orbits['panels'])==8
    for p in orbits['panels']:assert p['distinct_rotations']==256
    gates=[]
    for target in (313.778,304.51,295.0):
        cutoff=target*1e9/q**2/zero
        gates.append(dict(target_B=target,strict_zero_error_max_mean_T=cutoff,
             strict_integer_reduction=max(0,math.floor(default['toffoli_count']-cutoff)+1),default_pass=default['score']<target*1e9))
    summary=dict(sha256=res['sha256'],Q=res['Q'],static=res['static_T'],ops=res['ops'],official=oa,engine=ca,
       engine_rate_upper95=sweep['upper95'],empirical_R=ca['mean_R'],default=default['score'],gates=gates,replay=replay,
       cost_delta=default['score']-old['score'],T_delta=default['toffoli_count']-old['toffoli_count'],sample_ratio=ref['score']/default['score'],
       optimal_planned_width=min(widths_data,key=lambda x:x['model_cost'])['Q'])
    save(ROOT/'results.json',summary)
    chart(ds,old,ca,widths_data)
    lines=['# DQI phase lift at 889 qubits','',
       f"The unmodified Google verifier measured **{b(default['score'])}** on the default draw, down from {b(old['score'])} for Hybrid. That saves **{-summary['T_delta']:,.3f} executed Toffoli-like gates per shot** at the same width and zero failures. The resource ratio to the archived Google sample is {summary['sample_ratio']:.4f}×. The supplied 304.51B and 295B targets remain unmet. No submission was made.",'',
       f"The three official draws averaged **{b(oa['mean_score'])}** with {oa['value']} value and {oa['phase']} phase errors in 307,200 shots. The six-draw engine estimate was **{b(ca['mean_score'])}** with {ca['value']} value and {ca['phase']} phase errors in 614,400 shots. The first three draws are shared. Counting them twice would overstate the evidence.",'',
       f"[dqi.kmb](dqi.kmb) has {res['ops']:,} instructions and {res['static_T']:,} static Toffoli-like gates. Its SHA-256 is \x60{res['sha256']}\x60. [Source](source.zip) · [Rebuild](REBUILD.md) · [Method](METHOD.md) · [Evidence](evidence.zip) · [Verifier identity](receipts/candidate/verifier-run-0-1-2.json).",'',
       '## Cost by salt','', '| Draw | Verification | Value | Phase | Executed T | Cost |','|---|---|---:|---:|---:|---:|']
    for i,m in enumerate(ds):
        proof=f'[Engine](receipts/candidate/engine-{i}.json)'
        if i<3:proof+=f' and [Google](receipts/candidate/official-{i}.json)'
        lines.append(f"| {m['salt'] or 'Default'} | {proof} | {m['value_errors']} | {m['phase_errors']} | {m['toffoli_count']:,.3f} | {b(m['score'])} |")
    lines+=['','## Exceptional inputs','',
      f"On a [shared 102,400-shot replay](receipts/candidate/paired.json), the previous failure at shot 11,900 passed. Shot 52,373 failed instead. The total is still one. In the independent sweep shot 14,521 of lift-holdout-E failed. The raw failure rate was {1e6*sweep['observed_rate']:.3f} per million. The pooled one-sided 95% upper limit is {1e6*sweep['upper95']:.3f} per million under independent sampling. This is separate from the competition's per-draw penalty at δ = 2⁻¹²⁸. The private salt is unknown.",'',
      'The original 11,900 case and paired 52,373 case acquired a repeated quadratic in the padded locator. Both failed the last quadratic conversion step. The holdout at 14,521 has all 32 true roots and a square-free locator, but its third converter step divides by a zero residue. [Locator reconstruction](receipts/locator_causes.json) identifies the affected factors. The repeat panel found failures only at shift 184 for the holdout and shift 1 for the paired case.','',
      'The first six fixtures failed on the original decoder. The last two were discovered after relabeling. The repeat panel covers all 256 cyclic shifts of each fixture and uses new simulator seeds. Its stopping rule depends on coverage. It adds no official draws. [Panel counts](receipts/orbits.json) · [Original pivot analysis](receipts/heads.json) · [New holdout](receipts/holdout_trace.json) · [New paired failure](receipts/paired_trace.json).','',
      '| Fixture | Weight | Repeats | Distinct rotations with a failure | Value errors | Phase errors |','|---|---:|---:|---:|---:|---:|']
    for label,m in zip(['Original 11,900','Legacy 1','Legacy 2','Legacy 3','Legacy 4','Legacy 5','Holdout 14,521','Paired 52,373'],orbits['panels']):
        count=sum(bool(a+b) for a,b in zip(m['value_by_rotation'],m['phase_by_rotation']))
        lines.append(f"| {label} | {m['weight']} | {m['shots']:,} | {count} | {m['value_errors']} | {m['phase_errors']} |")
    lines+=['','## Resource accounting','',
       f"The phase lift replaced 40 pairs of products and saved 560 gates before postprocessing. [Source counters](fusion/fusion_counts.json) and the [gate ledger](dqi.resources.json) record the other stages. The exact bounded scan retained 47 products, merged four and retained six more. A final adjacent measurement removed one more gate. See the [planning receipt](fusion/local/result.json) and [last edit](fusion/local/admission.json).",'',
       f"The [17-width sweep](widths.csv) minimizes estimated cost at **889**. The empirical mean repetition factor is {ca['mean_R']:.12f}. The estimate uses the mean of the six products Q² T_j R_j. Extra widths are conditional schedules, without fresh simulations or a claim of global optimality. At Q = 889, starting with the default draw's T and holding zero failures, the strict targets need at least {gates[1]['strict_integer_reduction']:,} and {gates[2]['strict_integer_reduction']:,} fewer gates per shot, respectively.",'',
       'The code preserves the original arithmetic approximation on rare singular cases. The cyclic relabeling spreads the risk for a fixed input. Uniform random rotation preserves the official sampling distribution, so this run does not establish a lower population error rate.']
    if (R/'rebuild.json').is_file():
        rebuilt=load(R/'rebuild.json')
        assert rebuilt['dqi.kmb']['identical'] and rebuilt['dqi.kmb']['release_rebuild']==res['sha256']
        lines+=['','## Reproduction','','The [independent extraction](receipts/rebuild.json) regenerated identical circuit hashes at all five checkpoints. The [archive audit](receipts/source-audit.json) includes nested source packs. The [release comparison](receipts/release_delta.json) separates post-build diagnostic edits from the tested compiler files.']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
