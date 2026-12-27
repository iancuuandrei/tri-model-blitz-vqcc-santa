# SPDX-License-Identifier: Apache-2.0
"""Collate the two variants with status and scope attached to each estimate."""
from pathlib import Path
import math,json,statistics,hashlib,shutil,os
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def compact(r):
    return {k:r.get(k) for k in ['status','num_qubits','verified_shots','value_errors','phase_errors','toffoli_count','max_toffoli_count','effective_error_rate','repetition_factor','score','circuit_sha256']}
def summarize(name):
    d=root/name
    receipts=root/'receipts'/name
    c=root/(d/'post_0_8.done').read_text().strip()
    identity=sha(c)
    info=read(c.with_suffix('.resources.json'))
    assert identity==info['sha256']
    certs=[]
    prescreens=[]
    for tier,rows in [('official',certs),('engine',prescreens)]:
        for i,salt in enumerate(['','hybrid-proof-A','hybrid-proof-B']):
            file=receipts/f'{tier}-{i}.json'
            if not file.exists():continue
            r=compact(read(file))
            assert r['circuit_sha256']==identity and r['status']=='PASS'
            assert r['verified_shots']==102400 and r['num_qubits']==info['Q']
            assert r['max_toffoli_count']==info['static_T']
            assert math.isclose(r['score'],r['repetition_factor']*info['Q']**2*r['toffoli_count'],abs_tol=.001)
            rows.append(dict(salt=salt,**r))
    if certs and prescreens:
        for official in certs:
            idx=next((x for x in prescreens if x['salt']==official['salt']),None)
            if idx:assert official==idx
    smp=receipts/'stages.json'
    if smp.exists():
        r=read(smp)
        assert r['sha256']==identity
        if r['shots']==102400 and certs:assert r['mean_T']==certs[0]['toffoli_count']
        for recorded,counter in zip(r['stages'],info['stages'],strict=True):
            for key in ('stage','start','stop','peak','static_T','conditional_T'):
                assert recorded[key]==counter[key]
            counter.update(executed_T=recorded['executed_T'],charged_sum=recorded['charged_sum'])
        info['stage_shots']=r['shots']
    totals=dict(shots=sum(e['verified_shots'] for e in certs),
                errors=sum(e['value_errors']+e['phase_errors'] for e in certs),
                mean_score=statistics.mean(e['score'] for e in certs) if certs else None)
    if len(certs)==3 and len(prescreens)==3:
        sweep=read(receipts/'sweep.json')
        assert totals['mean_score']==sweep['mean_cost'] and totals['errors']==sweep['errors']
        totals['pooled_upper95']=sweep['upper95']
    return dict(name=name,file=c.relative_to(root).as_posix(),sha=identity,static=info['static_T'],Q=info['Q'],
        ops=info['ops'],stages=info['stages'],stage_shots=info.get('stage_shots'),official=certs,engine=prescreens,
        official_summary=totals,qhdl=info.get('qhdl'),google_stage_envelope=info.get('google_stage_envelope'),
        sweep=read(c.parent/'sweep_minimum.json'),forecast=read(receipts/'prediction.json') if (receipts/'prediction.json').exists() else None)
def tables(summary):
    results=[]
    for s in summary:
        for tier in ['official','engine']:
            for e in s[tier]:
                salt=e['salt'] or 'Default'
                results.append(f"| {s['name']} | {tier} | {salt} | {e['value_errors']} | {e['phase_errors']} | {e['toffoli_count']:,.3f} | {e['score']/1e9:,.6f} |")
    return '\n'.join(results)
def main():
    variants=[summarize(n) for n in ('hybrid','early') if (root/n/'post_0_8.done').exists()]
    qualified=[v for v in variants if v['official'] and v['official'][0]['salt']=='']
    assert qualified
    def key(v):
        r=v['official'][0]
        return (bool(r['value_errors']+r['phase_errors']),r['score'])
    best=min(qualified,key=key)
    receipt=best['official'][0]
    cost=receipt['score']
    mean=receipt['toffoli_count']
    q=best['Q']
    factor=receipt['repetition_factor']
    clean=read(root/'scoring.json')['repetition_k0_to_k6'][0]
    hit=not (receipt['value_errors'] or receipt['phase_errors'])
    proof=root/'receipts'/best['name']
    file=root/best['file']
    dest=root/'dqi.kmb'
    if not dest.exists() or sha(dest)!=best['sha']:
        shutil.copyfile(file,dest)
    assert sha(dest)==best['sha']
    data=dict(chosen=best['name'],selection='Minimum default-salt official score among zero-failure members, with zero failures preferred over a pass with failures.',
        official=receipt,Q2T=q*q*mean,thresholds={str(x):dict(passed=bool(hit and cost<x*1e9),zero_error_T_exclusive=x*1e9/(q*q*clean)) for x in [317.51,304.51,250,216.41]},
        # Reference is historical and never loaded as an input circuit.
        factor_vs_archived_sample=24439463583672.93/cost,controls=read(root/'scoring.json')['examples'],
        variants=variants,static_retention_sweep=read(root/'hybrid/post_0_8/sweep_minimum.json'))
    post=read(file.parent/'post.json')
    remaining=post['retention']['duplicate_pairs']-post['retention']['hosted']
    data['residual_reuse']=dict(optimistic_additional_T=remaining,score_if_all_free_at_889=(mean-remaining)*q*q*clean,
        assumption='All duplicate pairs could be retained without changing width or other charges, including any overlaps with merge savings.')
    controls=[]
    paired=root/'receipts/paired-1/rank.json'
    if paired.exists():
        rec=read(paired)
        data['paired_rank']={k:rec[k] for k in ['N','paired_agreement','delta_t','delta_t_se','precondition_verdict','draw_set']}
        controls.append(f"The [fixed-input comparison](receipts/paired-1/rank.json) measured an early-minus-hybrid difference of {rec['delta_t']:+,.3f} T across {rec['N']} paired batches. The engine found {rec['paired_agreement']['disagreements_total']} disagreements. The upstream precondition verdict was `{rec['precondition_verdict']}`. The run used one anchor draw and 256 shots per batch. The generic schedule string in the upstream report refers to the 48-draw default.")
    cross=root/'receipts/cross-draw.json'
    if cross.exists():
        rec=read(cross)
        data['cross_draw']={k:v for k,v in rec.items() if k!='charges_by_batch'}
        text1='The sets of failing shots differed.'
        if rec['same_failure_locations']:
            failures=rec['errors_zero_based']['hybrid']
            if not failures['value'] and not failures['phase']:
                text1='Both circuits passed all replayed inputs.'
            elif len(failures['value'])==1 and not failures['phase']:
                text1=f"Both circuits failed the value check at zero-based shot index {failures['value'][0]:,}. There were no phase failures. This establishes that the selected circuit can fail outside its three official draws."
            else:text1='The failing shots were identical.'
        controls.append(f"On a separate [replay of the early default input](receipts/cross-draw.json), the Rust engine used the same 102,400 shots on both circuits. {text1} The mean gate difference was {rec['early_minus_hybrid_T']['mean']:+,.4f}. This diagnostic deliberately fixes the input and carries no official score.")
    (root/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    rows=[]
    hist=read(root/'receipts/archived_controls.json') if (root/'receipts/archived_controls.json').exists() else None
    norm_line= (f"At zero failures and the archived m4 mean T, the same formula gives {hist['m4']['at_zero_failures']/1e9:.6f}B. The [archived controls](receipts/archived_controls.json) are separate from the live runs." if hist else '')
    for st in best['stages']:
        extra=f" | {st['executed_T']:,.4f}" if 'executed_T' in st else ''
        rows.append(f"| {st['stage'].replace('_',' ')} | {st['entry']} | {st['peak']} | {st.get('qhdl_peak','—')} | {st['exit']} | {st['static_T']:,} | {st['conditional_T']:,}"+extra+' |')
    h=' | Mean T' if best['stage_shots'] else ''
    bar='---:|' if best['stage_shots'] else ''
    sample=(f"Mean charges come from {best['stage_shots']:,} shots replayed through Kickmix at the stage boundaries." if best['stage_shots'] else '')
    metrics=[]
    for v in variants:
        cert=v['official_summary']
        if 'pooled_upper95' in cert:
            metrics.append(f"- The unmodified official verifier found {cert['errors']} failures across {cert['shots']:,} shots on {v['name']}. Its three-salt mean score was {cert['mean_score']/1e9:.6f}B. The pooled one-sided 95% Clopper–Pearson upper bound is {cert['pooled_upper95']*1e6:.3f} failures per million under independent sampling. This descriptive interval ignores selection and is separate from the competition penalty.")
        if len(v['engine'])==3:
            er=sum(x['value_errors']+x['phase_errors'] for x in v['engine'])
            av=statistics.mean(x['score'] for x in v['engine'])
            metrics.append(f"- The {v['name']} Rust sweep observed {er} {'failure' if er==1 else 'failures'} in 307,200 shots. The three-draw mean was {av/1e9:.6f}B.")
    crossing=304.51e9/(q*q*clean)
    gap=(mean-crossing)
    alternate=''
    if len(variants)==2:
        alternate='The early variant moved the change of coordinates from node 7 to node 6, saving 28 gates in each direction. Its 333,672 static gates are 12 below the published m4 count. Both post-passes checked that the entire section from the terminal input through its return was byte-identical across the two source builds before applying the same edits. See the [transfer receipt](early/post_0_8/post.json).'
    text=f"""# DQI local verification

The selected member is [dqi.kmb](dqi.kmb), SHA-256 `{best['sha']}`. The [official receipt](receipts/{best['name']}/official-0.json) used the standard 102,400 shots. It measured **{cost/1e9:.6f}B** at **{q} qubits** with mean **{mean:,.4f} Toffoli-like gates**, {receipt['value_errors']} value failures and {receipt['phase_errors']} phase failures. The repetition multiplier was {factor:.12f}. The archived Google sample scored 24,439.463584B, giving a {24439463583672.93/cost:.3f}× resource ratio. No Kaggle score is claimed.

The strict 317.51B gate {'passed' if hit and cost<317.51e9 else 'was missed'}. The 304.51B and 250B gates were missed. At this width, 304.51B requires a zero-error mean under {crossing:,.4f}, a remaining reduction of more than {gap:,.4f} gates per shot.

## Verification by artifact and salt

Each row represents 102,400 shots. A matching Rust run and official run use the same shots for that artifact and salt, so those rows must not be added as independent trials. Each file determines its own random draw. The Rust engine checks two sampled batches against the competition sampler on the first draw. The official verifier and Kickmix are byte-checked against the host hashes. The selection prefers a zero-failure default-salt official run and then minimizes its measured cost.

| Member | Verifier | Salt | Value errors | Phase errors | Mean T | Score in billions |
|---|---|---|---:|---:|---:|---:|
{tables(variants)}

{chr(10).join(metrics)}

Three draws cannot establish universal correctness or a private-salt expectation. This family retains the upstream approximate treatment of rare degenerate cases. Generator variations affect the artifact hash, so small differences across independent draws require caution.

{alternate}

{(chr(10)*2).join(controls)}

## Selected circuit by stage

Source peak is the maximum live allocation the native builder reported in that stage. QHDL peak comes from the reset-separated intervals on the final circuit, allowing register gaps. Conditional T counts gates carrying a classical guard or lying below a condition block. Those gates are included in static T. {sample} Total static T is {best['static']:,} over {best['ops']:,} instructions.

| Stage | Entry | Source peak | QHDL peak | Exit | Static T | Conditional T{h} |
|---|---:|---:|---:|---:|---:|---:|{bar}
{chr(10).join(rows)}

The 17-coefficient coupled border costs 1,218 gates per direction. The two applications saved 420 before cleanup. Replacing the two recovered m4 kernels cost 464 extra gates in the first member. The retained-products pass removed 52 gates and the AND merge removed four. All four measure-out sites identified by QHDL had already been handled by the retained-products pass. Its measure-first scan found no additional unguarded savings inside the stages.

Relative to the published m4 333,684 static gates, this artifact has a net change of {best['static']-333684:+,}. The archived m4 draw had three value errors. {norm_line} The lower observed cost relative to that draw comes from the failure penalty. It does not show lower expected cost.

## Width and score

The [planner sweep](hybrid/post_0_8/sweep.csv) evaluates 52 distinct budgets on the hybrid member with zero through 51 extra wires. The minimum prior to gate merging is 889 qubits and 333,732 static gates. Increasing to 890 saved 92 more gates, too few to offset the quadratic width charge. QHDL's reset-aware interval analysis also reaches a lower bound of 889 for the raw schedule. Budgets 885 through 888 remain infeasible for this allocation. No proof covers other schedules. The [interactive chart](resources.html) plots the static cost and the [gate limits](gate_limits.csv) use the exact official repetition factor for fixed failure counts.

The [alternate sweep](early/post_0_8/sweep.csv) also minimized the planned static cost at 889 qubits, with 333,676 gates before merging. The [hybrid forecast](receipts/hybrid/predicted.csv) and [early forecast](receipts/early/predicted.csv) use dqi_fast_rank with the three observed failure counts for each member. They hold conditional charges and merge savings fixed. With these assumptions, the [integer bound](receipts/hybrid/width-proof.json) shows that the cost increases at each of the 51 width increments, even if all conditional gates are free. Only Q = 889 was simulated.

At this width, retaining even all {remaining:,} remaining duplicate pairs for free would yield {data['residual_reuse']['score_if_all_free_at_889']/1e9:.6f}B on the selected draw. This estimate ignores feasibility and possible overlap with merge savings.

At zero failures, 900² × 315,398 × R gives 304.334146B. For 930² × 210,045 × R the score is 216.413811B. Neither point is a compiled member in this run.

## Reproduction and credits

The [method](METHOD.md) explains the circuit, tests and scope. The [source archive](source.zip) contains the generator snapshot with upstream attribution and no compiled circuit. The [rebuild guide](REBUILD.md) lists the host inputs and Linux commands. Use a fresh extraction. The [evidence archive](evidence.zip) contains the verification receipts, resource ledgers and recorded measurements. The [SHA-256 manifest](SHA256SUMS.txt) covers the selected circuit, source and individual result files.

Syed Asad Ali is the original builder. See [NOTICE](NOTICE), [source pins](provenance.json) and [the upstream acknowledgements](notices/m4.CREDITS.md). All new source is Apache-2.0. Upstream identifies a CC BY 4.0 mathematical seed behind its rank-62 witness. Neither recovered v13 table is shipped in this source kit. No official verifier was edited and no circuit was uploaded.
"""
    (root/'README.md').write_text(text,encoding='utf-8')
    print(best['name'],best['sha'],cost)
if __name__=='__main__':main()
