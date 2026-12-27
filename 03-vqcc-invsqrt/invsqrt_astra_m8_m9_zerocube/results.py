# SPDX-License-Identifier: Apache-2.0
"""Package the independently measured and projected scores. No historical binaries are read."""
from archive import *
optional=['cr9n','dd9n']
profiles=profiles+[t for t in optional if (root/t/'vqk.json').is_file() and (root/t/'vqk.json').stat().st_size>100]
import csv
from collections import defaultdict
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8',newline='\n')
def mdtable(head,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']+['---:']*(len(head)-1),*rows])
def stage(d):
    out=defaultdict(float)
    for s,i,p,f,b in d['stages']:
        k='MAIN' if s.startswith(('BM','MAIN')) else 'HO' if s.startswith(('FIVE','HO','REC','LIFT')) else s.split('_')[0] if s.startswith('DIV') else s
        out[k]+=f+b
    assert abs(sum(out.values())-d['estimate'])<1e-8
    return dict(out)
def collect():
    records={};files=[]
    old=['invsqrt_astra_m6_q35_m5_q34/q34','invsqrt_astra_m6_q35_m5_q34/q35','invsqrt_astra_q36_68k_to_sub57k/output']
    for i,rel in enumerate(old,5):
        d=root.parent/rel
        v=read(d/'vqk.json')
        b=read(d/'build.json')
        assert v['status']=='PASS' and v['failed_shots']==0 and v['verified_shots']==3133452
        records[f'prior{i}']=dict(origin=str(d/'vqk.json'),measured_here=False,m=i,method='CR',field=24,scale_bits=3,
            expected_T=[2386,1887,1567][i-5],Crot=v['rotation_count']*.25*v['rotation_t_each'],stage=stage(b),vqk=v)
    for tag in profiles:
        folder=root/tag
        sp=read(root/'analysis'/(tag+'.json'))
        b=read(folder/'build.json');v=read(folder/'vqk.json')
        assert v['status']=='PASS' and v['failed_shots']==0 and v['verified_shots']==3133452 and v['run']['threads']==2
        assert v['circuit_sha256']==sha(folder/'invsqrt.kmb')==b['kmb_sha256']
        assert b['kmx_sha256']==sha(folder/'invsqrt.kmx') and b['raw_sha256']==sha(folder/'parent.kmx')
        assert v['num_qubits']==b['Q']==b['peak'] and v['min_margin_units']==sp['angles']['margin']
        assert abs(b['expected_toffoli']-v['toffoli_count'])<.1
        assert abs(sp['angles']['charge']-.25*v['rotation_count']*v['rotation_t_each'])<1e-8
        assert v['t_count']==b['direct_T'] and v['rotation_count']==33
        assert abs(v['score']-v['num_qubits']*(v['toffoli_count']+sp['angles']['charge']+.25*v['t_count']))<1e-6
        m,cr=sp['s'][:2]
        records[tag]=dict(origin=tag+'/vqk.json',measured_here=True,m=m,method='CR' if cr else 'DD',field=sp.get('W',24),scale_bits=3 if any(sp['code']) else 4,
            expected_T=b['expected_toffoli'],Crot=sp['angles']['charge'],expected_score=b['score_estimate'],stage=stage(b),affine_rewrites=len(b['affine_rewrites']),vqk=v)
        files+=[folder/x for x in ['invsqrt.kmb','invsqrt.kmx','parent.kmx','build.json','vqk.json']]
        if (folder/'repro.json').exists():files.append(folder/'repro.json')
    winner=min(profiles,key=lambda t:records[t]['vqk']['score'])
    assert winner=='cr8n'
    w=records[winner];v=w['vqk']
    native={}
    for tag in optional:
        p=root/tag
        b=read(p/'build.json');s=read(p/'native_check.json')
        assert s['failures']==0 and s['n']==3133452 and s['restored'] and s['clean_scratch']
        assert s['kmx_sha256']==sha(p/'invsqrt.kmx')==b['kmx_sha256']
        assert b['kmb_sha256']==sha(p/'invsqrt.kmb')
        native[tag]=dict(expected_score=b['score_estimate'],Q=b['Q'],native=s,stage=stage(b),expected_T=b['expected_toffoli'],affine_rewrites=len(b['affine_rewrites']))
        files.append(p/'native_check.json')
        if tag not in profiles:files.extend(p/f for f in ['invsqrt.kmb','invsqrt.kmx','parent.kmx','build.json'])
    files.extend([root/'analysis/native9.py',root/'analysis/wsl_optional.txt'])
    audits=['cr8n','cr8u','dd8u','cr9n','dd9n','cr9','dd9','cr10u','dd10u','dd8n','cr10n','dd10n']
    for tag in audits:
        a=read(root/'analysis'/(tag+'_audit.json'))
        assert a['LP'][0]['integral_margin']==(native[tag]['native']['min_margin_units'] if tag in native else records[tag]['vqk']['min_margin_units']) and a['LP'][1]['dual']['upper_floor']<0
        assert not any(e['conflicts'] for e in a['fields'].values())
        files.append(root/'analysis'/(tag+'_audit.json'))
    folds=['cr8u','dd8u','cr9','dd9','cr10u','dd10u']
    nar=read(root/'analysis/narrow_budgets.json')
    assert len(nar)==18 and all(k['checked_rows']==384 for k in nar.values())
    uniform=[]
    for tag in folds:
        for W in range(21,25):
            d=nar[f'{tag}_w{W}'] if W<24 else read(root/tag/'build.json')
            s=stage(d)
            r=records[tag]
            a=read(root/'analysis'/(tag+'_audit.json'))
            q=d['Q'];assert q==r['m']+W+5
            uniform.append(dict(tag=tag,m=r['m'],method=r['method'],field=W,peak=q,scale_bits=3,carry_wires=2,conflicts=a['fields'][str(W)]['conflicts'],
                **s,T_before_rewrite=d['estimate'],Crot=r['Crot'],direct_T=4,projected_score=q*(d['estimate']+r['Crot']+1),
                compiled_samples=384 if W<24 else 3133452,vqk=r['vqk']['score'] if W==24 else None))
    with open(root/'widths.csv','w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=uniform[0].keys());writer.writeheader();writer.writerows(uniform)
    h=read(root/winner/'measurement_proof.json');a=read(root/winner/'affine_proof.json')
    o=read(root/winner/'alloutcome.json');rc=read(root/'rebuild.json')
    assert h['kmx_sha256']==a['kmx_sha256']==sha(root/winner/'invsqrt.kmx') and h['domain']==3133452 and h['residual_sign_coefficients']==0
    assert o['verdict']=='EQUIVALENT_ON_ACTIVATING_SAMPLES' and o['n_rows']==3133452 and not o['targets_skipped'] and not o['uncovered_targets']
    assert o['parent']==sha(root/winner/'parent.kmx')[:12] and o['child']==h['kmx_sha256'][:12]
    assert rc['archive']==sha(root/'source.zip') and rc['checks'][winner]['invsqrt.kmb']==v['circuit_sha256']
    files.extend(root/winner/x for x in ['affine_proof.json','measurement_proof.json','alloutcome.json'])
    files.extend(root/'analysis'/x for x in ['formula_check.json','residuals.json','small_ho.json','narrow_budgets.json'])
    stats=read(root/'analysis/residuals.json')
    dump(root/'results.json',dict(winner=winner,records=records,native_checks=native,threshold=62965.17,official_receipts=[],submitted=False,widths=uniform))
    short=['prior5','prior6','prior7','cr8n','cr9n' if 'cr9n' in profiles else 'cr9','cr10n']
    records={**native,**records}
    def row(tag):
        r=records[tag];z=r['vqk'];isnew=r['measured_here']
        return [r['m'],r['method'],f'[{tag}]({tag}/vqk.json)' if isnew else 'prior',r['field'],r['scale_bits'],z['num_qubits'],f"{z['toffoli_count']:,.6f}",f"{r['Crot']:.4f}",f"{z['score']:,.6f}"]
    def full(tags):
        return mdtable(['m','Method','Build','Field','Scale','Q','Mean Toffolis','Crot','vqk'],[row(t) for t in tags])
    stages=['NORM','ROOT','CENTRE','DIV1','DIV2','FOLD_K','HO','MAIN','END']
    counts=mdtable(['Build']+stages+['Affine saved','T'],[[t]+[f"{records[t]['stage'].get(j,0):g}" for j in stages]+[records[t].get('affine_rewrites',14),records[t]['expected_T']] for t in ['prior7','cr8n','dd8n','cr9n','dd9n','cr9','cr9p','dd9','cr10n','dd10n','cr8u','dd8u','cr10u','dd10u','cr6q35','cr6q34','test23']])
    terms=mdtable(['m','Method','Max abs(ε)','Max abs(u)','u² term','u³ term','u⁴ term'],
        [[m,c,stats[str(m)]['abs_epsilon'],stats[str(m)][c]['abs_u']]+[f"{stats[str(m)][c][str(j)]['weighted']:.9g}" for j in [2,3,4]] for m in (8,9,10) for c in ('CR','DD')])
    angle=[]
    for t in ['cr8n','dd8n','cr9n','dd9n','cr10n','dd10n',*folds]:
        aa=read(root/'analysis'/(t+'_audit.json'));p,q=aa['LP']
        angle.append([f'[{t}](analysis/{t}_audit.json)',p['integral_margin'],p['dual']['upper_floor'],f"{p['charge']:.6f}",q['dual']['upper_floor']])
    widths=mdtable(['Build','W21 · Q/T','W22 · Q/T','W23 · Q/T','W24 · Q/T'],[[t]+[f"{r['peak']} / {r['T_before_rewrite']:.10g}" for r in uniform if r['tag']==t] for t in folds])
    cost=mdtable(['Target','Allowed T at Q38','Decrease from 1502'],[[f'{z:,.2f}',f'{z/38-w["Crot"]-1:,.3f}',f'{1503+w["Crot"]-z/38:,.3f}'] for z in [62965.17,58597.44,57500.,54500.]])
    report=f"""# What happens when the inverse-square-root divisor grows

**The best new circuit scored {v['score']:,.6f} at m=8 and 38 qubits.** Its 33 rotations cost {w['Crot']:.6f} Toffoli equivalents. All {len(profiles)} newly measured builds passed every legal x with zero failures. Each vqk receipt used n_p=10, relative tolerance 2⁻²⁴, one shot per input and two threads. The best new score is {v['score']-62965.17:,.2f} above the 62,965.17 certification gate. No official three-salt run was triggered and nothing was uploaded.

[Winner KMB](cr8n/invsqrt.kmb) · [KMX](cr8n/invsqrt.kmx) · [Source](source.zip) · [Rebuild](rebuild.json) · [All measured scores](results.json) · [Width ledger](widths.csv) · [Reproduction](BUILD.md)

## Best measured score by divisor in these source families

{full(short)}

The first three rows reproduce the earlier local vqk JSON receipts. Their source paths and hashes are preserved in results.json. The 62,965.17 gate and 58,597.44 target came from the task. Neither is a measurement of a circuit in this sweep. Direct-division builds did not win at any new divisor.

## Why the score turned upward

The m=8 continued-root square emits no cubic gates. Relative to the m=7 control it saves 66.75 expected Toffolis in the correction. ROOT and CENTRE together cost 20 more and MAIN costs 46.25 more. Those increases absorb all but half a Toffoli of the correction saving. The cheaper scale handling and extra affine rewrites bring the full count down by 65. The two additional wires and higher rotation price still increase the score by {v['score']-records['prior7']['vqk']['score']:,.2f}.

The winning high-order stage uses a 9-bit low field, a single carry, and the original high slice's parity in the output low bit. Its correction spans 0 through 511. Keeping the four scale bits removes classification and reversal. The Q37 variant moves class coding to the two lowest bits after the correction. Its net score is {records['cr8u']['vqk']['score']:,.2f}. All affected x lie in 1 through 63. For example, the Q37 continued-root encoding changes the worst margin in that small set to at least 26,376,089,393 units, leaving the global minimum of 7,276,405 untouched.

At m=8 direct division saves 56.5 Toffolis in the first divider against the natural-scale continued root. DIV2 costs 21.5 more and the high-order correction costs 104.5 more. At m=10 the continued-root correction reaches 44 Toffolis while its MAIN already costs 591.125.

{counts}

CR continues the root and DD divides the centered residual by d. Both directions and residue replays are included. Columns up to END precede the whole-circuit substitutions. T is the expected Toffoli count after those substitutions. The score formula is Q × (T + Crot + direct T gates / 4). The four-residue router uses four direct T gates, adding 1 equivalent. The m=6 reflection control uses one direct T gate, adding 0.25.

{cost}

## Normalization and approximation

Normalize with n=x·4ᵏ in [2²⁰,2²²), q=floor(sqrt(n)/2^(10−m)), d=2q+1, a=2^(9−m)d, δ=n−a², ε=δ/a². At m=10 the residual is represented as 4n−d². The center forms n−q(q+1)−1 and appends two ones. The interval bound 1/(2^(m+1)+1) applies to the root offset. CR uses u=(a−sqrt(n))/a, DD uses u=−ε/2. Their quadratic, cubic and quartic coefficients are respectively (1,1,1) and (3/2,5/2,35/8). The last three columns are term magnitudes in tolerance units. [Exact rational extrema, raw powers and witnesses](analysis/residuals.json) cover every input.

{terms}

Omitting a cubic gate consumes a nonzero fraction of tolerance. The end-to-end phase test determines whether this is acceptable. The tested four-bit magnitude squares at m=9 and the zero- and two-level corrections at m=10 all gave negative rational LP upper bounds, even allowing a free intercept. [Low-resolution screens](analysis/small_ho.json) give the cuts, sample values and witnesses. Other quantizers can behave differently.

### Why the direct shortcut still needs divisor information

A numerator computed only from δ/d followed by division by d cannot approximate the entire domain. For m=9, x=1,051,650 and x=3,131,130 are in the same scale class. They have d=1025 and d=1769 respectively and both give δ/d=1. The required normalized numerators are sqrt(1025/1026) and sqrt(1769/1770). Their gap is about 3,438 tolerance units. Any square of the shared scalar is still identical. The direct path needs u=−δ/(2a²), which has another divisor factor. physics.py checks the disjoint relative-error intervals by exact squaring at all m. This excludes the specified divisor-blind shortcut only. Fusing the dependence on d into another stage would be a different construction.

## Width and rotation tests

All 24 combinations of two methods, three values of m and four field widths gave **zero conflicts** on the full divisor plus current top-bit key for consecutive sign differences and exit. Some absolute-sign keys conflict. The individual counts are in each audit. With three scale bits and two clean MAIN carries the measured compiler peak is m+W+5. The following entries are qubits and expected Toffolis before affine rewriting. The LP basis stays fixed across field widths for each row.

{widths}

The 21–23-bit ledger uses generated Boolean polynomials and a controlled-increment fallback where a carry schedule cannot fit. All 18 narrower schedules were emitted and checked against the recurrence on 384 inputs each. Their costs apply to these specific implementations. Better Boolean synthesis could reduce them. The separate [all-input comparison at W23](test23/vqk.json) reached {records['test23']['vqk']['score']:,.2f} for the natural-scale m=8 circuit. The m=6 W23 Q34 fallback is especially costly because only two scratch wires remain in its correction. It uses 4,300 Toffolis in HO_LOW alone. The extra wire at Q35 restores the compact schedule. These results explain why a conflict-free table by itself gives no score guarantee.

{mdtable(['Basis','33 margin','33 upper floor','33 Crot','32 upper floor'],angle)}

All margins use integer units of 2⁻⁶⁴ turn. The active-row rational witnesses bound the tested linear charts. The 33-signal prices use actual feasible rounded angles. The rounded 33-signal solutions are within two units of their integer upper bounds. In the 32-signal test the lowest rotation was removed and a free intercept was allowed. Each negative upper bound excludes this deletion in the tested chart. No 32-signal price is assigned.

## All fresh receipts

{full(sorted(profiles,key=lambda k:records[k]['vqk']['score']))}

## Additional m=9 checks

The two additional natural-scale m=9 circuits use 39 qubits. Independent native QHDL simulation with seeded measurement outcomes verified every x for [continued root](cr9n/native_check.json) and [direct division](dd9n/native_check.json). Both restored the input and cleared scratch. Their expected scores from the emitted schedules are {native['cr9n']['expected_score']:,.2f} and {native['dd9n']['expected_score']:,.2f}. The table above includes only builds with successful vqk receipts. {('The shared WSL service returned E_UNEXPECTED on the extra runs. These native checks are not vqk receipts.' if any(t not in profiles for t in optional) else 'Both extra runs also have vqk receipts.')}

## Verification and provenance

* [All-input receipt](cr8n/vqk.json) reports worst error {v['worst_error_over_tolerance']:.12f} of tolerance at x={v['worst_x']}. The minimum absolute margin is {v['min_margin_units']:,} units at x=51,996. The qubit register and binary were checked by Kickmix.
* [Affine proof](cr8n/affine_proof.json) verified {a['verified_affine_equalities']} substitutions, including {a['removed_by_measurement']} measurement erasures, on all 3,133,452 original rows.
* [Independent measurement proof](cr8n/measurement_proof.json) checked {h['measurements']} measurements in the generated grammar, including {h['conditional_intervals']} conditional intervals and {h['assignments_checked']} controller assignments. No residual sign coefficient remained. The fixed, unconditional sign is included in the integer phase.
* [QHDL alloutcome](cr8n/alloutcome.json) checked all x in disjoint batches. All {o['conditioned_targets']} activation targets were covered without a phase or data difference. This check samples outcomes. The sign-coefficient proof is separate.
* [Rebuild receipt](rebuild.json) binds a fresh source extraction to byte-identical KMX, KMB and build metadata. The archive excludes binary inputs and external per-input data. [Formula checks](analysis/formula_check.json) verify the inherited Boolean programs and the derived direct carry law.
* The one-shot validator and mathematical checks are local evidence. No official Google score or leaderboard claim is made.

Winner KMB SHA-256 `{v['circuit_sha256']}`.
"""
    (root/'README.md').write_text(report,encoding='utf-8',newline='\n')
    files.extend(root/x for x in ['results.json','widths.csv','source.zip','README.md','BUILD.md','NOTICE','LICENSE','rebuild.json','comparison.html'])
    files.append(root/'results.py')
    pack(root/'evidence.zip',files)
    files.append(root/'evidence.zip')
    (root/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(root).as_posix()}\n' for f in sorted(files)),newline='\n')
    print(winner,v['score'],len(files),sha(root/'source.zip'),sha(root/'evidence.zip'))
if __name__=='__main__':collect()
