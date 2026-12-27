# SPDX-License-Identifier: Apache-2.0
"""Build a report and a consistent machine-readable ledger from signed-off local checks."""
import json,math,hashlib
from pathlib import Path
from package import targets,sha
def load(p):return json.loads(Path(p).read_text())
def group(nm):
    if nm in ('NORM','ROOT','CENTRE'):return 'Front'
    if nm.startswith('DIV'):return nm.split('_')[0]
    if nm.startswith('MAIN'):return 'MAIN'
    if nm in ('FOLD_K','END'):return nm
    return 'HO'
rows={};files=[]
for j in targets:
    sub=Path(j)
    b=load(sub/'build.json');v=load(sub/'vqk.json');a=load(sub/'angle_proof_check.json')
    z=load(sub/'domain.json');q=load(sub/'measurement_proof.json');sp=load('analysis/plan'+b['variant']+'.json')
    assert b['kmx_sha256']==sha(sub/'invsqrt.kmx')==a['sha256']==q['kmx_sha256']
    assert b['kmb_sha256']==sha(sub/'invsqrt.kmb')==v['circuit_sha256']==z['hash']
    assert v['verified_shots']==q['domain']==z['N']==3133452 and v['status']=='PASS' and v['failed_shots']==0
    assert a['all_33_excluded'] and v['min_margin_units']==a['margin_floor']==z['margin']
    assert z['phase_errors']==0 and abs(z['expected_toffoli']-v['toffoli_count'])<.1
    assert z['expected_toffoli']==b['estimate']==sum(row[3]+row[4] for row in b['stages'])
    assert abs(z['charged_synthesis']-v['rotation_t_each']*v['rotation_count']/4)<1e-8
    groups={}
    for nm,live,peak,f,r in b['stages']:
        cat=group(nm);groups[cat]=groups.get(cat,0)+f+r
    gaps={}
    for limit in [62965,58597.44,57500,54000]:
        maxcost=limit/b['Q']-z['charged_synthesis']-.25
        gaps[str(limit)]=dict(delta_score=v['score']-limit,expected_toffoli_budget=maxcost,expected_toffoli_excess=b['estimate']-maxcost)
    rows[j]=dict(circuit=b['variant'],Q=b['Q'],expected=b['estimate'],groups=groups,
                 stages=b['stages'],endpoint=b['endpoint'],validator=v,carry=z['carry'],actual_extrema=z['extrema'],head=z['widths'],
                 signs=q,phase_optimization=a,rotation_equivalent=z['charged_synthesis'],gaps=gaps)
res=load('analysis/residuals.json')
price=load('analysis/direct5_price.json')
dd5=sum(f+r for n,_,_,f,r in price['stage_counts'] if group(n)=='HO')
result=dict(builds=rows,mathematics=res,dd5_screen=dict(s=price['s'],L=price['L'],guard=price['g'],arithmetic_stages=price['stage_counts'],HO=dd5,
  LP_free_offset=[{k:t[k] for k in ['nrot','margin','upper']} for t in price['trials']]),official_runs=0,uploaded=False)
Path('results.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
out=[];put=out.append
put('# Short-divisor inverse square root at 35 and 34 qubits\n')
put('**Best all-input vqk score of 74,334.22 on 35 qubits.** Both widths work with a 24-bit field and two free carry wires at MAIN. The best result misses 58,597.44 by 15,736.78. The official three-salt condition was not reached. No submission was uploaded.\n')
put('## Measured results\n')
put('| Build | Q | Expected Toffolis | vqk mean | Rotation equivalent | vqk score | Gap to 58,597.44 |')
put('|---|---:|---:|---:|---:|---:|---:|')
for j,title in zip(targets,['Continued root m=6','Continued root m=5','Direct m=6']):
    v=rows[j]['validator'];g=rows[j]
    put(f"| [{title}]({j}/vqk.json) | {g['Q']} | {g['expected']:,.1f} | {v['toffoli_count']:,.6f} | {g['rotation_equivalent']:.6f} | {v['score']:,.6f} | {v['score']-58597.44:+,.6f} |")
put('\nEach row uses all 3,133,452 legal inputs with one shot per input and two threads. Every row has zero failures. Dynamic counts vary with measurement outcomes. Each score includes one direct T worth 0.25 Toffoli equivalents. The reference score is the one supplied in the task.\n')
put('## Where the gates went\n')
put('| Stage | m=6 continued | m=5 continued | m=6 direct |')
put('|---|---:|---:|---:|')
for groupname in rows['q35']['groups']:
    put('| '+groupname+' | '+' | '.join(f"{r['groups'][groupname]:,.1f}" for r in rows.values())+' |')
put('\nThe six-bit direct divider saves 164.5 Toffolis at DIV1 against the optimized continued-root version. Its higher-order correction costs 309 more. The five-bit continued root saves one qubit but increases the cost of the higher-order correction by '+str(rows['q34']['groups']['HO']-rows['q35']['groups']['HO'])+' Toffolis. This tradeoff dominates the shorter adders.\n')
put('The five-bit direct alternative with DIV1 cut 5, DIV2 cut 2, four output fractional bits in the scaled front end, L=8 and one correction guard bit was screened and rejected. The arithmetic model costs '+f'{dd5:,.1f}'+' Toffolis for HO alone. Its 33-signal LP upper estimate even with a free phase offset is '+f"{price['trials'][0]['upper']:,.2f}"+' units. The 32- and 31-signal tests were also negative. This is a result for the specified polynomial and cuts. There is no verified score for that alternative.\n')
put('### Cost required at the measured rotation prices\n')
put('| Goal | Q35 allowed Toffolis | Q35 reduction needed | Q34 allowed Toffolis | Q34 reduction needed |')
put('|---|---:|---:|---:|---:|')
for limit in [62965,58597.44,57500,54000]:
    vals=[]
    for j in ('q35','q34'):
        h=rows[j]['gaps'][str(limit)]
        vals.extend((h['expected_toffoli_budget'],h['expected_toffoli_excess']))
    put(f'| {limit:,} | '+' | '.join(f'{v:,.3f}' for v in vals)+' |')
put('\nAt fixed angles the best Q35 circuit needs a reduction of more than 449 expected Toffolis to beat 58,597.44. The complete correction in that build costs only 439. A record would require changes outside the correction too.\n')
put('## Exact normalization and residuals\n')
put('Let a = 2^(9−m) d and delta = n − a². The binomial series is in epsilon = delta / a². The factor 16 in the original ratio only normalizes the m=7 center. The largest literal and normalized ratios are positive and occur at the same x for each m.\n')
put('| m | Q range for the root | x | d | delta | Max abs(delta / (16 d²)) | Max abs(epsilon) |')
put('|---|---|---:|---:|---:|---:|---:|')
for m,z in res.items():
    a=z['eps']['extreme']
    put(f"| {m} | {z['root_range'][0]}–{z['root_range'][1]} | {a['x']:,} | {a['d']} | {a['delta']} | {z['delta_by_16d2']['extreme']['ratio']} | {a['ratio']} |")
put('\n| Method | m | Quadratic / tolerance | Cubic / tolerance | Quartic / tolerance | Fifth / tolerance |')
put('|---|---:|---:|---:|---:|---:|')
for m,z in res.items():
    for method in ('DD','CR'):
        put('| '+method+' | '+m+' | '+' | '.join(f"{z[method+str(i)]['tol_multiples']:.8f}" for i in range(2,6))+' |')
put('\nDD expands (1+epsilon)^(-1/2). CR uses the geometric series in (a−sqrt(n))/a, whose absolute maximum is 1/(2^(m+1)+1). These entries compare individual dimensionless terms with 2^-24. Full signed rational extrema, exact powers and weighted terms are in [residuals.json](analysis/residuals.json). The emitted arithmetic uses parity-polynomial coefficients and a separately verified carry lift.\n')
for j,title in zip(targets,['Q35 continued root','Q34 continued root','Q35 direct division']):
    r=rows[j];v=r['validator'];z=r['actual_extrema'];p=r['signs']
    put('## '+title+'\n')
    put('| Stage | Entry wires | Peak | Forward | Reverse |')
    put('|---|---:|---:|---:|---:|')
    for n,l,w,f,t in r['stages']:put(f'| {n} | {l} | {w} | {f:.1f} | {t:.1f} |')
    put('\nEndpoint subcosts are '+', '.join(k+' '+str(a) for k,a in r['endpoint'].items())+'.\n')
    put(f"Actual correction range {z['correction'][0]} through {z['correction'][1]}, first carry {z['carry'][0]} through {z['carry'][1]}. The lift proof covers {r['carry']['count']:,} even inputs with representable output, including values outside the actual front-end image.\n")
    put('The folded sign and exit tests on the divisor and top-bit keys give the following results. A conflict excludes that particular decision rule. An absence of conflicts establishes a truth table only. The 24-bit schedule was compiled and checked.\n')
    put('| Field | Implicit digits | Available work wires | Conflicting stage keys |')
    put('|---:|---:|---:|---:|')
    for w,vals in r['head'].items():
        put(f"| {w} | {vals['implicit']} | {vals['arithmetic_work_wires']} | {vals['conflicts']} |")
    put(f"\nThe [measurement proof]({j}/measurement_proof.json) checks {p['measurements']:,} measurements and {p['conditional_intervals']} classically controlled intervals. Independent outcomes enter as sign coefficients. Each conditional interval is checked in both branches, with internal outcomes settled locally and identical outgoing data. The fixed unconditional sign is included in the integer phase calculation.\n")
    put(f"The [rational certificate]({j}/angle_proof_check.json) proves the exact integer margin {v['min_margin_units']:,} in units of 2^-64 turns for these 33 rotation signals. Its bound permits a free constant and complements. A unimodular observation minor bounds modular wrapping. For each of the 33 signals, fixing its angle to either adjacent T-grid endpoint gives a negative bound. This rules out keeping only 32 or 31 of these observations. Different arithmetic and routing can change the basis. Worst tolerance use is {v['worst_error_over_tolerance']:.12f} at x={v['worst_x']:,}.\n")
    put('KMB SHA-256 `'+v['circuit_sha256']+'`\n')
put('## Reproduction\n')
put('See [BUILD.md](BUILD.md) and [the clean rebuild receipt](rebuild.json). The compiler generates both file formats directly. For each binary, Kickmix independently serialized the KMX to identical bytes. The deterministic source archive contains code and small coefficient, formula and scheduling files. All circuit files are excluded from it. The separate evidence package contains the three builds, raw receipts, arithmetic checks, rational witnesses and phase proofs. SHA256SUMS covers the outputs and archives.\n')
put('The optional research archive overlays the source tree. Its C++ accelerator is compiled on Windows with g++ -std=c++17 -O3 -march=native -shared -static-libgcc -static-libstdc++ -o sieve.dll sieve.cpp. The numerical fit needs SciPy and HiGHS, the Boolean search needs PySAT. The idealized screen files refer to an early variant retaining the extra first-division digits. The selected plan files and the domain reports define the implemented integer recurrences. The fast replay uses the same integer target units and a separate C++ implementation of the arithmetic.\n')
Path('README.md').write_text('\n'.join(out)+'\n',encoding='utf-8',newline='\n')
print(json.dumps({k:[r['expected'],r['groups'],r['validator']['score'],r['head']] for k,r in rows.items()},indent=2))

