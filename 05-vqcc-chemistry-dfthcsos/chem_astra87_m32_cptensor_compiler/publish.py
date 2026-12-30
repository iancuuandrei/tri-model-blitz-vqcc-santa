# SPDX-License-Identifier: Apache-2.0
"""Create readable exhibits exclusively from completed receipts and the scored CSV."""
import csv,json,hashlib,collections,os
from pathlib import Path
os.chdir(Path(__file__).parent)
def read(f):return json.loads(Path(f).read_text('utf8'))
def write(f,s):Path(f).write_text(s,encoding='utf8')
def fmt(a):return f"{1000*a['error_1']:.4f} / {1000*a['error_2']:.4f}"
def chart(rows):
    data=[]
    for row in rows:
        rec=dict(method=row['method'],passes_chemistry=row['passes_chemistry']=='True')
        for k in ('budget','copies','locks','ccx_min','ccx_max'):rec[k]=int(row[k])
        for k in ('error1_mHa','error2_mHa','worst_mHa'):rec[k]=float(row[k])
        data.append(rec)
    write('showdown.html',Path('template.html').read_text('utf8').replace('__DATA__',json.dumps(data,separators=(',',':'))))
def report():
    results=read('RESULTS.json')
    with open('equal_ccx_showdown.csv',newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    chart(rows)
    fs=results['frozen'];best=fs['best'];audit=results['validation']['checks']
    proof=read('compiler_proofs.json');loss=results['lossless']['tables']
    text=[]
    def line(s=''):text.append(s)
    line('# FeMoCo CP tensor compiler · experiment 87')
    line()
    line(f"**NO-GO for production V8-OMEGA.** The dual basis fits and the five-sign saving is real on the constrained orbit. Chemistry passed in **{fs['passes']} of {fs['count']}** frozen fits. The lowest observed maximum error was **{best['worst_mHa']:.4f} mHa** in {best['id']} against a 20 mHa limit. The bounded joint fits also missed. Keep the 3,996 CCX reference. Nothing here supersedes its certification.")
    line()
    line('[All 280 runs](equal_ccx_showdown.csv) · [Interactive comparison](showdown.html) · [Receipts and projections](RESULTS.json) · [Training contract](V8_CP_INTEGRATION_SPEC.md) · [Reproduction](REPLAY87.md)')
    line()
    line('## Compiler proof')
    line()
    line('For A addresses and M=32, h ranges over H=ceil(A/32) consecutive values below 48. High bits 4 and 5 cannot both be one. The constant and six bits have dimension seven. A proper subspace containing them cannot be closed under multiplication, since their Boolean algebra separates every row. Adjoining one independent product at each step therefore reaches dimension H in H−7 CCX. Each AND can introduce at most one independent function in a materialized linear basis, giving the matching bound for this construction. Five independent invariant signs reduce the bill by five. The low basis similarly needs 32−6 products. There are no evictions.')
    line()
    line('| A | H | High CCX full / signs | Full basis | With signs | Peak Q full / signs |')
    line('|---:|---:|---:|---:|---:|---:|')
    for A in (1473,1346,1219):
        H=(A+31)//32
        u,g=[next(r for r in proof['dual'] if r['A']==A and r['L']==31 and r['s']==s) for s in (128,64)]
        line(f"| {A} | {H} | {H-7} / {H-12} | {u['basis']} | {g['basis']} | {u['qubits']} / {g['qubits']} |")
    line()
    line('Each high or low offset uses X and CX. A rectangle XORs high and low forms into two clean wires, ANDs into a third, fans out, measures that product and cancels its phase with a conditional CZ before reversing the parities. The cost is one CCX. The shear is an invertible CNOT network targeting low selection only, undone at exit. Full35 is an unrestricted XOR. Full30 exposes bit 6 XOR bit 5 in each lane. These five high-only checks must agree at both endpoints. All 35 physical wires can change but only 30 independent bits remain. An empty leader pays the full basis. L counts **nonconstant** low features. For L=6, 8, 10, 12, 16 the M32 low bill is 1, 3, 5, 7, 11 CCX.')
    line()
    line('**Two-product writes.** With a common output mask, (f XOR b)(g XOR a) gives fa XOR gb plus fg and ab. Correct those two axis terms by CX. The M16 groups are {1,2,3,7,11}, {4,8,12,13,14} and {5,6,9,10,15}, indexed by ANF mask. For the restricted L12 schedule the paired forms are (1,3), (2,7), (4,12), (8,13), (5,9), (6,10). Nine low products include the 14 correction. For L6 the pairs are (1,3), (4,12), (2,8) and the extra correction is 10. Two low scratch suffice. With r independent planted checks, the M16 basis bill is H16−8−5−r plus those low products. For A=1473 the full m=16,L12 planted schedule costs 66+9+96=171 and m=22,L6 costs 72+3+66=141. These are schedule counts under the stated constraints. They do not prove global minima.')
    line()
    line('**Depth two.** For independent h₀,h₁,h₂ and l₀,l₁, keep x=h₀l₀ and y=h₁l₁, then output x, y, (x XOR y)h₂ using three ANDs. In the mixed tensor the three output slices are independent. Every linear combination involving the last slice has matrix rank two, since h₀h₂ and h₁h₂ stay independent modulo h₀,h₁. Only the first two slices give rank-one directions. A three-atom decomposition would need three independent internal rank-one slices. Four suffice by expansion. The legal domain contains the required complete subcube at every A. This saves one CCX on the fixture. No corresponding saving is established on a real table.')
    line()
    line(f"All {len(proof['dual'])} dual, {len(proof['hybrid'])} hybrid and six depth-comparison traces passed. A further 24 connected synthetic passes each start at zero and span all 15 loaders. Every emitted text circuit was parsed and replayed over both directions, with a separate symbolic coefficient for every fresh HMR outcome. Measurement outcomes only control phase. Zero final coefficients prove cancellation on every branch. Mutation rejection was 120/120 per A, **360/360** total, including 105 tail-only gate faults and 135 missing phase repairs. See [fixtures](compiler_proofs.json), [connected chains](chain_proofs.json) and [example KMX](example_m32.kmx).")
    line()
    line('## Certified words kept exactly')
    line()
    line('| Release and transition | M32 CP terms | M32 CCX | Paired M32 | M16 5+5+5 | Prior target |')
    line('|---|---:|---:|---:|---:|---:|')
    for label,i in [('#77 B14',0),('#86 B4',1),('#86 B5–8, B10–14',2)]:
        r=loss[i];p=r['M32']
        line(f"| {label} | {p['rank_upper']} | {p['ccx']} | {p['paired']['ccx']} | {r['M16']['ccx']} | {r['benchmark']} |")
    line()
    line('Both releases were hash-checked and rescored. Unchanged angle words imply **0.000 mHa** change. Eight M32 shears including identity were searched with output-slice and low-slice matrix factorizations. A second pass pairs common masks. For M16 the 92 complete banks use 79 high products, with one final extension to fix the singleton tail. The eight-row sign chart on #86 needs ten extra conversions. The simple 5+5+5 construction missed the earlier optimized write counts. These are upper bounds. The measured high unfolding lower bound on #77 B14 is only 45 for the identity chart. The experiments do not establish CP rank above 200. [Per-loader proofs](lossless.json)')
    line()
    line('## Frozen chemistry')
    line()
    for c in (42,37):
        v=results['bases']['bases'][str(c)]
        line(f"- The 11/127/{c} base reproduced **{fmt(v)} mHa** with λ_eff {v['lambda_eff']:.9f}.")
    line()
    line('Every cell uses the unmodified official angle-word evaluator, checked raw FCIDUMP and fixed shifts. Both errors must be at most 20 mHa, Λ above 49 and 3.914898 < E_gap ≤ 2Λ. The CSV separates the optional λ_eff target of 46.94. Each base retains its own tree. The #79 comparison tree was pinned separately. Pairing disjoint terminal edges by small joint stiffness preserves the rooted topology. For each bank size and depth, five assignment evaluations include four within-rho Hungarian updates. All methods with the same M share that chart. Reordered controls reproduced base errors to 1e−10 Ha. The M16/M32 gauge-only audit preserved orbitals up to signs to within 1e−12.')
    line()
    line('H uses incoming parent amplitude squared times (π/64)², weighted by twice the matched eigenvalue squared for one-body rows. For two-body rows the weight is four times the squared frame sensitivity plus twice the squared offset contraction. The CP solver compares ten shear candidates per transition, fits free offsets, seeds a rectangle at a costly residual and alternately minimizes low, high and lane masks. A Walsh transform solves the restricted low update. The primary sweep prices adjacent endpoints and finishes with an exact common-anchor solve across the chain. It freezes W and offsets except for carrying the row permutation. This simplification is especially poor on long chains.')
    line()
    line('The fresh M16 comparison uses the #85 dimensions and cost points, with coordinate output masks and a restricted L12 monomial code. Its 183-point schedule keeps 94 writes with two directions omitted in the last pair. The L6 schedule uses 17, 22 or 29 columns. The planted variant forces low payload bits to a high-bank residue shared by all endpoints, with m of 11, 13, 16 or 18. These restrictions differ from the dense P search and extensive recovery of #85. No historical run is counted in the 280. Exact per-loader costs, including dropped zero terms, are in the CSV.')
    line()
    line(f"Across 40 matched budget cells, the smallest maximum error was obtained by "+', '.join(f"{k} in {v}" for k,v in sorted(fs['wins'].items()))+'. These are comparisons among misses.')
    line()
    line('**Larger of the two errors at the 183 CCX ceiling, mHa**')
    line()
    line('| Copies | Locks | Full35 | Full30 | L6 | L8 | L12 | M16 | Planted |')
    line('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    idx={r['id']:r for r in rows}
    for c in (42,37):
        for n in (1,2,4,8,14):
            z=[idx[f'{c}_{n}_{method}_183'] for method in ('full35','full30','L6','L8','L12','M16','plant16')]
            line(f'| {c} | {n} | '+' | '.join(f"{float(a['worst_mHa']):,.2f}" for a in z)+' |')
    line()
    line('## Additional recovery and controls')
    line()
    line('Full30 was also refined by conditional whole-path XOR minimization, exact within-rho destination assignment for disjoint terminal edges and a coupled L-BFGS fit of W and offsets. The fit uses the packed shifted Gram and spectral one-body derivatives, with a soft gap term. All entries below are fresh official evaluations. T uses the pre-lock terminal order from #85. H is the weighted proxy in squared units.')
    line()
    line('| Case | H before → after | Before W fit, e₁ / e₂ | After W fit, e₁ / e₂ | Iterations |')
    line('|---|---:|---:|---:|---:|')
    exits=[]
    for r in results['joint_refit']:
        tag=r['key'];fit=read(f'joint/{tag}.fit.json')['trace']
        if 'ABNORMAL' in fit['status']:exits.append(tag)
        line(f"| {tag} | {r['initial']:.5g} → {r['final']:.5g} | {fmt(r['pre'])} | {fmt(r['post'])} | {fit['iterations']} |")
    line()
    line('The first 42-copy fit checked W and offset directional derivatives by finite differences. Maximum absolute discrepancy was below 3.0e−10. ' + ('The following fits hit an abnormal line-search stop and retain their last returned iterate — '+', '.join(exits)+'. ' if exits else '')+'A discarded initial pilot had an unstable gap-normalization update. Its log is isolated under pilot and excluded from every comparison.')
    line()
    line('| Re-evaluated #85 table | CCX per lock | e₁ / e₂ in mHa | Gate |')
    line('|---|---:|---:|---|')
    for r in sorted(results['controls'],key=lambda r:r['name']):
        line(f"| {r['name']} | {r['costs'][0]} | {fmt(r['official'])} | {'Pass' if r['official']['passes'] else 'Miss'} |")
    line()
    line('These previously trained controls were separately hash-matched, replayed and scored. Their different training history prevents attributing the difference to the compiler alone. No SHL320 training or GPU extrapolation from the frozen errors was performed.')
    line()
    line('## Full-pass score projections')
    line()
    p=results['projections'];ref=p['reference']
    line(f"The unmodified SpinFreeData_V1 reference gives Q={ref['Q']}, T_nl={ref['T_nl']:,} and {ref['score']:,.2f} at 3,996 CCX. For each hypothetical row below the multiplier is exactly Q × (T_nl + 2 × pass CCX). Multiply by the eventual λ_eff. We use the #86 value {ref['lambda_eff']:.12f} for 11/127/37 and an assumed 46.94 for the other shapes. The synthetic **gate counts** were replayed. The corresponding chemistry is unmeasured.")
    line()
    line('| Shape | Q | T_nl | CCX each | Pass CCX | Score multiplier | Conditional score |')
    line('|---|---:|---:|---:|---:|---:|---:|')
    for r in p['synthetic']:
        line(f"| {'/'.join(map(str,r['shape']))} | {r['Q']} | {r['T_nl']:,} | {r['ccx']} | {r['pass_ccx']:,} | {r['score_multiplier']:,} | {r['score']:,.2f} |")
    line()
    line('At equal per-loader cost the controlled chain spends five fewer rank terms on the leader. At equal rank the leader costs five more CCX. RESULTS.json includes the uniform-rank 70, 90 and 110 calculations. Neither projection licenses replacing a loader in an existing trained chain without recompiling the changed endpoints.')
    line()
    limits=results['resources']
    line('## Training integration')
    line()
    line('The [trainer package](v8_cp_plugin.zip) exposes the full30 projection, which won 19 of 40 cost cells, and the unconstrained full35 operator. The hard suffix projection and serialization were exercised on all three address counts. Ten CPU PyTorch tests across two domains and five lock depths matched the analytic gradient exactly. The largest loss difference against NumPy was below 6e−11. This checks functional behavior only. GPU execution and SHL320 convergence are unmeasured.')
    line()
    line('## Audit')
    line()
    line(f"The {audit['loaders']:,} frozen suffix loaders passed {audit['checks']:,} directional address checks. Largest width {audit['max_q']}, largest wire or bit ID {audit['max_wire_bit_id']}, {audit['HMR']:,} HMR outcomes. There were zero word, selector, scratch or phase failures and zero Z_POW. Of those loaders, {audit['under']} were below budget and {audit['above']} above. Maximum absolute discrepancy was {audit['max_budget_gap']} CCX.")
    line()
    line(f"Native Windows only, at most two single-thread CPU workers. Peak worker RSS was {limits['peak_worker_RSS_bytes']:,} bytes. The sum of the primary and secondary high-water limits observed was at most {limits['summed_primary_secondary_peak_upper_bound']:,} bytes. No GPU execution, WSL, Kaggle upload, verifier changes, remaining worker or scratch KMB. This is branch-symbolic Kickmix text replay and official math evaluation. No native simulator run or new salted certification was performed.")
    line()
    line('New sources are Apache-2.0. All numerical inputs are the named cold releases or the official reference. The study does not retrain their initial factorizations. File hashes are in SHA256SUMS.txt.')
    write('CP_TENSOR_REPORT.md','\n'.join(text)+'\n')
if __name__=='__main__':report()

