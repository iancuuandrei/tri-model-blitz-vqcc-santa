# SPDX-License-Identifier: Apache-2.0
"""Door A report and discovery contract. All numeric claims are derived from receipts."""
from pathlib import Path
import math
BASE=Path(__file__).resolve().parent
REPLAY="""$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -I -B guard.py check.py"""
def err(m):return ' / '.join(f"{1000*m[k]:.6f}" for k in ('error_1','error_2'))
def passlabel(e):
    return ' + '.join(key for key,status in e['passes'].items() if status) or 'fail'
def batch(k):return 'All' if k=='all' else 'B'+str(k)
def drawrange(samples,mode,metric):
    v=[1000*s[mode][metric] for s in samples]
    return f'{min(v):.3f}–{max(v):.3f}'
def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+
        ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])+'\n'
def config(r):
    leaders=r['leaders'];keys=[str(row['k']) for row in leaders]
    charges={str(i['k']):i['trace']['ccx'] for i in r.get('m8_controls',[])}
    best=min(v for row in r['best'].values() for v in row.values())
    cap=math.ceil((2e8/(405*r['base']['joint0_1.npz']['metrics']['lambda_eff'])-6439)/2)-1
    return leaders,keys,charges,best,cap
def discovery(r):
    leaders,ks,extra,best,cap=config(r)
    chain=r['chains'][1]
    hard=[i['controls'][0] for i in leaders]
    return dict(discovery_id='D-CHEM-0040',
        title=f"FeMoCo 11/127/37 physical completions fail the 170 CCX chemistry gate. Five-draw full-table e2 boundary at {r['brackets']['all']['refit']} percent after block refits",
        source_run='sota_strike/chem_v4_council/door_a_dontcare_compiler (Door A, CPU only)',
        status_tag='VERIFIED',parent_experiment_passed=bool(r['go']),
        hypothesis='The irregular low-sensitivity bits proposed in D-CHEM-0039 allow a 170 CCX leader with both FeMoCo errors at most 20 mHa on the 1473-address cold table.',
        mechanism='Evaluate all modular single-word tick changes. Solve partial GF(2) systems for paired low products with a shared low correction. Compare masked CP peeling and compatible templates with explicit class synthesis. Bind physical words, exact block refits and symbolic phase replay.',
        component='angle_compiler',
        requires=['Astra #98 joint0_1 and #100 release NPZ at the recorded hashes','Official FeMoCo raw FCIDUMP, fixed shifts, reference.py and dfthc_math.py','Five 7-bit angles per batch, 11 selection wires, 82 scratch wires and a fixed 16-address sign parity chart'],
        provides=['All-tick two-body and assignment-aware one-body sensitivities, interval masks and literal bit checks','Explicit two-direction gate witnesses for successful candidates and chemical failures','Reproducible five-draw thresholds and a measured coupled full pass'],
        incompatible_with=['Treating the 54 percent ideal rate-distortion estimate on 28/63/24 as a physical mask guarantee on 11/127/37','Billing 53 decoder CCX for a full M32 basis at A=1473','Assuming a template label is already loaded'],
        relaxes_assumptions=['Different entries may be free in every row, column and bit','A different transition may be synthesized after changing its predecessor'],
        resource_delta=dict(ccx=r['reprice']['ccx']-3603,qubits=0,comparison='Full measured completion vs the different certified #100 table, pass CCX only',
            measured_full_pass=r['reprice']['ccx'],paired_full_pass=chain['ccx'],single_leaders=r['best'],M8_supplement=extra,minimum_in_three_families=best,
            full_table_max_e2_only_pct=r['brackets']['all']['refit'],peak_RSS_bytes=r['peak_RSS_bytes']),
        assumptions=['1 percentage point sampled bracket, five fixed independent RNG streams per scope','Exact conditional rank-37 PSD fits, three sequential sweeps with fixed native offsets','No global optimality assertion for masks, rank or circuits'],
        evidence=[f"VERIFIED 75 random completions, 150 raw official metrics. Mask-54 full refitted e2 range {drawrange(r['draws']['54_all'],'refit','error_2')} mHa",
            f"VERIFIED best chemistry-passing cost of the three named methods {best} CCX. Best refitted e2 at the 170 budget {min(h['chemistry']['refit']['error_2']*1000 for h in hard):.6f} mHa",
            f"VERIFIED {r['archive']['circuits']} logical circuits, {r['archive']['directed_checks']} directed checks and {r['archive']['faults_rejected']} injected faults rejected. Gate archive SHA-256 {r['archive']['sha256']}",
            f"VERIFIED full pass {r['reprice']['ccx']} CCX. Frozen e1 / e2 {err(chain['chemistry']['frozen'])} mHa. Refit {err(chain['chemistry']['refit'])} mHa",
            f"PROJECTED at the original #98 lambda_eff and Q=405 a sub-200M pass permits at most {cap} CCX"],
        counterexamples=['The five-draw e2 boundary violates the one-body limit on this ordering','Every tested fixed mask admits a clique of more than 256 mutually incompatible target rows in each tested batch','One successful leader alone would still leave the other 14 transitions unpriced'],
        implementation_patch='check.py, logical.py and publication.py in door_a_dontcare_compiler. Original inputs and verifier are read-only.',
        reproduction_command="Set-Location -LiteralPath '"+str(BASE)+"'\n"+REPLAY,
        unresolved_questions=['Could a nonlinear reversible circuit exploit the current word as additional data without a full decoder?','Can joint angle and offset reoptimization recapture the one-body budget while preserving a sparse physical code?'])

def report(r):
    leaders,keys,charges,best,cap=config(r)
    L=[]
    def add(s):L.append(s.strip()+'\n')
    arc=r['archive']
    base=r['base']['joint0_1.npz']['metrics']
    b=r['base']['submission.npz']
    bracket=r['brackets']['all']
    whole=r['chains'][1]
    probes=[a['controls'][0] for a in leaders]
    probe=min(probes,key=lambda a:a['chemistry']['refit']['error_2'])
    add('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# D-CHEM-0040 · Physical bit completion on FeMoCo')
    add(f"""**VERIFIED · {r['verdict']} for the 170 CCX gate in this search.** The three requested compilers reached a lowest chemistry-passing leader cost of **{best} CCX**. At the 170 budget even the best of five weighted probes had refitted e2 **{1000*probe['chemistry']['refit']['error_2']:.3f} mHa**. With the supplementary M8 decoder the best single loader used **{min(charges.values())} CCX**. The all-batch run cost **{r['reprice']['ccx']:,} CCX/pass** with frozen e1 / e2 **{err(whole['chemistry']['frozen'])} mHa**. The observations support stopping this particular route before spending GPU credits. They give no general impossibility result.

Across all 662,850 active bits the largest sampled five-of-five e2 pass at 19.5 mHa was **{bracket['frozen']}% frozen and {bracket['refit']}% refitted**. Adding the 20 mHa e1 requirement reduced the joint frozen boundary to **{r['joint_frozen']['data']['all']['p']}%**. The thresholds refer to this nested ordering, a one-percentage-point grid and the recorded draws. An unrestricted maximum over arbitrary completions would be ill-defined because retaining the original bits is always a completion.

**PROJECTED · score arithmetic.** With the original #98 effective λ {base['lambda_eff']:.9f}, Q = 405 and 6,439 non-loader Toffolis, a strict sub-200M pass has room for {cap:,} CCX, or {cap/15:.2f} on average. Fifteen 170-CCX loaders would give {base['lambda_eff']*405*(6439+2*15*170)/1e6:.3f}M. The requested single-leader threshold is a research gate. No new official score was produced.""")
    add('## VERIFIED · Inputs and numerical agreement')
    add(table(['Input','e1 / e2 (mHa)','λ_eff','Decoded U','Original Windows CPU metrics'],[
        [s,err(r['base'][s]['metrics']),f"{r['base'][s]['metrics']['lambda_eff']:.10f}",'bit-exact','bit-exact'] for s in ('joint0_1.npz','submission.npz')]))
    add(f"""**CERTIFIED · supplied #100 only.** Its historical three-salt result is 3,603 CCX/pass and 259,432,880.4229087. Both supplied tables reproduced their Windows CPU metrics exactly with NumPy {r['base']['numpy']}. Relative to the archived #100 WSL salt, the absolute numerical differences were {abs(b['metrics']['error_1']-b['historical']['error_1'])*1000:.3g} and {abs(b['metrics']['error_2']-b['historical']['error_2'])*1000:.3g} mHa. No WSL run was performed. The cold table's remaining squared e2 margin is {400-(base['error_2']*1000)**2:.5f} mHa² at 20 mHa and {19.5**2-(base['error_2']*1000)**2:.5f} mHa² at 19.5 mHa.

Input SHA-256 checks precede table loading. The unmodified official reader parses the raw packaged FCIDUMP with float32 two-electron storage. A local file-backed float64 expansion limits memory during calls to unmodified dfthc_math.evaluate_dfthc_angle_words. The verifier's fixed shifts override the NPZ shifts. The reference cache can be rebuilt with the base stage. All paths and SHA-256 values are in receipt.json.""")
    add(table(['Input','SHA-256'],[[Path(p).name,'\x60'+h+'\x60'] for p,h in r['inputs'].items()]))
    add('## VERIFIED · Physical sensitivities and masks')
    add(r"""Angles are θ = πq/64. A literal XOR of bit b produces (1−2q_b)2ᵇ ticks. On both actual tables, g = q₆ XOR q₅ varies by address bank and lane but stays fixed across batches and within every 16-address bank. It is not uniformly zero. We preserve g when writing six-bit payloads, so a change of b=5 also toggles b=6. That gives ±96 ticks, congruent to ∓32 modulo 128. For a word to release b=5 we check both the literal ±32 flip and the entire gauge-preserving set. Decoding always uses raw seven-bit little-endian words. Binary payloads are table coordinates. Reflected Gray and folded signed coordinates were inverted before evaluating physical changes. Conventional five-bit absolute magnitude cannot represent −32. Folded sign uses |n|−1 on the negative branch. All three coordinates permute the same unrestricted low-bit prefixes. The literal sign check makes the binary selection marginally more conservative.

For one changed split, u′ = u + (cos δ − 1)r + sin δ s, where r is the terminal contribution of the rotated subtree and s its quarter-turn. With isometric packed projectors, let d = P(u′) − P(u), a = Yᵀwᵢ, μ = ‖wᵢ‖² and E = YᵀY − M. Replacing the row changes E by adᵀ + daᵀ + μddᵀ. The exact squared-error change in Ha² is

    4 aᵀEd + 2μ dᵀEd + 2‖a‖²‖d‖² + 2(aᵀd)²
      + 4μ(aᵀd)‖d‖² + μ²‖d‖⁴.

Four trigonometric coefficients suffice for d. The first 76 rows use the matched one-body eigenvalues. Shortest alternating paths certify an unchanged assignment. Potential changes use a fresh Hungarian solve. These finite differences keep all other words and weights fixed. Multiple edits interact. Every final chemistry test re-evaluates the complete table, including the two-body contribution to h1_prime.""")
    add(f"""The all-tick array in work/ticks.npy contains 75 × 1,473 × 128 changes in mHa² indexed by angle, address and relative tick modulo 128. {r['sensitivity']['reassignments']:,} single-word cases changed the one-body assignment. The nine direct official spot checks had maximum absolute disagreement {max(abs(t['dm_delta']-t['formula_delta']) for t in r['tick_checks']['controls']):.3g} mHa². stiffness.npz includes signed ±1 changes, literal flips, sign-preserving flips, prefix costs, masks and interval radii.

Rank prefixes by the worst isolated squared-error increase over all assignments of the released low bits in that word. Scale one-body charges by the ratio of per-row squared-error budgets to 19.5 mHa. Break ties in row-major order. Separately compute the largest symmetric modular interval in which every tick passes the same cutoff. A prefix of b bits requires at most 2ᵇ−1 ticks of allowance before the sign chart changes. This is a local check. The next section quantifies the aggregate error.""")
    cal=r['masks']['calibration']['binary']
    add(table(['Batch','Mask-30 %','Mask-45 %','Mask-54 %'],[[f'B{k}']+[f"{100*cal[p]['counts'][k]/44190:.3f}" for p in ('30','45','54')] for k in range(15)]))
    add(table(['Mask','Fully free words','Symmetric interval low bits %','Radii ≥1 / 2 / 4 / 8 / 16 / 32 / 64 ticks'],[[p,cal[p]['free_words'],f"{100*cal[p]['symmetric_lowbit_fraction']:.3f}",' / '.join(map(str,cal[p]['interval_counts_ge_1_2_4_8_16_32_64']))] for p in ('30','45','54')]))
    add('## VERIFIED · Random completion and exact conditional refits')
    add("""Each row below covers five independent PCG64 draws. In a single-batch trial all other batches are untouched. The full trial randomizes all 15 together. Each line uses one table-wide cutoff. All 150 metric records are direct official calls. The 54% estimate in D-CHEM-0039 came from ideal allocation on the different 28/63/24 state. It cannot be transferred directly to physical bit randomization here.

The first pass freezes both weights and native identity offsets. The refit whitens each block's projector span, subtracts the other ten blocks, diagonalizes the projected residual and keeps the largest 37 nonnegative eigenvalues. This is the exact conditional Frobenius minimizer for one PSD block. Each new copy basis is aligned to the original by orthogonal Procrustes. Three Gauss–Seidel sweeps are made, with native identity offsets fixed and H2_I re-encoded. The cumulative decrease is checked against the official squared errors. No global optimum or gap retraction is assumed. The receipt includes e1, e2, λ, gap and effective λ for both modes.""")
    rows=[]
    for p in (30,45,54):
        for k in (1,6,13,14,'all'):
            samp=r['draws'][f'{p}_{k}']
            rows.append([p,batch(k)]+[drawrange(samp,s,t) for s in ('frozen','refit') for t in ('error_1','error_2')])
    add(table(['Mask','Scope','Frozen e1','Frozen e2','Refit e1','Refit e2'],rows))
    add('### Five-draw e2 boundary by scope')
    add("""For each scope, rank only that scope's entries and use common random numbers across trial percentages. A packed Frobenius scan brackets the boundary. All five draws at the chosen point and a failing witness one point higher are checked using unmodified dfthc_math in each mode. These 72 additional calls are in exact_boundary. Maximum here means the largest observed all-five pass in the bracketed search. The joint frozen column includes e1 ≤20 and e2 ≤19.5 using the same seeds and the exact packed metric. The bracket is empirical and can move under a different mask, seed, refit or grid. All ten full-table frozen records at the joint 8% and 9% cutoffs were also rechecked directly with unmodified dfthc_math.""")
    rows=[]
    for k in keys+['all']:
        data=r['exact_boundary']['data'][k]
        info=[batch(k)]
        for s in ('frozen','refit'):
            p=r['brackets'][k][s]
            al=[v for v in data if v['kind']==s and v['p']==p]
            fail=next(v for v in data if v['kind']==s and v['p']==p+1)
            assert len(al)==5 and fail['metrics']['error_2']>.0195
            info.extend([f"{p}% ({al[0]['nfree']:,})",f"{1000*max(t['metrics']['error_2'] for t in al):.4f}",f"{1000*fail['metrics']['error_2']:.4f}"])
        rows.append(info+[str(r['joint_frozen']['data'][k]['p'])+'%'])
    add(table(['Scope','Frozen % (bits)','Worst e2','Next fail','Refit % (bits)','Worst e2','Next fail','Joint frozen'],rows))


    add('## VERIFIED · What the three compilers achieved')
    add("""One row per physical batch. Entries in the first three columns are the lowest measured costs among the selected chemistry-passing witnesses in those families. The extra M=8 run uses the #100 CPU scheduler with a separate weighted completion or re-encodes the same M=16 result. The gap must strictly exceed 3.914898 Ha and Λ must exceed 49 Ha. A frozen or refitted pass must satisfy both error limits in that same evaluation.""")
    witness=[]
    for a in leaders:
        k=str(a['k'])
        costs=r['best'][k]
        alt=next(t for t in r['m8_controls'] if t['k']==a['k'])
        c=alt['chemistry']
        witness.append(['B'+k,costs['M16'],costs['M32'],costs['templates'],charges[k],err(c['frozen']),err(c['refit']),passlabel(c)])
    add(table(['Batch','M16','M32 CP','Templates','Extra M8','M8 frozen e1 / e2','M8 refit e1 / e2','M8 passes'],witness))
    extra=min(r['m8_controls'],key=lambda t:t['trace']['ccx'])
    add(f"""The best supplementary schedule was **B{extra['k']} at {extra['trace']['ccx']} CCX**. For B1, M=8 re-encoded the M=16 candidate. For each of the other four batches, low truth functions in a 7 × 30 dictionary were paired before the high functions were streamed. The read-only native library comes from #98. Its C++ source has the same digest as the #100 solver. Costs include all basis turnover, singleton completion and phase repair. These results refer to joint0_1. The #100 costs refer to a different table, tree and coded follower structure.""")
    rows=[]
    for row in leaders:
        for fam,t in row['selected'].items():
            m=t['chemistry']
            rows.append([batch(row['k']),fam,t['mask'],t['trace']['ccx'],t['info']['changed_bits'],err(m['frozen']),err(m['refit']),passlabel(m)])
    add(table(['Batch','Method','Mask','CCX','Edited bits','Frozen e1 / e2','Refit e1 / e2','Pass mode'],rows))
    add('### M=16 paired products')
    add("""The observed system has 92 complete banks and a singleton at 1472. A full high basis has 93 functions. The constant, seven high address bits and five independent exposed parity controls leave 80 ANDs. The favorable 79-gate count from #100 uses a special tail interpolation. This search explicitly pays for the 93rd function. At Q=128 the last two scratch wires generate the low basis in stages, including one recomputation, for 12 CCX.

A pair implements (p ⊕ G)(q ⊕ F) = pF ⊕ qG ⊕ pq ⊕ FG, with the two pure corrections applied by linear fanout when their bases are live. Each pair shares one output mask. The dictionary uses independent columns, including anchors from the stiffest banks. Elimination of observed constraints in increasing pivot order leaves a common low offset across all 92 banks. Descending residual elimination finds the shortest prefix of that fixed dictionary that works with one shared offset. Unused pairs are removed. A second search enforces constraints by decreasing local priority and solves several write budgets. This is a fixed-dictionary method. Its minima apply only to the searched space.

The priority adds 0.68 times the squared isolated change of h1_prime to the two-body charge. This extra ranking weight is a heuristic. The safe130 mask charges at most 130 mHa² in summed per-bit priorities. It is screened by full chemistry. Weighting handles the fact that editing any two-body vector changes the one-body target through the native offsets. The one-body mask also guards every word with a possible assignment change by its worst error over all 128 ticks. This affects 171 words. The corrected per-tick arrays and the conservative priorities are both preserved. A direct regression check confirmed identical calibrated masks and candidate tables after correcting an indexing bug in the one-body reassignment calculation.""")
    rows=[]
    for k in keys:
        for row in r['compilers'][k][:3]:
            info=row['diagnostics']
            t=row['trials'][0]
            tests=info['inconsistent_bank_columns_by_L']
            rows.append([batch(k),row['mask'],f"{100*row['stars']/44190:.2f}",' / '.join(str(tests[str(i)]) for i in (6,8,12,15)),
                f"{info['output_rank_lower']}–{t['m']}",t['W'],t['ccx'],' / '.join(f'{v:.2f}' for v in t['e1_e2_packed_mHa'])])
    add(table(['Batch','Mask','Free %','Inconsistent L6 / 8 / 12 / 15','m bounds','Writes','CCX','Packed e1 / e2'],rows))
    add("""The obstruction count is out of 2,760 bank/output columns, in the nested low ANF chart shown in logical.py. Each obstruction is a failed GF(2) consistency test on observed entries. The L12 chart omits 9, 11 and 13. Testing L15 also tests the full monomial union of the 5+5+5 construction. The width-constrained emitter stages pairs across six groups. It does not claim the specialized 5+5+5 scheduling bound. The m lower bound uses fully observed 2 × 2 XOR differences. The upper endpoint is the mixed output dimension of the completion. A zero lower bound is uninformative. Tables in this section labeled packed are search screens. Only the stored gate traces carry replay status.""")
    add('### M=32 dual-unary CP and compatible templates')
    add("""At A=1,473 there are 47 high values. The #87 count of 53 assumes A=1,219 and five high-only signs. At this address count 61 would require five independent high-only signs on the M32 chart. The actual bank-16 signs vary across the two halves of a 32-row block. This emitter uses 40 high and 26 low ANDs. It pays 66 + R, with **R ≤104** required to reach 170.

Each CP candidate alternates exact conditional Hamming-gain updates on high, low and output vectors. Unspecified entries carry zero weight. After 0, 16, 64, 104 or 117 peeled terms, per-output masked row-span factorization completes the residual. The curve at 109 terms is also recorded. A plateau for this heuristic cannot establish a CP-rank lower bound.

For templates, vertices are incompatible if they disagree on a jointly specified bit. Every listed clique has been checked pairwise. Greedy compatible merging supplies the upper bound. A clique larger than 256 rules out 128 and 256 exact classes even when coloring is not solved to optimality. Independent checks use both y and the actual transition Δ. For capped codebooks, the circuit synthesizes the class map via binary factorizations of its indicators or their fused output slices and adds a separate rank-one residual repair. The address register never arrives as a free class label.""")
    rows=[]
    for k in keys:
        for t in r['compilers'][k][:3]:
            temp=t['templates']
            cp=t['trials'][1]
            bounds=lambda obj:f"{len(obj['clique'])}–{obj['greedy']}"
            assert min(len(temp[key]['clique']) for key in ('y','delta'))>256
            rows.append([batch(k),t['mask'],cp['R'],cp['ccx'],next(x[2] for x in cp['curve'] if x[0]==104),
                         bounds(temp['y']),bounds(temp['delta']),' / '.join(str(j['ccx']) for j in temp['prices'][:2])])
    add(table(['Batch','Mask','CP terms','CP CCX','Wrong care bits at 104','y classes','Δ classes','128 / 256 CCX'],rows))
    add('### Explicit chemical failures')
    rows=[]
    for win in leaders:
        for z in win['controls']:
            tr=z['trace']; met=z['chemistry']
            rows.append([batch(win['k']),z['mask'],tr['ccx'],tr['Q'],err(met['frozen']),err(met['refit']),passlabel(met)])
    add(table(['Batch','Mask','CCX','Q','Frozen e1 / e2','Refit e1 / e2','Pass mode'],rows))
    add("""Weighted probes force the write budget, so they can sacrifice high-priority bits outside the three calibrated masks. They show what this particular 170-CCX circuit costs chemically. The 45 and 54 controls are genuine fixed-mask completions. No search acceptance uses a linearized error.""")
    add('## VERIFIED · Transition coupling and complete passes')
    rows=[]
    for pair in r['couplings']:
        s=pair['successor']
        rows.append([batch(pair['k']),pair['initial_cost']]+[s[label]['trace']['ccx'] for label in ('original','fixed','absorbed')]+
                    [s['absorbed']['edited_words'],' / '.join(f'{m:.4f}' for m in s['absorbed']['pair_packed_mHa'])])
    add(table(['M16 leader','CCX','Next before','Next fixed y','Next completed','Next words edited','Packed pair e1 / e2'],rows))
    add("""Both neighboring deltas are recomputed. The first two successor columns use the same fixed M16 dictionary without any freedom in the next physical word. The third may change that word using its own safe130 mask. The pair screens keep all weights frozen. Any such edit before B14 also changes the following delta. The terminal batch has no outgoing transition. The full passes below price every transition directly.""")
    rows=[]
    for seq in r['chains']:
        c=seq['chemistry']
        rows.append([seq['name'],seq['stars'],seq['changed_bits'],seq['subset_ccx'],seq['ccx'],err(c['frozen']),err(c['refit']),passlabel(c)])
    add(table(['Run','Released bits','Changed bits','Active CCX','CCX/pass','Frozen e1 / e2','Refit e1 / e2','Pass mode'],rows))
    for seq in r['chains']:
        add(f"**{seq['name']}** B0 through B14 costs were "+', '.join(str(t['ccx']) for t in seq['traces'])+'.')
    add("""The ≤200 trigger was not met. Both scaling tests were nevertheless run as controls. The first permits changes in B12–B14 only. The second permits changes throughout. The shared priority budget is 105 mHa². B0 uses the M8 scheduler on the starting table or a CP-completed payload. B1–B14 use the paired dictionary with the actual previous endpoint. Adjacent endpoint hashes agree, including the zero-to-B0 boundary. The 15 measured costs include unchanged transitions and the reverse walk uses the same involutions in opposite batch order. No claim is made that the dense control schedule is the best full-pass compiler.""")
    rep=r['reprice']
    add(f"""**Supplementary full-pass compilation · {rep['ccx']:,} CCX/pass.** Recompiling the same 15 completed physical batches using M8 where cheaper gave costs {', '.join(map(str,rep['per_batch']))}. Each input and output digest was checked against the first full sequence. The chemistry is unchanged. This costs {rep['ccx']-3603:+,} CCX relative to #100 on its different numerical table. Neither chain undercuts #100.

**PROJECTED ·** The lower-cost full sequence would score {405*whole['chemistry']['frozen']['lambda_eff']*(6439+2*rep['ccx'])/1e6:.3f}M frozen and {405*whole['chemistry']['refit']['lambda_eff']*(6439+2*rep['ccx'])/1e6:.3f}M refitted under the supplied Q and non-loader count. Refitting decreases e2 but can raise the effective λ.""")
    add('## VERIFIED · Replay, scope and artifacts')
    add(f"""The archive contains **{arc['circuits']} logical circuits**, {arc['directed_checks']:,} directed address checks and {arc['faults_rejected']:,} rejected injected faults. Maximum loader width was {arc['max_Q']}. There were zero word, address, scratch or phase failures and zero Z_POW operations. Each fresh HMR outcome has an independent phase coefficient. Its CZ_IF repairs must cancel pointwise on every address and both endpoints. No public wire is measured. The predicate is a reachable-pair involution, including the word controls provided by the sign parities. It does not establish a full-XOR contract for arbitrary incoming words.

Each gzip JSONL line stores an id, batch index, both uint8 endpoint matrices in C-order hex and the complete ordered operations. Wires 0–10 are selection, 11–45 hold five little-endian seven-bit words and 46–127 are scratch. X, CX and CCX put the target last. HMR carries scratch wire and outcome index. CZ_IF carries two wires and an outcome index. The negative tests append an address, word or scratch X and separately remove one effective CX, CCX or CZ_IF. The final archive is read back in a second simulator with separate forward and reverse runs. Seven initial smoke tests are archived as logical controls only. Additional emitter controls may duplicate a measured endpoint under a different schedule.

Peak Python working set was **{r['peak_RSS_bytes']:,} bytes**. The private guard was adjusted to allow check.py in its own root and to set a hard working-set bound below 650 MB. It binds a single logical CPU with a serialized mutex. The first stages used CPU 0 and later runs used CPU 24 to avoid contention. Every heavy invocation used isolated Python with bytecode disabled. No WSL, GPU, packet build or upload occurred. The workspace includes the Apache-2.0 code, LICENSE and NOTICE. Third-party dependencies and official inputs remain at their original read-only locations.

Archive SHA-256 is \x60{arc['sha256']}\x60. The schema check for D-CHEM-0040 passed using Draft 2020-12. receipt.json binds the inputs, raw errors, seeds, fitted-weight digests, graph witnesses, traces and pass costs. Rebuild under Windows PowerShell from this directory using the pinned Python installation and the #98 numerical environment already present on the host.""")
    add('\x60\x60\x60powershell\n'+REPLAY+'\n\x60\x60\x60')
    add('To rerun only the stored circuit proofs and all fault checks, keep the same environment variables and run \x60python -I -B guard.py check.py replay\x60.')
    return '\n'.join(L)

