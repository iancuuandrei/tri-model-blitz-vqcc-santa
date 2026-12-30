# SPDX-License-Identifier: Apache-2.0
"""Generate human-readable results from the audited receipts."""
from pathlib import Path
from itertools import product
def write(R):
    m=R['matrix']; C=R['chains']; reg=R['kmb_receipts']; anchor=R['archived_reference']; stats=R['runtime']
    phase=R['phase_audit']['coherent_tests']
    p=R['profiles']
    out=[]
    def add(s=''):out.append(s)
    def table(header,rows):
        add('| '+' | '.join(header)+' |')
        add('|'+'---|'*len(header))
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add()
    def fmt(x):return f'{x/1e6:.6f}M'
    def receipt(z):return reg[z]
    fails=[z['fail_rows'] for z in R['unequal_replay']['unequal_replay']]
    add('<!-- SPDX-License-Identifier: Apache-2.0 -->')
    add('# V9-TITAN 120 · Modular shifts and the 11/127/37 audit\n')
    add('**VERIFIER_LEGAL for a non-XOR circuit that exchanges both reachable endpoints with zero phase and clean workspace. FORBIDDEN as a general compiler for the proposed unequal-shift formula.** The checker applies the same file on return. A correct adjoint in a separate file cannot repair a failed return step. The literal arbitrary-input XOR oracle is a stronger requirement than this executable test.\n')
    add('**Unchanged #100 words reached 3,598 CCX/pass, down five from 3,603.** The saving comes from replaying D-CHEM-0038. The projected score is 259,242,750.06. The gap to the exact sub-244M ceiling is 401 CCX/pass. Only the original #100 score has a prior chemistry certificate. No new chemistry result or leaderboard submission is claimed.\n')
    add('## What the official code checks\n')
    add('The unmodified package is in [dfthcsos](../../data/official/verifiers/dfthcsos/). Line numbers refer to the files hashed in [results.json](results.json).\n')
    table(['Source','Observed behavior'],[
        ['[verify.py](../../data/official/verifiers/dfthcsos/verify.py) 582–600, 648–660','Load the family, derive the seed, recover once, then evaluate chemistry, resources and score. There is no second oracle-input test.'],
        ['[circuits.py](../../data/official/verifiers/dfthcsos/scoreinfra/circuits.py) 307–361, 419–479','Check disjoint, common public registers, forbid Z_POW, verify batch count and exact selection width. Here the registers are 11 + 5 × 7. The 128-wire cap is in verify.py 134, 539–554.'],
        ['circuits.py 385–417, 496–520','Basis-state trajectories. Initialize selection with all legal addresses and words at zero. Sample HMR outcomes. Check phase, selection, scratch and repeated words. No Hadamard, coherent address input or random word input is generated.'],
        ['circuits.py 522–542','Clear the simulator between stages and rewrite the actual preceding batch. Check final padding. All 75 positions are used here.'],
        ['circuits.py 544–557','Execute sim.do(circuits[k]) again in descending order. Require the exact preceding batch, then zero after B0. Charge both traversals.'],
        ['[SCORING_README.md](../../data/official/verifiers/dfthcsos/SCORING_README.md) 238–250, 268–286 and circuits.py 10–14','The stated oracle is XOR for arbitrary z. The scoring discussion also permits constructions that load the words and notes sampling limitations. Checker acceptance alone does not establish literal XOR or settle external eligibility.']])
    add('For one active slice let X_D denote XOR by D, T_a addition modulo 2^b, and F = T_c X_D T_−a. With B and C the two bases, D = B XOR C, the forward endpoint B+a always maps to C+c. The same file restores B+a exactly when\n')
    add('    ((C + d) mod 2^b) XOR D = (B − d) mod 2^b,   d = c − a.\n')
    add('This condition must hold on every lane of every address, including B0 where the previous word is zero. It is equivalently a condition on the carry masks. A shared shift d=0 always works. A difference of half the modulus also works because adding it toggles the MSB. For arbitrary endpoints these are the only universally safe differences, as setting B=C forces 2d=0. Other differences can work on particular data.\n')
    add(f'**Counterexample.** Fourteen identities followed by +1 on lane 0 give 0 → 1 → 2. A true inverse gives 1 → 0. Six unmodified recovery calls rejected reverse ANGLE_14. Native replay confirmed every value. Among 192 independently shifted fixture pairs the exact formula failed on {min(fails):,}–{max(fails):,} addresses per pair. All 76 one-body rows stayed intact. The failed circuits were in memory only. See [unequal.json](unequal.json) and [phase.json](phase.json).\n')
    add('## Full-chain receipts\n')
    add('Each family has 15 files. Each official invocation runs both traversals over all addresses and all 75 columns. The two directions use the same files. The runs used 12 + 12 + 12 + 12 + 12 + 4 independent repetitions per address. The cap rejected an initial single-allocation attempt at 64. No official code was edited. The extra per-file native tests use the same chunk sizes.\n')
    rows=[]
    for name in ('champion','shared64','tag5','tag8','tag15'):
        a=C[name]; res=a['resources']
        rows.append([f'[{name}]({name}/chain.json)',a['shots_each_direction'],int(res['angles_toffoli_per_pass']),int(res['angles_toffoli']),res['angles_qubits'],int(res['toffoli']),res['qubits'],fmt(a['projected_score'])])
    table(['Family','Shots/dir','CCX/pass','CCX both','Loader Q','Walk T','Total Q','Projected'],rows)
    add('**All new scores are projections.** I called the original resource_costs with the physical family, the measured two-pass count and shape metadata, then score_from_metrics with #100’s archived passing metrics, λ_eff = 46.94576866177339. The FCIDUMP chemistry calculation and full verify() were not rerun under this memory cap. The synthetic rows have no accuracy, gap or normalization certificate. For the upgraded champion, the recovered uint8 words and unchanged factorization support using the old metrics. Its circuit-dependent submission digest changed.\n')
    for name,a in C.items():
        add(f"- {name} recovered words SHA-256 \u0060{a['recovered_words_sha256']}\u0060")
    add()
    add('### Shared shift, K=64, A=1,501, r=16, b=3\n')
    add('Use T_a X_D T_−a. This conjugation is an involution for any D. B0 uses D = B0 XOR (−a) with the negation restricted to the active bits. This maps zero to B0+a and returns it to zero. A lone final add would in general break replay. The first file costs 203, including four extra CCX to XOR the negated shift. Fourteen subsequent files cost 199 each. Fifteen independent deltas give distinct batches. This chain misses 200M by 605 CCX/pass at the reference normalization.\n')
    add('### Different shifts via one protected bit\n')
    add('The additional [tag compiler](tag120.py) designates the low bit of word_0 as a batch marker. Each delta toggles this bit, and both shifts preserve it. For each transition define T to add the preceding or following shift according to this marker. Then T X_D T⁻¹ is self-inverse on all inputs. On the two reachable endpoints the marker chooses the correct shift in either direction. A reversible linear change of basis and an X set the toggle in a dependent coordinate. This imposes a real restriction on fitted words. It cannot be assumed on arbitrary external tables.\n')
    add('For A=1,588, K=32, r=16, b=3 the four active high input bits require four marker products on either side. Each shifted file costs 123 + 2 × (4 + 10) = 151. Each unshifted file costs 123. We shifted suffixes of 5, 8 and 15 batches. Suffixes test a single entry boundary and do not identify chemistry-sensitive batches. There are 15 distinct nonzero affine tables in the full run. See the [5](tag5/), [8](tag8/) and [15](tag15/) directories. The independent [variable-shift trials](variable120.py) also support general per-bank offsets. For b=7 the marker lane has even shifts, leaving six active bits on that lane.\n')
    add('## Arithmetic and phase proof\n')
    add('With c₀=0, compute pᵢ=(zᵢ XOR cᵢ) AND (aᵢ XOR cᵢ) and cᵢ₊₁=cᵢ XOR pᵢ. This is the majority carry. The highest carry-out is discarded. Write the sum from high to low. Before changing zᵢ, measure pᵢ and correct its phase using the surviving two linear forms. For subtraction use complement, addition and complement. This takes b−1 CCX per full lane on the exhaustive variable-input test. No global optimum is asserted.\n')
    add('A measurement outcome m on a basis component with bit p adds the sign (−1)^(mp). The conditional NEG, Z and CZ expansion of that same product contributes the identical sign, canceling it. Each outcome is uniform, and no data gate depends on an outcome. Thus a fixed branch has a common scale 2^(−#HMR/2). Each residual Boolean coefficient must vanish. This proves phase preservation on superpositions by linearity. The strict core uses formal word symbols and no nonlinear dependence on them. The adder checks cover 64, 256 and 16,384 ordered input pairs, separately for both signs. See [proof.json](proof.json).\n')
    total=sum(z['phase_coefficients'] for t in phase.values() for z in t)
    add(f'An independent off-trajectory check used a uniform superposition over all legal addresses, with one pseudorandom 35-bit label per address, on every file of all four synthetic families. The branch-resolved bit-sliced calculation found zero residuals in {total:,} address/outcome coefficients. The normalized overlap was +1 for every branch. A deleted conditional CZ reduced the absolute overlap on a selected branch in each of 60 trials. This is an exact calculation of the common-branch signs, separate from native basis-state sampling. The official checker additionally rejected an uncorrected phase, dirty work, a changed address and a rotation.\n')
    add('## Measured shift and fallback prices\n')
    add('For a shared shift an affine addend costs zero nonlinear gates to form. The arbitrary high table uses #103 cuts and a monomial basis, followed by exact HMR cleanup. Each side pays the displayed table price plus the adder. The entry correction is a separate strict XOR by −a. For affine inputs its lower-bit OR recurrence is cheaper than constructing a generic high table. The arbitrary entries are measured examples, not functions of H alone.\n')
    rows=[]
    for A,b in product((1501,1588),(3,4,7)):
        def z(m):return R['proof'][f'{A}_{b}_{m}']
        def q(m):return receipt(f'boundaries/A{A}_{m}_b{b}.kmb')['ccx']
        rows.append([A,(A+15)//16,b,z('affine')['adder'],z('affine')['alpha'],z('perbank')['alpha'],q('affine'),q('perbank')])
    table(['A','H','b','5-lane adder','Affine table','Per-bank table','Entry affine','Entry per-bank'],rows)
    add('For K=64, r=16 the following are true per-transition prices on unequal offsets. Each cell gives CCX / Q. The tagged and strict tests have different base constraints. The strict test needs no marker and handles all 35 starting bits independently. The [strict compiler](strict120.py) XORs the base delta, the two offsets and the two carry vectors. It computes the b−1 carry-source bits out of place for one lane at a time using a 5|6 address split. It erases each base bit by HMR with the full quadratic ANF correction. This is the measured cost of this explicit compute and uncompute design. It does not bound re-synthesis of the final delta table.\n')
    rows=[]
    for A,b in product((1501,1588),(3,4,7)):
        row=[A,b]
        for kind,mode in product(('variable','strict'),('affine','perbank')):
            k=f'{kind}/A{A}_{mode}_b{b}.kmb'
            u=receipt(k)
            row.append(f"[{u['ccx']} / {u['Q']}]({k[:-4]}.json)")
        rows.append(row)
    table(['A','b','Tagged affine','Tagged per-bank','Strict affine','Strict per-bank'],rows)
    add('## Shared-shift matrix of 192 verified transitions\n')
    add('Each cell gives **verified CCX/loader · modeled CCX/pass · projected score in millions**. The first two numeric columns give core cost and maximum physical loader Q. The pass model repeats the transition price 15 times and adds the verified B0 correction once. These rows price one transition each. Only the complete families above have full-chain receipts. Bold marks conditional scores below 200M. The complete [matrix](matrix/) includes base tables and per-file test receipts. [results.json](results.json) contains unrounded values, hashes, seeds and all branch checks.\n')
    add('The 16-row mixed rank r is computed after removing the pure high and low terms. It is checked on the actual base delta before modular addition. #116 supplies compact 3|8 for K=32, compressed 3|8 for K=48 and the upper K=64 ranks, and compact 4|7 for K=64 at r=16,20. #115 supplies steered 4|7 for K=74, counting its first five banks within the 74 logical labels. At addresses 96–99 in bank coordinates the latter aliases 64–67. K≤64 uses separate one-body exceptions. All synthetic shifts vanish on h=0…4. The first 76 rows in the shared-shift matrix are preserved exactly as generated. They are synthetic. The tagged experiment requires a marker pattern at input, including the first 76 rows. The supplied #100 words are checked separately, including all 76 rows.\n')
    for A in (1501,1588):
        lim=R['anchors'][A]['max_pass_under_200M']
        one=next(z for z in m if z['A']==A)
        add(f"### A={A:,} · {'/'.join(map(str,R['anchors'][A]['shape']))}\n")
        add(f"Walk T = {one['heuristic']:,} + 2P. Total Q = {one['total_q']}. At the archived λ, sub-200M requires P ≤ {lim:,}.\n")
        rows=[]
        for K,r in product((32,48,64,74),(16,20,24,30)):
            series=[v for v in m if (v['A'],v['K'],v['r'])==(A,K,r)]
            assert len({v['loader_q'] for v in series})==len({v['base'] for v in series})==1
            row=[K,r,series[0]['base'],series[0]['loader_q']]
            for mode,b in product(('affine','perbank'),(3,4,7)):
                v=next(t for t in series if t['b']==b and t['mode']==mode)
                cell=f"{v['verified_transition']} · {v['pass_ccx']} · {v['projected_score']/1e6:.3f}"
                row.append('**'+cell+'**' if v['projected_score']<200e6 else cell)
            rows.append(row)
        table(['K','r','Core','Q','Affine 3','Affine 4','Affine 7','Bank 3','Bank 4','Bank 7'],rows)
    add('## Unchanged 11/127/37 table\n')
    add('The [assembled family](champion/upgrade/) contains all 15 files. I checked the SHA of each [D-CHEM-0038 logical trace](../chem_v4_council/council_04/c4_leader_breaker_astra/trace_index.json), converted it into KMB and confirmed 11 files were byte-identical to [#100](../chem_astra100_certify_gpu98_260m_allgreen/release/). Native tests used the actual adjacent words in both directions. The original canonical submission digest also matched the [archived PASS](../chem_astra100_certify_gpu98_260m_allgreen/verify_logs/salt0.json). No factorization, weights or angle words changed.\n')
    add(f"Original digest \u0060{C['champion']['original_submission_sha256']}\u0060\n")
    add(f"New digest \u0060{C['champion']['submission_sha256']}\u0060\n")
    add('The dynamic test used #112 terminal scheduling with #103 cuts, one plane seed and the five invariant gauge controls on B1–B14. The #115 run used 72 resident labels and exact spill, with 32 swaps, one trial and one point search. The reduced variant also separates the mixed subspace and emits the pure residuals. Every price below has a native file receipt. This bounded comparison establishes no global minimum. B0 passed formal XOR. Each other winning #100 file had a counterexample to arbitrary-word XOR despite restoring both trajectory endpoints.\n')
    keys=['k','m','original','dynamic','steer','steer_reduced','d38']
    table(['k','m','Original','Dynamic','Steered','Steered reduced','Selected'],[[row.get(k,'–') for k in keys] for row in R['compiler_comparison']])
    add('The unchanged m=20 followers use 225 CCX. The unchanged m=16 followers omit ANF masks 9, 11 and 13 and use 176 each. Only the independent [dense fixture](champion/dense16.npz) restores those coefficients with seeded combinations from the same 16-dimensional output space. Its [strict price](champion/dense16.json) is 216. A [new 7+3+5 schedule](champion/dense16_carrier.json) uses the five invariant controls and costs 205 = 79 high + 11 low + 51 + 24 + 40 writes. This modified fixture is not a saving on the original words.\n')
    add('### Conditional follower targets\n')
    add('Let L include the initial 280-cost leader. Let S, D and F count sparse rank-16, dense rank-16 and rank-20 followers. With S+D+F+L=15 and L≥1, the measured-price model gives P=10+270L+176S+205D+225F. The projected score is λ_eff × 405 × (6,439 + 2P). With the old normalization, P≤3,197 beats 244M and P≤2,960 beats 235M. The proposed 3,195 budget leaves two gates of cushion. The table gives the fewest sparse followers for each feasible L with D=0.\n')
    rows=[]
    for threshold,front in p['frontier'].items():
        for z in front['min_L12_per_leader']:
            rows.append([int(threshold/1e6),z['F16_L12'],z['F20'],z['leaders_including_B0'],z['pass_ccx'],fmt(z['projected_score'])])
    table(['Target M','F16 L12','F20','Leaders incl. B0','P','Projected'],rows)
    add('The current (3,4,8) mix needs at least five transition replacements for 244M and seven for 235M at these prices. Converting four later leaders and one m20 to sparse m16 gives (8,3,4) at 3,173. Converting all seven later leaders gives (10,4,1) at 2,940. Keeping five leaders and replacing three later leaders and three m20 followers with sparse m16 gives (9,1,5) and 3,169 CCX. Keeping three leaders and converting the other five later leaders and all four m20 followers gives (12,0,3) and 2,932. A dense-only m16 plan with one leader reaches 3,150 and cannot reach 235M. All 680 four-class profiles are in results.json. Fitting these profiles while preserving accuracy and normalization remains unverified.\n')
    add('## Reusable entry point\n')
    add('Use [checked_loader](modshift_compile.py) with canonical core bytes for X XOR Y, two A×5 base tables and two ceil(A/16)×5 high tables in b-bit units. The function proves the core, checks replay, performs native verification and returns bytes and a receipt. It refuses to overwrite an existing destination. At B0 use zero X and zero preceding offsets with first=True. The conjugate option constructs the missing entry correction. For a general transition it rejects a mismatched reverse endpoint before emission. Choose strict for arbitrary-input XOR. Tagged methods require an already toggling dependent coordinate. The [API tests](api_test120.py) reproduced five existing byte strings and rejected the unprotected unequal case.\n')
    add('~~~python\nfrom modshift_compile import checked_loader\nraw, receipt = checked_loader(core_kmb, X, Y, a_prev, a_next, 3, method="strict")\n~~~\n')
    add('## Provenance and reproduction\n')
    add(f"Recorded peak Windows working set **{stats['peak_working_set']:,} bytes**. The Win64 guard sets a hard working-set maximum of 281,000,000 bytes, a process commit limit of 287,000,000 and a job commit limit of 290,000,000. Computation used CPU only, one thread per numerical library, no WSL and no uploads. Python {stats['python']}, NumPy {stats['numpy']}, local native Kickmix. The SHA ledger pins the original Google code, Apache compiler dependencies and native modules. No external files were written by the compiler.\n")
    add(f"All {stats['files']} local KMB paths ({stats['unique_sha256']} distinct byte strings) have matched receipts with 64 shots per legal address in each direction, ≥{stats['per_file_min_mutations']} rejected symbolic mutations each, width ≤128, no rotations and zero selection, word, scratch or phase errors. Identical copies share the original execution evidence. Static native CCX totals for unconditional circuits were cross-checked against the decoder. Official chains used live simulator counts. The per-file mutation suite includes 20 separate output flips, four other gate or state faults, a forbidden rotation and three detected gate deletions. The independent challenge cases are in phase.json. The two early logs matrix.log and upgrade.log retain a failed bank-map assertion and an unavailable module during development. Their resumed runs and the complete receipts supersede those partial logs.\n")
    add('Run from this directory in Windows PowerShell with the same sibling Apache projects and CPython runtime. The full script resumes matching completed outputs. In a clean copy of this folder containing the scripts and notices only at the same project depth, it rebuilds everything. The second command rechecks the manifest, all KMB receipts and native static counts. The third repeats all five official 64-shot family checks without cached recovery results.\n')
    add('~~~powershell\n.\\reproduce.ps1\npython -B check120.py\npython -B check120.py --chains\n~~~\n')
    add('The compiler and scripts are distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE), [SHA256SUMS.txt](SHA256SUMS.txt) and [results.json](results.json).')
    Path('REPORT.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
