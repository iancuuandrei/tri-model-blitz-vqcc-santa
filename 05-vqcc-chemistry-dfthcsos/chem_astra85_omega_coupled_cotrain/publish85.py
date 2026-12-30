# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained summary from the exact chemistry and trace receipts."""
import json
from pathlib import Path

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def build():
    audit=read('audit.json');best=audit['best'];tests=audit['tests']
    data={name:z['row'] for name,z in audit['results'].items()}
    output=[]
    add=output.append
    def link(k):
        return f"[{k}]({data[k]['receipt']})"
    def fmt(k):
        v=data[k]
        return f"{v['e1_mHa']:.6f} / {v['e2_mHa']:.6f}"
    def table(keys):
        add('| Experiment | e₁ / e₂ (mHa) | λ_eff | Λ | E_gap (Ha) | Locked CCX | Gate |')
        add('|---|---:|---:|---:|---:|---:|---|')
        for k in keys:
            if k not in data:continue
            v=data[k]
            add(f"| {link(k)} | {fmt(k)} | {v['lambda_eff']:.9f} | {v['Lambda']:.9f} | {v['E_gap']:.9f} | {v['locked_ccx']} | {'Pass' if v['passed'] else 'Miss'} |")
        add('')
    top=best['id']
    add('# Omega CPU co-training on FeMoCo76o113e\n')
    ok16=any(r['m']==16 and r['locks']==2 and r['passed'] for r in data.values())
    status='Two (16,12) locks also passed after additional recovery.' if ok16 else 'The two-lock (16,12) trials missed.'
    add(f"**Two (24,12) locks and a single (30,6) lock passed on both copy counts.** Two (22,12) locks, two (18,12) locks and a single (22,6) lock passed on 42 copies. {status} The lowest verified resource projection here is **{best['projected_score']/1e6:.6f}M** from {link(top)}. Its {best['full_ccx']:,} CCX per pass and λ_eff {best['lambda_eff']:.10f} put it below the supplied 276.91M comparison. Neither 240M nor 195M was reached. No official salts or uploads were used.\n")
    add(f"[Best table](best_omega_cpu_table.npz) · [Chemistry and complete selected gate list index](best_omega_proof.json) · [Audit](audit.json) · [All measured rows](coupled_2lock_showdown.csv) · [Replay and trainer API](REPLAY85.md)\n")
    add(f"SHA-256 of the selected table is `{best['archive_sha256']}`.\n")
    add('## What broke the two-lock barrier\n')
    add('The unmodified 11/127/42 [base](receipts/submission_base_11_127_42.json) measured 16.594647 / 17.304366 mHa. The 11/127/37 [base](receipts/submission_base_11_127_37.json) measured 19.646619 / 18.967807 mHa. Each retained its own tree. The #79 comparison tree was hashed separately. Sign gauges use seed 6174, 16-row banks and zero mixed gauge. The last bank has a single legal row.\n')
    order=read('results/order_42_2_12_85_3.json')
    add(f"The joint D13+D14 permutation moved {order['cross_bank']} rows between banks and {order['moved_one']} one-body rows in total. The [symmetry receipt](receipts/order_42_2_12_85_3.json) precedes any lock. The search considers swaps within all 127 destinations of each rho and all 76 one-body positions. It is a local permutation search, with no claim of factorial enumeration or global optimality.\n")
    add('Every error below comes from the unmodified official angle-word evaluator on the actual stored words, raw checked FCIDUMP and fixed shifts. Both errors must be at most 20 mHa, λ_eff at most 46.94, Λ above 49 and 3.914898 < E_gap ≤ 2Λ. Circuit width is the largest emitted loader register. System Q also includes state preparation. All chemistry and circuit claims are local to the recorded archives.\n')
    add('### Two L12 locks on the original 42-copy tree\n')
    add('| m | Frozen e₁ / e₂ | Joint e₁ / e₂ | Zero-word e₁ / e₂ | First soft e₁ / e₂ |')
    add('|---:|---:|---:|---:|---:|')
    for m in (24,22,18,16):
        keys=[f'ref_low{m}_02' if m in (24,16) else f'F_42_2_{m}_12']+[f'{mode}_42_2_{m}_12' for mode in ('A','B','C')]
        add('| '+str(m)+' | '+' | '.join(f"[{fmt(k)}]({data[k]['receipt']})" for k in keys)+' |')
    add('\nThe m=24 and m=16 frozen controls are the original #82 two-lock archives, re-evaluated here. For m=22 and m=18 I reproduced #82’s extension and recovery from its original paired tables and saved orders. The frozen quantity is D14. The common endpoint XOR can still change. The joint runs start independently from the #78 base. The zero-word control imposes zero at projection, then allows a shared word syndrome during common-XOR recovery. All these primary rows used the same recovery limits. The CSV gives the actual stops, including early line-search exits.\n')
    add('### Further recovery and soft-parity tests\n')
    table(['A_42_2_24_12','CT_42_2_24_12','RA_42_2_22_12','A_42_2_18_12','X_42_2_18_12','RX_42_2_18_12','CP_42_2_16_12','X_42_2_16_12','RX_42_2_16_12','ZRX_42_2_16_12']+sorted(k for k in data if k.startswith('V'))+['A_37_2_24_12','RA_37_2_24_12'])
    for m in (18,16):
        trial=min((v for v in data.values() if v['C']==42 and v['m']==m and v['L']==12 and v['locks']==2),key=lambda v:(not v['passed'],v['e2_mHa']))
        add(f"At m={m}, {link(trial['id'])} reached e₂ {trial['e2_mHa']:.6f} mHa. It {'passed all chemistry gates' if trial['passed'] else 'missed at least one chemistry gate'}.\n")
    add('A denotes joint projection and B the zero-word initialization. C adds four soft steps before projection. CT limits each step by curvature. RA adds a second W and offset solve plus 16 or 20 more discrete rounds. CP compares three global P bases and reopens every endpoint twice. X also reorders disjoint terminal triples. A leading R adds another refit. These extra runs have different budgets.\n')
    cp=read('results/CP_42_2_16_12.json')
    add('VO is an independent one-body repair of V7. It holds W and all 1,397 two-body rows fixed, reopens one-body words with common XOR moves, and takes damped Gauss–Newton steps on offsets tangent to the energy-gap constraint. Newton corrections restore the gap. This leaves e₂ invariant to numerical precision.\n')
    add('V2 continued V for 42 rounds with a higher one-body penalty. V3 independently started from V, updated both deltas twice in 32 rounds and finished with a 350-step copy rotation. V4 continued V2 for 26 rounds. V5 continued V3 for 40 rounds. V6 reopened the V4 deltas over 28 more rounds. V7 did the same for V5 over 25 rounds. V8 and V9 applied closing solves to V6 and V7 respectively. The complete sequence and hyperparameters are in the replay commands.\n')
    add('The X runs used the seed-87 basis selected from 82, 85 and 87 when it won the weighted projection comparison. The RX runs kept those deltas through another weight solve and 30 rounds at m=18 or 32 at m=16. The closing V fit kept both deltas, used a lower one-body penalty during integer updates and finished with a stronger one-body weight in the final W and offset solve.\n')
    add('For the two-lock terminal experiment I selected five disjoint triples of commuting edges. Their columns were (31,65,74), (32,59,64), (33,66,68), (34,63,71), (39,43,73). The [pre-lock control](receipts/order_42_2_12_985_3.json) retained the original errors. ZRX continued the recovered terminal fit with two additional W refits, a fresh delta update and 32 more integer rounds at lower one-body penalty.\n')
    add(f"At m=16 the joint P search chose seed {cp['rankseed']}. Successive residual projections changed {cp['delta_reopened'][0]['delta_edits']} and {cp['delta_reopened'][1]['delta_edits']} lane words of [D13,D14]. The ability to revise D14 is real. It did not by itself make these two locks pass. The discrete m=24 run already passed before soft training. Its bounded soft counterpart moved e₂ by {data['CT_42_2_24_12']['e2_mHa']-data['A_42_2_24_12']['e2_mHa']:+.6f} mHa, so this test does not establish a soft-loss advantage.\n")
    add('## The L6 result\n')
    table(['ref_j30_6','A_42_1_30_6','B_42_1_30_6','CG_42_1_30_6','G_42_1_30_6','CT_42_1_30_6','RCT_42_1_30_6','ERCT_42_1_30_6','T_42_1_30_6','ref_j22_6','A_42_1_22_6','B_42_1_22_6','C_42_1_22_6','T_42_1_22_6','T_37_1_30_6','T_37_2_30_6'])
    add('**Original order.** On the 42-copy base the bounded soft relaxation and the grid solver reached 22.662421 mHa e₂ after nine rounds. A new W and offset solve followed by 24 rounds reached 20.049533. Sixteen more integer rounds at α=0.02 reached the passing ERCT row. Its D14 was bit-identical throughout both continuations. Extra recovery is material.\n')
    if 'G_42_1_30_6' in data:
        delta=data['CT_42_1_30_6']['e2_mHa']-data['G_42_1_30_6']['e2_mHa']
        add(f"At the same nine-round grid budget, bounded soft training changed e₂ by {delta:+.6f} mHa versus G without soft training. No matched long continuation was run for G.\n")
    add('**Reordered terminal rotations.** T retains the same rooted topology. Only disjoint terminal rotations pass earlier rotations on disjoint vertices. The ten selected columns become the two last five-lane batches, with destination gauges replanted. The 42-copy lane pairs were (32,74), (31,59), (33,73), (34,71), (63,70), in zero-based input column numbers. The [pre-lock symmetry control](receipts/order_42_1_6_905_3.json) recovered the original errors. For m=30 the grid solver optimizes all 127 nontrivial cuts on the eight row and column labels. For m=22 the simultaneous product-code solver enforces both families of constraints. These results combine a new chart, bounded soft training and more recovery. They do not isolate the effect of differentiability.\n')
    add('## Scaling on one shared address order per experiment\n')
    add('Each row uses the same fast compiler policy across all 15 loaders. Higher-effort counts appear separately below. Each depth is fitted independently. H is the full signed-bin projection bill before and after the shared permutation with the same projection budget. It is not a physical error. The one-lock L12 row is a re-evaluated #82 reference. The L6 depth-one row uses the selected terminal chart. At greater L6 depths the solver uses that same chart with a shorter recovery budget.\n')
    add('| Code | Locks | e₁ / e₂ (mHa) | H drop | Full CCX | Chemistry |')
    add('|---|---:|---:|---:|---:|---|')
    for s in audit['scaling']:
        k=s['id'];r=data[k]
        drop='—' if s['H_drop_pct'] is None else f"{s['H_drop_pct']:.2f}%"
        add(f"| ({r['m']},{r['L']}) | {s['locks']} | [{fmt(k)}]({r['receipt']}) | {drop} | [{s['fixed_compiler_ccx']:,}]({s['proof']}) | {'Pass' if r['passed'] else 'Miss'} |")
    add('\nL12 used three permutation sweeps and 6, 3, 2, 1, 1 information-set trials for depths 2, 4, 6, 8, 11 respectively. Each fit used five conditional PSD sweeps, a 1.5% step toward their weights, up to 90 L-BFGS iterations on W and offsets with gap retraction, copy rotation, 15 one-body prefix sweeps and nine residual rounds. L6 depths ≥2 used two permutation sweeps, two trials through depth four and one thereafter, 40 L-BFGS iterations at most and four residual rounds. Each PSD solve is exact on the retained numerical span for one block while the others are fixed. The damped coupled fit is local. No failure in this sweep is an infeasibility proof.\n')
    add('## Emitted resources\n')
    add('| Table | Locked CCX | CCX per pass | Loader Q | System Q | T outside loaders | Projection |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for v in sorted((r for r in data.values() if r['projected_score']),key=lambda r:r['projected_score']):
        add(f"| {link(v['id'])} | {v['locked_ccx']} | {v['full_ccx']:,} | {v['max_loader_Q']} | {v['system_Q']} | {v['T_nonloader']} | {v['projected_score']/1.e6:.6f}M |")
    add('\nThe projection is λ_eff × Q × (T outside loaders + 2 × CCX per pass). The resource functions are the official SpinFreeData_V1 functions, with β=7, χ=10 and five lanes. The audit chooses the cheapest replayed implementation per transition on identical input and output words. Fast 4+7, paired-plane beam, static L6 and 3+8 leaders have different search budgets. A passing row compiled only with fast leaders is not a lower bound. Every reported CCX count comes from real operations on all 1,473 reachable addresses in both directions. Each replay checks scratch restoration, cancellation of every HMR phase coefficient, and rejection of six corruptions. A complete pass covers 44,190 directed address checks and 90 negative controls. This does not certify arbitrary incoming words or the salted file-format simulation.\n')
    sel=audit['results'][top]['selected']
    add('Selected pass in application order — '+', '.join(str(v['ccx']) for v in sel)+'.\n')
    add(f"The selected product is {best['lambda_eff']:.12f} × {best['system_Q']} × ({best['T_nonloader']} + 2 × {best['full_ccx']}) = {best['projected_score']:,.3f}. The independently passing [37-copy two-lock control](tables/RA_37_2_24_12.npz) also has a [full strong trace index](results/RA_37_2_24_12_leader16.json).\n")
    for cut in (240,195):
        lim=int((cut*1.e6/best['lambda_eff']/best['system_Q']-best['T_nonloader'])//2)
        add(f"At the selected shape and measured λ_eff, a score below {cut}M permits at most {lim:,} CCX per pass. The current shortfall is {best['full_ccx']-lim:,} CCX.\n")
    add('## Why the joint method works\n')
    add('For a given bank let C be the three disjoint four-sums or the nine rectangle checks. Then C(Bᵢ XOR Bᵢ₋₁)=0 exactly when CBᵢ=CBᵢ₋₁. Over a connected suffix all words must share one syndrome. Setting it to zero is a strictly stronger constraint. This equivalence only handles the low checks. A change to Bᵢ can still violate the output code unless its induced change is also compatible with P.\n')
    add('The native solver writes Bₜ(l) = A(l) XOR cₜ XOR F(l)VₜP, relative to a free anchor word A. This is equivalent to adjacent product-code differences for a common P. The zero-word branch constrains A itself to the low code. A weighted information set chooses the most costly observations first. Coordinate flips then price complete signed words. One set of order swaps spans the full 76-row group and each 127-row rho. Destination sign frames are priced before a swap. The L12 proposal price minimizes over all 64 shared XOR values with at most one edited slot per check per node. The L6 proposal uses a maximum spanning tree of the 4 by 4 grid. The joint discrete projection checks the real product code independently through #82 materialization.\n')
    add('For bit b take N = 2^(b+1). The sign function is the sum over j=0…N−1 of the sampled ±1 sign times [sin(π(t−j))/(N sin(π(t−j)/N))]², evaluated by its finite Fourier series. The cardinal weights are nonnegative and sum to one. The sign is exact on the integer lattice, smooth, and bounded in magnitude by one. A parity check costs half of one minus the product of its signs. Adjacent row differences of each delta eliminate the bank intercept for the nullspace checks of P. The single tail address has no checks. Integer slopes vanish, so an exactly integral start needs bounded dither.\n')
    grad=max(v['max_abs'] for v in tests['tests85']['gradient'])
    ad=max(v['grad_diff'] for v in tests['torch85']['tests'])
    add(f"Across 80 finite-difference probes the largest absolute discrepancy was {grad:.3e}. PyTorch CPU autograd differed from the NumPy derivative by at most {ad:.3e}. The physical gradient probes differed by at most {max(tests['bridge85']['physical_gradient_errors']):.3e}. Separate permutations at both copy counts preserved both official errors to 0.000 mHa at the displayed precision. [Gradient checks](results/tests85.json) · [PyTorch](results/torch85.json) · [Trainer bridge](results/bridge85.json).\n")
    add('## V8-OMEGA recommendation\n')
    add('1. Start a 37-copy pilot with the measured terminal (30,6) chart and keep the verified two-lock (24,12) table as the paired control. Preserve the checkpoint, 76 one-body rows, original fixed shifts, explicit words on dead branches and the new-slot-to-source mapping. The first compression experiment should be a 37-copy (22,6) terminal follower. Its chemistry on 37 copies is unmeasured here.\n')
    add('2. In the SHL320 relock loop, transport W and every row buffer, replant M16, reset stale optimizer directions and keep the selected suffix out of ordinary per-angle snapping. Use the existing 246 early waves and 74 later waves on the remaining prefix. Feed signed bins θ × 64/π to the parity loss. The 76 one-body rows must participate even when the continuous engine only owns two-body variables.\n')
    add('3. At waves 1, 64, 128, 192, 246 and 320, evaluate a four-step bounded relaxation on a copy. Use μ = 0.00025, 0.001, 0.004, 0.016 for the unscaled squared residual objective with one-body weight 0.025 and rank penalty 0.35. Limit each bin to min(0.42, sqrt(10⁻¹⁰/(H+10⁻²²))) from its anchor. Compare against a no-soft projection on the same permutation and compute budget. Keep the lower feasible physical result. These wave locations are proposed, not GPU measurements.\n')
    add('4. Reopen all endpoints together with project_chain. Recompute W, offsets, copy frame and free prefix, then verify every adjacent factor and re-evaluate actual integer words. Only expand after a full pass. The depth curves argue against assuming eleven cheap followers from a successful first lock. Keep the 240M and 195M targets as unachieved research goals.\n')
    add(f"All work used native Windows CPU processes, at most two active numerical workers, single-thread BLAS and an empty CUDA device list. Maximum observed peak working set was {audit['resources']['max_observed_peak_RSS_bytes']:,} bytes per process. The Windows hard working-set limit was 392 MiB for numerical workers. Compiler peaks were sampled. The final process check is in the audit. No WSL, accelerator training, official salts or uploads were used.")
    Path('OMEGA_COTRAIN_REPORT.md').write_text('\n'.join(output)+'\n',encoding='utf8')
if __name__=='__main__':build()
