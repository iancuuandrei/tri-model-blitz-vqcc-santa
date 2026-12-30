# SPDX-License-Identifier: Apache-2.0
"""Human-readable results from the checked JSON and the proof inventory."""
import json,sys,math
from pathlib import Path
D=Path(__file__).parent.resolve()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def main():
    report=read('RESULTS.json')
    V=report['VERIFIED'];P=report['PROJECTED'];hist=report['CERTIFIED']['reference']
    a=V['best_submission'];pf=V['stage3'];hw=V['hardware']
    q=V['stage2'];by={v['name']:v for v in q}
    best=min(q,key=lambda t:max(t['table']['e1_mHa'],t['table']['e2_mHa']))
    first=read('cold.json')['reference']['official']
    score=P['score'];gain=hist['score']-score
    syn=V['stage1'];tr=V['stage2_full_proofs']
    lines=[]
    add=lines.append
    add(f"""# V8-APEX on FeMoCo76o113e · Astra 94

**The new LSB training did not reach the 20 mHa limits.** The lowest-scoring passing export uses Astra 89 B's unchanged physical words with new leader schedules, fixed-word copy scaling and a joint weight and offset refit. Its projected score is **{score:,.2f}**. This saves **{gain:,.2f}** against the previously certified reference. The 255M, 243M and 232M targets remain unmet.

## CERTIFIED

Astra 89 B previously passed three official runs covering {hist['shots']:,} shots at {hist['score']:,.2f} and {hist['ccx']:,} CCX per pass. The local historical summary and all reference inputs are pinned in [inputs94.json](inputs94.json). No new official runs, salts, binary submissions, cloud jobs or uploads were performed.

## VERIFIED

### Exported table

| Gate | Independent result | Required |
|---|---:|---:|
| One-body error | {a['e1_mHa']:.9f} mHa | ≤ 20 |
| Two-body error | {a['e2_mHa']:.9f} mHa | ≤ 20 |
| Effective λ | {a['lambda_eff']:.12f} | ≤ 46.935 |
| Λ | {a['Lambda']:.12f} | > 49 |
| Gap | {a['gap']:.12f} Ha | > 3.914898, in domain |
| Loader width | {pf['max_nq']} | ≤ 128 |
| Z_POW and residual HMR phase | 0 and 0 | both zero |

The two-body margin is **{20-a['e2_mHa']:.9f} mHa**. The gap clears the requested floor by {a['gap']-3.914898:.9f} Ha. Small numerical changes warrant a fresh replay. [best_submission.npz](best_submission.npz) is the numerical archive. [independent_best.json](independent_best.json) reparses the original FCIDUMP and fixed shifts in a separate CPU process. Its official dictionary matches the cache-based check exactly.

Archive SHA-256 `{a['sha256']}`  
Physical words SHA-256 `{a['word_sha256']}`

### Stage 1 · Synthetic loaders

The same cross-lane parity map is used at both endpoints. In the free case the syndrome of the XOR may vary by bank. In the planted case each endpoint has the identical high-only value. These tests cover every legal address, including 76 through 79 in the mixed bank and the last address 1,472.

| m | Mode | Low groups | High | Low | Mixed writes | CCX | Width | Directed | Rejections |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    for t in syn:
        add(f"| {t['m']} | {'Planted' if t['planted'] else 'Free'} | {'+'.join(t['split'])} | {t['hi']} | {t['low']} | {t['W']} | {t['ccx']} | {t['nq']} | {t['checked']:,} | {t['killed']}/6 |")
    add("""
The m = 20 compiler joins the two single writes. At m = 18 and 16 a five-column block has 90 or 80 columns, respectively. The ordinary 5+5+5 decomposition used 135 or 120 mixed writes. The 8+7 decomposition cut this to 123 or 109, with different live-register costs. The 202 and 186 CCX results require the latter decomposition in this experiment. [stage1.json](stage1.json) records all ten trials.

### Bank labels and involution

Write the low-three-bit check as H. Its rows have no support on bits 3 through 5. Stacking a shared H with itself has rank r. At each node a fixed syndrome leaves 15 − r free low bits and 15 free higher payload bits. A planted loader exposes Hx as controls, writes only in the kernel of H, and reverses the exposing CNOTs. Both directions see the same Hx = Hy = s(h). The free-offset version cannot use those extra controls in general.

Each bank has 2^r candidate labels before rank requirements, or 1,024, 4,096 and 16,384. A full-rank 93 × r label table admits the product of (2^93 − 2^i) for i = 0 through r − 1. Requiring independence from the 13 public and sign columns on the first 92 banks gives 2^r times the product of (2^92 − 2^(13+i)). This count precedes any quadratic-span condition. Bank 92 contributes the leading 2^r factor.

For the cold continuous chart the exact separable quadratic search enumerated every low-three-bit tuple in each five-word cell, with carry-aware rerounding of its higher bits. For each bank it summed the minimum conditional cost over the participating cells. Both 12- and 14-follower objectives had a unique minimizer in every bank at all three ranks. No bank label stayed arbitrary at the minimum. The minimizing columns had ranks 10, 12 and 14, combined ranks 23, 25 and 27 on the complete banks, and quadratic rank 93 in all six cases. This establishes optimality for that fixed diagonal surrogate. The GPU optimizer independently selected feasible labels as locks accumulated. The labels were not forced to equal the surrogate optima.

[bank_optima.json](bank_optima.json) contains the actual 93-entry tables. [bank_proofs.json](bank_proofs.json) verifies the resulting controls on full synthetic transitions. Every such proof passed with six rejected mutations.

### Stage 2 · Full SHL320

The isolated CPU checks measured the cold gap-corrected state at %.6f mHa and the refined prelock state at %.6f mHa in two-body error. The numerical source is Astra 83's hash-checked D/probe/refined state, descended from its 62,000-step cold fit. No previously quantized grid initializes the new arms.

Each completed trajectory includes 320 stiffness waves, all 104,775 two-body angle locks and 37,720 accepted solver steps including any shared prefix. A shared prefix is reused only when every earlier nearest lock was unforced and the complete frozen set admits a joint solution under the new checks. Each bank maintains an affine binary system. Free offsets add one direction per syndrome component and transition in that bank. Planted runs tie the endpoint syndromes directly. Every physical table includes the 76 one-body rows. The one-body solve conditions on the four two-body rows in bank 4. No bank patch is needed.

The refined tree passes the formal sign test on only one adjacent pair before reordering. The source fitted follower constraints after its unconstrained grid. Here commuting edges were ordered by curvature, continuous angles were transformed into the physical M16 convention, and each new lock had to preserve feasibility. R denotes a run that also changes the sign representation when an entire bank can be transformed consistently and penalizes angles outside the selected interval. C denotes a local five-word lookahead. The B2_14, M1_14 and A2R_14 trajectories use a full-turn periodic distance to the allowed interval and recenter free angles at each wave. These changes preserve the definition of the checks.

All values below are from CPU-only calls to the unmodified evaluator. Initial means the first full numerical table including its one-body grid and gap correction. Final includes discrete single and paired edits and a coupled weight and offset refit. All errors are in mHa.

| Run | Checks | Followers | Shared waves | Initial e1 | Initial e2 | Final e1 | Final e2 | Final λeff | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|"""%(V['cold_inputs']['continuous/gap_corrected']['e2_mHa'],V['cold_inputs']['probe/refined']['e2_mHa']))
    for t in q:
        i=t['initial'];z=t['table']
        rs='/'.join(str(v) for v in sorted(set(t['widths'])-{0}))
        add(f"| {t['name']} | {'planted' if t['planted'] else 'free'} r={rs} | {t['nf']} | {t['shared_prefix']} | {i['e1_mHa']:.4f} | {i['e2_mHa']:.4f} | {z['e1_mHa']:.4f} | {z['e2_mHa']:.4f} | {z['lambda_eff']:.6f} | {'yes' if z['passes'] else 'no'} |")
    mix=by['M1_14'];unif=by['B1_14']
    add(f"""
The mixed free chain used {tr['M1_14']['ccx']:,} CCX versus {tr['B1_14']['ccx']:,} for uniform free m = 18. The mixed table lowered initial e2 by {unif['initial']['e2_mHa']-mix['initial']['e2_mHa']:.4f} mHa and final e2 by {unif['table']['e2_mHa']-mix['table']['e2_mHa']:.4f} mHa. Final e1 increased by {mix['table']['e1_mHa']-unif['table']['e1_mHa']:.4f} mHa. Both tables failed. Their seed and number of waves matched. Their feasible shared prefixes differed.""")
    orig=by['A1_12']['before_offsets_e2_mHa'];bounded=by['A1R_12']['before_offsets_e2_mHa']
    if V.get('stopped_pilot'):
        d=V['stopped_pilot']
        add(f"""
An earlier B2_14 trajectory was stopped after its free-angle representation diverged. The [last CPU diagnostic]({d['path']}) at wave {d['last_measured_wave']} measured {d['e2_mHa']:.4f} mHa. One interval penalty treated equivalent full rotations differently. The replacement run began from cold and used circular distance. The partial pilot is excluded from the completed ladder and archived under diagnostics. Its sampled peak was {d['sampled_peak_MiB']} MiB.""")
    add(f"""
The matched A1 replay shared 240 waves. At that checkpoint e2 was {orig['240']:.4f} mHa. Reframing and the boundary penalty together changed final pre-offset e2 from {orig['320']:.4f} to {bounded['320']:.4f} mHa. On the improved trajectory e2 rose from {bounded['280']:.4f} at wave 280 to {bounded['300']:.4f} at 300. The initial reframing was exact on all 89 banks touched by the two-body rows. The experiment does not isolate the two changes from each other.

Ranking the new tables by the larger of the two errors puts {best['name']} first, with {best['table']['e1_mHa']:.4f} and {best['table']['e2_mHa']:.4f} mHa. The best complete Arm B table had e2 of {V['gate_C']['best_B_mHa']:.4f} mHa. Arm B stayed above 20.3 mHa, so the uniform m = 16 GPU branch was skipped. The separate mixed-width test assigned m = 20 to B1–4, 18 to B5–8 and 16 to B9–14, with nested checks. Its chemistry also failed. The 12-follower free A1 run missed the 19.8 mHa escalation gate, so its 14-follower variant was skipped. The planted A2 arm was tested at both depths.

A separate diagnostic kept the angles fixed and performed 20 rank-constrained weight sweeps without the normalization penalty. The best two-body error across eight grids was {min(t['e2_mHa'] for t in V['weight_only_diagnostics']):.5f} mHa, on the initial ten-follower words. That table failed the other gates as well. These finite searches do not establish infeasibility. One-body recovery often increased e2 and normalization while reducing e1. [RESULTS.json](RESULTS.json) records optimizer stop reasons, including line-search failures and iteration limits. [trials.csv](trials.csv) preserves both table stages and all fixed-word trials. [waves.csv](waves.csv) records the CPU vector diagnostics before offset correction. Each native run contains a controls file checking every locked transition at both stages, and at least one actual gate trace per width.

### Complete chain replays

| Table | CCX/pass | Maximum width | Directed checks | Rejections | Chemistry |
|---|---:|---:|---:|---:|---|""")
    for name,p in tr.items():add(f"| [{name}]({p['proof']}) | {p['ccx']:,} | {p['nq']} | {p['checked']:,} | {p['mutations']}/90 | failed |")
    add(f"| [Export](proof_best.json) | {pf['ccx']:,} | {pf['max_nq']} | {pf['checked']:,} | {pf['killed']}/90 | passed |")
    add(f"""
### A smaller first loader on fully planted chains

When all fourteen transitions share the invariant, B0 itself satisfies H B0 = s(h). Subtracting the pure-high and pure-low axes annihilates this syndrome. The remaining mixed output rank is at most 30 − r. B0 starts with zero words, so it cannot use the five gauges or r syndrome columns as invariant inputs. The dedicated emitter starts with only the constant and seven high-address bits, then supplies the five post-conjugation sign bits as additional high-only outputs. No payload bit is assumed to be a clean ancilla. The generic B0 search on the low-rank table was stopped and replaced with this construction.

On the measured 14-follower planted m = 18 words the first loader cost {tr['B2_14']['ccx_by_batch'][0]} CCX. Its whole pass cost {tr['B2_14']['ccx']:,}. The m = 20 planted pass cost {tr['A2R_14']['ccx']:,}, including {tr['A2R_14']['ccx_by_batch'][0]} for B0. Both physical tables failed chemistry.

The [synthetic B0 tests](zero_synthetic.json) measured 247, 233 and 219 CCX for m = 20, 18 and 16. The [complete synthetic m = 16 chain](synthetic/complete16/proof.json) uses the curvature-optimal rank-14 labels, one 219-CCX B0 and fourteen 186-CCX followers. It passed 44,190 directed checks and rejected 90 mutations at 2,823 CCX. There are no molecular weights or chemistry results for this synthetic fixture.

### Stage 3 · Passing export

The export retains Astra 89 B's eight m = 22 followers. In the new 3+8 schedules B3, B6 and B9 each use 271 CCX, down from 272. The delayed quadratic anchor search reduced B0 from 284 to {pf['rows'][0]['ccx']} CCX. The remaining zero-loader trials and selected options are in the control directory. The selected costs from B0 through B14 are {', '.join(str(t['ccx']) for t in pf['rows'])}.

The proof reopens compressed JSON operations, reconstructs the physical endpoints from the final archive, and runs two packed simulators. Both directions are checked on all 1,473 reachable addresses. A separate coefficient is tracked for every HMR outcome. The export has {pf['hmr']:,} HMR events, zero residual phase, clean scratch, unchanged selection and no rotations. Each loader rejected output, address, workspace and phase faults, a removed CCX and a removed CZ. The proof covers the specified reachable boundaries. It does not assert arbitrary dirty inputs.

B14 has mixed output rank {pf['b14_screen']['m']} and low-address rank {pf['b14_screen']['low_rank']}. The fixed words cannot use the tested m = 16, L = 12 or L16 ≤ 8 replacements. No speculative B14 discount was taken.

Pure copy scaling takes each amplitude to its positive square-root scale and compensates its offset. The fixed-word continuation then optimizes the weights and offsets jointly. It leaves all angle bits unchanged and enforces the target gap by an analytic rescaling. Effective λ fell from {first['lambda_eff']:.10f} to {a['lambda_eff']:.10f}, a drop of {first['lambda_eff']-a['lambda_eff']:.10f}. This is smaller than the proposed 0.01 to 0.07 range. The selected candidate is {a['source']}. Its full loader proof is independent of the weight optimization.

### Resource evidence

The {len(hw['jobs'])} completed native GPU jobs ran serially. Sampled device peak was {hw['max_sampled_gpu_MiB']} MiB. Peak Torch reservation was {hw['max_reserved_MiB']:.0f} MiB. The highest recorded host working sets were {hw['max_gpu_host_bytes']/2**20:.1f} MiB for training and {hw['max_cpu_receipt_bytes']/2**20:.1f} MiB for CPU readback. Device usage returned to {hw['gpu_final'][2].strip()}. See [gpu_jobs.csv](gpu_jobs.csv) and [gpu_final.csv](gpu_final.csv).

## PROJECTED

The official preparation model returns 405 qubits and 6,439 non-loader Toffolis. The projected walk uses 6,439 + 2 × {pf['ccx']:,} = {pf['walk']:,} Toffolis. Multiplying by the verified effective λ and 405 gives **{score:,.2f}**. This is a local model result with no new official shots. Failed chemistry tables have no eligible score.

For the synthetic 2,823-CCX chain, inserting a hypothetical effective λ of 46.935 gives {P['conditional_m16_arithmetic']['score_if_chemistry_passed']:,.2f}. This is arithmetic only. Reaching it requires a molecular fit that passes every chemistry gate.

### Colab A100/H100 recipe

1. Start with one assigned GPU and the hash-checked reference data and refined checkpoint. Keep the CPU verifier in a separate process. Port the Windows working-set limiter and mutex to Linux and replace DLL loading with locally built shared libraries. Use the GPU's native NVRTC architecture.
2. First reproduce the A1 control using one CUDA stream, the FP64 anchors, TF32 disabled and the full 320-wave schedule. Compare all 80-wave checkpoints and the CPU receipts. Keep one CPU thread per math library.
3. Reuse an unforced prefix only after prefix94.py accepts every lock. Vary the cross-lane information set and lane ordering with the same step budget. Target the wave 280–320 interval and compare one-body offset recovery separately. Measure a single arm before raising any batch size.
4. Save the frozen mask, physical chart, tree and weights at each checkpoint. Recompute the gap, verify both sectors and repeat the raw-FCIDUMP and 15-loader checks on each promoted result. No cloud speedup or quality gain has been measured.

[Reproduction](REPRODUCE.md) · [Checksums](SHA256SUMS.txt) · [Discovery record](discovery.json)
""")
    (D/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    data=dict(discovery_id='D-CHEM-0030',title='Fully planted low-bit controls compress B0 as well as the followers',
        source_run=D.name,status_tag='VERIFIED',parent_experiment_passed=False,component='unified_solver',
        hypothesis='Shared low-three-bit parity checks and planted high controls might permit 12 to 14 followers within the FeMoCo error gates.',
        mechanism='Maintain one affine feasibility system per high bank during stiffness locking. Reframe a whole bank only if every frozen word has a joint completion. Expose identical endpoint syndromes as involution controls. For a fully planted chain the first loader also has mixed rank at most m. Emit its five gauge bits as high-only outputs from the public address basis.',
        requires=['11/127/37 cold continuous state','physical pure M16 sign convention','all 1473 rows','shared or nested H with no MSB support'],
        provides=['compressed B0 for fully planted chains','exact gate traces and rank checks','independent raw chemistry receipts','improved schedules for the inherited 89 B words'],
        incompatible_with=['using a changing delta syndrome as a free endpoint control','unconditional transfer of chemistry from synthetic or predecessor tables'],
        relaxes_assumptions=['full row-local L=15 needs no quartet parity between distinct low addresses','a change of sign convention can be accepted by checking every frozen constraint in the bank'],
        resource_delta=dict(synthetic_full_m16_ccx=2823,synthetic_B0_by_m={'20':247,'18':233,'16':219},best_ccx=pf['ccx'],ccx_delta_vs_89=pf['ccx']-3817,planted_by_m={'20':218,'18':202,'16':186},free_by_m={'20':228,'18':218,'16':204},projected_score=score),
        assumptions=['Reachable loader endpoints in both directions','Diagonal curvature only for the exhaustive bank-label optimality result','No official shots on any new archive'],
        evidence=['synthetic/complete16/proof.json','zero_synthetic.json','stage1.json','bank_optima.json','bank_proofs.json','trials.csv','proof_best.json','independent_best.json','RESULTS.json'],
        counterexamples=[f"The bounded 12-follower free m=20 arm finished at {bounded['320']:.6f} mHa before offset recovery.",'No new SHL chain passed all gates. The export retains the predecessor words.'],
        implementation_patch=['zero94.py','leaderplant94.py','locks94.py','bound94.py','bounded94.py','bank94.cpp','leader94.py','scale94.py','costfit94.py'],
        reproduction_command='powershell -File audit_input94.ps1',unresolved_questions=['Can a joint late-wave update preserve the stiff rows and still release enough low bits for the one-body fit?','Can the new weight table pass an official assessment?'])
    save('discovery.json',data)
if __name__=='__main__':main()



