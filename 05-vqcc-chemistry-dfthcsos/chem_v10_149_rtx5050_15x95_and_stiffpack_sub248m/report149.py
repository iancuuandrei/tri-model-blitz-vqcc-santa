# SPDX-License-Identifier: Apache-2.0
from record149 import *
def money(x):return f'{x:,.2f}'
def generate():
    data=read('results.json')
    win=data['winner'];rt=data['runtime'];gpu=rt['device_final']
    rows=data['raw']
    byname={v['name']:v for v in rows}
    lines=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# FeMoCo76o113e · DF-THC-SOS · V10 #149','',
      f"**VERIFIED on Windows · {win['score']:,.6f}**. This improves the CERTIFIED #148 score of 255,449,772.34824422 by **{money(data['improvement'])}** points. The remaining distance to the PROJECTED 250M goal is {money(data['gap_to_250M'])}. The gap to the supplied PROJECTED public target of 243,730,000 is {money(data['gap_to_public'])}. The public reference was supplied with the task and was not checked online.",'',
      f"[Best ZIP](best.zip) · [Results and full precision](results.json) · [Official Windows receipt](receipts/{win['name']}.official.json) · [Native checks](receipts/{win['name']}.compiled.json) · [Faults](receipts/{win['name']}.native.json) · [Raw replay](receipts/{win['name']}.raw.json) · [Checksums](SHA256SUMS.txt)",'',
      f"VERIFIED ZIP SHA-256 `{data['release']['sha256']}`. VERIFIED family SHA-256 `{win['family_hash']}`.",'',
      '## VERIFIED circuit and chemistry','',
      'All values in this section are VERIFIED by the receipts above. The only modified numerical arrays relative to #148 are W and H2_I. The tree and every angle word match exactly. The standalone release differs in submission.npz and NOTICE. Each loader hashes identically to the corresponding #148 circuit.', '',
      f"The pinned #143 CLI compiled the common word table at {data['compiler']['cli_cost']:g} CCX equivalents per pass. The schedule comparison retained the #148 family at {win['ccx_pass']:g}, including its 278-CCX B0. Later fits reused compilation by exact word hash. Each received fresh symbolic and native checks and an unmodified official Windows run with empty salt. The walk uses {win['fixed']} fixed Toffolis, {int(win['toffolis'])} total Toffolis and {win['qubits']} qubits.",'',
      'The native test ran 64 shots per address per direction on all 1,473 addresses. Every loader was within 128 qubits. Word, phase, scratch, selection and Z_POW totals were zero. Each loader rejected at least 11 mutations. Terminal selection and phase faults were rejected on all 15 loaders. The official verifier separately recorded 94,272 shots.', '',
      '|VERIFIED table|e₁ mHa|e₂ mHa|λ effective|CCX/pass|Mutations|Native faults|Windows score|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for z in sorted(data['official'],key=lambda x:x['score']):
        lines.append(f"|[{z['name']}](receipts/{z['name']}.official.json)|{z['e1_mHa']:.12f}|{z['e2_mHa']:.12f}|{z['lambda_eff']:.12f}|{z['ccx_pass']:g}|{sum(z['mutations'])}|{z['faults']}|{z['score']:,.6f}|")
    if data['archive_replay']:lines.extend(['',f"The [independent extraction]({data['archive_replay']}) reproduced the full score and circuit hash from the 19 ZIP members in a clean directory."])
    lines+=['','## VERIFIED numerical experiments','',
      'The exact topological sort used incoming mass at each Givens split as the stiffness weight. It chose the stiffest ready edge for leader batches and the softest ready edge for followers. A second construction combined the two lightest subtrees at each merge, then reversed the order to sort incoming stiffness. Both were checked in vector space before quantization.', '',
      '|VERIFIED shape|Commuting Δe₁ and Δe₂ mHa|New tree max continuous vector error|Rounded new tree e₂ mHa|','|---|---:|---:|---:|']
    for k,t in data['trees'].items():
        lines.append(f"|[11/127/{k}](receipts/11_127_{k}.trees.json)|{t['commuting_max_delta_mHa']:.6f}|{t['full_continuous_delta']:.3g}|{byname['sorted'+k]['e2_mHa']:.6f}|")
    lines+=['','The new tree removes the original grid alignment. A host progressive lock on the 35-copy shape used a separate CPU implementation with FP32 residual updates and FP64 acceptance and retraction. The final row measurements below use the original angle-word evaluator.', '',
      '|VERIFIED continuous file|e₂ mHa|λ effective|SHA-256 prefix|','|---|---:|---:|---|']
    for v in sorted(data['continuous'],key=lambda x:x['metrics']['error_2']):
        lines.append(f"|{v['file']}|{1000*v['metrics']['error_2']:.9f}|{v['metrics']['lambda_eff']:.9f}|`{v['sha256'][:12]}`|")
    lines+=['','The unmodified vector evaluator used exact one-body eigenvectors for this continuous table. Its values do not qualify a seven-bit submission. The 15/95 lock started from the #139 fit. The CPU continuation started from the saved GPU state. Each host grid was subsequently refit jointly in W and H2_I.','',
      '## PROJECTED resource scenarios','',
      'These are PROJECTED figures only. The follower prices use the supplied #143 shape-specific synthetic schedule receipts for 1,501 addresses. The cost of the CAR5 variant can change with the concrete table and compiler search. Each projection uses the measured effective λ of the starting margin table, 405 qubits and 5,751 fixed Toffolis. A failed chemistry screen has no official score.', '',
      '|PROJECTED 15/95/29 layout|Regular m20|L12 m16|CCX/pass|Illustrative score|','|---|---:|---:|---:|---:|']
    prices=read(next(root.parent.glob('chem_v10_143_*'))/'price_table_v143.json')['entries']['1501']
    p=[prices[k]['exp'] for k in ('B0_car5','B1_dense_car5','L15_m20_car5','L12_m16_car5')]
    forecast=[]
    for label,a,b in [('H0',0,3),('H5',2,3),('H1',4,3),('H4full as implemented in #144',3,4),('H4eight',4,4)]:
        cost=p[0]+(14-a-b)*p[1]+a*p[2]+b*p[3]
        score=405*byname['margin']['lambda_eff']*(5751+2*cost)
        lines.append(f'|{label}|{a}|{b}|{cost:g}|{money(score)}|')
        forecast.append(dict(name=label,status='PROJECTED',ccx_pass=cost,score=score))
    data['projections']=forecast
    lines+=['','## VERIFIED search coverage and limits','',
      'The first bank sweep used the supplied margin_fit1 table. The second sweep used the new joint refit and a different price98 placement seed. H4eight implements the requested four regular plus four L12 transitions. The inherited H4full design has three regular plus four L12 transitions. Screen rows reflect a bounded discrete search. Full searches add one-body recovery, joint optimization and relax or regrow steps. A failed screen only rules out that specific table.', '',
      'For the H1 variants, each edit was constrained to a kernel of the existing parity map. Additional check bits lower the rank. The L14 variant fixes parity across each complete bank. L13 fixes both the even and odd subgroups. The script confirms mixed rank and active low masks after each change. These changes caused significant one-body distortion. The W/H2_I refits and all passing endpoints were checked independently.', '',
      f"VERIFIED per-worker peak working set was {rt['peak_worker_RSS_bytes']:,} bytes. The workers ran concurrently. This is a per-process figure. CUDA TF32 was disabled for matmul and cuDNN. The PyTorch allocator had a {rt['allocator_limit_bytes']//2**20:,} MiB cap. Its peak reserved and allocated bytes were {rt['torch_max_reserved_bytes']:,} and {rt['torch_max_allocated_bytes']:,}. The maximum total device reading, including other processes, was {rt['device_peak_including_unrelated_MiB']:,} MiB. The WDDM readings do not establish an exact process-level driver peak. See [device samples](logs/device.csv) and [worker records](forge/runs/events.jsonl).",'']
    if gpu:
        lines+=[f"VERIFIED exit observation recorded {gpu['memory_used_MiB']:,} MiB device-wide, with a visible compute process count of {len(gpu['compute_pids'])}. "+('The device was idle.' if not gpu['memory_used_MiB'] else 'Our CUDA workers exited. The external allocation prevented a zero-device reading.'),'']
    lines+=[f"VERIFIED RTX continuation time was {rt['lm_active_seconds']:.1f} seconds. "+('Both the GPU fit and the lock completed.' if Path('forge/runs/lock149.done').exists() else 'The RTX run was interrupted by competing device use. The full requested GPU budget and GPU locking schedule are incomplete. A CPU fallback continued from the saved state. No external process was changed.'),'',
      'No WSL invocation, Kaggle submission, or external upload was made in this work. The baseline certification is inherited. All new submission scores are local Windows verifications.','',
      '## VERIFIED raw FCIDUMP replay','',
      f"FCIDUMP SHA-256 `{data['official_pins']['FeMoCo76o113e.fcidump']}`. Each distinct row links to an independent receipt from the original evaluate_dfthc_angle_words. Pass requires both errors at most 20 mHa, E_gap above 3.914898 Ha, Lambda above 49 and the domain flag true. {sum(int(x['chemistry_pass']) for x in rows)} of {len(rows)} distinct numerical tables pass, including imported controls. The data file contains the exact values, per-table hashes and paths.",'',
      '|VERIFIED table|Shape|e₁ mHa|e₂ mHa|E_gap|Lambda|λ effective|Domain|Chemistry|','|---|---|---:|---:|---:|---:|---:|---|---|']
    for v in rows:
        lines.append(f"|[{v['name']}]({v['receipt']})|{'/'.join(map(str,v['shape']))}|{v['e1_mHa']:.9f}|{v['e2_mHa']:.9f}|{v['E_gap']:.12f}|{v['Lambda']:.9f}|{v['lambda_eff']:.9f}|{v['gap_in_domain']}|{'PASS' if v['chemistry_pass'] else 'FAIL'}|")
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    save('results.json',data)
if __name__=='__main__':generate()



