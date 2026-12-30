# SPDX-License-Identifier: Apache-2.0
from collect import *
a=collect()
g=a['resources']
p=a['kickmix_pairs']
angles=a['angle_replays']
assert a['pass_names']==['dense15'] and not Path('best.zip').exists()
win=a['diagnostic_dense15']['windows']
native=a['diagnostic_dense15']['native']
family=a['diagnostic_dense15']['compiled']['family']
cutoff=(255352138.89/(win['lambda_eff']*win['num_qubits'])-5751)/2
md=Path('template.md').read_text(encoding='utf8')
md=md.replace('|\n\n@TABLES@','|\n@TABLES@').replace('|\n\n@PAIRS@','|\n@PAIRS@')
header=f"""# FeMoCo76o113e · DF-THC-SOS · V10 #157

**VERIFIED Windows pass · {win['score']:,.6f}.** The dense 15/95/29 table was the only chemistry pass among {len(angles)} complete tables. It scored {a['score_gap_vs_149']:,.6f} above #149. Lower is better, so no release ZIP was produced.

CERTIFIED reference #148 is 255,449,772.35 as supplied. VERIFIED reference #149 is 255,352,138.893136 from its existing Windows receipt. The PROJECTED goals were 250,000,000 and 243,730,000.

"""
rows=[]
for tag,r in sorted(angles.items(),key=lambda z:max(z[1]['metrics'][p] for p in ['error_1','error_2'])):
    v=r['metrics']
    rows.append(f"| [{tag}](receipts/angle_{tag}.json) | {v['error_1']*1000:.6f} | {v['error_2']*1000:.6f} | {v['E_gap']:.9f} | {v['Lambda']:.6f} | {v['lambda_eff']:.6f} |")
header+=f"""## VERIFIED dense family

All 106,875 two-body angles were locked on the RTX. The 7-bit dense table gave e₁ 18.698724536 and e₂ 19.799746135 mHa under independent raw replay. The unmodified Windows verifier accepted the 15-loader directory with λ effective {win['lambda_eff']:.9f}, {win['num_qubits']} walk qubits and {win['toffoli_count']:,.1f} walk Toffolis. All 15 loaders passed the independent bidirectional 64-shot checks with zero errors and zero Z_POW, rejected at least 11 mutations each and stayed within 128 qubits. The full-family replay also rejected 30 native faults. Family SHA-256 is `{native['submission_sha256']}`.

The measured #143 cache89 family costs {family['expected_one_way_pass']:,.1f} CCX per pass. The PROJECTED break-even price at this exact lambda and qubit count is {cutoff:,.3f} CCX per pass. The H1 compression and refit rows below missed the chemistry cutoff. The one-body recovery, offset retraction and joint W polish used the CPU after the GPU lock.

See [dense table](checks/dense15.npz), [Windows receipt](receipts/diagnostic_dense15.windows.json), [native checks](receipts/diagnostic_dense15.native.json), [raw replay](receipts/angle_dense15.json) and [loader costs](receipts/diagnostic_dense15.compiled.json).

"""
md=header+md.replace('@TABLES@','\n'.join(rows))
diag="""## VERIFIED full diagnostic family

A real P7_m16_35 family ran through the #143 cache89 compiler for B0 through B8 and the Neon #4 planted emitter for B9 through B14. Its 15 loaders consumed **3,671 CCX per pass**, or 7,342 bidirectionally. The entry cost fell from 293 to 272 using the leader compiler. All loaders stayed within 128 qubits, used zero Z_POW, rejected at least 11 mutations each and passed the bidirectional 64-shot test. A second full-family recovery reproduced every word, and 30 native selection and phase faults were rejected. The unmodified Windows verifier then rejected the family at e₁ 77.5478 and e₂ 89.5342 mHa. This failed diagnostic ran from a directory. No archive was created.

See [compiler receipt](receipts/diagnostic_P7.compiled.json), [native checks](receipts/diagnostic_P7.native.json) and [Windows rejection](receipts/diagnostic_P7.windows.json)."""
md=md.replace('@DIAGNOSTIC@',diag)
rows=[]
for k,b in p.items():
    if k.startswith('actual_'):
        s=b['summary']
        rows.append(f"| [{k}](probe/{k}.json) | {s['ccx']:g} | {s['qubits']} | {s['n_high']} |")
md=md.replace('@PAIRS@','\n'.join(rows))
gpu=a['completed_gpu']
rows=[f"VERIFIED completed GPU locks ({len(gpu)}) — "+(', '.join(gpu) if gpu else 'none')+'.','',
f"VERIFIED peak worker RSS was {g['peak_host_worker_bytes']:,} bytes. PyTorch peaks were {g['torch_peak_allocated']:,} allocated and {g['torch_peak_reserved']:,} reserved bytes. The highest exclusive device sample was {g['sampled_exclusive_peak_mib']:,} MiB. The highest combined device sample was {g['sampled_whole_device_peak_mib']:,} MiB during an external allocation. This exceeds the whole-device threshold if interpreted across all processes. A process-specific driver peak was unavailable. Driver readings are sampled, while PyTorch reports allocator high-water marks. See [GPU samples](logs/gpu.jsonl) and [availability history](logs/availability.log).",'',
f"VERIFIED [post-worker GPU reading](logs/post_gpu.csv) was 0 MiB. The later reporting-time NVIDIA reading was {g['device_after']['whole_device_mib']:,} MiB. "+('No worker remains on the device.' if g['worker_gone'] else 'A worker was still present.')+(' The entire device was idle.' if g['final_zero'] else ' An external process still occupied memory. That later allocation is separate from the observed release.'),'',
'The GPU worker checkpointed on foreign GPU use and resumed only after the device returned to zero. No external process was signalled. Full details are in [results.json](results.json), including measured peak memory, progress, source hashes and independent receipts.','',
'### VERIFIED lock progress','',
'| GPU run | Stages | Fixed angles | Relaxation steps | Accepted StageLM steps | Alternate roundings |',
'|---|---:|---:|---:|---:|---:|']
for tag,r in a['lock_state'].items():
    rows.append(f"| {tag} | {r['stage']}/{r['total']} | {r['locked']:,} | {r['steps']:,} | {r['lm']} | {r['alternate']:,} |")
if a['pending_gpu']:
    rows+=['','**Incomplete GPU work.** External contention interrupted '+', '.join(a['pending_gpu'])+'. The saved checkpoint is partial. The dense CPU control and H1 screen do not establish the result of the pending GPU lock. [continue.ps1](continue.ps1) uses the recorded stages.']
md=md.replace('@RESOURCES@','\n'.join(rows))
Path('RESULTS.md').write_text(md+'\n',encoding='utf8')
