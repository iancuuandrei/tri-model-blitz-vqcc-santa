# SPDX-License-Identifier: Apache-2.0
from bundle import *
def write():
    r=load('results.json')
    raw=r['raw'];rec=r['records'];w=rec['lower'];m=raw['lower'];s=r['score'];n=w['native']
    p=r['pins'];d=r['gpu']
    a=[];line=a.append
    line('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# FeMoCo #129 · Windows record strike\n')
    line(f"**VERIFIED · {s:,.5f}** on 11/127/37, J = 5, 7-bit. The Windows evaluator accepted 94,272 shots per direction. The score is {r['improvement_over_100']:,.2f} below #100 and {r['gap_to_244M']:,.2f} above the supplied 244M benchmark. Neither 250M nor 243M was reached.\n")
    line('**CERTIFIED** applies only to the inherited #100 result of 259,432,880.4229087. No WSL certification was run here. The supplied 3,598-CCX reference was not reconstructed. The actual winning family has 3,599 CCX.\n')
    line('[19-file ZIP](best.zip) · [NPZ](exports/lower.npz) · [15 loaders and audit](compiled_best/audit.json) · [Official Windows receipt](receipts/native_lower.json) · [Raw replay](receipts/lower.json) · [Data](results.json) · [SHA-256](SHA256SUMS.txt)\n')
    if 'package_recheck' in r:
        line('A [second official Windows run](receipts/recheck.json) checked all 19 ZIP members and reproduced the score with a new 64-shot salt. Both calls used the same canonical submission.\n')
    line('## Winning calculation\n')
    line(f"e₁ = {m['e1_mHa']:.12f} mHa, e₂ = {m['e2_mHa']:.12f} mHa, gap = {m['E_gap']:.13f} Ha. The remaining e₂ budget is **{20-m['e2_mHa']:.9f} mHa**. The official score is {m['lambda_eff']:.14f} × 405 × (6,439 + 2 × 3,599). The largest loader uses 128 qubits. At this λ, 3,199 CCX is the largest integer price below 244M, a 400-gate gap.\n")
    line('The new fit keeps all angle words and tree edges from #100. Signed L-BFGS and gap-constrained line searches changed W and H2_I. The H2_I-only step reduced e₁ from 19.961023 to 19.715247 at unchanged e₂ and about +0.002672 in λ. B10, B12 and B14 use the inherited #125 GL(11) circuits. The other 12 winners are #100 circuits. The savings come from their combination with the new coefficients.\n')
    line('## Full circuit receipts\n')
    line('**VERIFIED** means independent raw FCIDUMP chemistry and unmodified Windows recovery on decoded KMBs. Each family passed four distinct seeds × 16 shots per address per direction. Each has 135 symbolic mutation rejections across the 15 loaders and zero selection, workspace, phase, word and Z_POW errors. The official simulator also rejected [one injected fault per winning loader](receipts/native_mutations.json). **PROJECTED** marks arithmetic using measured costs and λ without a single-call score receipt, or explicit hypothetical prices.\n')
    line('| Family | CCX/pass | Q | λ_eff | Score | Evidence |\n|---|---:|---:|---:|---:|---|')
    for key in ['start','head','fixed','fixed2','lower','lower_strict','m14']:
        z=rec[key];u=raw[key.removesuffix('_strict')]
        nn=z['native']
        src=f"[VERIFIED](receipts/native_{key}.json)" if nn else 'PROJECTED'
        line(f"| [{key}]({z['audit']}) | {z['CCX']} | {z['Q']} | {u['lambda_eff']:.9f} | {z['projected_score']:,.5f} | {src} |")
    line('\nEvery column below gives CCX in loader order. Start compares strict #124 with #100 and #121. Head, fixed, fixed2 and lower share identical words, so they reuse exact delta matches and include #125. All received distinct family recoveries. The lower hybrid uses the reachable sign gauges for B1–B14. The strict control supports arbitrary input words. The 15/95/29 winner uses #112 strict leaders and #124 strict B14.\n')
    line('| Batch | Start | Lower hybrid | Lower strict #124 | m14 strict |\n|---|---:|---:|---:|---:|')
    for i in range(15):line('| B%d | '%i+' | '.join(str(rec[k]['counts'][i]) for k in ['start','lower','lower_strict','m14'])+' |')
    line('\n## All endpoint replays\n')
    line('The raw gate requires e₁ and e₂ ≤ 20 mHa, gap ≥ 3.914912 Ha and official acceptance. Each name links to the raw receipt. The two #123 imports are controls. The a-series branches independently from fixed to avoid accumulating a failed lock. Code trials preserve the 16-dimensional variation space and enforce L10. The m and t series cumulatively lock B14, B12, B10, B8, B6, B4 and B2. After a failure, later rows measure feasibility only. Odd locks continue m2. The retry screened 14 orders and seeds.\n')
    line('| Endpoint | Operation | e₁ mHa | e₂ mHa | Gap Ha | λ_eff | Gate |\n|---|---|---:|---:|---:|---:|---|')
    act=dict(start='initial snap',head='headroom snap',mild='free leaders',fixed='fixed words',fixed2='continuation',micro='leader retry',lower='line search',margin_fit1='margin seed',three_fit2='three seed')
    for x in r['events']:
        if x['kind']=='projection':act[x['name']]=f"B{x['j']} r{x['rank']} L{x['L']}"
    for key in ['margin_fit1','three_fit2']+r['order']:
        u=raw[key]
        line(f"| [{key}]({u['receipt']}) | {act[key]} | {u['e1_mHa']:.6f} | {u['e2_mHa']:.6f} | {u['E_gap']:.9f} | {u['lambda_eff']:.7f} | {'PASS' if u['green'] else 'FAIL'} |")
    line('\n## What limited the score\n')
    line('The four #100 r20 transitions were L15. Enforcing r16 and L12 together increased the two-body error on all four. The B14/B12/B10 L10 and r14 replacements also failed. In the margin run, B14 passed, and the next B12 lock failed at 20.703091 mHa e₂. Its retry reached 20.634406. The three-follower seed already failed on the first conversion to L12. No changed follower profile beat the fixed-word refit. These are bounded trials, with no lower bound on other training methods.\n')
    line('**PROJECTED** 15/95/29 pricing at λ = 46.94, Q = 405 and fixed T = 5,751 uses 289 per leader, 195 per r16 L12 and 211 per r20 L12. The actual m14 leaders cost 292–301 each.\n')
    for text,proj in zip(['Four r16 and two r20','Seven r16','Seven r16 and three r20'],r['projections']):
        line(f"- {text} would cost {proj['ccx']:,} CCX and score {proj['score']:,.2f}.")
    line('\n## Reproduction and limits\n')
    line(f"Windows RTX 5050. Allocator peak {d['max_allocated']/1048576:.2f} MiB allocated, {d['max_reserved']/1048576:.2f} MiB reserved, cap 2,200 MiB. The [worker](receipts/device_waves.json) released all allocations and reservations. Both CUDA processes exited. The final [device reading](receipts/device_after.csv) was 7,729 MiB free, matching the worker launch. No external PID inspection. Host peak {r['host_peak_bytes']:,} bytes and raw replay peak {r['raw_peak_bytes']:,} bytes. Numerical libraries ran single-threaded. M.npy came from #106 via read-only mmap. No WSL or uploads.\n")
    line('The event log retains startup import and serialization failures plus an abandoned per-lane L10 pivot that broke rank. All were corrected before promotion. The micro fit stopped abnormally and failed raw replay. The remaining work is separate certification. [Windows instructions](REPRODUCE.md) · [All events](events.jsonl)\n')
    for label,val in [('Raw FCIDUMP',p['FCIDUMP']),('dfthc_math',p['dfthc_math']),('verify',p['verify']),('#100 NPZ',r['input100_sha256']),('Winning NPZ',m['sha256']),('Canonical submission',w['canonical']),('ZIP',r['zip_sha256'])]:
        line(f"- {label} SHA-256 `{val}`")
    (ROOT/'RESULTS.md').write_text('\n'.join(a)+'\n',encoding='utf8')
if __name__=='__main__':write()
