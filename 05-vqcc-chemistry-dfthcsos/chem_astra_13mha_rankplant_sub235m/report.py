# SPDX-License-Identifier: Apache-2.0
"""Generate the run report and the checked comparison graphic."""
from evidence import *
def write():
    d=read('RESULTS')
    off=d['official']
    main=off['metrics']
    rec=d['receipt']
    s=d['seven_bit']
    diag=s['circuit_diagnostic']
    advanced=s['stress']
    extra=advanced['metrics']
    anchor=s['joint_bounds']['stepped']
    phys=anchor['metrics']
    control=s['joint_bounds']['linked_-1']
    costs=[x['ccx_by_loader'] for x in [diag,advanced,d['proof']]]
    rows=[]
    for case in s['measured_shapes']:
        q=case['planted']
        rows.append('| '+', '.join(map(str,case['shape']))+' | '+' | '.join(f'{v:.3f}' for v in [
            case['continuous'],case['rounded']['e2_mHa'],case['rounded_bounds']['fixed_words_relaxed_e2_floor_mHa'],
            q['410']['e2_mHa'],q['385']['e2_mHa'],q['330']['e2_mHa'],case['planted_bounds']['fixed_words_relaxed_e2_floor_mHa']])+' |')
    metrics='\n'.join(rows)
    price=s['optimized_continuous'][-1]
    cross=read('numeric_check')
    measured=s['audit']
    rs=d['replay']
    raw=s['raw_same_shape']
    independent=''
    if 'rawstepped' in raw:
        m=raw['rawstepped']['calibrated']
        independent=f"On the independent raw run, joint training and descent at rank sum {raw['rawstepped']['sum_r']} gave e1 = {m['e1_mHa']:.3f} mHa and e2 = {m['e2_mHa']:.3f} mHa."
    doc=f"""# FeMoCo76o113e rank planting and full-XOR verification

The 235M goal and the 243.996M comparison were missed. The nine-bit raw control passed the unmodified local verifier at **{off['score']:,.3f}**. Both seven-bit circuit studies passed the XOR checks and failed chemistry. Neither has a valid contest score. This is a local experiment. Nothing was submitted to Kaggle and prize eligibility has not been established.

## Accepted raw control

The independent 9 × 127 × 48 fit starts with Google's checked FCIDUMP and fixed shifts. The positive initialization, fade schedule and residual expansion are in positive.py and positive_train.py. The replay uses the full pipeline in source.zip. Its SHA-256 is `{rs['source_sha256']}`.

| Quantity | Measured value |
|---|---:|
| e1 / e2 | {1000*main['error_1']:.6f} / {1000*main['error_2']:.6f} mHa |
| λ effective / Λ | {main['lambda_eff']:.9f} / {main['Lambda']:.9f} |
| Gap | {main['E_gap']:.9f} Ha, in domain |
| Loader CCX per pass | {d['proof']['ccx']:,} |
| Heuristic Toffolis / total Toffolis | {off['resources']['heuristic_toffoli']:,} / {int(off['toffoli_count']):,} |
| Total qubits / widest loader | {off['num_qubits']} / {d['proof']['width']} |
| Independent verifier seeds / total shots | 3 / {rec['total_shots']:,} |
| Peak verifier RSS per process | {max(r['peak_rss_KiB'] for r in rec['runs'])/1024:.2f} MiB |
| Byte-identical files after full ZIP replay | {rs['identical']} of 16 |
| Linux archive byte match | {rs['archive_match']} |

The archive replay started in an empty directory extracted from source.zip. All eight continuous stage files, the final NPZ and all fifteen KMBs matched. The ZIP initially differed when packaged by native Windows Python. Packaging the same members with the original Linux Python implementation reproduced the entire original archive byte for byte. Its SHA-256 is `{rec['zip_sha256']}`.

The first archive run generated every file before the post-build proof stopped on a Python import error for rank. The module was present and hash-identical. Running `bash compile.sh raw_b9` again from the extraction under WSL reproduced the compilation report, symbolic proof and AVX-512 proof byte for byte. The replay logs preserve both attempts.

All three receipts have identical scores, resources, metrics and canonical hash `{off['submission_sha256']}`. The per-run seeds, wall times and memory are in raw_b9.receipt.json. Calls ran serially with CPU affinity and numerical library thread caps of two. This verifier has no --threads option. A 2,936,012 KiB virtual memory limit and a 160 MiB private mount constrained the official run. Each measurement used 1,219 addresses × 64 shots. The smaller 9 × 111 × 48 shape would have 1,075 addresses and 206,400 shots over three salts.

The independent continuous 9 × 127 × 48 training run gave 15.886111 mHa. A fresh deterministic initial fit and the archive replay can be compared in replay.json. A ten-bit numerical control gave e1 = {d['other_precision']['e1_mHa']:.3f} and e2 = {d['other_precision']['e2_mHa']:.3f} mHa. Only the nine-bit control received an official score.

## Why the assumed margin disappeared

The supplied boost checkpoint contains only V, W and err2. It lacks integer words, the one-body rows and H2_I. λ effective is undefined until offsets are supplied. The nearby fade_shrink_gpu.py, fade_shrink_turbo.py, polish_9_127_45.py and boost_c48_gpu.py describe a plausible training chain. The source loader depends on caches. No original invocation or bit-identical replay of that supplied checkpoint was established. Its SHA-256 is `{measured['sha256']}`.

The two-body target reconstructed from the official files differed from the local cache by at most {measured['cache_diff_max']:.3g} per entry. Direct evaluation reproduced {measured['continuous']['e2_mHa']:.9f} mHa. A fresh offset fit gave λ effective = {measured['continuous']['lambda_eff']:.6f}. Scaling each group along its offset direction reduced λ effective to {price['lambda_eff']:.9f} at e2 = {price['e2_mHa']:.6f} mHa, with absorbed matrix drift {price['anchor_drift']:.3g} Ha. These numbers refer to continuous vectors. Nearest seven-bit rounding on our balanced tree gave e2 = {measured['rounded_frozen']['e2_mHa']:.3f} mHa. The relaxed floor for this rounded table is {measured['rounded_relaxed_floor_mHa']:.3f} mHa.

### Matched seven-bit measurements

All entries are two-body errors in mHa. Each row uses the same fitted seed for its three compression levels. The smaller shapes were cut using exact single-removal costs and jointly relaxed. They are local fits. The two floor columns hold the respective integer words fixed.

| R, B, C | Continuous | Progressive grid | Grid floor | r=410 | r=385 | r=330 | r=330 floor |
|---|---:|---:|---:|---:|---:|---:|---:|
{metrics}

A deeper solve froze the angle constraints while fitting the other angles and weights. Its unconstrained control had e2 = {control['metrics']['e2_mHa']:.3f} mHa and a fixed-word floor of {control['e2_floor_mHa']:.3f} mHa. Planting 120 relations within the solve gave {s['joint_bounds']['linked_2']['metrics']['e2_mHa']:.3f} mHa. Another {len(s['descent']['sweeps'])} accepted sweeps with coupled ±1 and ±2 steps and two coefficient refits retained rank sum 330 at **e2 = {phys['e2_mHa']:.3f} mHa**, e1 = {phys['e1_mHa']:.3f} mHa and λ effective = {phys['lambda_eff']:.5f}. {independent}

The per-lane dynamic program allows a move only when both endpoint XOR changes agree on each protected bit. The terminal checks recompute the mixed rank directly from the 15 decoded delta tables after removing pure four-bit and seven-bit address functions. Signed subtree orientation makes bit 6 identical to bit 5, up to a physically irrelevant row sign. The implementation uses this general gauge in place of the two historical slot corrections, which were specific to a different tree and address order.

The fixed-word refit uses G = PPᵀ to apply the quartic loss on the nine coefficient blocks, avoiding reconstruction of the entire 2,926 × 2,926 residual inside each iteration. On the final rank-330 words, a float64 test gave an absolute directional derivative discrepancy of {abs(cross['gradient_analytic']-cross['gradient_central']):.3g} and a loss-change discrepancy of {cross['loss_difference_mismatch']:.3g} against full reconstruction. The independent random scaling test changed the absorbed matrix by {cross['scaling_drift_Ha']:.3g} Ha.

### Fixed-word lower bounds

Let P contain the symmetrically packed projectors of the decoded two-body rows, with off-diagonal entries multiplied by sqrt(2). Let Q span the columns of Pᵀ. Each admissible factor row is in this space, so XᵀX is supported on it from both sides. Allowing every symmetric core, even an indefinite core with unrestricted cross-group couplings, gives the orthogonal projection QQᵀ M QQᵀ. The Frobenius norm of the discarded component lower-bounds the residual for every possible coefficient refit. Pivoted QR and explicit float64 subtraction give **{anchor['e2_floor_mHa']:.3f} mHa** for the final rank-330 words. This calculation only applies to that fixed table. It places no global lower bound on other trees, rotations or training basins.

The proposed equality o X = v₀ also requires v₀ to lie in the same span. For the final table the component of v₀ orthogonal to that span has norm {anchor['anchor_floor_mHa']:.3f} mHa. Exact reanchoring is therefore unavailable even with freely chosen two-body weights. The drift of the fitted solution was {anchor['anchor_actual_mHa']:.3f} mHa. This drift and the verifier's assigned-eigenvector one-body residual are distinct. The small drift reported for the scaling operation measures only its additional change after the words have already changed.

## Circuit diagnostics

| Artifact | Mixed rank sum | CCX/pass | Widest loader | e2 in mHa | Status |
|---|---:|---:|---:|---:|---|
| boost_127_48_p2 | 330 | {diag['ccx']} | {diag['width']} | {s['measured_shapes'][0]['planted']['330']['e2_mHa']:.3f} | XOR only |
| tail_stress | {extra['sum_r']} | {advanced['ccx']} | {advanced['width']} | {extra['calibrated']['e2_mHa']:.3f} | XOR only |
| raw_b9 | {sum(read('raw_b9')['rank'])} | {d['proof']['ccx']} | {d['proof']['width']} | {main['error_2']*1000:.3f} | Official PASS |

For the first two diagnostics, loaders 0 and 1 cost 243 each using solve143. The others use a locally generated 4+7 paired-plane cover. The second case preserves the first two blocks and checks that fact before sharing their locally generated synthesis. The calibrated 4+7 variant using external spaces and every external text plan or netlist are excluded. The nine-bit control uses local two-window 4+7 synthesis with fast_meet. There was no holes_mega search on these tables. The seven-bit solver kept all dead words fixed. Rank sums alone do not measure installed gates.

Each family was read back from its KMBs and tested with formal incoming word symbols, independent HMR signs, 240 rejected mutations, zero word controls and zero Z_POW. The AVX-512 checker covered all contractual addresses in both directions. The 3,279-CCX circuit and the lower-error joint fit are different numerical tables. The joint fit has no claimed circuit cost.

## Files

* raw_b9.zip contains the 16 chemistry files. The raw source and instructions are in source.zip and REBUILD.md.
* research.zip contains the comparison code and evidence. Its optional seven-bit experiment requires the original boost checkpoint supplied in the workspace.
* RESULTS.json contains the measurements, bounds and receipts. replay.json compares the two installations file by file.
* official-inputs.json records the checked Google inputs and verifier implementation. No benchmark or competition files were altered.
"""
    Path('REPORT.md').write_text(doc,encoding='utf-8')
    data=[('Continuous boost',measured['continuous']['e2_mHa'],'base'),('Seven-bit grid',control['metrics']['e2_mHa'],'fail'),
          ('Rank 330, joint fit',s['joint_bounds']['linked_2']['metrics']['e2_mHa'],'fail'),
          ('After ±1/±2 moves',phys['e2_mHa'],'fail'),('Nine-bit raw control',main['error_2']*1000,'pass')]
    markup=''.join(f'<div class="row"><span>{label}</span><div class="track"><i class="{kind}" style="width:{number/60*100:.3f}%"></i></div><b>{number:.2f}</b></div>' for label,number,kind in data)
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Measured two-body error</title><style>
    *{box-sizing:border-box}body{margin:0;color:var(--foreground,#202630);font:14px var(--font-sans,system-ui)}
    header{display:flex;align-items:baseline;justify-content:space-between;gap:8px;font-weight:600;margin-bottom:12px}
    small{font-size:12px;color:var(--muted-foreground,#73808d);font-weight:400}
    .row{display:grid;grid-template-columns:145px 1fr 48px;align-items:center;gap:12px;min-height:33px}
    .track{height:11px;background:var(--secondary,#e5eaef);position:relative;border-radius:3px}
    .track:after{content:'';position:absolute;left:33.333%;top:-11px;height:33px;border-left:1.5px dashed var(--foreground,#202630)}
    i{display:block;height:100%;border-radius:3px}.fail{background:var(--chart-3,#cc803b)}.base{background:var(--chart-2,#7888a7)}.pass{background:var(--success,#287862)}
    b{text-align:right;font-size:13px;font-weight:550;font-variant-numeric:tabular-nums}footer{margin-top:11px;line-height:1.45}
    @media(max-width:480px){body{font-size:12px}.row{grid-template-columns:116px 1fr 37px;gap:6px}b{font-size:12px}}
    </style><body><header>Two-body error in mHa <small>Limit 20.00</small></header>"""+markup+"""<footer><small>The dashed line marks the acceptance limit. The three seven-bit measurements use the boost seed. The nine-bit control was trained independently from the official inputs.</small></footer></body></html>"""
    Path('errors.html').write_text(html,encoding='utf-8')
if __name__=='__main__':write()
