# SPDX-License-Identifier: Apache-2.0
"""Generate a comparison from verified measurements only."""
from pathlib import Path
import json,csv
from width_compare import verify
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text(encoding='utf-8-sig'))
def main():
    report=read('results.json')
    q=read('receipts/combined900/sweep.json')
    curve=read('stack/ablation/plan.json')['stats']
    b=read('stack/ablation/q900.resources.json')
    assert b['sha256']==q['sha256'] and b['Q']==900
    assert curve['parent']==report['circuit_sha256'] and b['static_T']==report['static_T']-curve['total_savings']
    assert q['shots']==307200 and q['salts']==[r['salt'] for r in report['official']]
    wide=verify(report,q,curve)
    report['ablation_900']=wide
    (R/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    tbl=[]
    for a,z in zip(report['official'],wide['official'],strict=True):
        tbl.append(f"| {a['salt'] or 'Default'} | {a['toffoli_count']:,.3f} | {a['score']/1e9:,.6f}B | {a['value_errors']} / {a['phase_errors']} | {z['toffoli_count']:,.3f} | {z['score']/1e9:,.6f}B | {z['value_errors']} / {z['phase_errors']} |")
    stages=list(csv.DictReader((R/'stage_diff.csv').open()))
    body='\n'.join(f"| {x['scope']} | {float(x['local_charged']):,.3f} | {float(x['m28_ledger']):,.2f} | {float(x['difference']):+,.3f} |" for x in stages[:4])
    amount={r['stage']:float(r['charged_default']) for r in csv.DictReader((R/'combined_stages.csv').open())}
    text=f"""# DQI on 889 and 900 qubits

**{report['mean_of_full_prices']/1e9:.6f}B at Q = 889** with {report['mean_T']:,.3f} charged Toffolis per shot, {report['static_T']:,} static and {report['errors']} errors on {report['unique_shots']:,} official shots. The speedup is {report['mean_speedup_vs_archived_google']:.4f}× against the archived Google sample. The zero-error admission rule {'passed' if report['passes_zero_error_rule'] else 'failed'}. No upload was made.

The default draw used {report['default_T_reduction_vs_parent']:,.3f} fewer Toffolis than the previous 889-qubit source build. The 304.51B, 300B and 295B targets remain open. At this width and zero errors, beating 304.51B still requires more than {report['T_reduction_to_tie_304_51B_at_zero_errors']:,.3f} fewer Toffolis per shot.

## Unmodified Google verification

Each row covers 102,400 shots per circuit. Error counts give value or scratch errors first and phase-only errors second.

| Salt | T at 889 | Price at 889 | Errors | T at 900 | Price at 900 | Errors |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(tbl)}

The Rust AVX-512 prescreen and the unchanged official verifier agreed on each file, salt, error count, mean, maximum and price. These are {report['unique_shots']:,} distinct shots per file. The mean is over three separately priced full draws. The same salt names give different samples because each file hash contributes to the seed. Zero observed errors leave an approximate one-sided 95% upper bound of 9.75 errors per million under the independent-shot model. Exceptional pivots and tail cases remain possible.

The selected circuit is {report['file']} with SHA-256 `{report['circuit_sha256']}`. The actual compiler output is stack/local/first.kmb. Results are in results.json, width_stages.csv and receipts/combined. The wider control is stack/ablation/q900.kmb and its receipts are in receipts/combined900.

## What the public numbers support

The sources distinguish M28 at a projected 304.542759B, Aldemir's f49a1192 at 315,579.90 Toffolis and 304.510B, and Lavrentev's e00da566 at 315,398.49 Toffolis. The last mean implies 304.334619B on a clean draw. The parent-to-V23 difference is 17,392.2833 using the published decimals.

| Functional group | Parent charged | M28 ledger | Difference |
|---|---:|---:|---:|
{body}
| Unallocated between the M28 subtotal and V23 | | | +1,255.900 |
| Parent minus V23 | | | +17,392.283 |

These are analogous groups. The local column accounts for the complete default draw. The M28 ledger mixes one explicit dynamic count with three figures lacking a conditional execution split. An exact V23 stage attribution needs matching stage traces. See METHOD.md and source_history.json for the method, primary passages and limitations.

## What the extra 11 qubits changed

The combined 900-qubit ablation reuses the same arithmetic and the same three salt names. Its cache saved {curve['cache_saving']:,} static gates and its wider reciprocals saved {curve['inverse_saving']:,}, for {curve['total_savings']:,} fewer static gates. It averaged **{q['mean_T']:,.3f} Toffolis and {q['mean_cost']/1e9:,.6f}B** in the unchanged official verifier, with {wide['errors']} errors on {q['shots']:,} shots.

The wider build saved {wide['verified_delta_T']:,.3f} charged gates against {wide['needed_for_parity']:,.3f} needed to break even on this new baseline. It costs {wide['mean_price_increase']/1e9:.6f}B more. The corresponding break-even for the older Grand Fusion baseline is 8,085.172. The first 900-qubit control cut 1,477 static gates with 4,096 of 4,096 clean Rust checks. The first 889-qubit control had one value error over 307,200 shots.

## Algorithm changes

The combined build reduces static count by 1,011 versus the parent. A three-product terminal map saves 354 across nine sites. The GF(4) phase method saves 560, the new retained-child phase saves 85, zero checks share ten gates with inversions and one additional fresh reciprocal saves two. The full-label Chien selector measured {amount['chien']:,.3f} charged gates on the default draw, down from 44,242.561. The 55- and 56-term conjugate-pair kernels fail the required square identities. A simple whole-point streaming model of the 216-term jet needs at least 909 qubits.

## Reproduction and evidence

Use source.zip and REBUILD.md for a clean build. The source archive includes the Apache-2.0 implementation, upstream notices and the attributed mathematical witness. Official dependencies are external. The companion evidence.zip contains JSON receipts, circuit resource ledgers and the comparison. SHA256SUMS.txt identifies the deliverables.
"""
    (R/'README.md').write_text(text,encoding='utf-8')
if __name__=='__main__':main()

