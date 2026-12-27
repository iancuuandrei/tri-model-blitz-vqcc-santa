# SPDX-License-Identifier: Apache-2.0
"""Build a local evidence summary from the checked receipts."""
from pathlib import Path
import json,hashlib,zipfile
w=Path(__file__).resolve().parent
def get(path):return json.loads((w/path).read_text())
s=get('stage_ledger.json')
v=get('output/vqk.json');a=get('analysis/fit.json')
p=get('output/measurement_proof.json');b=get('output/build.json')
r=get('rebuild_receipt.json');k=get('output/roundtrip.json')
n=get('output/proof_controls.json')
assert n['dirty_scratch_rejected'] and n['wrong_phase_rejected']
assert b['estimate']==1560 and b['affine_candidates_rejected']==0
stage='\n'.join('| '+label+' | '+' | '.join(f'{v:g}' if v*1000==int(v*1000) else str(v) for v in row.values())+' |' for label,row in s.items())
cost=36*(b['estimate']+a['charge']+v['t_count']/4)
text=f"""# Q36 inverse square root, n_p = 10

**The circuit passes the full numerical screen. It misses the cost target.** The two-thread local vqk score is **{v['score']:,.8f}**, compared with the supplied 68,838.58 baseline, the 62,965.17 official-verification trigger and the 58,597.44 public comparator. No official three-salt score exists for this digest. No upload was made.

- The 22 input bits encode integers from 1 through 3,133,452. All scratch must return to zero. The requested phase is 1/√x in turns, with relative tolerance 2⁻²⁴.
- The released circuit has {v['num_qubits']} physical qubits and {v['num_ops']:,} operations. It used {v['toffoli_count']:.12f} measured Toffoli-like gates per shot. The all-branch expectation is {b['estimate']:g}.
- The circuit uses 33 arbitrary rotations costing {a['charge']:.10f} Toffoli equivalents and four direct T gates costing one additional equivalent. The expected score is {cost:,.8f}. The one-shot-per-input draw differs because carry repairs depend on measurement outcomes.
- The screen covered {v['verified_shots']:,} inputs with {v['failed_shots']} failed shots. The worst error fraction of tolerance is {v['worst_error_over_tolerance']:.13f} at x = {v['worst_x']}. The minimum absolute slack is {p['min_slack']:,} units of 2⁻⁶⁴ turn at x = {p['worst_slack_x']:,}.

## Directional ledger

These are expected product charges after simplification. Each division includes residue recovery. The scale row joins the early scale encoder and its inverse with all terminal operations. The endpoint itself is counted once in the forward column. The frontier columns come from the supplied forensic report, whose cut points were inferred. The baseline uses the stage sums supplied in the task. The supplied 46 plus 49.5 split for NORM differs from the baseline source's 51 plus 44.5 and yields the same total.

| Stage | Baseline | Forward | Reverse | Build | Frontier | Δ from baseline | Excess over frontier |
|---|---:|---:|---:|---:|---:|---:|---:|
{stage}
| Total | 1676.5 | {sum(i['forward'] for i in s.values()):g} | {sum(i['reverse'] for i in s.values()):g} | 1560 | 1388.65625 | −116.5 | 171.34375 |

The largest remaining excesses are 67.5 for END plus scale, 44.375 for MAIN and 33.75 for H1. The endpoint alone spends 11 on digit extraction, 16 on class recovery, 120 on routing and phase operations, 2 on class restoration and 21.5 on digit restoration. The early scale encoder and inverse add 23. With the released rotation and T charges, beating 57,800 requires fewer than {57800/36-a['charge']-1:.6f} expected products. Even 1,375 with 232.23 rotation equivalents would cost 57,860.28 before any direct T charge.

## What was synthesized

The implementation adapts the Apache-2.0 continued-root fusion compiler and its local 64,960 successor. The source archive includes attribution and the license texts. No competitor KMB, KMX, gate stream or precomputed input tables are in the synthesis path. A restricted interval enumeration and PySAT generate the three differential frame decisions and four-product exit decision. Recursive affine partitions with quadratic interpolation handle digit reconstruction and the upper carry. A separate solver derives the lift from signed arithmetic. The carry scheduler constructs checkpoint schedules locally and searches for valid spill orders when the elementary partition fails. All scale projections are fitted in the build. The upper scale flag and the low class adjustments are repaid at earlier cuts of the inverse.

H1 evaluates a five-addend signed square with pair cutoff 13, a four-bit midpoint cube, offset −4 and a parity slot. The endpoint shares a product between neighboring high controls in each of two residue lanes. A reversible shear implements two-product decisions with a dirty destination. This implementation still pays for low digit selection, high routing and reconstruction. It did not realize the requested 126-product combined endpoint. The exact pass compares all affine suggestions against every legal input before accepting them. It removed {len(b['affine_rewrites'])} product gates. The fuller stage detail is in [build.json](output/build.json).

## Precision and taper experiments

The live full-domain LP used integer angle separation and an explicit realizable orientation. The denser cutoff-14, five-bit cube, offset −2 arithmetic admitted 33 rotations at 231.6617877 equivalents. Removing the lowest rotation increased the charge to 234.9576409 with the early scale steering. That alternative was a numerical trial only. The 224.5459 figure in the supplied report uses a different, fifth-order arithmetic map and lacks a costed reversible producer here. The selected cutoff-13 arithmetic gave a negative free-intercept margin in the tested 32-rotation fiber. The 232.23 figure is not the measured charge of this build.

The integer continuation sweep reproduced all original P values before trying alternative tapers. On the denser arithmetic, replacing the last four DIV1 multiplexers and the last DIV2 multiplexer by nearest-digit choices gave a relaxed margin near 31.0 million units. The same search on the emitted correction lost feasibility on the single DIV1 changes tested. In DIV2 the two final nearest-digit changes left a relaxed margin of about 17.5 million. The resulting angle penalty would exceed the six-product saving. These are local search results. They are not lower bounds on other arithmetic designs. Research drivers are in the surrounding workspace and are not generator inputs.

## Verification and provenance

1. [vqk](output/vqk.json) ran with two threads and one shot per x. [Kickmix](output/roundtrip.json) parsed the text and binary as equal and reproduced the KMB bytes. The external runtime and verifier hashes matched the pinned values. That check did not run the Google scoring program.
2. The independent [measurement proof](output/measurement_proof.json) processed all {p['domain']:,} rows and {p['measurements']:,} measurements. It checked {p['local_assignments']} local assignments across {p['independent_repair_groups']} conditional groups with at most {p['largest_group']} external bits per group. It verifies all branches by coefficient cancellation for the remaining independent signs, with {p['residual_sign_coefficients']} residuals and no differing data branches. It also checked the exact 64-bit phase and all {p['rotation_masks']} arbitrary controls. [Negative controls](output/proof_controls.json) detected both an altered phase repair and a dirty output qubit.
3. [Source rebuild](rebuild_receipt.json) from a new extraction of [source.zip](source.zip) verified {r['members']} archive members. The raw KMX, optimized KMX, KMB, build ledger, synthesized programs, class orders and LP result reproduced byte for byte. The independent proof was repeated. See [SHA-256 digests](SHA256SUMS).
4. The local strict ledger supports L, G, X and O for this component. V remains unmet. The official gate was conditional on beating 62,965.17, and no official salt was run. There is no claim of cash-prize eligibility.

## Offline reproduction

Use the Windows environment documented in [the extracted instructions](rebuild/README.txt). In an empty directory extracted from source.zip, run `python -I -B -u generate.py`. The process compiles its own numerical helper and regenerates all intermediate data. To repeat the independent external screen use `vqk verify invsqrt output/invsqrt.kmb --threads 2 --shots-per-x 1`.

| Artifact | SHA-256 |
|---|---|
| [Circuit](output/invsqrt.kmb) | `{v['circuit_sha256']}` |
| [Text](output/invsqrt.kmx) | `{p['kmx_sha256']}` |
| [Source](source.zip) | `{r['archive']}` |
"""
(w/'METHOD.md').write_text(text,encoding='utf-8',newline='\n')
files=['METHOD.md','comparison.html','source.zip','source.zip.sha256','SHA256SUMS','rebuild_receipt.json','stage_ledger.json',
       'output/invsqrt.kmx','output/invsqrt.kmb','output/vqk.json','output/build.json','output/measurement_proof.json',
       'output/proof_controls.json','output/roundtrip.json','LICENSE','NOTICE','rebuild/README.txt','compare.py','runtime_check.py',
       'negative.py','analysis/networks.json','analysis/orders.json','analysis/fit.json']
with zipfile.ZipFile(w/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(w/f,f)
with zipfile.ZipFile(w/'evidence.zip') as z:
    assert z.testzip() is None and all(z.read(f)==(w/f).read_bytes() for f in files)
digest=hashlib.sha256((w/'evidence.zip').read_bytes()).hexdigest()
(w/'evidence.zip.sha256').write_text(digest+'  evidence.zip\n')
print(digest,len(files))

