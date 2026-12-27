# SPDX-License-Identifier: Apache-2.0
"""Create the user-facing release note from the final checked ledger."""
from validate_artifacts import *
from pathlib import Path
import math
a=get('RESULTS.json'); rec=get('final.receipt.json'); study=get('study.json')
p=get('provenance.json')
n=get('final.default.json')
assert a['archive']=='final.zip' and a['byte_identical_members']==16
control=get('admitted.results.json')
assert control['ccx_per_pass']==3481
e=get('exhaustive-negative.json')
assert e[0]['name']=='final' and e[0]['mutations_rejected']==240
k0=get('k0_probes.json')
d={x['k']:x for x in study['point_construction']}
rows=[]
for k,c in enumerate(a['per_loader']):
    if k in d:
        z=d[k];terms=' + '.join(str(v['products'])for v in z['selected_groups'])
        rows.append(f"| {k} | 4+7 | 79 | {terms} | {c} | {z['point']} |")
    else:rows.append(f"| {k} | 3+8 | 147 | {c-147} | {c} | — |")
u=a['score']/n['toffoli_count']
report=f"""# FeMoCo76o113e full-XOR compiler

**{a['score']:,.2f} on three official local runs.** The compiler generated {a['ccx_per_pass']:,} CCX per pass and preserved the five-loader result of {a['ccx38']:,}. The ten 4+7 loaders required {a['ccx47']:,}. The 248.5M and 249.0M goals were missed. No upload was made.

| Family | 3+8 | 4+7 | CCX per pass | Evidence |
|---|---:|---:|---:|---|
| New table-only build | {a['ccx38']:,} | {a['ccx47']:,} | {a['ccx_per_pass']:,} | [Three-salt receipt](final.receipt.json) |
| Initial table-only control | 1,217 | 2,264 | 3,481 | [Three-salt receipt](admitted.receipt.json) |
| Prior strict build | 1,217 | 2,250 | 3,467 | Supplied prior record |
| Prior calibrated build | 1,217 | 2,181 | 3,398 | Supplied prior record |
| exp-f229 | 1,247 | 2,168 | 3,415 | Supplied prior record |
| New three-point experiment | 1,217 | {study['point_ccx']:,} | {study['point_ccx']+1217:,} | [Symbolic proof](pointproof.proof.json), [native proof](pointproof.avx.json) |

The final family improves the prior strict count by one CCX. It uses 68 more than the prior calibrated family and 51 more than exp-f229. At this λ and width each additional CCX per pass costs {2*u:,.2f} points. The scored cost is {u:,.8f} × (6,422 + 2C). A 248.5M cap therefore requires at most {a['cap_ccx']['248500000']:,} CCX. A 249.0M cap allows {a['cap_ccx']['249000000']:,}.

## What was synthesized

The selected recipe starts from the numerical angle words and tree. The first six-output groups use the 15-dimensional low contraction and Walsh-ranked extension. Subsequent groups reuse previous products and exact zero-amplitude cells. For the six-output reduction, fixing five matrices first gives high null vectors that the sixth output can meet with its own cell changes. For the last five-output block the solver removes the first four column spaces and alternates low-factor choices with linear high-factor solves inside a smaller binary matrix. It independently checks each returned factorization. The ten-loader result uses 79 resident products per loader. The 3+8 path refits all five covers after the adjacent deltas change. Each 3+8 loader creates four low and 143 high products over time. At most 81 of these occupy scratch simultaneously.

| k | Split | Cache creations | Output products | Selected | Point trial |
|---:|---|---:|---|---:|---:|
{chr(10).join(rows)}

The three-point experiment independently constructs 11 low, 44 or 47 pure high, 24 or 21 mixed and eight label products. It writes the canonical cache and augmented spans and the 77-bit parity after discovery. Two labels stay resident. The remaining six use pivot-rebased updates on 81 live scratch wires. Screening 100,000 orders per loader gave {study['terminal_checks']} full or partial closure checks on the short list. Of those, {study['terminal_complete']} proved complete. SAT produced alternate terminal maps for {study['sat_changes']} of ten selected point trials, with the original proved schedules available for fallback. The total order count is one million. The [study](study.json) separates order screenings, closure checks, and SAT choices.

The main cost in that experiment is the 35 or 36 point corrections still required after the off-point solve. The off-point products and the retained rank-one corrections together use 158 or 163 CCX before scheduling. The 17 switches and 81 resident products then give 256 or 261. This explains why the smaller 79-product cache won.

The separate k=0 search tested 16 starts for the stronger Walsh annihilators. At 20 checks the best span had rank {max(v['rank'] for v in k0['20'])} of 190. At 22 it had rank {max(v['rank'] for v in k0['22'])} of 188. This finite screen failed to remove either extra sign product. It gives no general lower bound.

## Admission

- The [deserialized proof](final.proof.json) covers all 1,219 addresses and 35 independent incoming word bits for all 15 loaders. Every selection bit returns intact. All scratch qubits clear, with zero word controls, zero target-to-target CX and zero Z_POW. The largest loader uses {a['qubits']} qubits. All {a['hmr']:,} formal measurement sign coefficients vanish. Padded addresses are outside this contract.
- The [Windows AVX-512 proof](final.avx.json) verifies 15 forward and 15 reverse batch transitions and restoration from the official deserialization. [All 240 corruptions](exhaustive-negative.json) were rejected, including a cancelling word-control pair for every loader.
- The [unmodified verifier inputs](official-inputs.json) identify Google's verify.py by SHA-256 {a['official_sha256']}. The three [default](final.default.json), [A](final.fe76-source-xor-a.json) and [B](final.fe76-source-xor-b.json) runs passed 78,016 shots each under the same canonical submission digest. The runs used serial WSL verification, two-CPU affinity, a 2.75 GiB process address-space limit and a 256 MiB private tmpfs. The measured peak process RSS was {a['verified_max_rss_kib']/1024:.1f} MiB. The verifier has no threads argument.
- The errors were {a['error_1_mha']:.14f} and {a['error_2_mha']:.14f} mHa. The one-body margin is only {0.02-a['error_1_mha']/1000:.3g} Ha, so portability to other linear algebra stacks remains unverified.
- A [clean replay](replay-final/rebuild.json) rebuilt all 16 members byte for byte from the [source archive](source.zip). The independently compressed ZIP digest {'also matched' if a['matching_zip'] else 'differed'}. The [source inventory](source-audit.json) binds the extraction to the source archive. The default recipe runs the bounded search and does not need the optional control seeds.

### Exact ZIP reproduction

After the Windows build, the 16 raw files are independent of ZIP compression. To match the container bytes too, run the final comparison under the original WSL Python and zlib. With the new extraction in the replay-final subdirectory of this delivery and the receipt alongside it, these are the commands used from the delivery directory in WSL.

```bash
source env.sh
cd replay-final
../../../.venv/bin/python replay.py compare ../final.receipt.json
cmp rebuilt.zip ../final.zip
```

Using Windows zlib for comparison may change the outer ZIP digest. The receipt check compares every uncompressed member separately.

## Numerical provenance and eligibility

The public starting arrays are attributed by the local records to [Ertuğrul Özer, version 15](https://www.kaggle.com/code/ozertuu/qcc-j5-portfolio-gm-33-824940), via [James Barlow’s public numerical dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-picks), entry factorizations/ea0a2ed2273b.npz. The [upstream record](provenance.json.upstream) supplies the credit and an Apache-2.0 designation. The local input hashes and changes are in [provenance.json](provenance.json).

The local chem_astra_8_127_50 guard routine adjusts weights and offsets and re-decodes U. [Running the guard again](reguard.log) from the public seed and Google FCIDUMP reproduced the tree and every word. Other entries differed by at most 4.45 × 10⁻¹⁶. The scored build pins the original guarded bytes. Its optimizer edited {p['edited']:,} of {p['dead']:,} zero-input cells and no live cells, recomputing the affected adjacent deltas. The largest absolute decoded-vector difference was {p['max_decoded_difference']:.3g}.

I found no generator for the specific public seed from FCIDUMP alone. An [independent spectral fixture](fresh.json) derived from Google's raw integrals produced 1,219 unique rows. It passed [15 serialized proofs](rawproof.proof.json) and [both native traversals](rawproof.avx.json) at 4,075 CCX. It lacks fitted weights and offsets and carries no chemistry score. The source archive includes the generator and all optimizer scripts.

No archived plans, imported binary subspaces or circuit binaries entered the synthesis. Public numerical ancestry remains. I could not verify the text of [discussion 768065](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) independently. Prize eligibility is unconfirmed.

## Files

- [Chemistry-only archive](final.zip)
- [Complete solver source](source.zip) and [rebuild instructions](README.md)
- [Verification evidence](evidence.zip), [results](RESULTS.json) and [hashes](SHA256SUMS.txt)
"""
Path('RUN_REPORT.md').write_text(report,encoding='utf-8')
