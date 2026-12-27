#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Summarize the measured run folders after the final CPU audit."""
import hashlib
import json
import math
from summary import HERE,RUNS,read,chart,ledger,manifest,JOBS

rows=[read(RUNS/name) for name in JOBS if (RUNS/name/"report.json").is_file()]
data=json.loads((HERE/"readback.json").read_text())
assert set(data)=={row["job"] for row in rows}
receipts=[]
for name,result in data.items():
    for key,entry in result["checked"].items():
        path=RUNS/name/key
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["receipt"]["archive_sha256"]
        receipts.append((path,entry["receipt"],max(entry["absolute_differences"].values())))
tables=list(RUNS.rglob("submission.npz"))
# This narrative describes the archived V2 experiment only. If a
# reproduction changes outcomes, use summary.py for the new ledger.
if tables or any(rec["passes_chemistry"] for _,rec,_ in receipts):
    raise ValueError("Measured outcomes changed. Use summary.py to generate the new run ledger.")
assert len(receipts)==len(list(RUNS.rglob("dfthc_math.json")))
assert len(receipts)==len(list(RUNS.rglob("candidate.npz")))
assert all(p.is_file() for p in (HERE/"gpu_final.csv",HERE/"R11_price_after.csv"))
assert ", 0 MiB," in (HERE/"gpu_final.csv").read_text(encoding="utf-8-sig")
unique=len({rec["archive_sha256"] for _,rec,_ in receipts})
peak=max(d for _,_,d in receipts)


def pick(limit):
    accepted=[]
    for path,rec,_ in receipts:
        a=rec["official"]
        if a["gap_in_domain"] and a["E_gap"]>3.914898 and a["Lambda"]>49. and a["error_1"]<=.0199 and a["lambda_eff"]<=limit:
            accepted.append((a["error_2"]*1000,path,rec))
    return min(accepted,key=lambda item:item[0])


def describe(limit):
    e,path,rec=pick(limit)
    rel=path.relative_to(HERE)
    a=rec["official"]
    return (f'- At λ_eff ≤ {limit:.2f} the [closest table]({rel.as_posix()}) gave e₁ = {a["error_1"]*1000:.6f} mHa, '
            f'e₂ = {e:.6f} mHa and λ_eff = {a["lambda_eff"]:.9f}. '
            f'The [CPU receipt]({rel.with_name("dfthc_math.json").as_posix()}) records SHA-256 `{rec["archive_sha256"]}`.')


target_e=pick(46.95)[0]

main=[r for r in rows if r["job"] in ("R11","R10","R9")]
costs=[math.sqrt(max(0.,row["e2"]**2-row["ec"]**2)) for row in main]
gains=[row["qstages"][0]-row["qstages"][3] for row in main]
drift=max(row["drift"] for row in rows)
assert drift<1.e-4
intro=f"""# V2-APEX · FeMoCo76o113e

**No table cleared the official numerical gate.** The closest trial satisfying the V2 one-body and normalization limits missed 20 mHa by **{target_e-20:.6f} mHa** and the 19.90 mHa target by **{target_e-19.90:.6f} mHa**. All three primary runs met the one-body and normalization targets. Two-body error blocked each one.

{describe(46.95)}
{describe(46.94)}

The primary 11/37 result improved by {main[0]["v1"]-main[0]["e2"]:.3f} mHa relative to V1. Increasing the constraint penalty on the fixed 11/37 grid reached 20.059276 mHa but raised λ_eff to 47.052278. Recomputing offsets in a separate CPU follow-up also missed. The run-level tables below retain each optimizer's own selection, including those outside the normalization limit.

## What limited the result

- In 11/37, 10/41 and 9/45 order, the observed values of √(e₂² − e_c²) were {costs[0]:.3f}, {costs[1]:.3f} and {costs[2]:.3f} mHa. These are descriptive differences combining rounding, weight refits and the offset correction. They do not establish independent error components. The projected 13.5–14.2 mHa range was optimistic for these fits.
- The two requested relocks and pair polish reduced e₂ by only {gains[0]:.4f}, {gains[1]:.4f} and {gains[2]:.4f} mHa before offset correction. Reopening 98.5% in a separate run made the grid worse. The trainer therefore restored the original 11/37 incumbent before applying compensated row beams.
- The 9/45 result exceeded the 21.5 mHa ceiling for a second seed. The 14/30 polar diagnostic used mask 1920 with 948 distinct two-body directions, 1,024 total addresses, 176,746 represented ordered pairs and no within-group duplicates. It stopped after the time-limited fit at 28.737024 mHa, above the 14.5 gate. This time-limited trial leaves longer runs unmeasured.
- All grids use seven-bit words with no reserved positions. No `submission.npz` was produced, so the parity branch stayed disabled. No WSL build, circuit verification, score claim or Kaggle upload was made.

"""
end=f"""
## Verification and provenance

- The [trainer](train_v2apex.py) and [launcher](campaign.py) build each primary fit from the official raw FCIDUMP and fixed shifts. The optional experiments consume only this workspace's own outputs. [Source digests](provenance/references.txt), the [license](LICENSE), [notices](NOTICE) and [reproduction guide](REPRODUCE.md) document the code lineage and schedules. The reported fits used no external checkpoint or historical tree.
- Every saved integer grid was checked by a separate [CPU process](readback.py) using the unmodified official `evaluate_dfthc_angle_words`. A further [audit](audit.py) repeated {len(receipts)} archive readbacks across {unique} distinct SHA-256 values, including the byte-for-byte copies selected at run level. The maximum absolute difference across all seven official fields was {peak:.3g}. The [full receipts](readback.json) preserve exact values and input digests.
- The largest logged residual-anchor discrepancy was {drift:.10g} mHa. Large increments were replayed in FP64. The maximum sampled device usage was {max(r["gpu"] for r in rows):,} MiB. The highest PyTorch reservation was {max(r["reserved"] for r in rows):,.0f} MiB. Device readings include other applications. CPU-only experiments show zero in both GPU columns.
- Only one V2 GPU trainer ran at once. R11 initially paused for other CUDA jobs, then continued under the clarified V2-only limit. The [pause log](contention.log), [process-boundary samples](gpu.csv) and [final device reading](gpu_final.csv) show the sequence. Each trainer called `torch.cuda.empty_cache()` and exited before the next one started. The last sample was 0 MiB.
- [Stages](stages.csv), [optimizer measurements](monitors.csv), [lock waves](waves.csv), [chart](errors.html), [machine-readable summary](summary.json) and [checksums](SHA256SUMS.txt) accompany the results.
"""
chart(rows)
(HERE/"summary.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
(HERE/"RESULTS.md").write_text(intro+ledger(rows)+"\n"+end,encoding="utf-8")
manifest()
print("archive checks",len(receipts),"unique",unique,"max difference",peak,"drift",drift)
print(describe(46.95))
print(describe(46.94))

