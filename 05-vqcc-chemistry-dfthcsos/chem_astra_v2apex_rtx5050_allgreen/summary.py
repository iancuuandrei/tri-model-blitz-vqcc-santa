#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Make a compact measurement ledger and a standalone result chart."""
from pathlib import Path
import json
import hashlib

HERE=Path(__file__).resolve().parent
RUNS=HERE/"runs"
JOBS=("R11","R11_wide","R11_fixed","R11_free","R10","R10_wide","R10_fixed","R9","R9_fixed","R9B","T14","R11_price")
V1={11:21.747616776555716,10:22.5708689386818,9:27.329147156662078}


def read(folder):
    stage=[json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    steps={e["tag"]:e for e in stage}
    rec=json.loads((folder/"report.json").read_text())
    if "parent" in rec:
        prev=(folder.parent/rec["parent"]/"events.jsonl").read_text().splitlines()
        original={e["tag"]:e for e in map(json.loads,prev)}
        steps={**original,**steps}
    shape=steps["input"]["shape"]
    r=shape[0]
    row=dict(job=folder.name,shape=shape,rows=steps["input"]["rows"],
             init=steps["initial"]["method"],cone=steps["cone"]["e_c_mHa"],
             ec=steps["continuous"]["e_c_mHa"],eout=steps["continuous"]["e_out_mHa"],
             accepted=steps["anneal"]["accepted"],evals=steps["anneal"]["evals"],
             drift=max(e.get("max_anchor_drift_mHa",0.) for e in stage),
             elapsed=rec["wall_s"],gpu=rec.get("sampled_peak_MiB",0),reserved=rec.get("allocator_peak_MiB",0),
             history=[e["e_c_mHa"] for e in stage if e["tag"]=="anneal"],
             status=rec["status"],v1=V1.get(r))
    if "official" in rec:
        o=rec["official"]
        row.update(archive=rec["archive"],sha256=rec["archive_sha256"],e1=o["error_1"]*1000,
                   e2=o["error_2"]*1000,gap=o["E_gap"],leff=o["lambda_eff"],lam=o["Lambda"],
                   passed=rec["passes_chemistry"],target=rec["target"],shape_target=rec["shape_target"],
                   selected=steps["selection"]["winner"],probes=steps["selection"]["hard_e2_mHa"],
                   guided=steps["guidance"]["enabled"],guided_trial=steps["guidance"]["guided_mHa"],
                   polish=steps["polish"]["e_c_mHa"],
                   qstages=[steps[k]["e2_mHa"] for k in ("SHL320","relock2","relock3","pairs")])
    if "parent" in rec:
        row["parent"]=rec["parent"]
        row["inherited_continuous"]=True
        if rec.get("reprice"):
            row["reprice"]=True
            row["shl400"]=steps["SHL400"]["e2_mHa"]
            row["qstages"][0]=row["shl400"]
            row["refined_mHa"]=steps["refined"]["e2_mHa"]
        elif rec.get("cpu_only"):
            row["qstages"]=[]
            row["fixed"]=not rec.get("free_gap",False)
            row["cpu_only"]=True
        else:
            row["wide_mHa"]=steps["relock_wide"]["e2_mHa"]
            row["refined_mHa"]=steps["refined"]["e2_mHa"]
    return row


def chart(rows):
    measures=[r for r in rows if "e2" in r and "parent" not in r]
    if not measures:
        return
    body=[]
    for row in measures:
        x=(row["e2"]-18)*10
        end=(row["v1"]-18)*10
        diff=row["v1"]-row["e2"]
        body.append(f"""<div class="row"><div><b>{row['shape'][0]}/127/{row['shape'][2]}</b>
<small>{row['rows']:,} rows</small></div>
<div class="track" role="img" aria-label="V2 {row['e2']:.3f} versus V1 {row['v1']:.3f} mHa">
<div class="bar" style="left:{x:.4f}%;width:{end-x:.4f}%"></div>
<span class="v2" style="left:{x:.4f}%">{row['e2']:.3f}</span>
<span class="v1" style="left:{end:.4f}%">{row['v1']:.3f}</span>
</div><b class="change">−{diff:.3f}</b></div>""")
    page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FeMoCo two-body errors in mHa</title><style>
body{margin:0;color:var(--foreground);font:13px var(--font-sans);font-variant-numeric:tabular-nums}
.head,.row{display:grid;grid-template-columns:87px minmax(0,1fr) 65px;column-gap:14px;align-items:center}
.head{font-size:12px;color:var(--muted-foreground);padding-bottom:7px;border-bottom:1px solid var(--border)}
.row{height:65px;border-bottom:1px solid var(--border)}
.row:last-of-type{border-bottom:0}
small{display:block;color:var(--muted-foreground);margin-top:3px}
.track{height:2px;position:relative;background:var(--border)}
.track::before{content:"";position:absolute;left:19%;top:-31px;height:63px;border-left:1.5px dashed var(--success)}
.bar{position:absolute;height:2px;background:var(--chart-1)}
.v2,.v1{position:absolute;top:-23px;transform:translateX(-50%);font-size:12px;font-weight:650;color:var(--chart-1)}
.v1{top:8px;color:var(--muted-foreground);font-weight:500}
.v2::after,.v1::after{content:"";position:absolute;width:9px;height:9px;top:19px;left:calc(50% - 4.5px);border-radius:50%;background:var(--chart-1)}
.v1::after{width:7px;height:7px;top:-11px;left:calc(50% - 3.5px);background:var(--muted-foreground)}
.change{text-align:right;font-size:13px}
p{font-size:12px;color:var(--muted-foreground);margin:7px 0 12px;line-height:1.45}
em{font-style:normal;color:var(--chart-1);font-weight:650}
@media(max-width:470px){.head,.row{grid-template-columns:69px minmax(0,1fr) 47px;column-gap:10px;font-size:11px}.change,.v2,.v1{font-size:11px}.v1{transform:translateX(-65%)}.v1::after{left:calc(65% - 3.5px)}}
</style><body><p>Official two-body error in mHa for the primary runs. <em>V2</em> is above each line and V1 is below. The dashed marker is the 19.90 target.</p>
<div class="head"><div>Shape</div><div>Lower is better</div><div style="text-align:right">Change</div></div>"""+''.join(body)+"""</body></html>"""
    (HERE/"errors.html").write_text(page,encoding="utf-8")



def ledger(rows):
    table=["## Official numerical readback","",
           "Errors are in mHa. The gap is in Ha. The gate column uses the tighter target for each shape. Follow-up rows show the original continuous error for their parent. The CPU and 400-wave follow-ups are separate experiments.","",
           "| Run | R/B/C | Rows | Continuous | e₁ | e₂ | Gap | Λ | λ_eff | Chemistry | Gate |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for row in rows:
        job=row["job"]
        lead=f'| [{job}](runs/{job}/'+("dfthc_math.json" if "e2" in row else "report.json")+f') | {"/".join(map(str,row["shape"]))} | {row["rows"]:,} | {row["ec"]:.5f} |'
        if "e2" not in row:
            table.append(lead+" — | — | — | — | — | skipped | continuous stop |")
        else:
            yes=lambda key:"pass" if row[key] else "miss"
            table.append(lead+f' {row["e1"]:.6f} | {row["e2"]:.6f} | {row["gap"]:.9f} | {row["lam"]:.6f} | {row["leff"]:.8f} | {yes("passed")} | {yes("shape_target")} |')
    table.extend(["","The numerical checker requires both errors at or below 20 mHa, a valid gap above 3.914898 Ha, raw Λ above 49 and finite λ_eff. The common V2 target is 19.90 mHa and λ_eff ≤ 46.95. The tighter per-shape limits are 19.60 and 46.94 for 11/37, 19.85 and 46.93 for 10/41, and 19.90 and 46.93 for 9/45.",
                  "","## Cold starts and signed fitting","",
                  "| Run | Cone | γ₁ | γ₂ | γ₃ | γ₄ | Signed steps | Evals | e_out | Peak drift |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in rows:
        if "parent" in row:continue
        seg=[f"{x:.4f}" for x in [row["cone"]]+row["history"]]+["—"]*(4-len(row["history"]))
        table.append(f'| {row["job"]} | '+" | ".join(seg)+f' | {row["accepted"]:,} | {row["evals"]:,} | {row["eout"]:.4f} | {row["drift"]:.4g} |')
    table.extend(["","The γ columns show continuous errors after each annealing phase. The measured residual discrepancy is in mHa. Large increments use direct FP64 values, which are also used for the anchor comparison.","",
                  "## Tree selection and locking","",
                  "The three primary SHL 40 probes choose the tree by strict minimum hard e₂. A fourth, guided SHL 40 on the winner selects whether to use the periodic penalty. All of these have provisional one-body words.","",
                  "| Run | Pooled | Huffman | Cluster | Winner | Guided | Used | Polished e_c |","| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |"])
    done=[r for r in rows if "e2" in r and "parent" not in r]
    for row in done:
        table.append(f'| {row["job"]} | '+" | ".join(f'{row["probes"][k]:.4f}' for k in ("pooled","huffman","cluster"))+
                     f' | {row["selected"]} | {row["guided_trial"]:.4f} | {"yes" if row["guided"] else "no"} | {row["polish"]:.4f} |')
    table.extend(["","| Run | SHL 320 | Reopen 50% | Reopen 35% | Pairs | Final e₂ | V1 e₂ |","| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in done:
        table.append(f'| {row["job"]} | '+" | ".join(f"{n:.5f}" if n else "—" for n in row["qstages"]+[row["e2"],row["v1"]])+" |")
    for row in rows:
        if row.get("reprice"):
            table.extend(["",f'The additional 11/37 run reused the original continuous output and the selected tree. Its 400-wave grid measured {row["shl400"]:.6f} mHa, followed by {row["refined_mHa"]:.6f} mHa before the offset finish.'])
        if "wide_mHa" in row:
            table.extend(["",f'{row["job"]} retained the stiffest 1.5% of the verified {row["parent"]} grid and reopened the rest. The wider relock produced {row["wide_mHa"]:.6f} mHa, the compensated search on the retained parent gave {row["refined_mHa"]:.6f} mHa, and the final two-body readback was {row["e2"]:.6f} mHa.'])
    table.extend(["","Only a strict improvement replaces the incumbent in the relocks and pair stage. The final gap correction can increase two-body error. V1 values are historical measurements from its stage ledger. V2 changed several variables at once, so the difference does not isolate a single change.","","## Resources and files","",
                  "| Run | Seconds | Sampled device peak MiB | PyTorch reservation high MiB | Archive |","| --- | ---: | ---: | ---: | --- |"])
    for row in rows:
        name=row["job"]
        link=f'[{row["archive"]}](runs/{name}/{row["archive"]})' if "archive" in row else "—"
        table.append(f'| {name} | {row["elapsed"]:.2f} | {row["gpu"]} | {row["reserved"]:.0f} | {link} |')
    table.append("")
    for row in rows:
        if "archive" not in row:continue
        table.append(f'- {row["job"]} SHA-256 `{row["sha256"]}`')
    return "\n".join(table)


def manifest():
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt"
                 and "__pycache__" not in p.parts)
    lines=[f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}" for p in files]
    (HERE/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    entries=[read(RUNS/name) for name in JOBS if (RUNS/name/"report.json").is_file()]
    if entries:
        chart(entries)
        (HERE/"summary.json").write_text(json.dumps(entries,indent=2)+"\n",encoding="utf-8")
        print(ledger(entries))

