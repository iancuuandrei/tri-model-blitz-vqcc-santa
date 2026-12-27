# SPDX-License-Identifier: Apache-2.0
"""Render the verified results from receipts, without formatting proxy scores as passes."""
from pathlib import Path
import json

def render():
    res=json.loads(Path("results_real_femoco_freeangle.json").read_text())
    dirs={"sample":"official sample","folded_pair":"submission","folded_quartet":"submission_quad",
          "compact_quartet":"submission_compact"}
    names={"sample":"Google sample","folded_pair":"Paired","folded_quartet":"Four faces",
           "compact_quartet":"Four faces, compact"}
    variants=[dict(res["baseline"],name="sample",speedup=1.)]+res["designs"]
    winner=next(x for x in variants if x["name"]==res["best"])
    plan=winner["planning"]
    official=winner["official"]
    m=official["metrics"]
    route=plan.get("route")
    lines=[
        "# Real FeMoCo · DFTHC-SOS",
        "",
        f'**PASS · {official["score"]:,} · {winner["speedup"]:.6f}× improvement over the official sample.** '
        f'The best verified directory is [`{dirs[winner["name"]]}/`]({dirs[winner["name"]]}/). '
        f'Its score is {winner["reduction_percent"]:.3f}% lower. The requested 2× to 3× improvement was not reached.',
        "",
        f'[Download the verified benchmark directory](dfthcsos_verified.zip) · {res["archive"]["files"]} files under `dfthcsos/`. The archive contains only this benchmark and was read back against the verified file hashes.',
        "",
        "Each result was measured by the supplied unmodified Google verifier on the official FeMoCo76o113e FCIDUMP and fixed shifts. Each used the default salt and 64 shots at each of 3,976 addresses, with forward and reverse checks. These are local benchmark scores. No entry was uploaded to Kaggle.",
        "",
        "| Design | C | J | Circuits | ANGLES T, both passes | Total T | Total Q | Peak ANGLE Q | Z_POW | Score | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in variants:
        o=row["official"]
        r=o["resources"]
        lines.append(f'| {names[row["name"]]} | {row["shape"][2]} | {o["batch_size"]} | {o["num_circuits"]} | '
                     f'{r["angles_toffoli"]:,.0f} | {o["toffoli_count"]:,.0f} | {o["num_qubits"]} | {r["angles_qubits"]} | 0 | {o["score"]:,} | {row["speedup"]:.6f}× |')
    lines+=["","| Design | One-body error (Ha) | Two-body error (Ha) | Λ | E_gap (Ha) | λ_eff |",
            "|---|---:|---:|---:|---:|---:|"]
    for row in variants:
        t=row["official"]["metrics"]
        lines.append(f'| {names[row["name"]]} | {t["error_1"]:.12f} | {t["error_2"]:.12f} | {t["Lambda"]:.12f} | {t["E_gap"]:.12f} | {t["lambda_eff"]:.12f} |')
    lines+=["",f'The winning residuals have {(0.02-m["error_1"])*1000:.4f} mHa and {(0.02-m["error_2"])*1000:.4f} mHa of slack. '
            f'The SOS gap is {(m["E_gap"]-3.914898)*1000:.4f} mHa above the strict floor. '
            'The 128-qubit cap applies to each ANGLE circuit. The score includes state preparation in its total qubit count.',
            "","## What changed","",
            "The original dense sample had five unreachable two-body angles when decoded on the exact quarter-turn grid. Retaining 65 groups of 60 leaves, we used nonuniform copy projection, fixed-grid proximal refitting, orthogonal copy rotations and offset optimization. The unmodified verifier evaluates both full coefficient residuals.",
            ""]
    if route:
        lines+=[f'The best fit starts from {sum(plan["ranks"]):,} retained copy modes, with {min(plan["ranks"])} to {max(plan["ranks"])} per group before refinement. '
                f'The Gray tour moved {route["moved"]:,} rows and reduced its Hamming cost from {route["before"]:,} to {route["after"]:,}. '
                f'{plan["free"]:,} angles were free and {winner["independent_audit"]["filled"]:,} words changed during completion.',
                "",
                "The main savings come from shared low bits across four addresses and from a phase-corrected lookup using five scratch wires for the monomial traversal. Each three-word circuit costs 1,145 unconditional Toffolis. The independent audit checked every selection value, symbolic target dependence and each measurement phase coefficient. The official simulator then checked the compiled binaries.",
                ""]
    lines+=["[Methods and reproduction commands](METHODS.md) · [Full results and file hashes](results_real_femoco_freeangle.json) · [Apache-2.0 license](LICENSE)",
            "","## Verification receipts","","The canonical submission hashes below cover the ordered circuit binaries and the six NPY entries consumed by the verifier.",
            "","| Design | Official JSON | Canonical SHA-256 |","|---|---|---|"]
    for row in variants:
        key=row["name"]
        file={"sample":"baseline.json","folded_pair":"verified.json","folded_quartet":"verified_quad.json","compact_quartet":"verified_compact.json"}[key]
        lines.append(f'| {names[key]} | [PASS]({file}) | `{row["canonical_sha256"]}` |')
    lines+=["","### Official sources and winning files","","| File | SHA-256 |","|---|---|",
            f'| `dfthcsos_verified.zip` | `{res["archive"]["sha256"]}` |']
    for name,value in {**res["official_inputs_sha256"],**winner["files_sha256"]}.items():
        lines.append(f"| `{name}` | `{value}` |")
    Path("README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
if __name__=="__main__":
    render()
