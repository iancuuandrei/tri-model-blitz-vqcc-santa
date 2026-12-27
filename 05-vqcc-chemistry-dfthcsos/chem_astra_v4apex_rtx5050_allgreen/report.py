# SPDX-License-Identifier: Apache-2.0
"""Measured results only. The cost screen and integer readbacks stay separate."""
from pathlib import Path
import math,csv,json
from manifest import verify_protected
from readback import HERE,digest
def read(p): return json.loads(p.read_text(encoding="utf-8"))
def main():
    verify_protected()
    d=read(HERE/"readback.json")
    stages=d["stages"]; released=d["released"]
    root=released["submission.npz"]
    chosen=read(HERE/"submission.json")["source"]
    assert released[chosen]["archive_sha256"]==root["archive_sha256"]
    p=root["official"]; a=root["J5"]; price=a["score_projection"]
    rows=list(csv.DictReader((HERE/"costs.csv").open()))
    costs={(int(v["R"]),int(v["B"]),int(v["C"]),int(v["J"])):v for v in rows}
    assert len(costs)==936
    def shape(s): return "/".join(map(str,s))
    def fmt(x): return f"{x:.6f}"
    def metrics(v):
        z=v["official"]
        return f"{z['error_1']*1000:.6f} | {z['error_2']*1000:.6f} | {z['lambda_eff']:.9f} | {z['E_gap']:.9f}"
    group={"B28":"28/63/24","R10":"10/127/41","B26":"26/63/25"}
    def stage(n,s): return stages[f"runs/{n}/{s}"]["report"]
    def ev(n,s): return [json.loads(v) for v in (HERE/f"runs/{n}/{s}/events.jsonl").read_text().splitlines()]
    out=[]
    def add(s=""): out.append(s)
    add("# V4-APEX · FeMoCo76o113e")
    add()
    add(f"**[submission.npz](submission.npz)** is a byte-for-byte copy of [{chosen}]({chosen}). The CPU evaluator measured e₁ = {p['error_1']*1000:.6f} mHa, e₂ = {p['error_2']*1000:.6f} mHa, λ_eff = {p['lambda_eff']:.9f}, Λ = {p['Lambda']:.9f} and gap = {p['E_gap']:.9f} Ha. SHA-256 `{root['archive_sha256']}`.")
    add()
    add(f"For J = 5, this table needs **{a['active']} active outputs out of 525** under the tested XOR representation. [Reconstruction map]({a['map']}) covers all {a['table_verified_addresses']:,} valid addresses. The exact model gives {price['Q']} qubits and {price['T_without_loaders']:,} non-loader Toffolis. The two loader assumptions project **{price['model_neon_score']/1e6:.3f}M** at 1.20× and **{price['model_48_score']/1e6:.3f}M** at 1.49×.")
    add()
    add("Both J = 5 projections exceed 240M. No verified 225M–240M score was obtained. Only the chemistry and table identities were checked. No circuit was built, sampled, submitted or uploaded. The score model uses physical width and gives no discount for dependent columns. An actual compiler could exploit those identities. The 284.67M comparator comes from the supplied compiler feedback and was not independently reproduced here.")
    add()
    add("## Measured chemistry")
    add()
    add("Each row uses the best grid after all locking runs, followed by the one-body fit and gap correction. Errors are in mHa. The extra-error column is √(e₂² − e_c²), with raw e_c. It includes all subsequent changes to the factors and offsets.")
    add()
    add("| R/B/C | Raw e_c | Corrected e_c | Corrected λ_eff | e₁ | e₂ | λ_eff | Gap, Ha | Extra error | Chemistry |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for n,label in group.items():
        c=stage(n,"continuous");g=c["gap_corrected"];end=stage(n,"endgame")["best"]
        e=c["e_c_mHa"]
        add(f"| {label} | {e:.6f} | {g['e_c_mHa']:.6f} | {g['lambda_eff']:.9f} | {metrics(end)} | {math.sqrt(max(0,(1000*end['official']['error_2'])**2-e**2)):.6f} | {'Pass' if end['passes_chemistry'] else 'Miss'} |")
    add()
    add("The checker requires both errors ≤ 20 mHa, a gap in its domain above 3.914898 Ha, Λ > 49 and finite λ_eff. Releases use both errors below 19.95 mHa and λ_eff ≤ 46.93 for B = 63 or ≤ 46.95 for R10. The extra B28 pruning runs additionally require e₂ ≤ 19.92 mHa.")
    add()
    add("## Hard locking and focused runs")
    add()
    add("All values are CPU measurements of e₂ on decoded integer words, with provisional one-body rows. The paired column shows the best of the full passes after paired moves. Focused columns include any accepted paired moves from their respective run.")
    add()
    add("| Shape | Signed steps in V4 | SHL320 | Pass 2 | Pass 3 | Paired | Focus at pass 2 / 160 | Focus at pass 3 / 120 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for n,label in group.items():
        c=stage(n,"continuous");v=stage(n,"lock")["passes"];f=stage(n,"focus")
        early=fmt(stage(n,"early")["e2_mHa"]) if f"runs/{n}/early" in stages else "—"
        add(f"| {label} | {c['accepted']:,} | {v['SHL320']:.6f} | {v['relock2']:.6f} | {v['relock3']:.6f} | {v['pairs']:.6f} | {f['e2_mHa']:.6f} | {early} |")
    add()
    for n,label in group.items():
        strings=[]
        for s in ("focus","early","late"):
            if f"runs/{n}/{s}" not in stages: continue
            obj=stages[f"runs/{n}/{s}"]; v=obj["source"]; relax=obj["settle"][-1]
            run_label={"focus":"The standard continuation","early":"The earlier continuation","late":"The later continuation"}[s]
            strings.append(f"{run_label} retained {v['locked']:,} angles, refit {v['free']:,} for 3,200 steps and reached {relax['e_mHa']:.6f} mHa before re-locking")
        add(f"- **{label}** " + ". ".join(strings) + ".")
    add()
    add("B28 and B26 both started directly from the official FCIDUMP and fixed shifts. The only imported numerical state was the authorized V3 R10 continuous fit. It was independently recomputed at 13.379085735 mHa before extension. The [R10 lineage](runs/R10/continuous/lineage.json) records the V2 and V3 history and hashes. The V3 and compiler workspaces received no writes. No public checkpoint was used. The optional 11/127/37 restart was skipped. Compiler-oriented pruning used the new raw-derived B28 grid.")
    add()
    add("## Released tables")
    add()
    add("The global rank removes constants and address functions. The J = 5 count sums the per-loader ranks after identical removals within each five-word batch. A relation spanning two batches cannot reduce that sum. All releases retain the exact integer sign gauge with 75 identical top-bit pairs.")
    add()
    add("| Archive | e₁ | e₂ | λ_eff | Gap, Ha | Global rank | J = 5 active |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for name,r in sorted(released.items(),key=lambda z:(z[1]["J5"]["active"],z[0])):
        if name in ("submission.npz","submission_b63.npz"): continue
        add(f"| [{name}]({name}) | {metrics(r)} | {r['information']['active_bits_modulo_affine']} | [{r['J5']['active']}]({r['J5']['map']}) |")
    add()
    add("The protected B63 alias is byte-identical to the ordinary B28 pruned table. All four hashes in [protected_B28.sha256](protected_B28.sha256) were rechecked. The first columns experiment targeted ten-word batches. Its global rank of 441 gives 449 active outputs at J = 5. All subsequent column searches were priced inside the five-word batches.")
    add()
    sparse=next(e for e in ev("B28","endgame_compact") if e["tag"]=="sparse_diff")
    normal=next(e for e in ev("B28","endgame") if e["tag"]=="bit_changes")
    add(f"Ordinary pruning changed {normal['changed_words']:,} words and cleared a net {normal['one_counts_before'][0]-normal['one_counts_after'][0]:,} low bits. The aggressive version refitted offsets and one-body words after changing the two-body grid. Relative to the tight file it changed {sparse['changed_words']:,} words and added {sparse['net_new_even_words']:,} even words. This sparsity alone left the J = 5 rank at 450.")
    add()
    add("The column runs impose linear parity relations between the output words and the address. A minimum-cost assignment permutes each 63-row group together with its W coefficients. The 76 one-body addresses are assigned separately. For the GPU experiment, whole batches of candidate moves failed the full numerical improvement test. The weight solve still improved the initial constrained grids. A subsequent CPU search used exact projector interactions and accepted a subset of simultaneous edits only after recomputation in FP64.")
    add()
    add("The smallest B28 map found uses 426 active outputs across the fifteen loaders. The individual counts are 30, 30, 30, 29, 30, 30, 26, 28, 28, 28, 28, 28, 26, 27 and 28. Its 24 additional relations were checked on every address. The final fixed-offset solve moved e₂ from 19.929367 to 19.797210 mHa while keeping the words fixed. [Parity masks and row provenance](runs/B28/endgame_rank24/columns.json) and the [loader reconstruction map](submission_28_63_24_j5_rank426.loaders.json) are provided. The 25- and 26-relation screens ended above 20 mHa before a one-body refit. This search did not reach fewer than 390 active outputs or establish any lower bound.")
    add()
    add("## Costs and the loader limit")
    add()
    add("The initial [936-row sweep](costs.csv) calls the official SpinFreeData_V1 model for 156 shapes at J = 5 through 10 with λ_eff = 46.925, N = 76, χ = 10 and seven-bit words. Its in-process runtime was 1.793 seconds. The generic width model favored J = 10 in all rows. It cannot predict the cost of fitting temporary qubits inside the 128-qubit loader limit. The subsequent compiler feedback requested J = 5, which leaves 82 scratch qubits for the trained shapes, versus 47 at J = 10. The [J = 5 comparison](j5_costs.csv) governs the final selection. The cap alone does not prove a global optimum over all compilers.")
    add()
    add("The original shortlist took 28/63/24 for its 1,764 two-body rows, 672 copies across all groups and 425 qubits at J = 10. R10 had the fewest addresses. The 16/95/27 reserve was left untrained. The requested 26/63/25 follow-up beats the 11/127/37 baseline under both J = 5 assumptions. At J = 5, 28/63/24 beats the baseline at 1.20× only.")
    add()
    add("| Shape | Addresses | Q at J = 5 | Non-loader T | J = 5 at 1.20× | J = 5 at 1.49× | Initial J = 10 at 1.20× | Initial J = 10 at 1.49× |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in [(11,127,37),(10,127,41),(10,127,43),(10,127,44),(26,63,25),(26,63,26),(28,63,24),(28,63,25),(30,63,22),(30,63,23),(32,63,20),(15,95,29),(16,95,27),(17,95,26),(13,111,31)]:
        v=costs[key+(5,)]; u=costs[key+(10,)]
        def proj(z): return f"{float(z['model_neon_score'])/1e6:.3f}M | {float(z['model_48_score'])/1e6:.3f}M"
        add(f"| {shape(key)} | {v['addresses']} | {v['Q']} | {v['T_without_loaders']} | {proj(v)} | {proj(u)} |")
    add()
    add("For A addresses, s = ⌈log₂ A⌉, and width m = 7J, the generic per-loader estimate is the positive root of x(x + 2s + m) = (A − s − 1)m. Multiply by ⌈75/J⌉ and the chosen factor to project CCX per pass. The projected score is λ_eff Q (T_without_loaders + 2 CCX_per_pass). The exact non-loader count includes the two state preparations and the Givens rotations.")
    add()
    add("| Strict target | Largest whole-number CCX per pass for the recommended file |")
    add("|---|---:|")
    for m in (225,240,243.73,284.67):
        add(f"| {m}M | {price['ccx_per_pass_strict_sub_'+str(m)+'M']:,} |")
    add()
    add("## Audit")
    add()
    hw=d["hardware"];cpu=d["cpu_audit"]
    add(f"The final [independent CPU audit](readback.json) covered all {cpu['checks']} NPZ files, including {cpu['published_count']} releases and aliases. The maximum difference from the original numerical receipts was {d['maximum_metric_difference']:.3g}. The reader imported no PyTorch. The continuous results were rechecked separately using the official vector evaluator.")
    add()
    add(f"The [device log](devices.csv) recorded a maximum of {hw['device_sample_peak_MiB']:,} MiB across samples. Peak PyTorch reserved memory was {hw['allocator_peak_MiB']:,.0f} MiB. The GPU workers ran serially and emptied their caches. CPU checks and later CPU-only table work overlapped some GPU stages. The [final device reading](gpu_final.csv) showed 0 MiB after exit. Device sampling is periodic.")
    add()
    add("See [replay instructions](REPRODUCE.md), [candidate receipts](candidates.csv), [continuous phases](continuous.csv), [locking waves](waves.csv), [J = 5 release projections](release_costs.csv) and [file digests](SHA256SUMS.txt).")
    (HERE/"RESULTS.md").write_text("\n".join(out)+"\n",encoding="utf-8")
if __name__=="__main__": main()
