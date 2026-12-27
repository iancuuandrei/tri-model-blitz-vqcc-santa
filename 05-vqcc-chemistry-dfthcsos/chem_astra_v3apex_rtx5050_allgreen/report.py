# SPDX-License-Identifier: Apache-2.0
"""Generate the evidence tables from the final independent audit."""
import json, csv, math, hashlib
from pathlib import Path
from dashboard import build
base=Path(__file__).resolve().parent

def read(path):
    return json.loads((base/path).read_text(encoding="utf-8"))

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def checksum():
    files=sorted(p for p in base.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and "__pycache__" not in p.parts)
    manifest=base/"SHA256SUMS.txt"
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(base).as_posix()}\n" for p in files),encoding="utf-8")
    for line in manifest.read_text().splitlines():
        sha,name=line.split("  ",1)
        assert sha==digest(base/name)
    print("Verified",len(files),"digests",digest(manifest))

def metrics(a):
    return f"{1000*a['error_1']:.9f} | {1000*a['error_2']:.9f} | {a['E_gap']:.12f} | {a['Lambda']:.9f} | {a['lambda_eff']:.9f}"

def generate():
    data=read("readback.json")
    tables=data["released"]
    build(data)
    primary=tables["submission.npz"]
    best=min(primary["costs"]["by_J"],key=lambda x:x["model_48_score"])
    q=primary["official"]
    a=data["cpu_audit"]
    out=[]
    emit=out.append
    emit("# V3-APEX results for FeMoCo76o113e\n")
    emit(f"**[submission.npz](submission.npz)** is the recommended seven-bit table at {'/'.join(map(str,primary['shape']))}. "
        f"The independent CPU evaluation measured e₁ = {q['error_1']*1000:.9f} mHa, e₂ = {q['error_2']*1000:.9f} mHa, "
        f"gap = {q['E_gap']:.12f} Ha and λ_eff = {q['lambda_eff']:.9f}. Its SHA-256 is `{primary['archive_sha256']}`.\n")
    emit(f"The selection minimizes the projected #48 score among completed grids meeting the shape targets and λ_eff ≤ 46.945. "
         f"At J = {best['J']}, the model projects **{best['model_48_score']/1.e6:.3f}M** at 1.49× and "
         f"**{best['model_neon_score']/1.e6:.3f}M** at 1.20×. The exact non-loader count is {best['T_without_loaders']:,} Toffolis. "
         f"The qubit count is {best['Q']}. To go below 265M requires at most {best['ccx_per_pass_strict_sub_265M']:,} integer CCX per pass at this J. "
         "No circuit was built or uploaded. Beating the 312.40M reference remains unverified.\n")
    emit("## Official CPU readbacks\n")
    emit("Both errors are in mHa. The official gate requires errors at most 20, a valid gap above 3.914898 Ha, Λ above 49 and finite λ_eff. The V3 check uses both errors at most 19.95 and λ_eff at most 46.96. Tight and pruned variants apply their own additional limits.\n")
    emit("| Archive | e₁ | e₂ | Gap, Ha | Λ | λ_eff | Official | V3 check |")
    emit("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for name,r in tables.items():
        emit(f"| [{name}]({name}) | {metrics(r['official'])} | pass | {'pass' if r['gate'] else 'miss'} |")
    emit("\nThe archived R11 file ending in `_official` is the early, narrow pass. The tight table minimizes e₂ in the focused fit. The pruned file passes the separate limits of 19.92 mHa and 46.95. Each published NPZ has an adjacent JSON receipt with its original path and hash.\n")
    if primary["word_sha256"]==tables["submission_11_127_37_tight.npz"]["word_sha256"]:
        emit("The recommended and tight tables have byte-identical angle words and use the same tree. Their weights differ. A single loader family therefore serves both. The recommended table trades some error margin for a smaller λ_eff.\n")
    emit("## Cold fits and the quantization gate\n")
    emit("Continuous values are recomputed against the original Hamiltonian. The gap-corrected columns refer to the same rows after adjusting offsets and weights. Continuous diagnostics use the official vector evaluator. Only integer tables count as passes.\n")
    emit("| Shape | Rows | Initial source | Signed steps in V3 | Raw e_c | Corrected e_c | Corrected λ_eff | Forecast e_c | Raw minus forecast |")
    emit("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    stages=data["stages"]
    def stage(n,name):
        return stages["runs/"+n+"/"+name]["report"]
    for n in ("R11","B24","B22","R10"):
        s=stage(n,"continuous")
        shape=s["shape"]
        r,b,c=shape
        diag=s["gap_corrected"]
        pred={"B24":15.2,"B22":14.3}.get(n)
        origin="V2 continuous from raw" if b==127 else "raw FCIDUMP"
        dif=f"{s['e_c_mHa']-pred:+.6f}" if pred else "—"
        emit(f"| {r}/{b}/{c} | {76+r*b:,} | {origin} | {s['accepted']:,} | {s['e_c_mHa']:.9f} | {diag['e_c_mHa']:.9f} | {diag['lambda_eff']:.9f} | {pred or '—'} | {dif} |")
    emit("\nBoth B = 63 screens ran through positive initialization, 7,600 cone steps and 55,500 signed steps. The 24-group shape cleared the 15.2 mHa cutoff and had the lower error. The 22-group shape did not enter locking. Its 1,386 two-body rows plus 76 one-body rows give 1,462 addresses.\n")
    emit("| Shape | Pass 1 e₂ | Pass 2 e₂ | Pass 3 e₂ | After paired edits e₂ | Best finished e₁ | Best finished e₂ | λ_eff | Gate |")
    emit("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for n in ("R11","B24","R10"):
        s=stage(n,"lock")
        m=s["passes"]
        full=[(k,v) for k,v in data["integer_candidates"].items() if k.startswith(f"runs/{n}/") and not v["provisional_one_body"]]
        eligible=[v for k,v in full if v["official"]["error_1"]<=.01995 and v["official"]["lambda_eff"]<=46.95]
        rec=min(eligible or [v for k,v in full],key=lambda v:v["official"]["error_2"])
        e=rec["official"]
        emit(f"| {'/'.join(map(str,s['shape']))} | {m['SHL320']:.6f} | {m['relock2']:.6f} | {m['relock3']:.6f} | {m['pairs']:.6f} | {1000*e['error_1']:.6f} | {1000*e['error_2']:.6f} | {e['lambda_eff']:.7f} | {'pass' if rec['gate'] else 'miss'} |")
    emit("\nPass values are official two-body readbacks with provisional one-body words. Each of the two relocks starts with zero frozen angles, relaxes all variables, and locks all entries in 320 waves. The last columns select the lowest finished e₂ with e₁ ≤ 19.95 mHa and λ_eff ≤ 46.95 across all trials for that shape. See [all candidate readbacks](candidates.csv) for the other tradeoffs.\n")
    emit("### R11 follow-ups\n")
    emit("The 40,000 extra continuous steps took R11 from 13.408645 to 12.565796 mHa and R10 from 14.371080 to 13.379086 mHa. The three complete locking passes and pair search reached 20.075588 mHa before fitting the one-body rows. The first fixed-gap fit missed at 20.015008. Pricing the augmented norm produced a first official pass at 19.996367. A separate broad periodic penalty from the continuous state failed at 31.049628 mHa and contributed no weights to the winner.\n")
    emit("The decisive continuation began at wave 160 of the second full pass. It kept the 4,448 entries already locked, refitted the rest for 3,200 steps and locked in 260 smaller waves. This yielded 19.935672 mHa after pair polishing. The subsequent one-body solve, offset adjustment and two fixed-gap weight objectives produced the tight and lower-normalization alternatives. These are measurements of these runs, with no global optimality claim.\n")
    emit("### Two-body error on the other fits\n")
    for n in ("B24","R10"):
        e=stage(n,"continuous")["e_c_mHa"]
        m=stage(n,"endgame")["best"]["official"]
        x=m["error_2"]*1000
        extra=math.sqrt(max(0.,x*x-e*e))
        limit=math.sqrt(max(0.,20**2-e*e))
        label="24/63/27" if n=="B24" else "10/127/41"
        outcome="above" if extra>limit else "below"
        emit(f"- At {label}, the observed √(e₂² − e_c²) was {extra:.6f} mHa, {outcome} the {limit:.6f} mHa compatible with 20 mHa at this continuous error. The finished two-body error was {x:.6f} mHa.")
    emit("\nThis difference includes rounding, subsequent weight changes and gap correction. It describes these fits and does not prove a lower bound for either shape. Only passing grids are eligible for pruning. The B = 63 and R10 fits exceeded 20 mHa, so no passing file was issued for either.\n")
    emit("The first R10 CPU readback failed to allocate 18.1 MiB of host memory after the full grid had been saved. A fresh CPU worker verified the exact saved archive. The resume routine checked all 95,250 words, the tree and weights against wave 320, preserved the original events and ran both remaining relocks. The final audit checked that grid again. The [first log](R10_lock.log), [recovered receipt](R10_recovered_receipt.json) and [continuation log](R10_resume.log) document the interruption.\n")
    emit("## Angle information and pruning\n")
    emit("A sign change propagated through each Givens tree makes every cosine nonnegative and uses word 96 at a quarter turn. Bits 6 and 5 then coincide for every angle, including in the one-body rows. All 525 physical positions remain available to the loader. The active count is the GF(2) rank after removing the constant and address columns.\n")
    emit("| Archive | Nonconstant | Equal top-bit pairs | Active | Zero words | Sum of word entropies | Sum of six-bit marginal entropies |")
    emit("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name,r in tables.items():
        st=r["information"]
        emit(f"| [{name}]({r['entropy_file']}) | {st['nonconstant_bits']} | {st['identical_top_bit_pairs']} | {st['active_bits_modulo_affine']} | {st['zero_words']:,} | {st['sum_word_entropy_bits_per_row']:.6f} | {st['sum_six_bit_entropy_per_row']:.6f} |")
    emit("\nEntropies are empirical bits per row over valid addresses with equal weight. The sum of marginal entropies does not account for dependence across angles. [Word entropy](word_entropy.csv) and [bit entropy](bit_entropy.csv) give every column. The per-archive JSON files preserve exact histograms. [All passing grids](passing_grid_columns.json) groups results by the SHA-256 of their angle words.\n")
    emit("The R11 pruning sweep changed 4,308 distinct words and increased the count of even words by 3,014. It tested both neighboring coarser bins, corrected the gap and kept only directly checked groups. The independent count stayed at 450. Whether these changes save Toffolis requires compilation.\n")
    emit("## Resource estimates by batch size\n")
    emit("The official SpinFreeData_V1 model uses N = 76, χ = 10 and β = 7. Q includes the persistent angle-word registers. For each tested J, the largest preparation workspace exceeds any free workspace of a valid 128-wire loader. The table gives exact Q and exact non-loader T. CCX and scores in the last four columns use generic loader projections. [Full CSV](costs.csv) includes component counts and budgets. [All passing candidate costs](passing_candidate_costs.csv) also includes intermediate CPU-verified files.\n")
    emit("For A addresses, n = ceil(log₂ A), m = 7J and b = 2n + m, the Opus model uses ceil(75/J) × (√(b² + 4(A − n − 1)m) − b)/2 per pass. It includes a full-width final batch. Multiplying by 1.49 or 1.20 yields the loader estimates. The projected score is λ_eff × Q × (T + 2 × estimated CCX per pass). The model does not discount sign redundancy or measured entropy a second time.\n")
    for name,r in tables.items():
        emit(f"### {name}\n")
        emit("| J | Loaders | Q | T | #48 CCX/pass | #48 score, M | Neon CCX/pass | Neon score, M |")
        emit("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for z in r["costs"]["by_J"]:
            emit(f"| {z['J']} | {z['loaders']} | {z['Q']} | {z['T_without_loaders']:,} | {z['model_48_ccx_per_pass']:.2f} | {z['model_48_score']/1.e6:.3f} | {z['model_neon_ccx_per_pass']:.2f} | {z['model_neon_score']/1.e6:.3f} |")
        emit("")
    emit("## Provenance and verification\n")
    emit(f"The final CPU audit ran unmodified evaluate_dfthc_angle_words {a['checks']} times across {a['archives']} distinct file hashes without importing PyTorch. The largest absolute difference from the original independent CPU receipts was {data['maximum_metric_difference']:.3g}. The audit also used evaluate_dfthc_vectors on each continuous fit. The [full numerical receipts](readback.json), [reproduction guide](REPRODUCE.md), [references](provenance/references.txt), [continuous steps](continuous.csv), [lock waves](waves.csv), [model chart](scores.html) and [SHA-256 manifest](SHA256SUMS.txt) accompany the tables.\n")
    for k,h in data["input_sha256"].items():
        emit(f"- {k} `{h}`")
    emit("\n### Released file hashes\n")
    for name,r in tables.items():
        emit(f"- [{name}]({name}) `{r['archive_sha256']}`")
    hw=data["hardware"]
    emit("\n### Device usage\n")
    emit(f"One V3 GPU trainer ran at a time. The maximum PyTorch reservation was {hw['allocator_peak_MiB']:.0f} MiB. The highest sampled device reading was {max(hw['stage_sample_peak_MiB'],hw.get('device_sample_peak_MiB',0))} MiB. Device samples include unrelated applications and can miss short peaks. All V3 GPU workers called empty_cache before exiting. The [device log](devices.csv) covers the serial launcher, and [additional boundary samples](boundaries.csv) cover standalone GPU jobs. The [final reading](gpu_final.csv) records device usage after exit.\n")
    emit("R11 and R10 resumed only the authorized raw-derived V2 continuous factors and their continuous-fit trees. V3 generated each cluster tree from its own extended fit. Both B = 63 shapes started directly from the official data. No external checkpoint, WSL circuit build or Kaggle upload was used.\n")
    (base/"RESULTS.md").write_text("\n".join(out),encoding="utf-8")
if __name__=="__main__":
    generate()
    checksum()
