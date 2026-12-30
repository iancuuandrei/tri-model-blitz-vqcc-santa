# SPDX-License-Identifier: Apache-2.0
"""Derive the release report and comparison graphic from the checked receipts."""
from check97 import *
def comma(number):return format(Decimal(str(number)),",f")
def draw(baseline,actual):
    diff=[a-b for a,b in zip(baseline,actual)]
    assert sum(diff)==149
    bars=[]
    for i,(p,c,n) in enumerate(zip(baseline,actual,diff)):
        size=abs(n)*1.12
        sign="win" if n>0 else "cost"
        label=str(n) if n>=0 else f'−{abs(n)}'
        bars.append(f'<div class="col {sign}" title="B{i} · {p} → {c} CCX"><div class="bar" style="height:{size:.2f}px"><b>{label}</b></div><span>{i}</span></div>')
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FeMoCo76o113e · CCX savings by loader</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#16212a);font:13px/1.45 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{width:100%;margin:0 auto;max-width:900px}
header,footer{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:4px 16px}
strong{font-size:15px;letter-spacing:-.02em}
small,footer,.col span{color:var(--muted-foreground,#606d79);font-size:12px}
.chart{margin:8px 0 4px;display:grid;grid-template-columns:repeat(15,minmax(0,1fr));height:207px;position:relative}
.chart:before{content:"";position:absolute;inset:130px 0 auto;height:1px;background:var(--border,#b3bfc9)}
.col{position:relative;text-align:center;border-radius:4px}
.col:hover{background:color-mix(in srgb,var(--foreground,#16212a) 5%,transparent)}
.bar{position:absolute;left:22%;right:22%;min-height:1px}
.win .bar{bottom:77px;background:var(--chart-2,#0e896e);border-radius:3px 3px 0 0}
.cost .bar{top:131px;background:var(--chart-4,#bd681c);border-radius:0 0 3px 3px}
b{font:600 11px/1.3 var(--font-mono,monospace);position:absolute;left:50%;transform:translateX(-50%);white-space:nowrap}
.win b{bottom:calc(100% + 4px)}
.cost b{top:calc(100% + 4px)}
.col span{position:absolute;bottom:0;left:0;right:0}
footer{padding-top:6px;border-top:1px solid var(--border,#bec9d2)}
@media(max-width:440px){b{font-size:10px}.col span{font-size:11px}}
</style></head>
<body><main>
<header><strong>149 fewer CCX per pass</strong><small>FeMoCo76o113e · #89 → #97</small></header>
<div class="chart" role="img" aria-label="Savings for loaders zero through fourteen are """+", ".join(map(str,diff))+""" CCX per pass.">"""+"".join(bars)+"""</div>
<footer><span>Loader number</span><span>Bars below zero show extra CCX</span></footer>
</main></body></html>"""
def ref_counts():
    p=ROOT.parent/"chem_astra89_certify_v7apex_267m_allgreen"/"verify_logs/summary.json"
    provenance=report("provenance")
    assert digest(p)==provenance["external_sha256_relative_to_sota_strike"][p.relative_to(ROOT.parent).as_posix()]
    old=read(p)
    assert old["selected_candidate"]=="B"
    counts=old["candidates"]["B"]["by_loader"]
    assert sum(counts)==3817 and old["candidates"]["B"]["modeled_score"]==provenance['reference89']['score']
    return counts
def chart():
    old=ref_counts()
    new=[r['ccx'] for r in read(SRC/"schedules.json")]
    write(ROOT/"comparison.html",draw(old,new))
def main():
    z=validate(upstream=True)
    ref=report("provenance")["reference89"]
    proto=report("provenance")["receipt96"]
    pre=report("preflight")
    audit=report("independent_zip_audit")
    build=report("build")
    rebuild=report("clean_rebuild")
    a=z["metrics"]
    counts=ref_counts()
    doc(LOG/"comparison.json",dict(reference89=dict(score=ref["score"],ccx_per_pass=sum(counts),per_loader=counts),
        input96=dict(projected_score=proto["projected_score"],ccx_per_pass=3675,per_loader=[r["baseline"] for r in pre["loaders"]]),
        release97=dict(score=z["score"],ccx_per_pass=z["ccx_per_pass"],per_loader=z["per_loader"])))
    chart()
    delta=Decimal(z["score_savings_vs_89"])
    per=100*delta/Decimal(str(ref["score"]))
    shot_table=[]
    for r in z["runs"]:
        tag=r["tag"]
        timing=(LOG/(tag+".time.txt")).read_text()
        wall=re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([^\n]+)",timing)[1].strip()
        shot_table.append(f'| "{r["salt"]}" | [{r["status"]}](verify_logs/{tag}.json) | {r["exit_code"]} | {r["verified_shots"]:,} | {comma(r["score"])} | [{r["rss_kib"]:,}](verify_logs/{tag}.time.txt) | {wall} |')
    loaders=[]
    for i,(r,n89) in enumerate(zip(pre["loaders"],counts)):
        d=r["stats"]
        loaders.append(f'| {i} | {n89} | {r["baseline"]} | **{d["ccx"]}** | {d["low"]} | {d["high"]} | {d["writes"]} | {d["hmr"]} | {d["ops"]:,} |')
    totals=[sum(r["stats"][a] for r in pre["loaders"]) for a in ("low","high","writes","hmr","ops")]
    loaders.append('| **Total** | **3,817** | **3,675** | **3,668** | '+' | '.join(f'{v:,}' for v in totals)+' |')
    write(ROOT/"RESULTS.md",f"""# FeMoCo76o113e B2close · Astra 97

**3/3 PASS at {comma(z["score"])}** in WSL using the unmodified Google DF-THC verifier. The new family uses **3,668 CCX per pass**, saving 149 versus the verified Astra 89 family and 7 versus Astra 96's symbolic baseline. The score improves on Astra 89 by **{comma(delta)} points ({per:.5f}%)**. These are local official-verifier results. No upload or remote leaderboard run took place.

[Submission ZIP](release/best.zip) · [Apache-2.0 build kit](source.zip) · [Run summary](verify_logs/summary.json) · [Reproduction steps](REPRODUCE.md) · [File hashes](SHA256SUMS.txt)

## Official verification

| Salt | Result | Exit | Shots | Score | Peak RSS (KiB) | Elapsed |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(shot_table)}

The three distinct input seeds produced byte-identical result JSON. The verifier reported no errors across {z["verified_shots"]:,} shots. Each run used 64 shots at each of 1,473 addresses. The [UTC ledger](verify_logs/serial.tsv) shows nonoverlapping processes. The maximum measured RSS was **{z["peak_rss_kib"]:,} KiB ({z["peak_rss_kib"]/1024:.6f} MiB)**, with {983040-z["peak_rss_kib"]:,} KiB of headroom under the 960 MiB ceiling. GNU time measured each verifier invocation. The [environment](verify_logs/affinity.txt) records CPU affinity 0 and 1, a 3,145,728 KiB address-space limit and one thread per numerical library.

All 29 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) hashes match. The snapshots cover the verifier, both package initializers, all four scoring modules, the raw FCIDUMP, fixed shifts, all 19 unpacked release members and best.zip. The driver also checked verify.py immediately before and after each invocation.

## Chemistry and resources

| Measure | Official result | Acceptance condition |
|---|---:|---:|
| One-body error | {a["error_1"]*1000:.12f} mHa | ≤ 20 mHa |
| Two-body error | {a["error_2"]*1000:.12f} mHa | ≤ 20 mHa |
| Λ | {a["Lambda"]:.12f} | > 49 |
| Energy gap | {a["E_gap"]:.12f} Ha | > 3.914898 Ha |
| Gap in domain | {str(a["gap_in_domain"]).lower()} | true |
| Effective λ | {a["lambda_eff"]} | Score multiplier |
| ANGLE qubits | {audit["max_qubits"]} | ≤ 128 |
| Z_POW | {audit["total_z_pow"]} | 0 |

The smaller error margin is {20-a["error_2"]*1000:.9f} mHa on the two-body residual. The largest absolute difference from the two errors recorded by #96 on Windows is {max(abs(a[key]-proto["official"][key]) for key in ("error_1","error_2"))*1000:.3g} mHa. The effective normalization is identical. The 11 × 127 × 37 table uses five seven-bit words per batch. The walk costs 335 + 4,154 + 1,950 + 2 × 3,668 = **13,775 Toffolis**. The official resource count is 118 persistent and 287 temporary qubits for a total of **405**. The score is effective λ × 13,775 × 405.

## Compiler result

| Loader | #89 | #96 | #97 | Low | High | Writes | HMR | Operations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(loaders)}

The #89 figures come from the supplied three-pass reference and its [loader counts](verify_logs/comparison.json). The #96 counts come from its symbolic proof, which projected {comma(proto["projected_score"])}. The new family saves {comma(Decimal(str(proto["projected_score"]))-Decimal(str(z["score"])))} points against that projection. The compiler held every physical word and numerical array fixed.

- B0 uses eight retained phase-repair controls with the suffix starting at paired write 18. This removes one high product. The selected schedule has no conditional CCZ.
- B1, B2, B9, B11 and B13 now use the D-CHEM-0032 terminal construction at 270 CCX, matching B3 and B6. B13 saves two CCX. The other four improvements save one each. Every noninitial leader uses 96 writes, four low products and 170 high products.
- The four rank-22 followers stay at 237 and the three disjoint L=12 followers stay at 183. The [recorded schedules](src/schedules.json) are the best verified counts from the bounded trials. There is no global optimality claim.

[Per-loader savings from #89](comparison.html) · [Preflight proof](verify_logs/preflight.json) · [Selected terminal trials](verify_logs/refinements.jsonl)

## Exact checks and reproducibility

The [independent ZIP audit](verify_logs/independent_zip_audit.json) decoded the actual binary packets, checked all 22,095 forward and 22,095 reverse transitions, and rejected 315/315 mutations plus 30/30 individual faults at address 1,472. Selection, word, scratch and HMR phase errors were all zero. The phase check requires a zero coefficient for every fresh measurement bit. The proof covers all legal selectors with clean scratch at the specified adjacent word boundaries.

All eight NPY entries in the canonical submission are byte-identical to the pinned B2close entries, including the tree, physical words and both fixed-shift fields. The normalized orbital decoder gives **max_U_difference = 0.0**. An independent scalar trigonometric calculation without row normalization differs from stored U by at most {audit["max_scalar_trig_roundoff"]:.3g}.

The [isolated rebuild](verify_logs/clean_rebuild.json) started with only the extracted source archive, built fresh native libraries and matched **18/18 required artifacts** byte for byte. The check covered the 15 KMBs, submission.npz, tree_edges.npy and best.zip. LICENSE and NOTICE also matched, giving 19/19 identical archive members. The source archive reproduced itself and the rebuild directory was removed. The [first build](verify_logs/build.json) and rebuild took {build["elapsed_s"]:.1f} and {rebuild["build"]["elapsed_s"]:.1f} seconds.

The [input pins](verify_logs/provenance.json) and [lineage check](verify_logs/lineage.json) tie the supplied cold-start #96 table to its selected B2close fit and the #83 and #95 checkpoint manifests. This release rebuilds circuits and packaging from that numerical result. Training was outside the build. The certifier used CPU only.

## SHA-256

| Item | Digest |
|---|---|
| [Submission ZIP](release/best.zip) | {z["best_zip_sha256"]} |
| [Source ZIP](source.zip) | {z["source_zip_sha256"]} |
| [Submission NPZ](release/submission.npz) | {audit["submission_npz_sha256"]} |
| [Standalone tree](release/tree_edges.npy) | {digest(REL/"tree_edges.npy")} |
| Official submission digest | {z["submission_sha256"]} |
| [B2close input](src/inputs/B2close.npz) | {NPS} |
| Physical word bytes | {AWS} |
| [Verifier before](verify_logs/verifier_before.sha256) | {z["verifier_sha256_before"]} |
| [Verifier after](verify_logs/verifier_after.sha256) | {z["verifier_sha256_after"]} |
| [Full Apache License 2.0](release/LICENSE) | {LIC} |
""")
if __name__=="__main__":
    if "--chart" in sys.argv:chart()
    else:main()
