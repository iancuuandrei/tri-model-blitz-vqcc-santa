"""Readable results and compact T3 chart."""
from inspect81 import *
def write():
    paired=readcsv('j6_vs_j5_equal_bits.csv');controls=readcsv('results/control_comparison.csv')
    frontier=readcsv('j6_compiler_frontier.csv')
    detail=readcsv('results/loader_candidates.csv')
    n=len(paired);loss=[float(x['delta_score'])/1e6 for x in paired]
    assert n==32 and min(loss)>0
    assert len(controls)==2
    table={(int(r['A']),int(r['B_active'])):r for r in paired}
    L=[];put=L.append
    put("""# KILL J = 6 for the next V7-APEX GPU run

Keep J = 5 for #82. **Six lanes lost all 32 equal-budget score comparisons** and all 16 comparisons at matched two-body error ceilings on the two complete checkpoints. At a shared λ_eff of 46.93 the penalty ranged from **+2.660M to +41.724M**. Every newly constrained or directly rounded table failed chemistry, so its score under the verifier's rejection rule is **∞**.

The six-lane tree itself worked. It preserved all 75 payloads for all 64 gauge assignments and lowered raw e₂ in 16 of 16 matched tests. On the released controls below, re-encoding the same chemistry for J = 6 cost more CCX and seven more qubits. These controls are the most direct comparison at equal physical accuracy.

## Same physical factors, measured λ_eff

The original evaluator and score formula use the actual words and emitted gates below. We ran a Windows symbolic backend through the original Python family checks. No official Kickmix run, salts, GPU lock or submission took place.

| Released shape | e₁ / e₂ (mHa) | λ_eff | Q₅ / Q₆ | CCX₅ / CCX₆ | Score₅ / score₆ (M) |
|---|---:|---:|---:|---:|---:|""")
    for x in controls:
        put(f"| {x['shape']} | {float(x['J5_e1_mHa']):.4f} / {float(x['J5_e2_mHa']):.4f} | {float(x['J5_lambda_actual']):.6f} | {x['J5_Q']} / {x['J6_Q']} | {x['J5_ccx']} / {x['J6_ccx']} | {float(x['J5_score_from_metrics'])/1e6:.3f} / {float(x['J6_score_from_metrics'])/1e6:.3f} |")
    put("""
The two five-lane controls use the same local compiler portfolio as J = 6. The supplied #77 record of 276.908M used different optimized gates and a different 11/127/37 table. This study did not beat it. At λ_eff = 46.93, beating it on 11/127/37 with six lanes requires at most **3,941 CCX** and a passing table.

## Equal active budgets

B counts independent mixed payload directions for actual edges. For each k we measure the rank of the adjacent XOR after removing pure high and low functions, restricted to live output lanes. We charge every gate on the whole register. Reducing the number of loaders by two did save 21–41 CCX at A = 1,219, but the qubit penalty outweighed that saving. At the other three sizes CCX also increased.

Each entry gives **J5 / J6**. CCX counts are exact for the least-cost emitted combination of three engines at each fixed table, layout and allocation. All combinations use the same words at each boundary, so choosing the cheapest engine per loader minimizes the sum. No global optimum over tables, codes, schedules or circuits is claimed. Scores below are conditional at 46.93. [The full ledger](j6_vs_j5_equal_bits.csv) includes exact integer T×Q, actual λ_eff, e₁, e₂, cumulative e₂ cost per removed bit, score_from_metrics, counts and rank by loader.

| Shape | B | CCX per pass | Model score (M) | Δ₆₋₅ (M) |
|---|---:|---:|---:|---:|""")
    for x in paired:
        put(f"| {x['shape']} | {x['B_active']} | {x['J5_ccx']} / {x['J6_ccx']} | {float(x['J5_score_at_46_93'])/1e6:.3f} / {float(x['J6_score_at_46_93'])/1e6:.3f} | {float(x['delta_score'])/1e6:+.3f} |")
    put("""
The first two shapes use the first 9 or 10 complete groups of 11/127/37, with zero columns added to W and the offsets to match C. Their errors are measured truncation controls. They do not predict trained 9/127/45 or 10/127/43 performance.

## What the tail costs

The checker starts at orbital 0 and rejects a different root. It requires exactly 13 loaders of six 7-bit registers, selection width 11 and at most 75 scratch qubits. The last three registers must become zero **after** ANGLE_12. Their incoming 21 bits still need to be cleared. The last batch carries at most 18 new payload bits. The erased payload added 18 independent XOR directions on all 32 tables. At B = 340 the last loader introduced 12 and implemented rank 30. At B = 450 the full pass introduced 450 and implemented a sum of ranks of 468.

Q = P_prep + 7J + max(Tmp_prep, Tmp_angle). This gives 405 → 412 for the 127-row shapes and **390 → 397** for 28/63/24. Total Toffolis equal twice the emitted per-pass CCX plus 6,422 / 6,641 / 6,439 / 5,885 in increasing address order. At 11/127/37 and B = 340, J = 6 needs ≤3,806 CCX to beat J = 5 at equal λ_eff. We measured 4,295.

## Matched integer chemistry

Each pair uses its own sign-safe tree on the same continuous checkpoint. Two leaders remain free. From batch 2 onward the trellis imposes the same number of deleted bits per pass, proportionally distributed over live angles. It minimizes a separable curvature penalty exactly within those check groups. We then evaluate actual errors with the original fixed shifts and full FCIDUMP. A projection can change e₁ substantially. All values in this table exceed the 20 mHa e₂ limit.

| B | e₂ on 11/127/37 (mHa) | e₂ on 28/63/24 (mHa) |
|---|---:|---:|""")
    for b in reversed(BUDGETS):
        row=[]
        for a in (1473,1840):
            x=table[a,b];row.append(f"{float(x['J5_e2_mHa']):.3f} / {float(x['J6_e2_mHa']):.3f}")
        put(f"| {b} | {' | '.join(row)} |")
    put("""
At the five-lane B = 450 e₂ ceiling for 28/63/24, six lanes could drop to 420 bits. They still cost 7,174 versus 6,684 CCX and +24.583M at 46.93. [The error-ceiling sweep](results/error_caps.csv) minimizes conditional cost over the eight measured budgets at each five-lane e₂ ceiling. It also tests simultaneous e₁ and e₂ ceilings. Empty B₆ means no feasible six-lane point on that grid.

## Trees and compiler checks

The top-level trees target 11/127/37. [The other arrays](trees) include 28/63/24. The minimum-error and maximum-follower files coincide because the best observed quantizer was fully protected. With continuous error removed in quadrature, the balanced / J5 / J6 errors are 287.302 / 236.716 / 233.443 mHa and 262.181 / 231.570 / 221.659 mHa. The separate stiff-prefix trees place 61.85% and 62.44% of the weighted tangent mass in B0–B1, with mean leader-to-follower ratios 8.918 and 9.142. Their raw e₂ rises to 278.034 and 264.802 mHa.

For a signed chart q ∈ [−32,31], bits 6 and 5 agree. Traverse the edges backward with all leaf masks zero. At each edge (p,c), equal incoming masks make the sign multiplying q positive for every G. The only change is bit 6 toggled by G[k mod 6], so the merged mask is mask[p] XOR 2^(k mod 6). Our construction satisfies equality 75 times and ends at mask 3, giving a global sign (−1)^(G₀ XOR G₁). Padding creates no rotations. [The sign receipt](receipts/certificate.json) covers all 64 assignments, every signed value at every edge and extreme branches. The largest absolute component difference was 6.66 × 10⁻¹⁶, with zero bit or transition leakage.

[The 396-loader grid](j6_compiler_frontier.csv) includes actual 3+8 leaders, 4+7 asymmetric followers, 5+6 resident followers, last loaders and three-low-check projections. The latter alter rows and are excluded from the matched chemistry comparison. Across the grid and 68 full families we emitted 3,252 loader instances including repeated cases. Both directions passed 9,620,460 address tests and 39,024 of 39,024 injected faults were rejected. These are proofs on the two reachable word states per address. The use of gauge wires as controls leaves the stronger arbitrary-input XOR oracle unproved.

[Four additional within-group row permutations](results/permuted_passes.csv) achieved three low-address checks without changing the physical factors. Recompiling all 13 loaders at B = 220 saved another 18 CCX on 11/127/37 and 19 on 28/63/24. Six lanes still lost by 9.032M and 12.293M respectively. The main table keeps the shared source-order protocol. The CSV also records the best six-lane cost after these extra trials.

**Resource exception.** The production Python peak was 356,536,320 bytes. An early exploratory search reached a sampled 463,532,032 bytes (442.06 MiB), over the decimal 450 MB limit. It was stopped and its results were discarded. [Methods and reproduction](RUN.md) and [the audit](audit.json) give scope, hashes and limits.""")
    Path('J6_VERDICT.md').write_text('\n'.join(L)+'\n',encoding='utf8')
    chart(paired)
def chart(paired):
    d=[[int(t['B_active']),t['shape'],round(float(t['delta_score'])/1e6,3),int(t['delta_ccx'])] for t in paired]
    view="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,#20262b);font-family:var(--font-sans,system-ui)}
h3{margin:0 0 6px;font-size:16px;font-weight:650}p{margin:4px 0;font-size:12px;line-height:1.55;color:var(--muted-foreground,#78808a)}
#legend{display:flex;flex-wrap:wrap;gap:7px 16px;font-size:12px;margin:12px 0 0}
#legend span{display:inline-flex;align-items:center;gap:5px;font-variant-numeric:tabular-nums}
i{width:12px;height:3px;display:inline-block}svg{width:100%;height:230px;display:block;overflow:visible}
text{font-family:inherit;font-size:11px;fill:var(--muted-foreground,#78808a)}
#read{min-height:21px;font-variant-numeric:tabular-nums;font-size:12px}
</style></head>
<body><h3>Six-lane score penalty at equal payload</h3>
<p>J6 minus J5, millions of score units at λ_eff = 46.93. Lower is better.</p>
<div id="legend"></div><svg id="figure" role="img" aria-label="All 32 six-lane cost projections exceed their matched five-lane projections"></svg>
<div id="read"></div><p>Active bits per pass along the horizontal axis. All newly rounded tables failed chemistry.</p>
<script>
const data=DATA,shapes=[...new Set(data.map(d=>d[1]))],b=[...new Set(data.map(d=>d[0]))],
colors=['var(--chart-1,#377fc5)','var(--chart-2,#008e7a)','var(--chart-3,#bc720e)','var(--chart-4,#ac5090)'],
chart=document.getElementById('figure'),read=document.getElementById('read');
document.getElementById('legend').innerHTML=shapes.map((s,i)=>'<span><i style="background:'+colors[i]+'"></i>'+s+'</span>').join('');
function paint(){
const w=chart.clientWidth,left=29,right=40,top=11,bot=201;
const x=t=>left+(t-220)/230*(w-left-right),y=t=>bot-(bot-top)*t/45;
let s='';
for(let v=0;v<=40;v+=10){
 s+='<path d="M'+left+','+y(v)+' H'+(w-right+5)+'" stroke="var(--border,#bbb)" stroke-width="'+(v===0?1.4:0.6)+'"/><text x="20" y="'+(y(v)+4)+'" text-anchor="end">'+v+'</text>';
}
for(const t of b)s+='<text x="'+x(t)+'" y="221" text-anchor="middle">'+t+'</text>';
shapes.forEach((name,i)=>{
 const ds=data.filter(d=>d[1]===name);
 s+='<polyline stroke="'+colors[i]+'" fill="none" stroke-width="2.1" stroke-linejoin="round" points="'+ds.map(d=>[x(d[0]),y(d[2])].join(',')).join(' ')+'"/>';
 ds.forEach((d,k)=>{s+='<circle data-index="'+(8*i+k)+'" tabindex="0" cx="'+x(d[0])+'" cy="'+y(d[2])+'" r="3.3" fill="'+colors[i]+'"><title>'+name+' · B '+d[0]+' · +'+d[2]+'M</title></circle>';});
 s+='<text x="'+(w-right+5)+'" y="'+(y(ds[7][2])+4)+'">'+ds[7][2].toFixed(1)+'</text>';
});
chart.innerHTML=s;
function show(d){read.textContent=d[1]+'   ·   '+d[0]+' bits   ·   +'+d[2].toFixed(3)+'M   ·   '+(d[3]>0?'+':'')+d[3]+' CCX/pass';}
chart.querySelectorAll('circle').forEach(el=>{for(let event of ['focus','pointerenter','click'])el.addEventListener(event,()=>show(data[Number(el.dataset.index)]));});
show(data[20]);
}
paint();window.addEventListener('resize',paint);
</script></body></html>"""
    Path('view.html').write_text(view.replace('DATA',json.dumps(d)),encoding='utf8')
if __name__=='__main__':write()

