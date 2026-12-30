# SPDX-License-Identifier: Apache-2.0
from collect145 import *

def report(z):
    fs=z['families']
    primary=[f for f in fs if f['gauge']['base']==main]
    best=min(fs,key=lambda f:f['score'])
    wide=min((f for f in primary if f['J']>5),key=lambda f:f['score'])
    base=next(f for f in primary if f['J']==5)
    receipts=z['receipts']
    lines=[]
    add=lines.append
    def cell(xs):
        add('| '+' | '.join(map(str,xs))+' |')
    def table(headers):
        add('')
        cell(headers)
        cell(['---']*len(headers))
    def m(score):return f'{score/1e6:.3f}'
    def num(x):return f'{x:,.2f}'
    def shape(f):return f['gauge']['base'].replace('_','/')
    add('# FeMoCo76o113e · variable-width ANGLE loaders · #145')
    add('')
    add(f"The lowest **VERIFIED Windows score** was **{num(best['score'])}** on {shape(best)} at J={best['J']}, with {best['ccx']:,} CCX per pass. The lowest new-width score on 12/111/35 was **{num(wide['score'])}** at J={wide['J']}. It differed from the matched J=5 control by {(wide['score']/base['score']-1)*100:+.2f}%. Lower is better.")
    add('')
    if best['score']>=259119820.10:
        add(f"The best result was {num(best['score']-259119820.10)} above the supplied #134 threshold and {num(best['score']-243730000)} above the supplied public target. No best.zip was exported. The public target is a comparison supplied with the brief.")
    add('')
    add('**CERTIFIED** is reserved for independent three-salt certification. No new certification, WSL invocation, GPU operation or upload was performed here. **VERIFIED** means 64-shot bidirectional native Kickmix checks plus a decoded two-endpoint proof and negative tests. Every reported full family also passed the unmodified Windows verifier. **PROJECTED** marks arithmetic using verified unit costs, without a passing chemistry submission for that combination.')
    add('')
    add('## VERIFIED complete families')
    add('')
    add('Counts are sums over one forward traversal. High includes the last products needed to clean up scratch. The loader qubit column includes selection, data and scratch. Q is the official total problem qubit count. Each family directory contains a submission archive, its tree, every KMB and the individual checks.')
    table(['Base','J','K','Q','Loader qubits','Scratch','Low','High','Writes','CCX/pass','Official score','Errors in mHa','Receipt'])
    for f in fs:
        c=f['components']
        r=f['official']
        metric=r['metrics']
        cell([shape(f),f['J'],f['K'],f['Q'],f['loader_q'],f['tmp'],c['low'],c['high']+c.get('bridge',0),c['writes'],f['ccx'],num(f['score']),f"{1000*metric['error_1']:.6f} / {1000*metric['error_2']:.6f}",f"[PASS]({f['name']}/official.json)"])
    add('')
    add('The separate prefix-tree QROM smoke tests established the padding contract on real data before optimization. Both runs started from zeros, loaded all 75 words and cleared back to zeros.')
    table(['J','K','Words padded','Q','Shots/address/direction','Receipt'])
    for f in z['smoke']:
        cell([f['J'],f['K'],f['J']*f['K']-75,f['Q'],64,f"[PASS]({f['name']}/official.json)"])
    add('')
    add('## Gauge and provenance')
    add('')
    add('For each source I used the tree embedded in its NPZ. The separate tree.npy beside the primary input differs. The loader sidecar tree_edges.npy is the embedded tree. The reconstruction test used the official Givens decoder on the input angles and every regauged table. The other archive arrays were retained unchanged. A row may flip its overall sign, which leaves its outer product unchanged.')
    table(['Source','Matches adjacent tree.npy','Largest 1 minus absolute dot, magnitude','Input SHA-256'])
    for key in sources:
        gs=[f['gauge'] for f in fs if f['gauge']['base']==key]
        if gs:cell([key.replace('_','/'),gs[0]['external_tree_matches'],f"{max(g['max_projective_error'] for g in gs):.3g}",gs[0]['source_sha256']])
    add('')
    add('The sign carrier for each lane is bit 6 XOR bit 5, constant on each group of 16 addresses. Its value is chosen independently of the seven bank address bits and the constant over GF(2). Reversing the Givens tree selects the signed chart one edge at a time. A CX bracket exposes each unchanged carrier as a high control. The opening transition has no such inputs. A lane padded with zero loses its carrier on the final transition.')
    add('')
    q=receipts.get(f'lock_{main}_J7_quad_3/angle_k_0.json')
    if q is not None:
        dense=next(f for f in primary if f['J']==7)['loaders'][0]
        add(f"The quadratic gauge uses independent products of bank bits. It passed both complete QROM smoke tests. In the matched B0 comparison at J=7 the quadratic gauge cost {q['ccx']} CCX and the random gauge cost {dense['ccx']} CCX. The full paired-plane sweep used the same deterministic random-gauge recipe at every width.")
        add('')
    add('## Paired planes and the live-control limit')
    add('')
    add('The input tensor is the address table with its pure low and pure high terms removed, expressed in low algebraic normal form. The output rank is m. The solver draws a subspace of the right kernel of the flattened tensor. For two independent low directions it solves the simultaneous homogeneous constraints on the shared output mask in 64 bits. It accepts both tensor columns together only when they extend the basis by two. Low-product spill must remain in the allowed span. It then solves B G = Mᵀ over GF(2) and checks the product bit for bit. B and G digests, dimensions and seeds are in the receipts. The counting estimate from the brief is a parameter count for a generic tensor. It gives no construction or universal lower bound for an individual table.')
    add('')
    add('The following measurements use the actual second transition B1. The 3/8 column uses a three-bit low address and eight-bit high address in the full family. The 4/7 column uses a separate verified probe on the same table. The solver uses masks in the seven-dimensional low function space, so their packed values range from 1 to 127. Restricting them to the integers 1 through 7 would span at most three directions.')
    table(['J','m','Kernel dim','dt','Pairs','Counting estimate','High + cleanup','3/8 CCX','4/7 CCX','3/8 live capacity','Evictions'])
    for f in primary:
        j=f['J']
        row=f['loaders'][1]
        c=row['compiler']
        g=c['stages'][0]
        r=next((receipts[k] for k in (f'lock_{main}_J{j}_random_4/angle_k_1.json',f'bench_{main}_J{j}_random_4/angle_k_1.json') if k in receipts),None)
        cell([j,g['m'],g['d_phi'],g['dt'],g['pairs'],g['count_reference'],c['components']['high']+c['components'].get('bridge',0),row['ccx'],r['ccx'] if r else '—',c['cap'],c['evictions']])
    add('')
    ext=receipts.get(f'lock_{main}_J11_random_3/angle_k_1.json')
    if ext:add(f"The optional J=11 B1 probe used two output blocks of ranks 32 and 34. It passed at {ext['ccx']} CCX and {ext['Q']} qubits. This is a unit measurement only.")
    add('')
    add('The scheduler keeps the low monomials live and fills a high-control window. Each step releases a linear combination chosen to preserve the earliest remaining demands. When one product cannot economically reach a needed direction, the compiler adds two or more products into one scratch qubit. Measurement corrections are linear or quadratic on surviving controls. The original moving target list caused repeated work and hit its iteration cap on J=9 and J=10. The finished scheduler locks a group of writes that fits after an eviction and completes that group before changing it.')
    add('')
    add('### Fixed-order calculation from decoded B1 circuits')
    add('')
    add('At low address zero the two controls of each paired write reduce to its high functions. The analysis replays the emitted KMB on those bank addresses. Let P denote the protected span of the constant, high address bits and carriers. At a cut let U and V include P and the demanded directions in the prefix and suffix respectively. A scheduler with capacity C must have generated at least dim U − dim P directions before the cut and at least dim V − C after it. The excess over a single basis build is at least max(0, dim(U ∩ V) − C). A dynamic program also sums the rank deficits for disjoint consecutive intervals. The floor below takes the stronger result. This argument assumes this write order, these high functions and a fixed live capacity. Other factorizations and orders may behave differently.')
    table(['J','Cut after pair','Protected','Prefix rank','Suffix rank','Intersection','C','Excess','High floor','High observed'])
    for f in primary:
        u=f['cut']
        c=f['loaders'][1]['compiler']['components']
        cell([f['J'],u['cut'],u['P'],u['prefix'],u['suffix'],u['overlap'],u['capacity'],u['excess'],u['partition_cost_floor'],c['high']+c.get('bridge',0)])
    add('')
    add('### Necessary counts with these fixed write streams')
    add('')
    add('Each row sums the rank certificates from all its decoded loaders. The pass floor adds the observed low and paired-write counts, which are fixed in this comparison. The target ceiling is the largest integer pass cost compatible with the supplied 243.73M target at the verified Q, λ and fixed cost. These inequalities apply to the measured circuit structure.')
    table(['J','High floor','Pass floor','Target ceiling','Floor minus ceiling'])
    for f in primary:
        cell([f['J'],f['ordered_high_floor'],f['ordered_ccx_floor'],f['max_ccx_at_public_target'],f['ordered_ccx_floor']-f['max_ccx_at_public_target']])
    if all(f['ordered_ccx_floor']>f['max_ccx_at_public_target'] for f in primary):
        add('')
        add('All six fixed streams exceed the target even with this optimistic rank accounting. Any successful redesign must change at least one of the held assumptions, such as the paired decomposition, order, control capacity or the role of output wires.')
    add('')
    add('## VERIFIED synthetic follower unit prices')
    add('')
    add('Deterministic 4|7 synthetic probes have random carried data, J unchanged high controls, and a mixed delta restricted to the listed monomials. L=12 omits masks 9, 11 and 13. L=13 omits 14 and 15. L=15 uses all nonconstant masks. The ranks are round(6J × 16/30) for L=12 and 13 and round(6J × 20/30) for L=15. Every saved fixture includes both endpoints and a circuit.')
    table(['J','L','m','A=1311','A=1406','A=1408','A=1473'])
    for j in range(5,11):
        for l in (12,13,15):
            rows=[receipts.get(f'followers/A{a}_J{j}_L{l}/angle_k_0.json') for a in (1311,1406,1408,1473)]
            if any(rows):
                cell([j,l,next(r for r in rows if r)['compiler']['stages'][0]['m'],*[f"[{r['ccx']}]({r['receipt']})" if r else '—' for r in rows]])
    add('')
    add('## PROJECTED follower score matrix in millions')
    add('')
    add('For each shape, the official SpinFreeData_V1 heuristic gives the fixed cost and workspace. The projection is λ × Q × (fixed + 2 × (opening + (K − 1) × follower)). The opening price is a verified first transition at the same A and J. For A=1311 and 1406 this is a shortened prefix of the primary table, a synthetic proxy. The matched 12/111/35 calculation uses its measured λ. The other shapes use the reference assumption 46.94. No refit or accepted λ is implied for those shapes.')
    add('')
    add('The unit-price scenario uses the same price for the final transition even when zero padding changes the carrier count. It does not show that the synthetic transitions can be chained or preserve chemistry. For the primary shape, results.json also gives the sensitivity to substituting its real dense final transition when there is padding.')
    names=['12/111/35','12/111/33','13/95/33','14/95/29']
    table(['J','L',*names])
    for j in range(5,11):
        for l in (12,13,15):
            selected={r['shape']:r for r in z['prices'] if r['J']==j and r['L']==l}
            if selected:cell([j,l,*[m(selected[k]['score']) if k in selected else '—' for k in names]])
    add('')
    add('### Closest projected rows per shape')
    table(['Shape','J','L','Q','Fixed','Opening','Follower','Maximum follower for 200M','Maximum λ','M'])
    for shape_name in names:
        candidates=[p for p in z['prices'] if p['shape']==shape_name]
        if candidates:
            t=min(candidates,key=lambda row:row['score'])
            cell([shape_name,t['J'],t['L'],t['Q'],t['fixed'],t['B0'],t['unit'],t['max_follower'],f"{t['max_lambda']:.6f}",m(t['score'])])
    add('')
    if z['prices']:
        t=min(z['prices'],key=lambda row:row['score'])
        add(f"**{sum(r['at_most_200M'] for r in z['prices'])} of {len(z['prices'])} projections reach 200M.** The lowest was {m(t['score'])}M. These measurements do not establish an accepted sub-200M submission or a general impossibility result. A positive demonstration would need one consistent fitted table with verified padding, a legal trajectory and an official accuracy pass.")
    add('')
    add('### J=8 through J=10 with both endpoints priced at zero')
    add('')
    add('For each row, remove both the opening and final padded transitions from the bill. At the assumed λ, the remaining K − 2 identical followers must fit within floor((200,000,000 / (λ Q) − fixed) / 2) CCX. The table shows the smallest overrun at each width, selecting the most favorable result across all four shapes and three follower types.')
    table(['J','Shape','L','Interior count','Unit price','Interior cost','Pass budget','Excess'])
    for j in (8,9,10):
        rows=[p for p in z['prices'] if p['J']==j]
        if rows:
            p=min(rows,key=lambda a:(a['K']-2)*a['unit']-a['budget'])
            cost=(p['K']-2)*p['unit']
            cell([j,p['shape'],p['L'],p['K']-2,p['unit'],cost,p['budget'],cost-p['budget']])
    wide_rows=[p for p in z['prices'] if p['J']>=8]
    if wide_rows:
        closest=min(wide_rows,key=lambda p:p['score'])
        misses=sum((p['K']-2)*p['unit']>p['budget'] for p in wide_rows)
        add('')
        add(f"{misses} of {len(wide_rows)} J=8–10 cases exceed the budget from the interior alone. With measured opening and follower prices, the lowest projection in this range is {m(closest['score'])}M at J={closest['J']}, L={closest['L']} on {closest['shape']}. This conclusion applies to these prices, ranks and λ assumptions. Different fitted data could have lower ranks or better decompositions.")
    add('')
    add('## Checks and reproducibility')
    add('')
    add(f"Across {z['verification_count']} saved loader receipts, {z['mutations']} mutations were rejected. Each record reports zero word, phase, selection and scratch errors, no Z_POW and at most 128 qubits. The full-family simulation runs inside the official verifier with 64 shots per address, both directions. The independent proof decodes each KMB and checks both endpoints and every independent HMR phase coefficient. Negative tests are symbolic. These are trajectory checks, with no universal-XOR claim for arbitrary input words.")
    add('')
    add(f"The peak recorded Windows working set was {z['peak_bytes']:,} bytes. The guard requests a hard maximum working set of 238,000,000 bytes. The limit applies to physical residency. The verifier allocates large reference tensors. CPU workers ran serially with one thread requested for BLAS and OpenMP, CUDA hidden and no torch imports.")
    add('')
    add('See [REPRODUCE.md](REPRODUCE.md) for the commands, [results.json](results.json) for the full ledger including the exploratory runs, [official.json](official.json) for the verifier receipts and [SHA256SUMS.txt](SHA256SUMS.txt) for file hashes.')
    (W/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':report(collect())




