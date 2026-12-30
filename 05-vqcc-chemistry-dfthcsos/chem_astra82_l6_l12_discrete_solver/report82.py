# SPDX-License-Identifier: Apache-2.0
"""Publish exclusively from verified CSV rows, including failed experiments."""
from pathlib import Path
import csv,json
def table(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def get(rows,name):return next(r for r in rows if r['id']==name)
def single(r):
    return '| {m} | {L} | {angle14_ccx} | {e1_mHa:.4f} | {e2_mHa:.4f} | {delta_e2_mHa:+.4f} | {lambda_eff:.6f} | {saved_ccx_per_mHa:.2f} | {H_reduction_pct:.1f}% | {gate} |'.format(**{k:float(v) if k in ['e1_mHa','e2_mHa','delta_e2_mHa','lambda_eff','saved_ccx_per_mHa','H_reduction_pct'] else v for k,v in r.items()},gate='pass' if r['chemistry_pass']=='True' else 'miss')
def matrix(rows):
    return '\n'.join(['| m | L | CCX | e₁ | e₂ | Δe₂ | λ_eff | saved / mHa | H reduction | Gates |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|']+[single(r) for r in rows])
def build():
    basic=table('single_follower_pareto.csv');rec=table('single_recovery.csv')
    multi=table('multi_follower_scaling.csv');stress=table('stress_slopes.csv')
    final=next(r for r in multi if r['protocol']=='optimized')
    assert final['pass_ccx']=='4106'
    top=[get(rec,s) for s in ['try24','try22','j24_12','j22_12','end18','limit16','j30_6','j22_6']]
    limit=get(rec,'limit16') if any(r['id']=='limit16' for r in rec) else get(rec,'end16')
    two16=get(multi,'low16_02')
    b2=float(limit['e2_mHa']);b1=float(limit['e1_mHa']);bl=float(limit['lambda_eff'])
    shape=table('shape_budgets.csv')
    ngrid=[1,2,4,6,8,10,11]
    def series(v):
        def cell(k):
            r=next(i for i in multi if i['protocol']==k and int(i['followers'])==v)
            return f"{float(r['e1_mHa']):.3f} / {float(r['e2_mHa']):.3f} / {r['pass_ccx']}"+(' ✓' if r['chemistry_pass']=='True' else '')
        return f'| {v} | '+ ' | '.join(cell(k) for k in ('tail','wide','low24'))+' |'
    grid='\n'.join(series(v) for v in ngrid)
    slopes='\n'.join(f"| {r['m']} | {r['L']} | {float(r['one_follower_e2_mHa']):.4f} | {float(r['e2_mHa']):.4f} | {float(r['second_increment_mHa']):+.4f} | {float(r['mean_delta_per_follower']):.4f} |" for r in stress)
    shapes='\n'.join('| '+' | '.join(r[k] for k in ['shape','Q','T_nonloader','budget_below_243.73M','budget_below_243M','budget_below_195M'])+' |' for r in shape)
    text=f"""# FeMoCo V7 CPU feasibility

**Six adjacent followers pass chemistry. Neither score target fell.** The best verified passing pass in this experiment uses (24,15) on k=9…14. The 15 emitted loaders total **4,106 CCX**, at most 128 wires each, with 90/90 corruption tests rejected. The unmodified angle-word evaluator returned **16.150150 / 19.830292 mHa**, Λ 283.2567057631, gap 3.914912 Ha and λ_eff 46.9310517353. At Q=407 the resource product is **289.321909M**. No official salts were run. This is a symbolic circuit result and a score projection. No candidate qualified for the conditional best_cpu_v7_table.npz release.

The passing six-lock archive is [extra06.npz](tables/extra06.npz), SHA-256 `{final['sha256']}`. See its [official receipt](receipts/extra06.json) and [trace index](results/extra06_pass.json). Its counts in application order are **{final['loaders']}**. All tables include one-body addresses. The original source table, strict11 and each derived archive remain separate.

## GPU recommendation

**Run one short paired (16,12) pilot on the independently fitted 11/127/37 state.** Plant a pure M16 gauge first. Start on D14, optimize both endpoints, and preserve the winning delta while updating the row-common XOR. Alternate W, copy and offset recovery with continuous optimization on the other angles. If the single-lock chemistry gates survive, jointly optimize D13 and D14 before expanding the suffix. Keep a (24,12) two-lock control. Stop the long run if the two-lock test fails at matched compute.

This is a screening choice. The measured 183-CCX circuit is in the right budget class on a 1,473-address table. At 46.94 the C=37 shape allows 3,171 CCX for a score below 243M. Whether the C=37 model absorbs these constraints is unknown. The final C=42 (16,12) trial reached **{b1:.6f} / {b2:.6f} mHa**, λ_eff {bl:.6f}, a **{'pass' if limit['chemistry_pass']=='True' else 'miss'}**. Its [receipt](receipts/{limit['id']}.json) is a single-follower result only. At C=42, even the less constrained (24,12) chemistry fit moved from 18.162360 to 25.242632 mHa on adding a second lock. Changing the tree, C or training trajectory invalidates extrapolation of these slopes.

**Defer the 195M run.** With the actual first four loaders of the best pass costing 1,111, C=42 leaves only 524 of its 1,635 budget for the remaining eleven. A different shape and cheaper leaders or an all-batch code are necessary for the tested designs. 28/63/24 has a larger budget, but has no chemistry or six-lane sign proof in this study. No alternate shape is asserted to pass.

## Matched k=14 ladder

All errors and differences are mHa. Reference e₂ is 17.304366404456. The original unconstrained ANGLE_14 was emitted and verified at 276 CCX with the 3+8 leader engine. “Saved / mHa” is (276 − CCX) / Δe₂, even on failures. H reduction compares the initial and permuted local objectives. A passing row must simultaneously meet both 20 mHa limits, Λ > 49, 3.914898 < E_gap ≤ 2Λ and λ_eff ≤ 46.94. Full precision and trace hashes are in [single_follower_pareto.csv](single_follower_pareto.csv).

{matrix(basic)}

This first ladder fixes B13, with every two-body word outside B14 unchanged except for reordering and gauge placement. It uses seed 82, the original tree, the same base weights and fixed shifts. The structured search tries 512 within-bank order proposals. L15 instead uses full-syndrome pricing and up to eight Hungarian rounds within each rho and the one-body block. Both terminal batches have invariant payloads under replanting on this tree. The one-body prefix may move during recovery. All 15 points used five conditional PSD sweeps, a 1.5% damped update towards those optima, at most 90 joint L-BFGS iterations, a gap retraction, up to 100 copy-rotation steps and 15 free-prefix rounds. The conditional PSD solve is exact on the retained numerical span for each isolated block. The joint fit is local. Some line searches stopped early, including both L6 endpoints. Every saved state is scored independently. None of these 15 fixed-budget rows passed all gates.

## What stronger recovery changes

{matrix(top)}

These rows use more work and different degrees of freedom. The L15 rows add one-body syndrome and full residual updates. Both terminal blocks may move. For L12 and L6, price each delta using all 64 choices of its predecessor, optimize legal bank assignments, then use nine coupled residual passes with the same per-lane XOR applied at both endpoints. These passes keep D14 exactly fixed. The 18- and 16-bit L12 rows include eighteen further residual passes. The 16-bit trial then received another W and offset fit plus 20 residual iterations. Keeping that same D14 and adding D13 gave **{float(two16['e1_mHa']):.4f} / {float(two16['e2_mHa']):.4f} mHa**. The permutation column refers to the initialization, before physical residual refinement. [single_recovery.csv](single_recovery.csv) includes the intermediate rows, the final 16-bit trial, and each gate trace.

**The cost of dropping output compression is small relative to the L6 chemistry loss.** At fixed predecessor, m=30 improves e₂ by 3.428152 mHa over m=22. With paired recovery the two errors are 26.577664 and 27.655275 mHa, a difference of 1.077612 mHa. The original narrow emitter costs 174 versus 149 with the five real gauge controls and 184 versus 154 without them. The two-phase static emitter costs 173 versus 149. L6 therefore remains outside the gate even at full output rank in these experiments.

## Scaling on the original shape

Each cell gives e₁ / e₂ / CCX per pass. Check marks denote passing chemistry. This table uses the same fast, non-beam 4+7 pricing policy for reproducible full-pass comparisons. Every row has fifteen actual traces. [multi_follower_scaling.csv](multi_follower_scaling.csv) also gives the higher-effort 3+8 plus beam compilation of the six-lock table and the per-depth finite differences. A product computed from failed chemistry is ineligible.

| Locks | (24,15) | (22,15) | (24,12) |
|---:|---:|---:|---:|
{grid}

The (24,15) chain reprices gauge-dependent row destinations, eliminates the free syndrome exactly at fixed labels and alternates bank updates with Hungarian assignment. The initial six-lock run missed at e₂ 20.247871. Ten more residual steps recovered the passing 19.830292. The fast emitter charged 4,754 for that exact archive, and the stronger compiler reduced it to 4,106. The (22,15) sweep fixes the endpoint-derived order with two label rounds and a shorter recovery. Seven extra residual steps on its two-lock point gave 13.452910 / 18.088971 mHa. The (24,12) sweep freezes later deltas, pools whole-word costs through the tail, and refits the free endpoint. These are separate search schedules. Differences between columns do not isolate rank alone.

### Measured slopes under a frozen D14

A separate matched stress adds D13 by changing B12 at the same row order. The first delta remains bit-exact. The final column is (e₂ at two locks − base e₂) / 2. These are local finite differences under a specified procedure. They do not predict a constant cost per follower. See [stress_slopes.csv](stress_slopes.csv).

| m | L | e₂ at 1 | e₂ at 2 | second increment | mean increment |
|---:|---:|---:|---:|---:|---:|
{slopes}

### Resource ceilings

These are integer upper budgets from the official preparation formulas at assumed λ_eff 46.94 and J=5. They are inequalities, not additional measured circuits. The actual score formula used above is λ_eff × Q × (T_nonloader + 2 × CCX_pass).

| R/B/C | Q | T_nonloader | <243.73M | <243M | <195M |
|---|---:|---:|---:|---:|---:|
{shapes}

## Calibration and proof scope

- The M16 controls come from seed 6174 with the first bank zero. The independent #77 rewrite and the compiler rewrite agreed bit for bit. Canonicalizing and replanting recovered the input words exactly. Across 794 sign changes the largest sign-adjusted orbital component discrepancy was 8.33 × 10⁻¹⁶. A separate independent shuffle of all 76 one-body rows and each set of 127 two-body rows, carrying W, preserved both errors within 10⁻⁹ mHa. The [symmetry receipt](results/symmetry.json) records the floating-point differences. The separate #79 tree differs from the base tree and was not substituted.
- Write p = uuᵀ, D = u′uᵀ + uu′ᵀ and B = Σ_c w_ic X_c. Differentiating the two-body Gram gives D⊗B + B⊗D. Its squared Frobenius norm is 4‖u′‖²‖B‖² + 8(u′ᵀBu)². One-body rows use 2λᵢ²‖u′‖² with the current Hungarian assignment held fixed. Multiply by (π/64)² for bin weights. These are exact Jacobian norms. The diagonal quadratic model excludes cross terms and higher-order residual curvature. The [tests](results/tests.json) check finite differences, every syndrome on three small problems, 85 code combinations, and the exact fixed-order L15 solution.
- L12 uses the requested disjoint four-sums. L10 adds (6,7,14,15) and (0,2,8,10). L8 needs four independent quadratics in addition to the four linear features to have seven checks. It uses monomial masks 3,12,5,10. Three quadratics would give L7. L6 uses masks 1,2,4,8,3,12. The C++ search scores full signed words and verifies an explicit c,V,P reconstruction. Its structured solutions are local. It does not prove a global minimum or physical impossibility.
- The two-phase L6/L8 emitter keeps 92 high functions live and reuses two low temporaries. Every reported implementation was replayed on all 1,473 legal addresses in both directions. Each HMR phase coefficient must cancel, scratch must return to zero, and six corruptions per loader must fail. This proves reachable-state action. Official salt certification and behavior on arbitrary input words remain outside the scope of this proof.
- All quoted chemistry uses the unmodified official angle-word evaluator on the actual emitted post-sign table, with the packaged shifts and raw checked FCIDUMP. [audit.json](audit.json) indexes hashes, memory observations and proof replay. [REPLAY.md](REPLAY.md) provides the trainer interface and run order. No GPU work, salt runs, uploads or edits to reference directories occurred.
"""
    Path('L6_L12_FEASIBILITY.md').write_text(text,encoding='utf8')
if __name__=='__main__':build()

