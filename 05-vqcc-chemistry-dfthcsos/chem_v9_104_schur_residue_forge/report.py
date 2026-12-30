# SPDX-License-Identifier: Apache-2.0
"""Render the audit in full precision and a compact human-readable form."""
from pathlib import Path
def write(data):
    sch=data['schur']
    torch=data['stage_lm']
    real=sch['k212']
    steps=torch['steps']
    rows=data['one_body']
    lines=['<!-- # SPDX-License-Identifier: Apache-2.0 -->',
    '# V9 forge · CPU qualification on FeMoCo76o113e',
    '',
    '**The 70-relation one-body gate passed at eight bits on all three fixed two-body targets. '
    'It failed at seven bits on all three. No full-table pass was obtained.** '
    'The extra bit changes the loader and Givens cost. No score, circuit certification or GPU timing is inferred.',
    '',
    'The saved NPZs and [receipt](receipt.json) include input and result provenance. '
    'Measurements used one CPU thread, an empty CUDA device list, no WSL and no uploads. '
    f"Peak measured process working set was **{data['limits']['peak_bytes']:,} bytes**. "
    'The official evaluator ran with a hard Windows working-set limit and a read-only mapping of the cached integrals. '
    'Working set includes resident mapped pages. It measures RSS, not commit size.',
    '',
    '## Fixed two-body targets',
    '',
    'All rows below come from the unmodified official evaluate_dfthc_vectors routine. '
    'Each trial decodes its own 76 integer one-body rows. The supplied two-body directions and weights stay fixed. '
    'The offset changes, so each trial rebuilds H1 prime and performs the verifier’s overlap assignment. '
    'k212 uses the corrected continuous directions. #100 and #60 use the physical seven-bit directions. '
    'Their respective e₂ values remain 12.759002, 19.996646 and 19.009134 mHa. '
    'This isolates one-body feasibility. An eight-bit trial does not establish a seven-bit loader result.',
    '',
    'The 20 and 40 profiles use four and eight one-bit transitions. The 70 and 90 profiles use seven and nine two-bit transitions. '
    'Seventy therefore locks the last 40 columns, with five free two-bit residues per address. '
    'The sweep tries projection from the previous result and a fresh Hungarian start. '
    'Going from 40 to 70 here releases one earlier boundary. The nested LM schedule instead uses six one-bit boundaries and a final two-bit boundary at 40.',
    '',
    '| Target | Bits | Relations | e₁ (mHa) | λ_eff | E_gap (Ha) | ‖Δoffset‖ | Gate |',
    '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['name']} | {r['bits']} | [{r['relations']}]({r['file']}) | {r['e1_mHa']:.12f} | {r['lambda_eff']:.12f} | {r['E_gap']:.12f} | {r['offset_norm']:.6f} | {'pass' if r['gate'] else 'miss'} |")
    lines+=['','Gate means e₁ ≤ 19.5 mHa and λ_eff < 47.0. Offset search used λ_eff < 46.95 and E_gap > 3.914898 Ha. '
        'The receipt stores full floating-point outputs. This is a feasible-point search, with no lower bound for seven bits.',
        '',
        '## Joint negative control',
        '',
        'These six full physical word tables use the same tree and carrier as their one-body rows. '
        'The two-body rows were rounded under the same 70 constraints, retaining the old weights and the fitted one-body offsets. '
        'The unmodified evaluate_dfthc_angle_words function rescored every row. '
        'All six violate both error gates. Rounding moves X and therefore changes H1 prime. '
        'Wave 2 needs a global angle and weight refit, followed by new offsets and fresh one-body matching.',
        '',
        '| Target | Bits | e₁ (mHa) | e₂ (mHa) | λ_eff | E_gap (Ha) |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in data['unrefitted_joint_control'].items():
        if isinstance(r,dict):
            label,bits=name.split('_')
            lines.append(f"| [{label}](joint_{name}_70.npz) | {bits} | {1000*r['error_1']:.6f} | {1000*r['error_2']:.6f} | {r['lambda_eff']:.8f} | {r['E_gap']:.8f} |")
    lines+=['','## Schur and tensor checks','',
        'For a group let P have rows vec(uᵢuᵢᵀ), X = wᵀP and gᵢ = wᵢ X. A tangent q splits into its projection onto the rows of P and an orthogonal remainder. '
        'An unrestricted local weight change exactly cancels the projected component. '
        'The remaining symmetric Gram derivative is gᵢ⊗q⊥ + q⊥⊗gᵢ. Orthogonality gives 2‖gᵢ‖²‖q⊥‖². '
        'The fast kernel uses PPᵀ = (uuᵀ)² elementwise and q·pⱼ = 2(uᵢ·uⱼ)(duᵢ·uⱼ). '
        'This identity is for the local eliminated diagonal at zero ridge. A positive projector ridge is a stabilized surrogate.',
        '',
        'The independent test assembles the full BC weight normal, fixes the copy-rotation nulls with a pivoted triangular gauge and solves each cross column by Cholesky. '
        'Timings exclude tangent generation. Peak working sets are process high-water marks as of each measurement.',
        '',
        '| Group | Full normal | Angles | Max relative error | Fast seconds | Full seconds | Fast peak bytes | Full peak bytes |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in ('synthetic','k212'):
        r=sch[key]
        lines.append(f"| {key} | {r['dimension']}² | {r['tested']} | {r['max_relative']:.8e} | {r['fast_seconds']:.8f} | {r['full_seconds']:.8f} | {r['fast_peak_bytes']} | {r['peak_bytes']} |")
    lines+=['',f"PyTorch and NumPy agreed to {torch['schur_k212_relative']:.4e} maximum relative error on k212 group 0. "
        f"The real normal consumed {real['normal_bytes']:,} bytes and had {real['nulls_fixed']} fixed null coordinates.",
        '',
        f"Both synthetic StageLM steps were accepted with {torch['frozen']} frozen angles unchanged. "
        f"The largest relative errors were {max(r['jvp_relative'] for r in steps):.6e} for the JVP, "
        f"{max(r['gradient_relative'] for r in steps):.6e} for the directional objective derivative and "
        f"{max(r['adjoint_relative'] for r in steps):.6e} for the adjoint check. "
        f"The cost fell from {steps[0]['cost_before']:.9g} to {steps[-1]['cost']:.9g}. "
        f"Whitened updates in {torch['whiten_accepted']} groups reduced the residual norm from {torch['before_whiten']:.9g} to {torch['after_whiten']:.9g}. "
        'A 16-orbital staged refinement and an 11-orbital complete quantizer smoke test also passed. CUDA execution remains untested.',
        '',
        '## Carrier and suffix checks','',
        f"The seven-bit chain audit counted **{data['checked_relations']:,} target bits with zero violations**. "
        'The sign code is the XOR of the top two bits. Five carrier bits are fixed for every 16-address bank including the bank crossing address 76. '
        'Inverse rotations propagate signs from child to parent before any modular projection. '
        'Each candidate lives in its exact half-open carrier interval. The tests reject mutations to the carrier, bit zero and bit one. '
        'All 32 carrier patterns and B = 63, 79, 95, 127 were exercised on synthetic rows. '
        'Four rows were checked against all 1,024 residue choices each.',
        '',
        'Reverse leaf removal preserves parent precedence and sibling order. Lane trials rank all 120 permutations and evaluate up to three legal alternatives per block with exact residue reoptimization. '
        'The nearest legal residue is globally optimal per row and lane for fixed order, chart and diagonal weights. '
        'Tree order, permutation selection and nonlinear chemistry search remain heuristic. '
        'The mixed profile uses depths 1,1,1,2,2,2,2,3 across eight boundaries, including a shallow entry into the stronger suffix. '
        'A free prefix can still have an unconstrained incoming transition. No circuit cost saving is asserted.',
        '',
        '| Tree | 70 tested bits | Masked XOR errors | Carrier errors | Weighted cost before → after | Mixed cost before → after |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ('T212','100','60'):
        checks=data['chains'][name]['checks']
        r,m=checks['70'],checks['mixed']
        lines.append(f"| [{name}](chain_{name}_70.npz) | {r['tested_bit_relations']} | {r['nonzero_masked_xor']} | {r['carrier_errors']} | {r['weighted_before']:.5f} → {r['weighted_after']:.5f} | {m['weighted_before']:.5f} → {m['weighted_after']:.5f} |")
    lines+=['','The weighted costs use squared word units. These structural tests include one-body initializer rows and are separate from the annealed one-body trials.',
        '',
        '## Wave 2 handoff','',
        'Use v9_quantizer.refine for the two-body phase. Supply shifted M in isometric lower-triangle coordinates, with off-diagonal entries scaled by √2 on each pair index. '
        'Use a float64 torch tensor on the selected device. Pass NumPy u, w, ordered edges and one five-bit carrier row per two-body address. '
        'The default 20 → 40 → 70 progression locks the chosen suffix, applies matrix-free LM with per-row copy blocks and trust damping, snaps the free prefix and refits weights. '
        'Use v9_quantizer.quantize when hbase, native offsets, the gap constant and carriers for all addresses are available. '
        'For native offsets use H2_I minus the sum of lowercase weights over bases. '
        'Recheck the budget after a weight change. Offset bending accepts only feasible improvements and may fail to restore an infeasible start. '
        'Use the official evaluator for acceptance. The 500 MB CPU cap was measured for the listed verification runs only.',
        '',
        'The native one-body kernel uses exact fixed-assignment row changes with single and sampled paired stride moves, collective lane moves and geometric cooling. '
        'The official overlap assignment is recomputed at block boundaries. '
        'The portable NumPy fallback is intended for small checks. Build the native loop for production. '
        'The source files were written independently using the problem equations and the allowed verifier and fixture formats. No external optimizer source was imported.',
        '',
        '## Reproduction on Windows','',
        'Run in this directory with NumPy, SciPy and psutil. The tensor test also needs PyTorch. '
        'The recorded CPU tensor run used Python 3.12 and torch 2.8.0+cpu. The other tests used Python 3.13. '
        'Use an interpreter with the corresponding dependencies for each step. The expensive commands run serially.',
        '',
        '```powershell',
        "$env:CUDA_VISIBLE_DEVICES = ''",
        "$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'",
        "$env:TEMP = $env:TMP = (Get-Location).Path",
        'g++ -std=c++17 -O3 -march=native -ffp-contract=fast -shared -static -s moves.cpp -o moves.dll',
        'python -B explicit.py',
        'python -B torch_checks.py',
        'python -B chains.py',
        "python -B sweep.py '100,k212,60' '7,8' '0,20,40,70,90' 195",
        "python -B official_replay.py '100,k212,60' '7,8' '0,20,40,70,90'",
        'python -B joint.py',
        'python -B verify_forge.py',
        '```',
        '',
        'The final command checks the saved receipts and arrays, runs small independent tests and regenerates this report. '
        'On Linux the optional native loop can be built with g++ -std=c++17 -O3 -fPIC -shared moves.cpp -o moves.so. '
        'The Windows working-set guard and verification scripts are platform-specific.']
    Path('REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
