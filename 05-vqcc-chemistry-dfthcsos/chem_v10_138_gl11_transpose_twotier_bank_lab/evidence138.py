# SPDX-License-Identifier: Apache-2.0
def relaxation(d,line):
    line('## Can a better W rescue the closest projections?')
    line('For the two strongest seven-batch Mode 1 projections, the numerical answer is no at fixed two-body words. The same holds for two Mode 2 checks. This is separate from the direct raw measurements. The table brackets the minimum in a larger model allowing arbitrary matrices within each group, removing both the PSD constraint and the copy-rank limit.')
    line('| Fixed projection | Relaxed lower estimate mHa | Relaxed candidate mHa | Raw frozen refit e₂ mHa |\n|---|---:|---:|---:|')
    for key,v in d['fixed_word_relaxation'].items():
        line(f"| {key} | {v['relaxed_floor_mHa']:.6f} | {v['relaxed_candidate_mHa']:.6f} | {v['raw_refit_mHa']:.6f} |")
    line('Let Pᵢ contain orthonormalized packed dyads of the rows of group i, P stack all groups and G = PPᵀ. The model Pᵀ Z P has arbitrary block-diagonal Z. The original weights form a subset. For candidate residual D = M − Pᵀ Z P, set R = blockdiag(P D Pᵀ). The normal operator F(X) = blockdiag(G X G) obeys ⟨X,F(X)⟩ ≥ λ_min(G) tr(Xᵀ X G) = λ_min(G) ‖X‖² because the diagonal blocks of G are identities. The remaining improvement in squared residual is ⟨R,F⁻¹R⟩. It is at most ‖R‖²/λ_min(G). A second bound is ‖Pᵀ G⁻¹ R P‖² because this matrix has the same block moments as D, so its orthogonal projection onto the model equals the projection of D. The smaller bound is subtracted from the squared residual with an extra 10⁻⁹ margin. dual138.py uses averaged conjugate-gradient iterates and recomputes the residual explicitly. These are FP64 diagnostics, not interval certificates. They cannot exclude a different word table. The first, weaker attempt in relax.json had loose or vacuous bounds and skipped two rank-deficient cases.')
    v=d['packed_target_check']
    line(f"confirm138.py compared all {v['entries']:,} scaled pair-matrix entries with the unmodified FCIDUMP loader and shifts. Maximum absolute difference was {v['max_abs_diff']:.3g}. The two saved Mode 1 deep refits agree with the official angle-word e₂ values to less than 10⁻¹⁰ Ha.")
def restriction_check(d,line):
    if 'independent_audit' in d:
        a=d['independent_audit']
        line(f"An independent subcube-parity audit regenerated {a['chemistry_tables']} pre-refit projections, checked the {a['families']} circuit families and inspected {a['soft_cells']:,} soft row-batch assignments. It found {a['violations']} word, residue or mode violations. The ten-row boundary of the shorter fixtures needs a rank check because one of the first ten monomials vanishes there. The corrected projector uses the independent restrictions on each legal prefix.")
