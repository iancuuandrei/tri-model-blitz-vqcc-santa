# SPDX-License-Identifier: Apache-2.0
"""Generate the portable report from immutable verification receipts."""

from ledger import *


def fmt(x):
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def price(x):
    return f"{x / 1e6:.3f}M"


def render(data):
    items = data["receipts"]
    stats = data["stats"]
    matrix = data["matrix"]
    lines = []
    add = lines.append

    def table(headers, rows):
        add("| " + " | ".join(headers) + " |")
        add("|" + "|".join("---" for h in headers) + "|")
        for row in rows:
            assert len(row) == len(headers)
            add("| " + " | ".join(map(fmt, row)) + " |")
        add("")

    def lookup(a, j, r, L):
        return next(v for v in matrix if (v["A"], v["J"], v["rank"], v["L"]) == (a, j, r, L))

    def prices(a, j, r, L):
        row = lookup(a, j, r, L)
        return [row[m]["cost"] for m in ["strict", "sign"]]

    def pair(a, j, r, L):
        return " / ".join(map(fmt, prices(a, j, r, L)))

    def label(p):
        return f"{p['leaders']} + {p['followers']} × r{p['r']} L{p['L']}" if p else "none"

    def cell(p):
        return f"{label(p)} ({price(p['projected_score'])})" if p else "none"

    def model(s, j, mode, rate="46.95"):
        return next(
            p for p in data["blueprints"][rate] if (p["shape"], p["J"], p["mode"]) == (s, j, mode)
        )

    def link(k):
        return "[" + k + "](" + k + "/audit.json)"

    add("<!-- SPDX-License-Identifier: Apache-2.0 -->")
    add("# V10 #124 · Streaming 4|7 angle loaders")
    add("")
    add(
        "**The complete J=5 strict-XOR synthetic family costs 2,684 CCX per pass.** At λ = 46.95, 24/63/24 projects to **198,302,715**. The J=4 family costs 2,872 CCX and projects to **201,504,611.10** on that shape. Both use 75 words and the original Windows Kickmix recovery function. No new chemistry-qualified score is claimed."
    )
    add("")
    add(
        "For job_03, the first strict-XOR target on 24/63/24 is **one dense J=5 batch and fourteen r12 L12 transitions**. Train for zero raw ANF coefficients at 9, 11 and 13 as well as a mixed rank at most 12. The complete synthetic example uses 358 for B0, twelve 166s and two 167s. A real export needs fresh compilation, a fresh λ and both chemistry checks. The archived 24/63/24 diagnostic failed its two-body test. No live training export was used."
    )
    add("")
    add(
        "[All receipts, source digests, profiles and sensitivity calculations](results.json) · [Compiler](stream47.py) · [Native solver](stream47.cpp) · [Global cover search](global47.cpp) · [CLI](compile47.py) · [Proof and replay](verify47.py)"
    )
    add("")
    add("## VERIFIED complete circuits and PROJECTED walk scores")
    add("")
    add(
        "Each family uses a separately generated synthetic table. The final J=4 transition depends on its predecessor. Their r12 follower masks differ. This is a feasibility demonstration for each chosen recipe. Width alone cannot explain the difference in score."
    )
    add("")
    rows = []
    for k in ("families/J5", "families/J4"):
        z = items[k]
        rows.append(
            [
                link(k),
                z["J"],
                len(z["records"]),
                "r12 L12" if z["J"] == 5 else "r12 L8",
                z["expected_one_way"],
                2 * z["observed_mean_one_way"],
                max(r["qubits"] for r in z["records"]),
                z["shots_per_circuit_per_direction"],
            ]
        )
    table(
        [
            "Receipt",
            "J",
            "Loaders",
            "Followers",
            "CCX/pass",
            "Both passes",
            "Loader Q",
            "Shots/dir/loader",
        ],
        rows,
    )
    for k in ("families/J5", "families/J4"):
        z = items[k]
        add(
            f"* J={z['J']} in batch order — "
            + ", ".join(str(t["ccx"]) for t in z["records"])
            + ". Concatenated KMB SHA-256 `"
            + z["digest_kmb"]
            + "`."
        )
    add("")
    add(
        "The J=4 initial fourth lane is constrained to L8 so the last transition can erase that lane. B18 writes three new fields and clears the previous fourth. The official call used num_angles=75 and checked the zero padding. J=5 needs no padding."
    )
    add("")
    table(
        [
            "Shape",
            "J",
            "Fixed T",
            "Q",
            "CCX/pass",
            "Projected score",
            "λ at 200M",
            "Spare integer CCX/pass below 200M",
        ],
        [
            [
                v["shape"],
                v["J"],
                v["T_nl"],
                v["Q"],
                v["pass_cost"],
                f"{v['projected']:,.2f}",
                f"{v['lambda_for_equality_200M']:.9f}",
                v["headroom_to_strict_pass"],
            ]
            for v in data["full_synthetic_families"]
        ],
    )
    add("## VERIFIED loader pricing")
    add("")
    add(
        "Each cell shows **arbitrary-word strict XOR / borrowed signs**, in CCX per loader. Every row represents one specified transition. A rank and mask count alone do not determine a universal price. The 1,588-address cases apply to C=24, 22 and 20 because C does not change A. Matrix values use the best verified 4|7 candidate for each exact delta and mode. The unmodified older controls below stay separate."
    )
    add("")
    for a in (1588, 1714, 1501):
        add(f"### A = {a:,}")
        add("")
        rows = []
        for j in (5, 4):
            for r in sorted(
                set(v["rank"] for v in matrix if v["A"] == a and v["J"] == j), reverse=True
            ):
                row = [j, r]
                for L in (15, 12, 10, 8):
                    row.append(pair(a, j, r, L) if L != 10 or r <= 20 else "—")
                rows.append(row)
        table(["J", "Mixed rank", "Full L15", "L12", "L10", "L8"], rows)
    add(
        "L15 uses all nonconstant masks. L10 and L8 are explicit design choices. The raw omission test includes the pure low component and applies only to observable coefficients in the partial last bank."
    )
    add("")
    table(
        ["L", "Retained ANF masks", "Omitted masks"],
        [
            [
                L,
                ", ".join(map(str, g)),
                ", ".join(str(i) for i in range(1, 16) if i not in g) or "none",
            ]
            for L, g in MASKS.items()
        ],
    )
    add("### Matched input provenance")
    add("")
    add(
        "* At 1,588 the dense B1 at each J uses the unchanged #106 b2joint_3 diagnostic. Its prior errors were 19.908398 and 22.663115 mHa. J=5 r24, r20 and r16 at L15 and L12 use the exact #112 fixtures. The remaining entries are synthetic. None of these prices certifies a new fit."
    )
    add(
        "* At 1,501 both dense B1s use #106 compressed. Its J=5 B14 is the r20 L15 case. The r20 L12 row uses the changed #112 fixture. J=5 r16 L12 uses the unchanged #111 F02_L12_fit_one20_2_1 B14. #106 and #111 export bytes match their prior passing raw replay receipts. The chemistry checks belong to the original 75-word tables. No refit or new integral replay was performed."
    )
    add(
        "* At 1,714 all entries are synthetic. Other unspecified entries at 1,501 are synthetic. The generation seed, exact pair, and every delta and source digest are retained for replay. J=4 and J=5 B1 span different columns."
    )
    add("")
    table(
        [
            "Exact input",
            "Inherited receipt replay",
            "Inherited CCX-equivalent",
            "New strict / sign",
        ],
        [
            [
                name,
                link("controls/" + tag),
                items["controls/" + tag]["expected_one_way"],
                pair(a, 5, r, L),
            ]
            for name, tag, a, r, L in [
                ("1,501 #106 B1", "prior1501_30", 1501, 30, 15),
                ("1,501 #106 B1 cubic", "bridge1501", 1501, 30, 15),
                ("1,501 #106 B14", "stage1501_20_1", 1501, 20, 15),
                ("1,501 changed B14", "omit1501_20", 1501, 20, 12),
                ("1,501 #111 B14", "stage1501_16_0", 1501, 16, 12),
                ("1,588 diagnostic B1", "borrow1588", 1588, 30, 15),
            ]
        ],
    )
    add(
        "The comparison controls are inherited Apache KMBs reverified on the same deltas. The 288.5 entry is a symbolic expectation with one conditional CCZ. Its fresh observed mean was "
        + f"{items['controls/bridge1501']['observed_mean_one_way']:.9f}"
        + ". The additional real #111 B12 rank-20 check measured "
        + " / ".join(
            fmt(items["cases/F02_B12_" + mode]["expected_one_way"]) for mode in ("strict", "sign")
        )
        + "."
    )
    add("")
    add("### What consumed the gates")
    add("")
    rows = []
    for a, j, r, L in [
        (1588, 5, 30, 15),
        (1588, 4, 24, 15),
        (1588, 5, 16, 12),
        (1588, 5, 12, 12),
        (1588, 4, 12, 8),
        (1714, 5, 30, 15),
        (1501, 5, 16, 12),
    ]:
        row = lookup(a, j, r, L)
        for mode in ("strict", "sign"):
            rec = items[row[mode]["file"]]["records"][0]
            p = rec["plan"]
            c = p["components"]
            rows.append(
                [
                    a,
                    j,
                    r,
                    L,
                    mode,
                    p["plan"],
                    p["work"],
                    p["span_high"],
                    c["high"],
                    c["low"],
                    c["writes"],
                    p["evictions"],
                    rec["expected"],
                ]
            )
    table(
        [
            "A",
            "J",
            "r",
            "L",
            "Mode",
            "Plan",
            "Work",
            "Distinct nonlinear high rank",
            "High CCX",
            "Low CCX",
            "Writes",
            "Evictions",
            "Total",
        ],
        rows,
    )
    add(
        "The 92 nonlinear directions at A=1,588 describe one simultaneous high basis. Dense paired writes can require both controls to be linear combinations of many banks. The next cut can use a direction that a previous cut discarded. HMR removes a wire without a Toffoli charge when its quadratic repair exists. A newly needed direction still costs a product. Even an ideal 92-product high span with the observed J=4 dense write plan and 11 low products exceeds 220. This calculation constrains that plan only."
    )
    add("")
    add("## PROJECTED job_03 budgets")
    add("")
    add(
        "The original SpinFreeData_V1 was evaluated at N=76, χ=10, β=7 and cross-checked against resource_costs. Q includes 7J persistent word qubits and the larger of preparation and loader temporary space. For one-way price P, the score model is λ × Q × (T_nl + 2P). All main tables fix λ = 46.95 as a planning assumption. It has not been measured on the synthetic words. Budget arithmetic uses rational numbers. The JSON includes strict and inclusive thresholds and alternative λ values."
    )
    add("")
    rows = []
    for s in data["resources"]:
        cap = limits(s, "46.95")
        rows.append(
            [
                s["shape"],
                s["J"],
                s["N"],
                s["outer_T"],
                s["inner_T"],
                s["givens_T"],
                s["T_nl"],
                s["Q"],
            ]
            + [cap[str(t)]["strict_integer_pass"] for t in TARGETS]
        )
    table(
        [
            "Shape",
            "J",
            "Loaders",
            "Outer",
            "Inner",
            "Givens",
            "T_nl",
            "Q",
            "P <220M",
            "P <210M",
            "P <200M",
        ],
        rows,
    )
    add("### Minimum follower counts in the verified 4|7 menu")
    add("")
    add(
        "Entries give the number of dense leaders plus the number and type of followers. At least one dense leader is retained in this planning model. The JSON also prices all-follower designs separately. Each row minimizes follower count, breaking ties by larger r × L and then larger r. This tie-break is a heuristic for training flexibility. The lowest score at a fixed width comes from using the cheapest follower for every available transition. Mixed-profile optima in the JSON maximize total r × L at the minimum follower count. These are exact discrete calculations conditional on repeating the measured unit prices. They do not prove that the profile can fit the chemistry, or that a different table will have those unit prices."
    )
    add("")
    for mode in ["strict", "sign"]:
        add(
            "#### "
            + ("Strict arbitrary-word XOR" if mode == "strict" else "Reachable sign subspace only")
        )
        add("")
        rows = []
        for s in data["resources"]:
            p = model(s["shape"], s["J"], mode)
            rows.append(
                [s["shape"], s["J"], p["leader"]]
                + [cell(p["min_followers"][str(t)]) for t in TARGETS]
                + [price(p["cheapest_one_leader"]["projected_score"])]
            )
        table(
            [
                "Shape",
                "J",
                "Leader",
                "Below 220M",
                "Below 210M",
                "Below 200M",
                "Cheapest with one leader",
            ],
            rows,
        )
    add("### If the initial batch is also constrained")
    add("")
    add(
        "No leader is mathematically required by the verifier. Calling every batch a follower means imposing the same rank and mask restriction on B0 relative to zero. This can change feasibility. The table shows the least expensive repeated unit price without a dense leader and the minimum follower count below 200M when zero leaders are allowed. These all-constrained examples have no full-family chemistry evidence."
    )
    add("")
    rows = []
    for s in data["resources"]:
        p = model(s["shape"], s["J"], "strict")
        q = p["cheapest_unrestricted"]
        rows.append(
            [
                s["shape"],
                s["J"],
                label(p["unrestricted_min_followers"]["200"]),
                label(q),
                q["pass_cost"],
                price(q["projected_score"]),
            ]
        )
    table(
        ["Shape", "J", "Minimum strict <200M", "Cheapest strict recipe", "CCX/pass", "Projection"],
        rows,
    )
    add("### Rank-12 L12 training option")
    add("")
    add(
        "Form the wordwise XOR delta between consecutive batches, starting from zero. Let D(h,l) be its output-bit vector at address 16h+l. The rank constraint is the GF(2) column rank of the legal rows D(h,l) ⊕ D(h,0) ⊕ D(0,l) ⊕ D(0,0). For each bank and each omitted mask m in {9,11,13}, require the XOR of D(h,l) over all submasks l of m to be zero whenever 16h+m is legal. Enforce these conditions on the quantized words. A lower floating-point factor rank alone does not ensure either condition."
    )
    add("")
    add(
        "These estimates use one full-rank leader and a common follower price. The 1,588 family above illustrates real variation across independently generated synthetic transitions. For each shape, the final column gives the number of additional integer CCX per pass permitted before reaching 200M. A negative number is the required saving."
    )
    add("")
    rows = []
    for s in data["resources"]:
        p = model(s["shape"], s["J"], "strict")
        v = next(v for v in p["by_profile"] if v["r"] == 12 and v["L"] == 12)
        q = v["one_leader"]
        rows.append(
            [
                s["shape"],
                s["J"],
                p["leader"],
                v["price"],
                q["pass_cost"],
                price(q["projected_score"]),
                p["limits"]["200"]["strict_integer_pass"] - q["pass_cost"],
            ]
        )
    table(["Shape", "J", "Leader", "r12 L12", "CCX/pass", "Projection", "Headroom"], rows)
    add("### Alternative using reverified earlier dense loaders")
    add("")
    add(
        "These are separate projections. The previous 3|8 dense circuits were measured on the same transitions. Their reuse as prices for other leaders is an assumption. For the cubic case, eligibility uses the expected price. A salt-dependent borderline case must be rerun."
    )
    add("")
    rows = []
    for s in data["resources"]:
        if s["J"] != 5 or s["A"] == 1714:
            continue
        mode = "sign" if s["A"] == 1588 else "strict"
        tag = "controls/borrow1588" if s["A"] == 1588 else "controls/bridge1501"
        other = items[tag]["expected_one_way"]
        new = [
            v | {mode: dict(cost=other)}
            if (v["A"], v["J"], v["rank"], v["L"]) == (s["A"], 5, 30, 15)
            else v
            for v in matrix
        ]
        p = profile(s, new, mode, detail=False)
        rows.append([s["shape"], mode, other] + [cell(p["min_followers"][str(t)]) for t in TARGETS])
    table(["Shape", "Mode", "Inherited leader", "Below 220M", "Below 210M", "Below 200M"], rows)
    add("## Construction and checks")
    add("")
    add(
        "The compiler factors the legal mixed tensor after removing its pure low and high components. Möbius inversion gives the low ANF masks. It extends only unobservable tail coefficients. In a paired write, (u(h) ⊕ b(l))(v(h) ⊕ a(l)) supplies the two mixed products u·a and v·b. Their pure high and low spill is corrected by linear broadcasts. A high correction can be written at any previous birth in its span."
    )
    add("")
    add(
        "The staged searches include 5+5+5, 7+8, 6+6, 4+4 and 5+5. The global search draws constraints from the flattening nullspace. For each output vector it solves the compatible low kernel, accepts two independent columns with a legal product spill and solves the final basis exactly. Search is bounded. The selected minimum is over emitted candidates only. The compiler does not guarantee a global circuit optimum."
    )
    add("")
    add(
        "At a cut, the scheduler extends the desired space with live directions. It eliminates a quotient pivot from surviving wires and proves its HMR correction over the remaining basis. A random linear form u is chosen. The native solver finds v in the kernel of multiplication by u modulo the current plus desired space, with u·v outside the live span. A final combination schedule discharges the remaining phase terms."
    )
    add("")
    add(
        "Strict mode leaves every initial word symbol independent. Sign mode first exposes bit 6 ⊕ bit 5, borrows the resulting zeros, transfers each spent sign ancilla to clean scratch and restores the public bits. Public qubits are never measured. The proof covers all legal addresses and every word input with matching sign bits in sign mode. That is a narrower contract than the official arbitrary-z XOR specification. Use strict mode for general exports."
    )
    add("")
    table(
        ["Eviction control", "CCX", "CCZ_IF", "Expected", "Observed mean", "Receipt"],
        [
            [
                {"True": "Early + CCZ_IF", "redo": "Early + recompute", "False": "Keep parent"}[
                    style
                ],
                items["controls/cubic_" + style]["records"][0]["ccx"],
                items["controls/cubic_" + style]["records"][0]["ccz_if"],
                items["controls/cubic_" + style]["expected_one_way"],
                f"{items['controls/cubic_' + style]['observed_mean_one_way']:.9f}",
                link("controls/cubic_" + style),
            ]
            for style in ("True", "redo", "False")
        ],
    )
    add(
        "The cubic ablation compares early eviction and conditional correction, early eviction and coherent recomputation, and keeping the parent. One independent HMR bit sets a conditional CCZ with probability one half. Holding a parent can still be preferable when capacity permits."
    )
    add("")
    add(
        f"**{stats['circuits']} retained KMBs across {stats['receipts']} receipts**, {stats['official_calls']} calls to unmodified dfthcsos.scoreinfra.circuits.recover_words_from_circuits, {stats['shots_each_direction']:,} loader executions per direction and {stats['mutation_rejections']:,} rejected mutations. Maximum loader width {stats['max_qubits']}. Zero Z_POW, word, phase, scratch or selection errors. The isolated official calls run zero → delta → zero. The symbolic proof checks two consecutive applications on the full declared input domain, including the actual nonzero boundaries. Both full families run through all 75 columns. Salts use the concatenated KMB digest, with four groups of 16 or eight groups of 8 shots per address per direction. No Kaggle salt certification or submission was attempted."
    )
    add("")
    add(
        "The final ledger recomputes rank and mask support from packed physical words independently of the compiler. [Additional symbolic tests](sanity.json) cover fully occupied seven-bit words, zero, pure high, a last-row impulse and sign extension. Decoded KMBs are reserialized byte for byte. The symbolic simulator propagates all address rows together and keeps input-word symbols separate from Boolean constants. Every HMR creates an independent phase coefficient. Each must vanish on all rows, with all scratch zero after both directions. The tests inject address, output, phase, scratch, reference, public measurement and rotation faults and delete gates, including CCZ where present."
    )
    add("")
    add(
        f"Peak simulator process RSS was **{stats['sim_peak']:,} bytes**. The highest Windows job commit was {stats['peak_private_job_commit']:,} bytes. The two compiler build trees sampled {stats['compiler_builds'][0]['sampled_peak_sum']:,} and {stats['compiler_builds'][1]['sampled_peak_sum']:,} bytes. A Windows Job limits process commit to 260 MB and job commit to 275 MB. SetProcessWorkingSetSizeEx enforces a 282 MB hard working-set maximum, lowered to 102 MB for the second batch. The conservative sum of the two simulator process peaks was {stats['peak_by_group']['cases'] + max(stats['peak_by_group'][g] for g in ('refined', 'families', 'controls')):,} bytes. No external process inspection, WSL, GPU, leaderboard traffic or new chemistry evaluation was needed."
    )
    add("")
    add("## Reproduce on Windows")
    add("")
    add(
        "Use this directory, the original sibling Apache #112 plane library, the official verifier and the native Windows Kickmix installation. The compiler checks the #112 DLL hash. NumPy and psutil are required. The source and dependency hashes are in results.json. Use fresh output names. Each successful audit retains its KMB files and receipts."
    )
    add("")
    add("~~~powershell")
    add("$env:CUDA_VISIBLE_DEVICES = ''")
    for e in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        add(f"$env:{e} = '1'")
    add("$env:TEMP = (Get-Location).Path")
    add("$env:TMP = $env:TEMP")
    add("python -B build.py")
    add("python -B build_global.py")
    add(
        "python -B stream47.py compile D:\\path\\to\\preset_A.npz --J 5 --mode strict --out preset_A_J5"
    )
    add("python -B stream47.py replay families/J5")
    add("python -B stream47.py replay families/J4")
    add("python -B stream47.py synthetic --J 5 --out replay_J5 --chunk 8")
    add("python -B stream47.py synthetic --J 4 --out replay_J4 --chunk 8")
    add("python -B atlas.py")
    add("python -B refine.py early")
    add("python -B refine.py controls")
    add("python -B refine.py late")
    add("python -B sanity.py")
    add("python -B ledger.py")
    add("python -B report.py")
    add("python -B check_results.py")
    add("~~~")
    add("")
    add(
        "Substitute the real .npz path containing angle_words or a .npy array of shape (A,75). Add --try-cubic to test a conditional CCZ eviction against holding its parent on dense transitions. The CLI refuses out-of-tree output folders and nonempty family destinations. Replaying a receipt reads its exact bytes and verifies its hashes. The atlas resumes completed rows. Archived KMBs from #121 are used only as labeled controls. See [NOTICE](NOTICE) and [LICENSE](LICENSE)."
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    data = load(ROOT / "results.json")
    (ROOT / "REPORT.md").write_text(render(data), encoding="utf8")
    print(peak())
