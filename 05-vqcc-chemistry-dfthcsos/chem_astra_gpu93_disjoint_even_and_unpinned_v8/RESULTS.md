# FeMoCo76o113e · Disjoint locks and full prefix training
**Keep #89.** The lowest modeled score here is **271.521357M** at **3,923 CCX/pass**. That is 4.043534M above the incumbent. The [37-copy table](hybrids/multi37/single/refit/bridge/table.npz) passed at 19.976717 / 19.998731 / 46.931963778. Its two-body margin is 0.001269 mHa.

**CERTIFIED** applies only to the inherited #89 result of 267,477,822.73494348. The inherited summary records 282,816 shots. Each of its three score receipts matched the stored hash. No new certification or submission took place.

**VERIFIED** covers 73 table evaluations in separate CPU interpreters, 73 exact raw-FCIDUMP reproductions and all 15 symbolic loaders on each of 10 passing tables. **PROJECTED** covers all new scores. The strict limit at the best table's normalization is 3,816 CCX/pass. It still needs 107 fewer CCX. The record-only export was omitted because the score exceeds #89.

[Comparison](comparison.html) · [Trials](trials.csv) · [Results data](RESULTS.json) · [Independent best replay](independent_best.json) · [All raw replays](raw_replays.json) · [Controls](raw_controls.json) · [Audit](audit.json) · [Reproduction](REPRODUCE.md) · [Discovery](discovery.json)

## VERIFIED · Disjoint ladder

The table shows the lowest maximum error among eligible runs at each rung, with passes preferred. Errors are in mHa. All gates apply jointly to the unrounded numbers. A dash means the previous rung failed.

|Track|Copies|CCX per lock|Even locks|e₁|e₂|λ_eff|Gate|
|---|---:|---:|---:|---:|---:|---:|---|
|A1a|37|183|2|19.283019|19.904797|46.927292327|[PASS](runs/A_omega_37_2_2c/main-2/table.cpu.json)|
|A1a|37|183|4|27.106177|25.597690|46.920701652|[FAIL](runs/A_omega_37_4_0c/main/table.cpu.json)|
|A1a|37|183|7|—|—|—|NOT RUN|
|A1b|37|132|2|31.545320|31.578803|46.920647592|[FAIL](runs/A_local_37_2_0/main/table.cpu.json)|
|A1b|37|132|4|—|—|—|NOT RUN|
|A1b|37|132|7|—|—|—|NOT RUN|
|A2a|42|132|2|33.752329|33.449607|46.916395277|[FAIL](runs/A_local_42_2_0/main/table.cpu.json)|
|A2a|42|132|4|—|—|—|NOT RUN|
|A2a|42|132|7|—|—|—|NOT RUN|
|A2b|42|183|2|19.156998|18.992293|46.927192350|[PASS](runs/A_omega_42_2_2c/main-1/table.cpu.json)|
|A2b|42|183|4|27.567300|26.368568|46.924304946|[FAIL](runs/A_omega_42_4_0c/main/table.cpu.json)|
|A2b|42|183|7|—|—|—|NOT RUN|

The first two locks are Δ14 and Δ12. Four add Δ10 and Δ8. Seven would add Δ6, Δ4 and Δ2. Each pair can choose a separate common XOR per address and lane. All pairs still share the row order within each ρ, the 76 one-body addresses, the tensor fit, W and the offset constraints. All one-body addresses use the same code, including rows 64–75 in the mixed bank. Patch cost is zero.

Each disjoint trial starts from the #78 cold factors and matching grid. The order solver uses reverse topological elimination, pairing splits by low simultaneous curvature. The softer split in each terminal pair goes to the even word. This is a local scheduling heuristic. It does not imply a globally optimal order. Before projection the reordered grid exactly reproduced the original evaluator output on both shapes. For later hybrid reorders the sign gauge was also restored, preserving projectors to floating-point tolerance.

For m16 L12, the improved initializer prices the common bank syndrome by a min-plus trellis, searches the candidate syndromes and solves each four-address parity check with bounded lists. The fourth row follows from the other three. All changes are decoded back to exact legal words. For local L8 d80, one joint order prices all disjoint components before alternating legal bit-mask sweeps and within-group assignments. The two d80 trials failed at two locks. Four-lock trials were independent joint refits from #78 launched after a raw two-lock pass. The two-lock solution was not frozen.

## VERIFIED · Adjacent experiment

Each cell gives e₁ / e₂ / λ_eff. The 37-copy pair uses 183 + 183 CCX. The 42-copy pair uses 132 + 132 CCX. Both include the shared B12 endpoint.

|Protocol|37 copies|42 copies|
|---|---:|---:|
|#92 pinned 91%|[20.481823 / 21.051449 / 46.925699061](raw_controls.json)|[48.708868 / 45.168957 / 46.948728259](raw_controls.json)|
|0% pinned, B0–B12, 746 steps|[44.514166 / 51.343958 / 47.276216329](runs/omega_37_16_12_2_equal65/reopen3/table.cpu.json)|[166.092217 / 114.517859 / 48.129288030](runs/local_42_80_8_2_swap_equal65/primary/table.cpu.json)|
|0% pinned, B0–B12, 2,902 steps with fresh offsets|[46.783168 / 58.628853 / 47.151834769](runs/omega_37_16_12_2_all65/reset/table.cpu.json)|[55.028884 / 77.055473 / 47.237717146](runs/local_42_80_8_2_swap_all65/reset/table.cpu.json)|
|0% pinned, B0–B11, 746 steps|[37.389390 / 38.355573 / 47.114397155](runs/omega_37_16_12_2_equal/reopen3/table.cpu.json)|[51.284819 / 54.694794 / 47.381108469](runs/local_42_80_8_2_swap_equal/primary/table.cpu.json)|
|0% pinned, B0–B11, 2,902 steps|[35.765572 / 33.523158 / 47.059593939](runs/omega_37_16_12_2/reopen3/table.cpu.json)|[75.324934 / 63.016246 / 47.649551707](runs/local_42_80_8_2_swap/primary/table.cpu.json)|
|0% pinned, B0–B11, 2,902 steps with fresh offsets|[19.531613 / 26.413723 / 46.929264624](runs/omega_37_16_12_2/reset/table.cpu.json)|[24.805822 / 27.415653 / 46.931432213](runs/local_42_80_8_2_swap/reset/table.cpu.json)|

At 37 copies, the 746-step full-prefix change versus #92 was +24.032343 mHa in e₁, +30.292509 mHa in e₂ and +0.350517268 in λ_eff.

At 42 copies, the 746-step full-prefix change versus #92 was +117.383350 mHa in e₁, +69.348903 mHa in e₂ and +1.180559771 in λ_eff.

The original zero-prior path releases B0–B11 but keeps B12 as the root of a fixed three-word component, allowing common-XOR proposals. The full-prefix experiment instead releases all 90,805 two-body angles in B0–B12. B13 and B14 start at their projected words. During progressive hardening, each of the 6,985 B12 coordinates chooses a common XOR across the three words by weighted angular distance. Both deltas are exact at closure. Intermediate continuous states have no circuit or chemistry claim. One-body words are recovered on CPU. All 17 GPU fits were run serially.

The matched runs use byte-identical #92 seeds, 746 accepted GPU steps and the same CPU schedules as the stated controls. The 37-copy control ends at reopen3, the 42-copy control at primary. A separate 110-wave arm uses 2,902 steps. Rebuilding the offsets in the new weight frame is an additional intervention. Pinning, damping, root closure and the location of discrete proposals are not separately identified. No unpinned endpoint passed. This is evidence against allocating a full-chain job under these schedules. Other seeds and objectives remain open.

## VERIFIED · Hybrid and full passes

All passing tables are listed in projected-score order. The selected odd probes tested m20 and m22 with B7, B9 or B11 following the joint price screen. The 42-copy two-odd result preserves the B12 and B14 locks, and reaches B7 at 238 CCX and B9 at 239 CCX. It is separate from the failed four-even rung.

|Copies|Locks and measured CCX|e₁|e₂|λ_eff|CCX/pass|Projected M|
|---:|---|---:|---:|---:|---:|---:|
|37|[B9 238, B12 183, B14 183](hybrids/multi37/single/refit/bridge/table.raw.json)|19.976717|19.998731|46.931963778|[3923](hybrids/multi37/single/refit/bridge/full/proof.json)|271.521357|
|37|[B9 238, B12 183, B14 183](hybrids/multi37/single/refit/trade/edit/tight/table.raw.json)|19.346241|19.999644|46.929719687|[3925](hybrids/multi37/single/refit/trade/edit/tight/full/proof.json)|271.584400|
|37|[B9 238, B12 183, B14 183](hybrids/multi37/single/refit/tight/second/table.raw.json)|19.731477|19.992354|46.929918420|[3925](hybrids/multi37/single/refit/tight/second/full/proof.json)|271.585550|
|37|[B12 183, B14 183](runs/A_omega_37_2_2c/main-2/table.raw.json)|19.283019|19.904797|46.927292327|[3958](runs/A_omega_37_2_2c/main-2/full/proof.json)|272.824719|
|42|[B7 238, B9 239, B12 183, B14 183](hybrids/multi42/pair/refit/tight/one/table.raw.json)|19.933379|19.676605|46.928619440|[3886](hybrids/multi42/pair/refit/tight/one/full/proof.json)|280.902937|
|42|[B7 228, B12 183, B14 183](hybrids/rank42/m20/refit/table.raw.json)|19.949052|19.602687|46.927737190|[3911](hybrids/rank42/m20/refit/full/proof.json)|281.852635|
|42|[B11 238, B12 183, B14 183](hybrids/rank42/m22/refit/table.raw.json)|19.609062|19.255143|46.927801973|[3920](hybrids/rank42/m22/refit/full/proof.json)|282.196818|
|42|[B12 183, B14 183](runs/A_omega_42_2_2c/main-1/table.raw.json)|19.156998|18.992293|46.927192350|[3958](runs/A_omega_42_2_2c/main-1/full/proof.json)|283.644704|
|42|[B12 183, B14 183](runs/A_omega_42_2_0/main-1/table.raw.json)|19.099608|19.923467|46.927512744|[3960](runs/A_omega_42_2_0/main-1/full/proof.json)|283.723038|
|42|[B12 183, B14 183](runs/A_omega_42_2_2c/main/table.raw.json)|19.760691|19.775716|46.925749818|[3965](runs/A_omega_42_2_2c/main/full/proof.json)|283.903367|

The [lowest-score pass](hybrids/multi37/single/refit/bridge/full/proof.json) uses B9 at 238 and B12 and B14 at 183. The smallest total count was 3,886 at 42 copies, where larger state-preparation costs increase the score. Loaded table SHA-256 for the best projected score is `b1d91088b41eb3d1efeedbe6c43ec66ae91f8d439b8133fe64f7f9f110159360`.

|Loader|CCX|Local Q|HMR|Directed checks|Mutations rejected|
|---:|---:|---:|---:|---:|---:|
|[B0](hybrids/multi37/single/refit/bridge/full/B0.json.gz)|287|128|190|2946|6|
|[B1](hybrids/multi37/single/refit/bridge/full/B1.json.gz)|276|128|179|2946|6|
|[B2](hybrids/multi37/single/refit/bridge/full/B2.json.gz)|276|128|179|2946|6|
|[B3](hybrids/multi37/single/refit/bridge/full/B3.json.gz)|276|128|179|2946|6|
|[B4](hybrids/multi37/single/refit/bridge/full/B4.json.gz)|276|128|179|2946|6|
|[B5](hybrids/multi37/single/refit/bridge/full/B5.json.gz)|276|128|179|2946|6|
|[B6](hybrids/multi37/single/refit/bridge/full/B6.json.gz)|275|128|178|2946|6|
|[B7](hybrids/multi37/single/refit/bridge/full/B7.json.gz)|275|128|178|2946|6|
|[B8](hybrids/multi37/single/refit/bridge/full/B8.json.gz)|275|128|178|2946|6|
|[B9](hybrids/multi37/single/refit/bridge/full/B9.json.gz)|238|128|91|2946|6|
|[B10](hybrids/multi37/single/refit/bridge/full/B10.json.gz)|275|128|178|2946|6|
|[B11](hybrids/multi37/single/refit/bridge/full/B11.json.gz)|276|128|179|2946|6|
|[B12](hybrids/multi37/single/refit/bridge/full/B12.json.gz)|183|128|93|2946|6|
|[B13](hybrids/multi37/single/refit/bridge/full/B13.json.gz)|276|128|179|2946|6|
|[B14](hybrids/multi37/single/refit/bridge/full/B14.json.gz)|183|128|93|2946|6|

All 1,473 addresses were replayed forward and backward for every loader. The independent simulator checked the selection, word, scratch and every HMR phase coefficient. Each pass has 44,190 directed checks and rejects 90 mutations. There are zero residual phases and zero Z_POW operations. The active domain is the legal address set and the two reachable endpoint words. Gate counts come from serialized operation lists.

## PROJECTED · Score arithmetic and Colab decision

The model is λ_eff × Q × (T_nl + 2 × CCX/pass). The official preparation model gives Q 405 and T_nl 6,439 at 37 copies, and Q 407 and T_nl 6,935 at 42 copies. The following scenarios assume exactly 2,188 CCX across eight leaders and λ_eff 46.935. No seven-lock table qualified.

|Copies|Seven followers at|Assumed CCX/pass|Projected M|
|---:|---:|---:|---:|
|37|132|3112|240.706852|
|37|183|3469|254.279045|
|42|132|3112|251.370390|
|42|183|3469|265.009607|

**NO-GO for a 12–14 adjacent-follower build on A100/H100.** Releasing the entire prefix did not pass the two-lock test. The four-even fits also failed, so a seven-even campaign is premature. More GPU throughput alone has no demonstrated route across these gates.

**GO for a bounded hybrid experiment.** Start from the 37-copy two-even pass, retain both legal XORs and optimize the three soft odd components jointly with the prefix and offsets. Keep the 42-copy two-odd result as a regression fixture. Only advance a schedule after all three chemistry gates, the gap and a raw replay pass, then price the actual 15 traces. A 37-copy refit at the present best normalization must fit within 3,816 CCX/pass. The best existing hybrid is still short by 107 CCX. No cloud job was started.

## Provenance and limits

The #78 source tables and converged factors, #92 licensed code, seeded controls, #89 compiler excerpts, official inputs and the council cache remained read-only. This is a continuation of cold-FCIDUMP factors. All published chemistry numbers come from the original evaluator in CPU-only processes without Torch. The gates are e₁ and e₂ ≤20 mHa, λ_eff ≤46.935, Λ >49 and a valid gap in (3.914898, 2Λ]. All assignments and comparisons use unrounded values.

26 trial records include at least one abnormal optimizer line-search stop. They remain measured endpoints, with no claim of convergence or global optimality. The trials include continuations of the same seed. The ledger contains no projected full score for a failing or partially compiled table.

[GPU log](gpu_jobs.csv) records 17 serial jobs, a peak allocator reservation of 762 MiB and a maximum boundary reading of 878 MiB. Device sampling is discontinuous. The working-set maximum was capped at 1,040 MiB per Python worker. [Final reading](gpu_final.csv) was 0 MiB. No binary circuit, WSL invocation, certification or upload was used. [SHA-256 inventory](SHA256SUMS.txt) and [license](LICENSE) accompany the evidence.

