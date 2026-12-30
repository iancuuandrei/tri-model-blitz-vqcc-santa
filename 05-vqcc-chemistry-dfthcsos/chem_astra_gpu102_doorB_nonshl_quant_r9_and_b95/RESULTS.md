# Door B · Non-SHL quantization and the B95 gate

**INCOMPLETE for a sub-243M claim or Colab promotion.** The lowest measured two-body error was **22.104302 mHa** (C, direct SHL320 start, CPU). That misses 20 mHa by 2.104302 mHa and would require another 88.600 mHa² reduction. No new table passed both chemistry gates. There is no new verified circuit score or submission.

## Seven-bit results

Using the original FCIDUMP and fixed shifts, the 212k state reproduced at 12.759001548 mHa and the 137k state at 12.961047868 mHa. Tax is e₂² − e_c² in mHa² against the state that generated each grid. SHL320 and all its descendants use 137k. The other R9 results use 212k. Each new table has 1,219 addresses, with all 75 words per address stored in the signed range −32 through 31 modulo 128.

| Run | Start | e₁ (mHa) | e₂ (mHa) | Tax (mHa²) | 400 − e₂² (mHa²) |
|---|---:|---:|---:|---:|---:|
| SHL320, published local grid at 137k | 137k | continuous | 22.273566 | 328.123 | -96.112 |
| 64-wave probe, native | 212k | continuous | 24.592932 | 442.020 | -204.812 |
| 64-wave probe, refined | 212k | continuous | 24.479544 | 436.456 | -199.248 |
| [SHL320, 32 W cycles](runs/SHL_refit/cpu.json) | 137k | 24.819048 | 22.108669 | 320.804 | -88.793 |
| [SHL320, 50 W cycles](runs/SHL_match/cpu.json) | 137k | 23.019260 | 22.107631 | 320.759 | -88.747 |
| [A, uniform periodic, native](runs/A_unif/cpu.json) | 212k | 20.688727 | 135.555363 | 18212.464 | -17975.256 |
| [A, stiffness weighted, refined](runs/A_weight/cpu.json) | 212k | 23.400446 | 26.135440 | 520.269 | -283.061 |
| [A, adaptive periodic, native](runs/A_focus/cpu.json) | 212k | 21.761778 | 22.327856 | 335.741 | -98.533 |
| [B, soft to STE, refined](runs/B_ste/cpu.json) | 212k | 19.280926 | 131.293299 | 17075.138 | -16837.930 |
| [C, adaptive A start, CPU](runs/C_A/onecheck.json) | 212k | 13.953752 | 22.280069 | 333.609 | -96.401 |
| [C, STE start, CPU](runs/C_B/cpu.json) | 212k | 31.286988 | 79.941617 | 6227.870 | -5990.662 |
| [C, direct SHL320 start, CPU](runs/C_shlCPU/onecheck.json) | 137k | 14.715871 | 22.104302 | 320.611 | -88.600 |
| [D, shorter FP64 CPU check](runs/D_cpu/cpu.json) | 212k | 27.166440 | 38.693689 | 1334.409 | -1097.202 |
| [C, shorter D start, CPU](runs/C_Dcpu/cpu.json) | 212k | 25.625842 | 37.475209 | 1241.599 | -1004.391 |

The initial SHL benchmarks have exact two-body words and continuous one-body eigenvectors. All new rows use the official integer-word evaluator. Where a separate one-body solve reduced e₁ without changing W or e₂, the table shows that receipt. The original measurements remain in audit102.json. No projection of loader cost enters the chemistry comparison.

## What reopening the grid bought

* With the same 50 complete W cycles, SHL320 reached 22.107630931 mHa with all words fixed and 22.104302092 mHa with six unlocked sweeps. The additional reduction was **0.003328839 mHa**, or **0.147174 mHa²**. That is 1.96% of the squared improvement over the supplied SHL320 endpoint.
* On the original grid, 1,462 of 342,900 single changes lowered the fixed-W residual. The stiffest improving word ranked 52,550 by current curvature. The sum of the best independent single improvement on each row was 0.146502 mHa². Cross terms make this a diagnostic only.
* The fixed-W screen ruled out every one of 40,713,952 within-row pairs touching the stiffest 50,000 positions. The smallest lower bound on the cost increase was 0.002762 mHa². The same check after 50 W cycles ruled out 40,714,640 pairs with a minimum bound of 0.003002 mHa². Both screens used all 16 increment combinations and checked 3,429 pairs directly. The rank is recomputed for the current W.
* These are local, numerical results. They leave open changes across rows, changing W at the same time as a proposed jump, and different continuous basins. Equal row counts alone give no guarantee of equal tax. The historical 282–307 mHa² estimate is not the measured tax of these pinned baselines.

## Scope and promotion

The 1 mHa transfer threshold was 21.273566494 mHa. No tested method crossed it. The raw R11 controls gave 10.797547815 mHa for k227 and 10.801768739 mHa for k227reset. The latter was the SHL1280 seed. Its joint0_1 table re-evaluated to 17.420036102 mHa. No new R11 transfer was measured. No dual-error R9 pass triggered the follower compiler, symbolic tests or the 48-to-45 reduction.

A, B and D use different schedules and budgets. Their comparison describes these executions only. Exact W refitting means a closed-form conditional optimum for each block per sweep. There is no claim of global optimality over all W or of an exhaustive search over every pair in the multi-pass optimizer. The exhaustive stiffness screen is a separate fixed-state calculation.

## B95 continuity test

The 30k seed is verified. The 100k result is pending.

| Steps | Raw e_c (mHa) | State manifest SHA-256 |
|---:|---:|---|
| 30,000 | 14.739913525 | `b8778722eb1c8dcf07cdda78863ce687cdf844661cee82257a37f1a09fa0e751` |

## Verification and resource limits

VERIFIED refers to the raw numerical replay. The maximum measured process working set was 884.008 MiB, the peak allocator reservation 722 MiB and the largest sampled device usage 969 MiB. GPU memory was 0 MiB at startup and None MiB in the final sample.

An unrelated Python job opened a GPU context during STE. It held 246 MiB after STE exited. Exclusive ownership could not be maintained during that overlap. The next GPU launch stopped at the idle check. CPU work continued with CUDA hidden. The external process was left untouched. The failed admission check is retained separately from successful training logs.

No WSL operation, circuit binary, Kaggle upload, external certification or Colab job was used. Reproduction instructions and the residual identity are in [REPRODUCE.md](REPRODUCE.md). See [full data](RESULTS.json), [independent audit](audit102.json), [the fixed-W pair screen](pairs_50000.json) and [the matched control](pairs_50000SHL_match.json).
