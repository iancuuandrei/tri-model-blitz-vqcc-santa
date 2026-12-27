# Santa Sniper

The native referee accepted all 1,000 official rows of **submission_gpu_sniper.csv** at **123,779** instructions. Eight rows beat the original, and none became longer. The 400 to 2,000 saving target was not reached. No Kaggle upload was made.

| Local result | Instructions | Difference from 123,788 |
| --- | ---: | ---: |
| zikuanqi submission | 123,788 | 0 |
| yeshenyue best_verified on this disk | 123,790 | +2 |
| Shortest public program per row | 123,780 | −8 |
| Original baseline with only the new solver result, submission_search_only.csv | 123,787 | −1 |
| Merged programs plus the new solver result, submission_gpu_sniper.csv | 123,779 | −9 |

The seven seed wins came from yeshenyue's best_verified.csv. The additional merged_best_v1.csv scored 123,898 and contributed no further win. The yeshenyue README listed 123,823 for best_verified.csv. The installed referee gave 123,790. The separate infrastructure merge also scored 123,780 locally.

## What the GPU found

Rank 186, scored_0179, fell from 186 to 185 instructions. Five private intermediates disappeared. A new four-intermediate construction writes target 26542089029750 in five instructions instead of six. In evaluation order, the successful two-branch split computes

```text
43783424890    = 43783425450 - 560
7521           = 6969 + 552
26498305533846 = 3523242326 * 7521
43783495904    = 43783424890 + 71014
26542089029750 = 43783495904 + 26498305533846
```

The graph scheduler kept the peak at 48 registers. The original greedy schedule failed for all 12 arithmetic matches. A reverse beam of width 128 found a legal order for this one. The final executable includes this fallback. The full candidate program is in wins/scored_0179_185_cuda_split22_beam.json. The two independent verifier logs are verify.txt and verify_search_only.txt.

## Measurement

The reference gap equals the original instruction count minus the number of targets absent from the starting values. Ties use the puzzle ID. The top 300 ranks were fixed before any substitution. All 300 went through CPU and GPU selection, including cases with no eligible large cut.

* The CPU pass examined 9,606 cones with at least three removable instructions and made 1,226,164,828 admissible dictionary probes.
* The first GPU pass examined 2,186 cones of size at least five. It used the full two-step table for 779 cones with at least six instructions. Its 12 arithmetic hits all concerned scored_0179. This pass predates beam scheduling, so gpu.log records zero immediate savings. See beam.log and reproduced.log for the successful scheduling passes.
* The six-step extension examined 168 cones of size at least seven. The balanced three-operation branch was searched separately by expanded.cpp. These are additional passes over overlapping cones.
* Supplemental CPU and GPU passes checked eligibility on ranks 301 through 1,000. The tail logs keep those measurements separate.
* test_cpu_final.log records a one-thread AVX-512 probe microbenchmark. It excludes dictionary creation, scheduling and I/O. Throughput on this busy machine varied across runs. test_gpu_final.log compares all reported CUDA tuples against scalar enumeration on two small fixtures for four-, five- and six-step searches.
* campaign_summary.json contains log hashes and aggregate counts. GPU base_grid_inputs sums the base launch grid sizes. It excludes the tiled triple kernel and does not count individual arithmetic checks. CPU summed row times include concurrent workers.

## Implementation

dag.hpp lifts instructions to a value graph, finds removable ancestors by reference counts, and excludes the root, its removed inputs and dependent descendants. Independent values on either side of the original write can be reused. Every proposed expression is checked for integer overflow, exact division, positive subtraction, value_limit and cycles. Scheduling frees operands at their last use and charges a destination for an immediately dead target. beam.hpp searches forward and reverse when the initial schedule is too wide.

dictionary.hpp implements the exact pair table and a 256 KiB blocked Bloom filter. Three bits are in the same word of a 64-byte block. AVX-512 tests eight complements at once. For positive divisor d, the odd inverse and rotation recover q, which is accepted exactly when q is at most floor((2^64 − 1) / d). Multiplication bounds use widened products or precomputed limits. Bloom hits always go through an exact key lookup.

cuda_host.hpp loads the CUDA driver and NVRTC dynamically. kernels.cu batches pair and leaf products over each cone, probes inverse Horner chains, and builds the exact two-step dictionary for lateral (2,2) and (3,1) matching. Larger tables use multiple 256 KiB filter shards. The six-step pass adds a (3,2) probe. expanded.cpp uses the same tiled kernel for the balanced (3,1) arrangement. Each match is reconstructed and replayed on the host. A candidate or hash probe overflow stops the run. A search miss does not establish optimality. The search keeps a representative witness per pair value and limits the scheduler's beam.

The implementation was informed by the local yeshenyue rebuild.cpp, dual.cpp, cuda_horner.cu and test_arith.cpp. The official input, third-party sources and baselines are read-only inputs. The arithmetic and schedule checks run locally.

## Reproduce from PowerShell in this directory

The executable targets WSL2 on the local AVX-512 processor. CUDA uses the installed driver and the local NVRTC 12.9 files in nvrtc. The build targets the detected device, sm_120 on this RTX 5050 Laptop GPU. Run one launcher at a time. Search defaults to two CPU workers and caps at three. The native verifier runs with one Rayon worker.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = (Get-Location).Path
$env:TMP = $env:TEMP
$env:RAYON_NUM_THREADS = '1'
wsl.exe --exec bash build.sh
python -B run.py gpu 186 186 check_win
python -B audit.py
```

For the full focused campaign, keep cases.txt and rank.csv as the frozen public seed, even after improvements. The launcher writes distinct rerun logs when given a label and compares each atomic candidate against the current verified CSV. A previously admitted row will be rediscovered without adding a duplicate admission.

```powershell
python -B run.py cpu 1 300 repeat_cpu
python -B run.py gpu 1 300 repeat_gpu
python -B run.py deep 1 300 repeat_deep
wsl.exe --exec bash build.sh expanded
python -B run.py expanded 1 300 repeat_expanded
python -B audit.py
```

campaign.py verifies the full temporary CSV with elf-calc.exe before replacing the output. admissions.jsonl records each accepted program, its source, running score and verifier hash. audit.py reconstructs the journal from the baseline, checks frozen inputs and rankings, replays all programs, and generates the search-only CSV. Optional experiments pack, walk, extra and repack can be built by passing their names to build.sh. They explore scheduling, equivalent formulas and the original arithmetic hits.

To run the native verifier directly

```powershell
& ..\..\target\release\elf-calc.exe verify --input ..\..\data\official\puzzles.csv --submission .\submission_gpu_sniper.csv
```
