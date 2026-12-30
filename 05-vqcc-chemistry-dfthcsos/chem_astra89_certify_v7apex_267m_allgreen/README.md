# Astra 89 | V7-APEX build and certification

[Results](RESULTS.md) · [Release ZIP](release/best.zip) · [Standalone build kit](source.zip) · [Run summary](verify_logs/summary.json) · [Checksums](SHA256SUMS.txt)

The release uses the cold V7-APEX D/sweep8/c0x1 table, marked B here. The other table, A, is D/fitA/opt0x1. Both originate in Astra 83. The 15 winning circuits cost 3,817 CCX per pass. The official command reads the 18 files in the release directory. The wrapper checks every byte against the ZIP before evaluating it.

## Reproduction

Follow [the build guide](src/README.md) in a fresh directory containing a copy of source.zip. The archive embeds both input tables and is sufficient for the CPU build. It includes the full license and attribution. Official verification additionally requires the existing Google DF-THC verifier, reference data and WSL environment. The build reuses no upstream DLL or circuit. It does not retrain the chemistry.

The distributed workspace stores the same compiler in src and the two numerical inputs in inputs. The build guide uses the name code for a fresh extraction. Use an empty output directory and a new log directory for a fresh experiment. The certification wrapper refuses to overwrite a run.

## Check the receipts in place

These checks read the finished receipts and verify the existing independent audit, both ZIPs, the selected schedules, serial timing, seeds, shots, resource limits and score. Run from the directory containing this file.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
python -I -B check89.py
~~~

In WSL, run the following from the workspace to verify the complete inventory. SHA256SUMS.txt excludes itself.

~~~bash
sha256sum -c SHA256SUMS.txt
~~~

## Evidence map

| Question | Where to look |
|---|---|
| Which external inputs were used? | [Provenance](verify_logs/provenance.json) and [input tables](inputs/) |
| What did the compiler try? | [Selection](verify_logs/selection.json), [cross-check](verify_logs/preflight.json) and the leaders, followers and cache JSONL logs for A and B in [verify_logs](verify_logs/) |
| Which settings reproduce each circuit? | [Frozen schedules](src/schedules.json) and [build receipt](verify_logs/build.json) |
| Could fixed-word scaling on A change the choice? | [Per-copy scaling screen](verify_logs/scaling_A.json) |
| Do the exact ZIP contents work in both directions? | [Independent raw ZIP audit](verify_logs/independent_zip_audit.json) and [decoder](src/audit_zip89.py) |
| Do the bytes reproduce from the bundled sources? | [Rebuild receipt](verify_logs/clean_rebuild.json) |
| What ran in WSL? | [Wrapper](src/run_wsl_certify89.sh), [affinity](verify_logs/affinity.txt), [serial ledger](verify_logs/serial.tsv), [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) |
| What remained at handoff? | [Cleanup receipt](verify_logs/cleanup.json) |

The two numeric projections in selection.json describe the selection step before certification. Its shot_certified_here flags apply only to that step. The final official records are in summary.json and the three verify_*.json files. The helper provenance89.py checks the local read-only reference workspaces. The helper select89.py summarizes the search records. The optional scaling screen in scale89.py was evaluated on the official packed integrals and does not write a submission.

[LICENSE](src/LICENSE) and [NOTICE](src/NOTICE) cover compiler attribution and the provenance of the embedded inputs. No upload is involved.

