# DQI verified release

Use [the corrected circuit and complete report](fix/release/README.md) or [the complete 18-file download](dqi_verified_889.zip).

The three official draws on the corrected 889-qubit build averaged 309.573997073 billion with 328,816.970621745 charged gates per shot. There were zero observed value and phase errors across 307,200 shots. The 304.332, 300 and 288 billion goals remain open. No leaderboard submission was made.

- [Verified circuit](fix/release/dqi.kmb)
- [Standalone Apache-2.0 source](fix/release/source.zip)
- [Official draws](fix/release/official.csv)
- [Native width study](fix/release/pareto.csv)
- [Per-stage results](fix/release/stages.csv)
- [Evidence and earlier failed case](fix/release/evidence.zip)
- [SHA-256 inventory](fix/release/SHA256SUMS.txt)

The earlier work in the top-level source archive and the release, src, clean and evidence folders predates the weight-14 repair. The final deliverables are in fix/release. All six raw draw receipts are preserved in the final evidence. Use the complete download above to avoid intermediate compiler files.

Each member in the complete download was rehashed after compression. To check the files after extraction, run `python -B check_release.py` with Python 3.11 or newer inside the extracted folder.

**Bundle SHA-256** `49b9766023d69c08f689a1615c5a811b1d817cc6de2eb3c772f772a832b7eb5d`
