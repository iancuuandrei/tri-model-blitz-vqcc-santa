# Astra 148 · FeMoCo76o113e · DF-THC-SOS

**CERTIFIED locally under Ubuntu WSL. All three salts passed at 255,449,772.34824422 with 3,596 CCX/pass.** The unmodified Google verifier recorded 282,816 shots with zero errors. No upload took place.

The reduction was 3,670,047.75 points versus #134 and 114,065.54 versus #144, using full precision before rounding. #144 had a Windows verification. #134 had three official WSL passes.

[Release](release/best.zip) · [Apache-2.0 source](source.zip) · [Rebuild guide](REPRODUCE.md) · [Summary](verify_logs/summary.json) · [Checksums](SHA256SUMS.txt)

## Official verification

| Salt | Result | Shots | Errors | Exact score | Peak KiB |
|---|---|---:|---:|---:|---:|
| `""` | [PASS](verify_logs/salt0.json) | 94,272 | 0 | 255,449,772.34824422 | [924,060](verify_logs/salt0.time.txt) |
| `"allgreen148-A"` | [PASS](verify_logs/salt1.json) | 94,272 | 0 | 255,449,772.34824422 | [923,524](verify_logs/salt1.time.txt) |
| `"allgreen148-B"` | [PASS](verify_logs/salt2.json) | 94,272 | 0 | 255,449,772.34824422 | [924,220](verify_logs/salt2.time.txt) |

The three derived seeds were distinct. All stdout files matched byte for byte, all stderr files were empty and all 29 pinned release and reference files were unchanged. GNU time recorded a peak of **924,220 KiB (902.558594 MiB)**, below the 960 MiB limit. See [serial timing](verify_logs/serial.tsv) and [CPU and cgroup settings](verify_logs/affinity.txt).

The walk uses 6,245 + 2 × 3,596 = 13,437 Toffolis and 405 qubits. Effective λ is 46.940550616777564. The errors are 19.992571450494 and 19.973208314255 mHa.

## What changed

[Direct ZIP comparison](verify_logs/lineage.json) found changes only in B0 and NOTICE. The original #144 H1 11/127/35 numerical NPZ, its eight arrays, standalone tree and the other 14 loaders remain byte-identical. No refit was performed.

B0 fell from 281 to 278 CCX. The [search](SEARCH.md) recovered 78 prefix products, then used four early anchors and six quadratic directions protected from step 48 onward. [The winning schedule](B0_4.json) has 4 low and 178 high products, 96 paired writes, three initial stalls and no terminal bridges or conditional CCZ. Native Kickmix verified both directions at 64 shots per address and rejected 11 mutations before selection.

## Independent tests

- [Raw ZIP audit](verify_logs/independent_zip_audit.json) passed 22,095 forward and 22,095 reverse transitions, with no phase, word, selection or scratch errors. It rejected 315 symbolic mutations and 30 extra last-address faults.
- [Windows Kickmix](verify_logs/native_faults.json) rejected 30 of 30 selection and phase faults at address 1,472. Peak Windows RSS across the logged build, rebuild and audit processes was 146,812,928 bytes.
- [Isolated rebuild](verify_logs/clean_rebuild.json) matched 19/19 members, the entire submission ZIP and the source ZIP. The source kit compiles fixed text schedules from affine products, linear updates and erasure polynomials. It contains no KMBs or native binaries. The schedule search and numerical training are outside the rebuild.

## SHA-256

~~~text
a8f13645d39f68d8d6ed7f0a90e0c00762c923272acabcabf00d90827cef0166  release/best.zip
5421046cc15045e145ef6152787def4c960ec7186b57696bb3bc282ae8323da4  source.zip
0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d  dfthcsos/verify.py
2fde9c363cc27a685eda5a0419f4bb80a9ba76b0546bcf916052f93a6312f87e  Google submission identity
6660cf1c3a64d7f344c47a9956a09e4af5541077c9e28619c6c7dd23c6d917a7  submission.npz
a59f5f3f858b404e4f29ee8cc154f0e7dd2790397bc41f361b0e50274dcf9192  raw angle words
f5c98b0cb62e4e810e6972c8a3e8162f3d5f2fc86f17cb2951f51377938d19a5  #144 best.zip
~~~
