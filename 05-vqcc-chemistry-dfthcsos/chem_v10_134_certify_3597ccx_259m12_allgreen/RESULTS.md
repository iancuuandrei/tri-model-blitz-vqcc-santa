# Astra 134 · FeMoCo76o113e DF-THC-SOS

**CERTIFIED · 3/3 PASS at 259,119,820.10** using the unmodified Google verifier locally in Ubuntu WSL. All three salts returned **259,119,820.09587416** with **3,597 CCX/pass**, **405 qubits** and **13,633 Toffolis per walk**. No upload or leaderboard run took place.

The full-precision reduction from #100 (259,432,880.4229087) is **313,060.32703454** points, or **313,060.33** rounded once. Subtracting the two displayed scores gives 313,060.32.

[Submission](release/best.zip) · [Apache-2.0 source](source.zip) · [Reproduction](REPRODUCE.md) · [Summary](verify_logs/summary.json) · [Checksums](SHA256SUMS.txt)

## CERTIFIED · Official runs

| Salt | Result | Exit | Shots | Errors | Exact score | Peak KiB | Peak MiB | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `""` | [PASS](verify_logs/salt0.json) | 0 | 94,272 | [0](verify_logs/salt0.stderr.txt) | 259,119,820.09587416 | [925,764](verify_logs/salt0.time.txt) | 904.066406 | 1:16.89 |
| `"allgreen134-A"` | [PASS](verify_logs/salt1.json) | 0 | 94,272 | [0](verify_logs/salt1.stderr.txt) | 259,119,820.09587416 | [924,740](verify_logs/salt1.time.txt) | 903.066406 | 0:48.99 |
| `"allgreen134-B"` | [PASS](verify_logs/salt2.json) | 0 | 94,272 | [0](verify_logs/salt2.stderr.txt) | 259,119,820.09587416 | [925,308](verify_logs/salt2.time.txt) | 903.621094 | 0:42.37 |

**282,816 verified shots** across three distinct derived seeds, 64 shots per address per run. Each process exited successfully with empty stderr. Scores and costs had zero standard deviation. The three stdout files were byte-identical.

GNU time measured a maximum of **925,764 KiB (904.066406 MiB)**, leaving 57,276 KiB below 960 MiB. The [serial log](verify_logs/serial.tsv) and [environment](verify_logs/affinity.txt) record CPU affinity, single-thread numerical libraries and the private 912 MiB cgroup memory ceiling. All 29 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) hashes match.

**Chemistry** used #129 `lower.npz` unchanged. The one-body error was 19.946549798189692 mHa and the two-body error was 19.999769651504417 mHa, leaving 0.000230348495583 mHa on the tighter bound. The fallback was unused. The gap was 3.9149120500005665 Ha, Λ was 283.24878540218026 and effective λ was 46.93039132458625.

The walk costs 335 + 4,154 + 1,950 + 2 × 3,597 = 13,633 Toffolis. The 118 persistent and 287 temporary qubits total 405. The score equals effective λ × 13,633 × 405.

## VERIFIED · Windows CPU and reproducibility

- The [independent ZIP audit](verify_logs/independent_zip_audit.json) proved both directions on all 1,473 legal addresses from clean scratch for each of 15 loaders. All 44,190 directed transitions passed with zero selection, word, phase or scratch errors across every measurement outcome. The involution claim covers these reachable boundary states.
- All 315 symbolic mutations and 30 additional symbolic point faults were rejected. [Native Kickmix tests](verify_logs/native_faults.json) separately rejected 30 faults confined to address 1,472, one phase and one selection fault per loader.
- The [isolated rebuild](verify_logs/clean_rebuild.json) extracted only the 33 source members into a fresh directory, rebuilt the native libraries and regenerated every KMB. Direct comparison matched **19/19 members**, the full submission ZIP and the source archive. All eight NPY streams, the whole NPZ and the standalone tree matched the input. The supplied numerical fit is the starting point.
- [Provenance](verify_logs/lineage.json) records the reconstruction of #131’s B0 schedule from the winning witness. The source stores search offsets and four quadratic directions. It synthesizes the gates without prebuilt circuits. B0 uses strict XOR, four initial stalls and zero terminal bridges. #125’s GL(11,2) maps use only X and CX around B10, B12 and B14. #100 supplies the remaining eleven schedules.

## VERIFIED · Loader costs and SHA-256

All loaders use 128 qubits, zero Z_POW and zero conditional CCZ. The [build log](verify_logs/build.json) records the component counts and [preflight](verify_logs/preflight.json) pins each original KMB.

| Batch | Low | High | Writes | CCX | HMR | Gates | KMB SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| B0 | 4 | 179 | 96 | 279 | 183 | 66,725 | `0da753d35e74200daf28406e2341aa9c64e6a8517133a87f192870d20d52392c` |
| B1 | 4 | 170 | 96 | 270 | 174 | 65,865 | `495b890956b900fd4b04c26b06d45f593325f37dc937d8e3e5e3e2f6aca33604` |
| B2 | 4 | 170 | 96 | 270 | 174 | 66,022 | `af916ce77cd4e25a290a0b138a48237e29bdbd3c4fd7a784a759e6e5c7b1157f` |
| B3 | 4 | 170 | 96 | 270 | 174 | 65,921 | `fd84e22d4130a4f2815132e29053db4db8ee5dd0c3f69770e2b51899d82f61c7` |
| B4 | 11 | 79 | 135 | 225 | 90 | 42,737 | `b0c7ab5568e38131bddf122e675764108b133a18059029573f5212ad7a453c43` |
| B5 | 11 | 79 | 135 | 225 | 90 | 42,488 | `460b0a6e899188cd09eb74688f52643dc47aeeb9087bda4c68fb5193bf03209e` |
| B6 | 4 | 170 | 96 | 270 | 174 | 65,753 | `a80d30ee3c5630e029fa5db0ce09acbedb492c8903a155f3dfe6f9ffd7442005` |
| B7 | 11 | 79 | 135 | 225 | 90 | 42,319 | `c8df618c553822a54a9991ba29a84d1ee97476b9d3372c8c001bc1a095b5c012` |
| B8 | 11 | 79 | 135 | 225 | 90 | 42,556 | `02f41a44a242e4826b53d382c04dd4515c54c9131eb9cffa54b131c54ce9b6aa` |
| B9 | 4 | 170 | 96 | 270 | 174 | 66,287 | `dedbba249a113f2a75a93b9055486ec030b1e13d9b7429a8fc099dea60ec0c01` |
| B10 | 8 | 79 | 89 | 176 | 87 | 32,657 | `c3d31a1cb69dbeec4676ebf4e098546f08cc706ae65689c51b51ef6cf90d9541` |
| B11 | 4 | 170 | 96 | 270 | 174 | 66,115 | `c86879601f6a835a9e556e64fcc27278eb4d49fe021807dd41bd9b01c5a5f78e` |
| B12 | 8 | 79 | 89 | 176 | 87 | 32,603 | `d5ebf81410ea873d952884f30c423eae09cccca29eeadfbb59dce9d6532cac8d` |
| B13 | 4 | 170 | 96 | 270 | 174 | 66,044 | `bdeef6bd2c1bd8878dd60deb215559633b8ee4ce4f8673001c910d237e6a845e` |
| B14 | 8 | 79 | 89 | 176 | 87 | 32,550 | `73eb8136c503d2b77268ca3c8ec8dc74e43ca72c8552a39fd2ecfdbf404194cb` |
| **Pass** | **100** | **1,922** | **1,575** | **3,597** | **2,022** | **796,642** | |

## VERIFIED · Package and input SHA-256

The [manifest](SHA256SUMS.txt) covers every local file except itself. The [preflight receipt](verify_logs/preflight.json) includes the upstream compiler hashes.

~~~text
6e5caf193e4a0e3d25ab1fbdc64d62c21efa6cebd4d63f54f4725bb3f3d39d67  release/best.zip
b46419d02c310348bf2636f63d4866bdce308ea2536c9de3a7d69524e9ff0dbb  source.zip
2fe5b14cc22b2f6f7e7dc8afe2dd04cf268dbe0411bd48c641077aef5303eaa0  Google submission identity
f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc  lower.npz = submission.npz
a008611e1a5852735375973c4d98105c8f3744dc271f2db1bb7bda57d7b9f412  fixed2.npz (unused)
b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd  angle_words (raw uint8)
313d7e1de5b5637d84ded91018e750f0d5d4e340e7d1206de580ade30e8b02a3  tree_edges.npy
cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30  LICENSE
f2c364a6c70e48d77383f3c53ae1d2f4f2feac18c4fcf72eb4b86f376699d9b9  NOTICE
36a94d0af48dc1a0969daa3e7ac74d3ab04cf2ce0e40653f32c1ced46a4db84e  submission.npz/U.npy
493455168533aebd35953782658bccbc416590fb79129bc91ef40b53889fbc6d  submission.npz/W.npy
7d330c793cc3f69fa3e8fde6fb92fb0beb228b988263c87a129b482d1b5cc6e5  submission.npz/H1_I.npy
0a26cdf970aff4855b91fd07e3eae0f9694a53027adff322e0d7d47a0b923a2f  submission.npz/H2_I.npy
36ccc4a1c76660ca82a2ba2c6dc6802e8f26b8bf5dbcbc610479e9ba8279f11b  submission.npz/Hsym_lower.npy
313d7e1de5b5637d84ded91018e750f0d5d4e340e7d1206de580ade30e8b02a3  submission.npz/tree_edges.npy
393b7c4b8955f3c83f0e9da4567f0c8c938d4449c4a60228b4ad2c06f0a71d8e  submission.npz/angle_words.npy
bf829c4710025ea559002e4a00d3d062c0ff73f046ff4419e374d3656ce1c1c3  submission.npz/brot.npy
e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd  dfthcsos/FeMoCo76o113e.fcidump
7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87  dfthcsos/FeMoCo76o113e.fixed_shifts.npz
81915e324cc0cade67f52a54b7a51991fd96abaea94d1f8a4d423dae20e57348  dfthcsos/__init__.py
be90e0d503d5c20dcac0102af638b9a4ccad0341daa5baa5d49216a259e4516f  dfthcsos/scoreinfra/__init__.py
fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c  dfthcsos/scoreinfra/circuits.py
7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da  dfthcsos/scoreinfra/costs_prepare.py
ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8  dfthcsos/scoreinfra/dfthc_math.py
a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39  dfthcsos/scoreinfra/reference.py
0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d  dfthcsos/verify.py
cf84657d91fb53d7558872ac64969dd5ad88d0bf7fdd8ae5f7e00b8c95fdf4cc  Kickmix/Windows
3f505732bb3a6427079ef8e2ba9f51bc22a986d3bf02a364f6c033eefd3c37d2  Kickmix/WSL
~~~
