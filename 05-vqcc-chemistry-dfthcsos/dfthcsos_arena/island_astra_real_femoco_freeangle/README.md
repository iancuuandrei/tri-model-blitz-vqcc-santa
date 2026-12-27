# Real FeMoCo · DFTHC-SOS

**PASS · 2,148,234,264.5027394 · 1.562027× improvement over the official sample.** The best verified directory is [`submission_quad/`](submission_quad/). Its score is 35.981% lower. The requested 2× to 3× improvement was not reached.

[Download the verified benchmark directory](dfthcsos_verified.zip) · 26 files under `dfthcsos/`. The archive contains only this benchmark and was read back against the verified file hashes.

Each result was measured by the supplied unmodified Google verifier on the official FeMoCo76o113e FCIDUMP and fixed shifts. Each used the default salt and 64 shots at each of 3,976 addresses, with forward and reverse checks. These are local benchmark scores. No entry was uploaded to Kaggle.

| Design | C | J | Circuits | ANGLES T, both passes | Total T | Total Q | Peak ANGLE Q | Z_POW | Score | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Google sample | 60 | 8 | 10 | 79,480 | 93,237 | 730 | 119 | 0 | 3,355,599,588.3155375 | 1.000000× |
| Paired | 32 | 5 | 15 | 65,896 | 75,601 | 694 | 128 | 0 | 2,519,076,424.1849337 | 1.332075× |
| Four faces | 32 | 3 | 25 | 57,250 | 66,955 | 670 | 128 | 0 | 2,148,234,264.5027394 | 1.562027× |

| Design | One-body error (Ha) | Two-body error (Ha) | Λ | E_gap (Ha) | λ_eff |
|---|---:|---:|---:|---:|---:|
| Google sample | 0.003185195032 | 0.018639570631 | 308.455939733094 | 3.965477244292 | 49.301369250574 |
| Paired | 0.009029980615 | 0.019527291612 | 296.303918146150 | 3.915800025778 | 48.012501401067 |
| Four faces | 0.009103844200 | 0.019065968578 | 294.775478218758 | 3.915800021485 | 47.887682738635 |

The winning residuals have 10.8962 mHa and 0.9340 mHa of slack. The SOS gap is 0.9020 mHa above the strict floor. The 128-qubit cap applies to each ANGLE circuit. The score includes state preparation in its total qubit count.

## What changed

The original dense sample had five unreachable two-body angles when decoded on the exact quarter-turn grid. Retaining 65 groups of 60 leaves, we used nonuniform copy projection, fixed-grid proximal refitting, orthogonal copy rotations and offset optimization. The unmodified verifier evaluates both full coefficient residuals.

The best fit starts from 1,510 retained copy modes, with 11 to 32 per group before refinement. The Gray tour moved 3,201 rows and reduced its Hamming cost from 1,639,924 to 1,590,102. 158 angles were free and 140 words changed during completion.

The main savings come from shared low bits across four addresses and from a phase-corrected lookup using five scratch wires for the monomial traversal. Each three-word circuit costs 1,145 unconditional Toffolis. The independent audit checked every selection value, symbolic target dependence and each measurement phase coefficient. The official simulator then checked the compiled binaries.

[Methods and reproduction commands](METHODS.md) · [Full results and file hashes](results_real_femoco_freeangle.json) · [Apache-2.0 license](LICENSE)

## Verification receipts

The canonical submission hashes below cover the ordered circuit binaries and the six NPY entries consumed by the verifier.

| Design | Official JSON | Canonical SHA-256 |
|---|---|---|
| Google sample | [PASS](baseline.json) | `276d464ff14da828b6b33e8487d99975494cbdf0c3cb2bd37dd3c3ddc4002695` |
| Paired | [PASS](verified.json) | `6969721a93744031961c81a7bb19ee3156cec5a7a3c9c6bab0404fe7e10991d0` |
| Four faces | [PASS](verified_quad.json) | `5306257c7f6fd3d95e48513b8eec078cab5af8a047ae21b3e0c86fc57c376afe` |

### Official sources and winning files

| File | SHA-256 |
|---|---|
| `dfthcsos_verified.zip` | `e7b898167b2cdf53732f15f7e2f96bb63c1b65e9767fc1c0373ea7ac6301b2ce` |
| `verify.py` | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| `SCORING_README.md` | `c2228569f96e58e118419bc32be2be9e33d6abffb8117cb0b91e1fc25b2a0230` |
| `FeMoCo76o113e.fixed_shifts.npz` | `7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87` |
| `FeMoCo76o113e.fcidump` | `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd` |
| `scoreinfra/__init__.py` | `be90e0d503d5c20dcac0102af638b9a4ccad0341daa5baa5d49216a259e4516f` |
| `scoreinfra/circuits.py` | `fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c` |
| `scoreinfra/costs_prepare.py` | `7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da` |
| `scoreinfra/dfthc_math.py` | `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8` |
| `scoreinfra/reference.py` | `a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39` |
| `kickmix.so` | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |
| `angle_k_0.kmb` | `3c73fea527da4a7e995cd3d8bacf4745f8a89bcdf934302baea08cd2c9b1aed7` |
| `angle_k_1.kmb` | `023b3cb1ff46f65a300d8076b5e4b256ec2bfa4d80d94b2be82d4b65cff2f06c` |
| `angle_k_2.kmb` | `53dea3b4e1a2da8b2412c655a2241c7d3a51f60a238e8c7be081b1f4a5d7d39f` |
| `angle_k_3.kmb` | `15cc26fabd11029e587fecb88fca6ef02d03b1ea6548b1900d3e519aa175dece` |
| `angle_k_4.kmb` | `c0afe9f6dd28d89a9be71794d2151abf2921a2079c3bd3ee33251d922a56e0b6` |
| `angle_k_5.kmb` | `12b40b5ae28f8379a152325a7fac46275a2b9ba5d9586fbe00643233e3f8a50d` |
| `angle_k_6.kmb` | `e1409f5878aac8a4f4eb73f683f5b845c813b7d1e3af0a1ce6fa07b681b69a36` |
| `angle_k_7.kmb` | `9b9696f47434434bc47d36e52a01dd9d0624a1f6c45e66a9a9a71cc4c968c174` |
| `angle_k_8.kmb` | `5be73da1d1c9cb42a6a95aae1f9f5f8d2207ddb24ab5527cf83059d77d6c4431` |
| `angle_k_9.kmb` | `af70f47207848459892dd2d51786d52f320dc866cc5abb996d91d61f85d9f0f5` |
| `angle_k_10.kmb` | `010cbc35f93de1533e3e9c2c085c4dafd8736a203812213b9a54fd520a54f89e` |
| `angle_k_11.kmb` | `ab2d9d060752ab0bc705ded680b2bb940a78354c58dc1fc3651286b92bb6feb4` |
| `angle_k_12.kmb` | `276b113cc6014291a12b1410155a99fcf30c6a0fa3f15b57000467c4077a9912` |
| `angle_k_13.kmb` | `388bac5fcd6fae6dbfb78045ecec2dce99e7ea09285bfdd37fe7cd1b0d03f796` |
| `angle_k_14.kmb` | `229c91e148156e2ba05b2f4455670341576a816a10a0edca7a252f2c19175b25` |
| `angle_k_15.kmb` | `7c0e5217cc2abbe46fb220d26cc9b2c24b9ea6b5bc5b644be9f64742d3e89cac` |
| `angle_k_16.kmb` | `ca6810fb67ab33b99b1343c517c5ec0b790ca8fb9326ea5d577d93641f49eb41` |
| `angle_k_17.kmb` | `7296718d0de49bf9ae7243696c597a990006021e6d3a495581ddce63e7676a09` |
| `angle_k_18.kmb` | `c1a62c0e56848faa892032a074bf03ffbff3fd690102d3c291c49b4aa51af046` |
| `angle_k_19.kmb` | `4f5e32bddc3732bd630bc94660b7960c2ddd66cdac48cdbf20e0faf51f72f538` |
| `angle_k_20.kmb` | `aa8ca4ee99e5798b19ebd479707a8cf2391a272750deba32fed0ac26908cfa35` |
| `angle_k_21.kmb` | `a095b9ae42bd7a57f25040f89fb34479845293010d3f11f2df0d0e5c126ea165` |
| `angle_k_22.kmb` | `d95391dd25169fb9cb5df8c85393b4d09e31876ab07319d14089bd0e213c70f5` |
| `angle_k_23.kmb` | `aad5216b760b294fe8966c928725fc875eb5ee966797162fe1426852e7eb8793` |
| `angle_k_24.kmb` | `8b6270b7f3ca8dc1a233982ad64859f4ff94550f804956c022c25992df65f2bc` |
| `submission.npz` | `75a9bf08133580dd88f2da354c425e5f5884c5629475d7cd68ea7fb6fdae9b28` |
