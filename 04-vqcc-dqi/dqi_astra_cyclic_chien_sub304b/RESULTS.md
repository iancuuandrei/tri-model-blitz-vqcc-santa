# DQI verification at 889 qubits

The unmodified Google verifier passed all three salts with 0 value and 0 phase errors in 307,200 shots. The five engine salts passed with 0 value and 0 phase errors in 512,000 shots. They share the first three sets of shots. The total is 512,000 distinct full-draw samples. The separate 4,096-shot native smoke test is excluded.

The mean official score is **309,052,676,722.35535**. The circuit improved the supplied #18 mean by 0.815145265 billion and remains 4.720676722 billion above the supplied 304.332 billion comparison point. At this width and zero failures, passing that comparison point requires another 5,014.112 charged gates per shot on average. No leaderboard submission was made.

| Verification | Draws | Mean charged gates | Mean Chien | Mean score |
|---|---:|---:|---:|---:|
| Google | 3 | 328263.2452441406 | 43983.9739127604 | 309,052,676,722.35535 |
| kickmix-engine 0.6.0 | 5 | 328263.2730625000 | 43983.9687519531 | 309,052,702,912.7332 |

Each draw uses 102,400 shots. Each score is computed separately with the official confidence bound. The two simulators agree on shot counts, errors, score, gate counts and reaction depth for each shared salt.

| Provider | Salt | Value errors | Phase errors | Chien | Mean charged gates | Score |
|---|---|---:|---:|---:|---:|---:|
| engine | default | 0 | 0 | 43983.98348633 | 328263.15017578 | 309,052,587,217.5711 |
| engine | cyclic-889-A | 0 | 0 | 43983.97282227 | 328263.25245117 | 309,052,683,507.61786 |
| engine | cyclic-889-B | 0 | 0 | 43983.96542969 | 328263.33310547 | 309,052,759,441.8771 |
| engine | cyclic-889-C | 0 | 0 | 43983.95894531 | 328263.29484375 | 309,052,723,419.30444 |
| engine | cyclic-889-D | 0 | 0 | 43983.96307617 | 328263.33473633 | 309,052,760,977.29553 |
| official | default | 0 | 0 | 43983.98348633 | 328263.15017578 | 309,052,587,217.5711 |
| official | cyclic-889-A | 0 | 0 | 43983.97282227 | 328263.25245117 | 309,052,683,507.61786 |
| official | cyclic-889-B | 0 | 0 | 43983.96542969 | 328263.33310547 | 309,052,759,441.8771 |

## Where the savings came from

The implemented scan packs 241 independent checks into 14 live parity wires, versus 227 in the previous schedule. The 241-check schedule is optimal for the supplied additive order in the interval model. The best global permutation is unresolved. The direct cyclic order packed 84, and the best tested subgroup order packed 182. Six GF(4) norm rows recovered rank 12,416 and packed the same 241 checks at this width.

On the official draws, 72,205,891 predictions were used, averaging 235.04521810 per shot. The inactive-mask pivot change admitted 1,829,309 zero masks from 1,903,493 total. On exactly these masks, the original 11-gate bypass would charge 44217.84107096 gates per shot. The new scan charges 43983.97391276, a saving of **233.86715820**. The five-salt saving is 233.86710547. These are reconstructed from the measured CCX, CCZ and HMR counts after independently replaying non-scan guards. The formulas and width proof are in METHOD.md and LIMITS.md.

The 1,500 to 5,000 Chien target was missed. For the given fixed six norm rows, an order-independent upper bound is 325 saved gates with 14 parity bits. Even an optimistic 25-wire predictor is bounded by 534 in that model. A zero-error 900-qubit candidate would need fewer than 312,979 total gates for 302 billion. A wider circuit was not submitted for verification.

The overall reduction against the three earlier #18 receipts is 865.814309896 gates. It includes the combined converter and terminal passes, the extra early carry release and the return-phase implementation. Outside Chien the measured reduction was 631.950983 gates. The three favorable stage deltas alone omit the work moved into extraction and the second wide inversion. These two circuit digests induce different sampled inputs, unlike the same-mask Chien comparison.

## Artifact integrity

The released circuit is 591,065,167 bytes with 66,889,216 instructions, 329,357 static charged gates, peak Q = 889 and reaction depth 22,862. The comparator pass removed 3,288,600 classical instructions. The archive was freshly extracted and built. All five compiler checkpoint digests agreed. A byte comparison over the full circuit succeeded. Rebuild inputs and optional searches are included with the Apache-2.0 source and upstream notices, including the attribution for a CC BY 4.0 mathematical seed. The official Google files are external runtime dependencies.

| Resource | Peak bytes | Limit |
|---|---:|---:|
| Native simulator | 634,408,960 | 2.5 GiB |
| Engine scope | 1,225,920,512 | 3.5 GiB |
| Google scope | 2,751,827,968 | 3.5 GiB |

Google verification used two workers, serial salts, a 3,520 MiB cgroup ceiling and the #18 file-backed C++ allocator. The binary and verifier were hash checked. The verifier and extension were unmodified. The combined WSL log has a partially overwritten prefix where allocator diagnostics and standard output shared the file. The individual JSON receipts are intact and are the basis for the reported counts. The samples provide evidence under the official distribution. Rare exceptions in the inherited decoder remain possible.

| File | SHA-256 |
|---|---|
| dqi.kmb | c2fa97447f477c039c9fc81b1e781e3efa4c06aeb4b48a96c8dbd8e8616ce117 |
| source.zip | 805bddde1742a540fdbe0e8b007470b45088c016345e92ecf40c499c6c1702e8 |

The evidence archive includes the raw draw records, scan accounting, stage tables, build checks and search measurements. The optional dynamic.py diagnostic runs from the build directory with its receipts and the Rust compiler installed. The standalone checksum list also covers the evidence archive.
