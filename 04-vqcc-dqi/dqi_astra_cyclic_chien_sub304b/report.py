# SPDX-License-Identifier: Apache-2.0
"""Format the verified results without rounding the machine-readable evidence."""
from pathlib import Path
import math,json
here=Path(__file__).resolve().parent
result=json.loads((here/'results.json').read_text())
off,eng,h=result['official'],result['engine'],result['baseline']
s=off['same_mask_chien']
t=eng['same_mask_chien']
def trials(a):
    return f"{a['value_errors']} value and {a['phase_errors']} phase errors in {a['verified_shots']:,} shots"
lines=[]
for d in result['draws']:
    salt=d['salt'] or 'default'
    lines.append(f"| {d['provider']} | {salt} | {d['value_errors']} | {d['phase_errors']} | {d['scan']:.8f} | {d['T']:.8f} | {d['score']:,} |")
assert result['unique_shots']==512000 and off['passes']==3 and eng['passes']==5
table='\n'.join(lines)
cost=off['mean_cost']
metric=off['mean_cost']/off['mean_T']
q=off['mean_T']-304332000000/metric
a=result['peak_bytes']
message=f"""# DQI verification at 889 qubits

The unmodified Google verifier passed all three salts with {trials(off)}. The five engine salts passed with {trials(eng)}. They share the first three sets of shots. The total is 512,000 distinct full-draw samples. The separate 4,096-shot native smoke test is excluded.

The mean official score is **{cost:,}**. The circuit improved the supplied #18 mean by {-h['change_cost']/1e9:.9f} billion and remains {h['cost_above_reference']/1e9:.9f} billion above the supplied 304.332 billion comparison point. At this width and zero failures, passing that comparison point requires another {q:,.3f} charged gates per shot on average. No leaderboard submission was made.

| Verification | Draws | Mean charged gates | Mean Chien | Mean score |
|---|---:|---:|---:|---:|
| Google | 3 | {off['mean_T']:.10f} | {s['mean_new']:.10f} | {cost:,} |
| kickmix-engine 0.6.0 | 5 | {eng['mean_T']:.10f} | {t['mean_new']:.10f} | {eng['mean_cost']:,} |

Each draw uses 102,400 shots. Each score is computed separately with the official confidence bound. The two simulators agree on shot counts, errors, score, gate counts and reaction depth for each shared salt.

| Provider | Salt | Value errors | Phase errors | Chien | Mean charged gates | Score |
|---|---|---:|---:|---:|---:|---:|
{table}

## Where the savings came from

The implemented scan packs 241 independent checks into 14 live parity wires, versus 227 in the previous schedule. The 241-check schedule is optimal for the supplied additive order in the interval model. The best global permutation is unresolved. The direct cyclic order packed 84, and the best tested subgroup order packed 182. Six GF(4) norm rows recovered rank 12,416 and packed the same 241 checks at this width.

On the official draws, {s['active_total']:,} predictions were used, averaging {s['mean_active']:.8f} per shot. The inactive-mask pivot change admitted {s['admitted_zero_masks']:,} zero masks from {s['zero_masks']:,} total. On exactly these masks, the original 11-gate bypass would charge {s['mean_original']:.8f} gates per shot. The new scan charges {s['mean_new']:.8f}, a saving of **{s['mean_saved']:.8f}**. The five-salt saving is {t['mean_saved']:.8f}. These are reconstructed from the measured CCX, CCZ and HMR counts after independently replaying non-scan guards. The formulas and width proof are in METHOD.md and LIMITS.md.

The 1,500 to 5,000 Chien target was missed. For the given fixed six norm rows, an order-independent upper bound is 325 saved gates with 14 parity bits. Even an optimistic 25-wire predictor is bounded by 534 in that model. A zero-error 900-qubit candidate would need fewer than 312,979 total gates for 302 billion. A wider circuit was not submitted for verification.

The overall reduction against the three earlier #18 receipts is {-h['change_T']:.9f} gates. It includes the combined converter and terminal passes, the extra early carry release and the return-phase implementation. Outside Chien the measured reduction was {(-h['change_T']-44217.837239583336+s['mean_new']):.6f} gates. The three favorable stage deltas alone omit the work moved into extraction and the second wide inversion. These two circuit digests induce different sampled inputs, unlike the same-mask Chien comparison.

## Artifact integrity

The released circuit is {result['circuit_bytes']:,} bytes with {result['num_ops']:,} instructions, {result['static_T']:,} static charged gates, peak Q = 889 and reaction depth {result['reaction_depth']:,}. The comparator pass removed 3,288,600 classical instructions. The archive was freshly extracted and built. All five compiler checkpoint digests agreed. A byte comparison over the full circuit succeeded. Rebuild inputs and optional searches are included with the Apache-2.0 source and upstream notices, including the attribution for a CC BY 4.0 mathematical seed. The official Google files are external runtime dependencies.

| Resource | Peak bytes | Limit |
|---|---:|---:|
| Native simulator | {a['native']:,} | 2.5 GiB |
| Engine scope | {a['engine']:,} | 3.5 GiB |
| Google scope | {a['official']:,} | 3.5 GiB |

Google verification used two workers, serial salts, a 3,520 MiB cgroup ceiling and the #18 file-backed C++ allocator. The binary and verifier were hash checked. The verifier and extension were unmodified. The combined WSL log has a partially overwritten prefix where allocator diagnostics and standard output shared the file. The individual JSON receipts are intact and are the basis for the reported counts. The samples provide evidence under the official distribution. Rare exceptions in the inherited decoder remain possible.

| File | SHA-256 |
|---|---|
| dqi.kmb | {result['sha256']} |
| source.zip | {result['source_zip_sha256']} |

The evidence archive includes the raw draw records, scan accounting, stage tables, build checks and search measurements. The optional dynamic.py diagnostic runs from the build directory with its receipts and the Rust compiler installed. The standalone checksum list also covers the evidence archive.
"""
(here/'RESULTS.md').write_text(message,encoding='utf-8')
print(message[:1240])

