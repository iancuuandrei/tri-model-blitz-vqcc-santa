"""Write the short experiment report from the actual receipts."""
from pathlib import Path
import json

def make():
    d=json.loads(Path('results_sparseframe.json').read_text())
    rows=[d[k] for k in ('primary','lower_score_alternate','nine_bit_precision_test') if d[k]]
    labels=['10 bits, tighter error','10 bits, lower score','9 bits, split projectors']
    text=['# FeMoCo76o113e · sparse frames and quantized projectors','',
          f'**{len(rows)} local PASS receipts. The 25× target was missed.** The lowest verified score is '
          f"**{d['best_verified_score']:,.0f}** ({rows[1]['score_ratio']:.4f}× against the supplied Google sample). "
          'The designated submission also meets the tighter 0.0185 Ha two-body target. No entry was uploaded.','',
          'Each 10-bit version shares four pairs of rows across groups. Median support is all 76 orbitals. '
          'The main saving comes from a 994-address Boolean lookup that supplies four rows at a time. '
          'It cuts the angle cost from 79,480 to 55,850 Toffolis, still above the 2,500–5,000 goal.','',
          '| Design | Score ↓ | Ratio | ANGLE T | Total T | Peak ANGLE Q | Total Q | Shots |',
          '|---|---:|---:|---:|---:|---:|---:|---:|',
          '| Google sample | 3,355,599,588 | 1.0000× | 79,480 | 93,237 | 119 | 730 | 254,464 |']
    for label,rec in zip(labels,rows):
        x=rec['official'];r=x['resources']
        text.append(f"| [{label}]({rec['directory']}/) | {x['score']:,.0f} | {rec['score_ratio']:.4f}× | {r['angles_toffoli']:,.0f} | {x['toffoli_count']:,.0f} | {r['angles_qubits']} | {x['num_qubits']} | {x['verified_shots']:,} |")
    text+=['','| Receipt | (R,B,C) | ε₁ in Ha | ε₂ in Ha | Λ | Gap in Ha | λ_eff | Files |',
           '|---|---|---:|---:|---:|---:|---:|---|']
    for label,rec in zip(labels,rows):
        m=rec['official']['metrics']
        text.append(f"| [{label}]({rec['receipt']}) | {tuple(rec['shape'])} | {m['error_1']:.9f} | {m['error_2']:.9f} | {m['Lambda']:.6f} | {m['E_gap']:.6f} | {m['lambda_eff']:.6f} | [ZIP]({rec['zip']['file']}) |")
    text+=['',
          'All new submissions used the unmodified official verifier, the packaged 128,128,348-byte FCIDUMP and fixed shifts, 64 shots per address, 25 circuits, J=3 and zero Z_POW instructions. The 128-wire cap applies to each ANGLE circuit. Total Q includes shared and persistent state-preparation work. The ratio compares resource scores. The reference score comes from an existing local run of the Google sample.','',
          '## What worked','',
          '- The primary fit starts from the official sample. It uses projected integer moves, shared orbitals, a damped weight refit, copy rotations and a final offset fit. The lower-score alternate starts from the earlier local 10-bit solution. The alternate has just 0.00005314 Ha of two-body margin.',
          '- At fixed width, reducing the angle precision to nine bits left 0.0221015 Ha after the second refit. Splitting each projector between two neighboring grid points canceled first-order rounding error. It passed but nearly doubled the row count, increasing the score. The four-way eight-bit control reached 0.0122464 and 0.0191006 Ha with gap 3.942155 Ha. That control has full cached residuals and symbolic circuit checks only.',
          '- For the 3,976-row 10-bit table, the modeled ANGLE counts were 88,650 for J=1, **55,850 for J=3**, and 63,120 for J=5. J=15 needs 162 public wires. J=3 is the best of these lookup designs. The official receipts price the selected J.','',
          '## What failed and what is excluded','',
          '- The pair spectrum needs at least 290 modes. Rank 280 misses by construction. The four suggested small triples also fail the rank bound. At B≤9 a trace inequality alone rules out 0.020 Ha.',
          '- Exhaustive enumeration with RBC≤8,192 retained 12,612 shapes after the pair-rank and B gates. Realignment removed 1,416 and the common-span inequality removed another 718. The remaining 10,478 include 533 at RBC≤4,096. Shape (58,12,5) had the lowest remaining cost estimate with free angles. A 120-step continuous fit reached only 1.48888 Ha.',
          '- The pure THC fit at (1,436,320) ended at 0.65050 Ha. The continuous (5,60,60) and (80,12,4) controls reached 1.23385 and 1.68487 Ha. These local fits do not prove that the shapes are infeasible.',
          '- Hard thresholding was tested for every k from 4 through 16. At k=12 the measured free-edge fraction was 41.9% on the magnitude-correlation MST and 49.4% on the balanced tree. The full error was 1.20711 Ha. The best tested support size was k=16 at 1.02990 Ha. A 2,048-entry global Lloyd dictionary gave 0.57181 Ha.',
          '- The fixed shifts imply λ_eff > 46.78617. Combining this with the rank and PREPARE bounds gives a 43.18 million score floor for all brot≥7, excluding 80×. Pure R=1 in the requested box costs at least 141.95 million even if angles are free. The other regimes still leave 25× open.','',
          '## Evidence and reproduction','',
          '[Derivations and optimizer](METHODS.md) · [Run instructions and input provenance](REPRODUCE.md) · [Machine-readable results](results_sparseframe.json) · [Tests](tests/test_sparseframe.py)','',
          'The [15,328 shape and precision settings](shape_costs.csv) contain ordinary unary counts. [Independent bounds](resource_bounds.csv) assume free angles. [Low-RBC enumeration](low_rbc.csv) covers every shape surviving the first two necessary conditions. [Frame trials](frame_probes.json), [integer trajectories](quantized.json), [projector splitting](lift.json) and [codebook refits](fit.json) record the rejected controls as well as improvements.','',
          'The best verified score remains more than 15 times the 130 million target.']
    if not d['nine_bit_precision_test']:
        text=[line.replace('It passed but nearly doubled the row count, increasing the score.','It met the cached numerical thresholds and nearly doubled the row count. The official check is pending.') for line in text]
    Path('README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':make()
