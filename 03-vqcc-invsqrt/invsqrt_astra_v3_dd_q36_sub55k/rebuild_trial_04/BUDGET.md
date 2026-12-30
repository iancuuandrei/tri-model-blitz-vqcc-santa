# Q36 cost check

The verified circuit missed the score target. With its six direct T-like gates and fitted 32 rotations, the cost outside the Toffoli count is 234.620233 Toffoli equivalents. At 36 qubits this leaves the following budgets.

| Score | Maximum expected Toffolis |
|---:|---:|
| 58,597.44 | 1,393.0864 |
| 55,500 | 1,307.0464 |
| 55,000 | 1,293.1575 |

I reran the gate accountant with H1, both flag folds and every generated MAIN and END Boolean program body assigned zero cost. The existing adder and router implementations still emit their control and measurement scaffolding. This isolates what further Boolean synthesis can change if the scaffold stays fixed. These counterfactual rows are not functional circuits.

| DIV1 precision | y6 in reverse sweep | Front end | MAIN | END | Subtotal |
|---|---|---:|---:|---:|---:|
| 4 | Retired | 714.5 | 431.375 | 185.5 | 1,331.375 |
| 5 | Retired | 741.0 | 431.375 | 185.5 | 1,357.875 |
| 4 | Retained | 714.5 | 453.750 | 185.5 | 1,353.750 |
| 5 | Retained | 741.0 | 453.750 | 185.5 | 1,380.250 |

Even in the first accounting row, 55,500 requires another 24.329 Toffolis of savings before including a correction or any Boolean program. This conclusion applies to the measured code paths. Other routing, arithmetic or postprocessing could change those counts.

In the actual candidate, the front end with flag processing, MAIN and END total 1,621.75. H1 with f9 recovery adds 2,233.5. Of that amount, the forward low correction and offset cost 369, and the forward carry routines cost 360. The remaining 1,504.5 are charged to the reverse sweep, including measurement debt repayment. Further work should target those carry and offset computations as well as the fixed arithmetic.

The reproducible accounting is in fixed_cost_audit.py and evidence/fixed_cost.json. The raw candidate stage receipt is d3.stages.json. The final clean-up preserved the Toffoli count and removed 6,555 instructions.
