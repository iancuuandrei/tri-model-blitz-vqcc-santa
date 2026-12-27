# Q36 DD inverse square root circuit

## Result and limits

This is a research candidate for the inverse square root task with n_p = 10. Its score exceeds both 55,500 and the supplied comparison score of 58,597.44. The generator uses the V3 division, MAIN and END designs with a new two-zone correction. No score improvement over the supplied comparison is claimed.

The local vqk run on the final circuit covered all 3,133,452 inputs once. It reported 36 qubits, 35,017 operations, 3,855.251704 expected Toffolis per tested shot, six direct T-like gates, 32 fine rotations and a score of 147,235.389738. The smallest absolute margin was 28,749,296 units of 2^-64 turns. The maximum error divided by tolerance was 0.99958246054. This is a one-shot-per-input diagnostic. The official verifier uses 64 shots per input. Shot-dependent averages can vary with the salt.

| Component | Raw expected Toffolis |
|---|---:|
| Normalization through DIV2, including shift encoding and f8 recovery | 757.00 |
| H1 and f9 recovery | 2,233.50 |
| MAIN | 580.75 |
| END | 284.00 |
| Total before rotation synthesis | 3,855.25 |

The three stages outside H1 already cost 1,621.75 expected Toffolis. The proposed budget of 1,300 requires further architectural changes. The two primary costs in H1 are the carry functions and their reconstruction during the reverse sweep. The reported counts include the reverse sweep. The cleanup removes 6,555 instructions with no change in the static number of CCX operations.

## Deterministic reconstruction

Extract the source archive into a new directory. Use CPython 3.13, NumPy 2.5.5 and kickmix 1.0.0. The optional search dependencies are listed in requirements.txt. No network connection, prebuilt circuit, external source checkout, GPU, cache, SAT solver or LP solver is needed by the default reconstruction once the runtime dependencies are installed.

~~~sh
python -B rebuild.py
sha256sum -c expected.sha256
python -B prove_branches.py invsqrt.kmb
~~~

The build reads the selected integer constants and rotation angles, emits an instruction stream from reversible Boolean programs, checks two measurement seeds on 2,076 inputs, runs the commuting and quadratic peephole pass, and writes the binary with kickmix. It creates rebuild_receipt.json. The file legal_p.bin is a 524,288-bit support mask for the signed 19-bit quotient. Bit P + 262,144 records whether that quotient occurs. The mask is used to synthesize carry logic. It stores no output phases. Regenerate it directly from the recurrence with python -B generate_inputs.py support.

## Arithmetic and synthesis

For x from 1 through 3,133,452 the circuit chooses k such that n = x times 4^k lies in [2^20, 2^22). Write Q = floor(sqrt(n / 64)), d = 2Q + 1 and delta = n - 16d². The two 18-row non-restoring divisions use five and one fractional bits respectively. The first produces D near -4096 delta / d. The second produces P near 512 D / d. The front end alone without flag handling costs 741.0 at F1 = 5 and 714.5 at F1 = 4. The F1 = 4 alternatives examined here did not give a feasible full-domain angular fit.

The three shift wires store min(k,7). A reversible two-Toffoli map also forms f8 for k in {8,9} and f9 for k in {9,10}. The first flag toggles the low bit of D. The second toggles the low bit of the corrected word. Measurement erases each flag, with its sign repaid after reconstruction. The END classifier uses the two remainder wires as well as quotient and root information. Quotient-only classifiers produced conflicting labels.

The correction approximates 2^27 times ((1 - P / 2^25)^(-1/2) - 1). Let T = floor(P / 64), L = P mod 64 and M = T for nonnegative T, or bitwise complement of T for negative T. The low word uses two guard bits. The identity

~~~text
M² + M = 4096 M - sum_{0 <= i < j < 12} 2^(i+j) (M_i xor M_j)
~~~

gives weighted affine rows. The fit retains the integer-weight terms of 3(M²+M)/32768 at two guard bits, selects integer weights for the lowest terms and adds an offset from the upper six bits with five prefix exceptions. This defines h(T) in h1_bit7_q36.py. The main dividend adjustment is U = 2(P + h(T)) + (T mod 2), followed by the f9 XOR. The low adder produces L' and the low carry bit. Two successive lookups on legal states supply the remaining carry bits for the high word. The reverse lookups use the state after each add. The generator checks interpolation on every specified address. Unspecified addresses need only preserve the globally reversible implementation.

The MAIN stage uses the 24-wire field with the V3 framing and the two-clean-wire path throughout. This build retains y6 during the reverse sweep. A bounded CaDiCaL search for the full y6 reconstruction did not yield an economical implementation. The generated search programs and their seed data are included. There is no proof of minimum AND count. Quadratic extensions of partial binary functions use GF(2) elimination. The carry and offset tables use positive and negative Davio expansions, including selected-only addresses in the difference calculation.

The END router uses the V3 cyclic lanes and 32 complementary fine rotations. A complementary rotation contributes the angle only when its original control is zero. This fixes the global offset. The HiGHS program maximizes a common absolute margin using these actual columns and integer reference targets. Every rounded fit is checked on the complete domain, including x = 1 through 15. The initial six-bit midpoint fit had a rotation cost of 229.1343. Its constants changed when the correction was compiled to affine rows. The implemented fit costs about 233.12 rotation equivalents, above the requested 228.

## Reproducing the searches

The default build uses frozen solver outputs. In another extraction, install the search dependencies and run the following commands. The search also works without the optional native accelerator. It will take longer.

~~~sh
python -B generate_inputs.py support
python -B generate_inputs.py phases
python -B generate_inputs.py seeds
python -B generate_inputs.py nets
~~~

The phases command recomputes the midpoint LP, derives allowable integer corrections for each bin, runs the discrete rounding search and refits the final controls. The nets command regenerates the initial partial-function candidates and the selected shift and framing networks. Different solver versions can select different optima. The deterministic rebuild uses refit_32.json and nets36. The separate screen_v3.py driver covers DD and the CR control. The optional Windows accelerator in v3_fast.cpp can be compiled with g++ -std=c++20 -O3 -shared -static -o v3fast.dll v3_fast.cpp. The Python recurrence is the reference.

The seeds command synthesizes the inherited framing examples from their partial truth tables. The solver gets up to 240,000 conflicts on the three-AND pre-15 frame. A smaller search budget can select a different network. Only alternate frame candidates from the F1 = 4 search are included. The final shift classifiers all come from the F1 = 5 search. BUDGET.md explains the fixed-gate accounting and how it limits reductions from replacing Boolean functions alone.

## Independent checks

prove_branches.py represents the value of every wire by a polynomial over GF(2) in one idempotent variable per HMR instruction. Each coefficient is a bitset over legal inputs. It tracks conditional operations, classical bit writes, phase signs and measurement resets. It checks that every rotation fires independently of the outcomes, that the final sign has no outcome-dependent term, and that all input and scratch wires are restored. This is a circuit-specific check for the supported instruction set. Phase accuracy still requires numeric comparison to the inverse square root target.

External verification uses vqk with two threads, the QHDL all-outcome equivalence screen and the unmodified official Google verifier. The QHDL screen samples activating outcome assignments. It does not enumerate every outcome. The official command for a single salt is shown below.

~~~sh
python verify_submission_invsqrt.py invsqrt.kmb --max-workers 2 --salt "$SALT"
~~~

The verifier and external checking tools are external dependencies for those checks. They do not participate in reconstruction. No submission was uploaded.
