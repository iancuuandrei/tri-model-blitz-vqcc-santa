# Short-divisor inverse square root compiler

The three builds come from formulas, integer schedules and small XOR/AND circuits. The only required runtime dependencies are Python 3.11 or newer and NumPy 2.x. Both Kickmix formats are written locally by the source. No precompiled circuit is required.

    python -B build.py

The default builds are q35 (six variable bits, continued root), q34 (five variable bits, continued root) and d35 (six variable bits, direct division). Each folder receives invsqrt.kmx, invsqrt.kmb and build.json. To select a subset, pass the desired folder names on the command line. The compiler does a deterministic 18,000-case smoke test. Run check_hashes.py in the extracted directory to compare the newly generated files with the release digests.

## Verification

    python -B check_hashes.py
    python -B branches.py q35/invsqrt.kmx q34/invsqrt.kmx d35/invsqrt.kmx

The all-outcome proof uses the included unmodified Apache-2.0 qhdl_bitsim module. To also compare both file formats in the supplied Google Kickmix implementation and test all inputs with vqk, use the Linux script in the VQCC installation. It takes VQCC_BASE from the environment, defaulting to /mnt/d/tri-model-blitz/04-google-quantum-vqcc. It uses that project's .venv and the sibling 00-alphaevolve-arena/sota_infra/bin/vqk installation.

    bash verify.sh q35 q34 d35
    python -B audit.py q35 q34 d35
    python -B certificate.py q35 q34 d35

The last command needs SciPy with HiGHS. It generates and checks rational certificates including the direct upper bound for the emitted orientation, the bound with a free phase offset, and the 66 endpoint exclusions. To check existing certificates using only integer and rational operations on their supporting rows, run the following command after extracting the matching evidence into the build directory.

    python -B certificate.py --verify q35 q34 d35

The supplied source includes fixed high-precision angle coefficients, short polynomials and the Boolean formulas used for compilation. Search against other coefficients is optional. The research archive contains the fitting and exploratory code. The source archive stands alone for rebuilding.

## Arithmetic

The scale is the least k with n = x times 4^k at least 2^20. Write Q = floor(sqrt(n) / 2^(10-m)), d = 2Q+1. The center is 2^(9-m) times d. All widths refer to the number m of variable divisor wires. The two fixed one digits require no wires.

DIV1 either continues the root from this center or divides the centered residual by d. DIV2 is non-restoring division with a midpoint. Both stages measure only the final residue and reconstruct it in reverse using the recorded quotient signs. The scale encoder makes k saturate at 7 and XORs 0,1,2,3 into the quotient for classes 7,8,9,10.

Let p = 2P, where P is the signed DIV2 output after scale encoding. Let L be the first split. A signed parity polynomial of T = floor(p/2^L) with one guard digit supplies H, with its low bit set to the parity of T. U = p + H. Put R = U mod 2^A at any split A. Store the parity of floor(U/2^A) minus floor(p/2^A) as a single carry c. For a lift from A to B the integer predictor D on the still unchanged p >> B obeys

    0 <= (U >> (A-s)) - ((p >> A) << s) - D < 2^(s+1).

The same inequality holds for an independently fitted predictor on U >> B. Each polynomial uses parity functions of the high slice. The forward update first adds c into bits A through B. It then uses the complemented R high bits and c as a low addition window, adding D into that window and bits A+1 through B. Restoring the low window leaves the exact upper carry. The reverse projection subtracts its predictor and the old p bit from the updated word to regenerate the parity of the carry into B. It omits target toggles on that single bit while reversing the calculation. The final split satisfies 0 <= H < 2^B so the top update needs only a controlled increment.

The exhaustive check in audit.py verifies both inequalities throughout the specified even p interval with representable U, and checks every legal x lies in the interval. The number of p values is a separate count from the number of inputs x.

MAIN starts at 2^27+U. The top two signs are constant. Three more decisions use differences of adjacent signs synthesized from four divisor bits and bit 23. The 24-bit field contains 22 final quotient digits and two remainder bits. Two carry wires are free at every forward row. The router synthesizes the high three variable quotient digits and a constant one. Rotation widths and signs come from the selected 33-term complementary orientation. The gate optimizer cancels commuting involutions while respecting read and write dependencies.
