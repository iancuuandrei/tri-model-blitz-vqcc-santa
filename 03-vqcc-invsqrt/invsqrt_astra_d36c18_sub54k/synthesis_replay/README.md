# Rebuild the 36-qubit inverse-square-root circuit

This is a local research result for n_p = 10. The measured vqk score is 74,505.09. See METHOD.md for the accuracy, score breakdown and limits.

## Byte-identical build

Python 3.13 and NumPy are sufficient for the generator, its own KMB writer, the all-branch proof and the fixed-cut audit. Run from the extracted archive root. The build uses no installed Kickmix library, external data, downloaded circuits or additional checkout.

    python -m pip install -r requirements.txt
    python -B build.py
    python -B test_route.py
    python -B prove.py
    python -B witness.py

The primary result is output/invsqrt.kmb. Its SHA-256 must equal 9e4ececfbb8663b7d2119e17f221d261500009731f35485b5a0309121c14ca72. The annotated output/profile.kmb includes the eleven stages for vqk profile. output/parent.kmx contains the full generation before commuting cancellations. The analysis directory holds the angle vector, product DAGs and audit records. The vendor directory holds input-independent adder schedules. The package contains no input-indexed lookup table of answers.

On the originating Windows machine use the following command in PowerShell 7.

    ./reproduce.ps1 -Proof

The Python parameter accepts any other compatible interpreter. The script checks the expected hash. Use a fresh directory for a separate synthesis run because that operation regenerates analysis files.

## Reproduce the searches

Use the native Windows interpreter, g++ 13 with C++17 and the additional packages listed in synthesis-requirements.txt. The tested solver versions are HiGHS 1.16.1 and python-sat 1.9.dev27 using CaDiCaL 1.9.5.

    python -m pip install -r synthesis-requirements.txt
    ./reproduce.ps1 -Synthesis

The synthesis path compiles screen.cpp and intervals.cpp, runs refit.py, evaluates the rounded-tail alternatives and runs decisions.py, synth_lift.py and resynth.py. The replay compares freshly fitted integer angles with the frozen vector. The latter remains the canonical build input to avoid solver tie-breaking changes. The SAT scripts reconstruct care sets and search the differential controls and lift terms. To search the inherited scale and quotient DAGs afresh, run the following command.

    python -B resynth.py --search w23 w24 w22 q18 q19 q20

Alternative Boolean witnesses are written under tmp. The signed carry scheduler and its upstream search tools are included in vendor. The frozen schedules are used for byte identity. Exact solver choices may depend on the solver version and platform.

## Optional external checks

The reference scripts assume the local VQCC installation. Set VQCC_BASE to the VQCC project root in WSL for another installation with the same layout. The generator and prove.py are independent of these checks.

    bash check.sh output all

This checks Kickmix equality, profiles the annotated binary, runs vqk with two threads and runs qhdl_alloutcome and the qhdl-based structural proof. To run only the independent proof use python -B prove.py. The solver and verification records under evidence are for the hash printed above.

The separate official.sh script runs the pinned unmodified Google verifier with three independent salts in sequence. It is an optional local check with two workers and a per-process three-GiB virtual-memory limit. A total WSL VM limit is separate. This script has not been run on this above-threshold result. Nothing here uploads to Kaggle.

The code is provided under Apache-2.0. See LICENSE, NOTICE and LICENSES for attribution and preserved upstream notices.
