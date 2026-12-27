# A 36-qubit inverse square root circuit

The four-wire phase emitter scored **64,330.42601888** on the two-thread vqk screen. One shot on each of 3,133,452 legal inputs produced no failures. The previous generator scored 64,960.44063 under the same test. This result is above the 62,965.17 trigger for the three official salts. It carries no official score or prize eligibility determination.

## Offline build

Extract the source into a fresh directory. The production compiler uses CPython and NumPy. The tested versions are CPython 3.13.7 and NumPy 2.5.5. Run the following in the extraction root.

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B ledger.py output
    python -B rebuild.py

The second manifest check compares the generated binary, text circuit and unsimplified parent to the pinned SHA-256 values. The binary digest is `c66b94cb20d27d6cdd8de424ef9bed6c523ecc2f489834fa918a997f38f8f9dc`. Read METHOD.md for the arithmetic, cost attribution and verification limits.

## Source and regeneration

The archive contains no circuits, external executables, JSON tables, angle files or lookup caches. The compiler constructs its product graphs from the Boolean equations in formulae.py and its narrow schedules from the recurrence in vendor/invsqrt_fc_narrow.py. The projections in scale.py use deterministic binary elimination and a seeded affine-factor search. The arithmetic witnesses in angles.py determine all 33 rotation angles by integer and rational operations on freshly computed rows. Their values agree exactly with the full-domain fit used for the previous generator. The circuit performs no lookup by input position.

For the local Windows project, run `pwsh -NoProfile -File .\reproduce.ps1 -Verify`. The external verification dependencies are the supplied WSL Kickmix runtime, vqk and the unmodified qhdl scripts, located relative to the project path supplied through `-Base`. The wrapper runs vqk with two threads. The qhdl activation sweep calls the external check function on disjoint row batches to bound memory. branches.py verifies the sign contributions of the measurement grammar independently. The exhaustive integer check in domain.py compares the exact phase and each rotation mask with the arithmetic oracle.

The optional `-Refit` also needs the native Windows MinGW C++ compiler and SciPy. It compiles screen.cpp, rediscovers the tight arithmetic rows and checks their rank. After that setup, `python -B study14.py` builds both versions of the separate 14/5 experiment under experiment14 and experiment14_single. That precision branch has a higher circuit cost. The score above belongs to the 13/4 correction.

Code and attribution are under Apache-2.0. See LICENSE, NOTICE and LICENSES. No upload is performed.
