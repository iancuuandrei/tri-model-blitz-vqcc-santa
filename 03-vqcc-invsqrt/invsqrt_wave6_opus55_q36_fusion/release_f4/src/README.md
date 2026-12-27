# A 36-qubit inverse square root circuit (fusion revision)

The all-x vqk screen (one shot on each of 3,133,452 inputs, two threads) gives **63,970.63**:
36 qubits, 1,539.507 expected Toffolis, 33 rotations and 4 direct T gates, with 0 failures.
The parent release scored 64,330.43 on the same screen. See FUSION.md for the four changes and
METHOD.md for the inherited design. This is above the 62,965.17 trigger for official salts and
carries no official score. Nothing was uploaded.

## Offline build

Extract into a fresh directory and use CPython 3.13 with NumPy (tested with 3.13.7 and 2.5.5):

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B rebuild.py

The last command compares the generated KMB, KMX and unsimplified parent with expected.sha256.
`check.sh output all` (WSL, official kickmix, vqk, qhdl) repeats the verification.
