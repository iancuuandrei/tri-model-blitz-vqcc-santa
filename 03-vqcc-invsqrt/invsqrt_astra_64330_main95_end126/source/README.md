# Q36 continued-root inverse square root

The generated circuit achieved 63,755.59099173 on the local two-thread vqk screen. It passed every legal input. Both target scores remain unmet and official salted verification was not triggered. METHOD.md contains the directional ledger, the arithmetic and the measurement proof scope.

## Clean build

Extract the archive into an empty folder. The production compiler uses Python and NumPy. The measured versions were CPython 3.13.7 and NumPy 2.5.5. Run these commands in the extraction root.

    python -B rebuild.py manifest
    python -B build.py --folder output
    python -B rebuild.py
    python -B verify_logic.py
    python -B ledger.py output
    python -B comparison.py
    python -B audit_rows.py

The second manifest check compares the KMB and both text streams against their pinned digests. The build recomputes all numerical coefficients, classification predicates, Boolean circuits and carry schedules. It contains no circuit files, machine code, serialized angles or JSON data inputs.

## External checks

On the project host, run the following from the extraction directory on drive D.

    pwsh -NoProfile -File .\reproduce.ps1 -Verify -Refit

The optional refit requires native MinGW g++, SciPy and HiGHS. It re-enumerates the active LP constraints and compares them with the rational fit. The verifier path uses the existing WSL environment, official Kickmix module, vqk and external qhdl scripts. Those tools are not redistributed. The Windows checks use the Python runtime specified in the PowerShell wrapper. For example, the following records peak working set and fails if it exceeds 2 GiB.

    python -B bounded.py receipts/domain.json domain.py output

To build the slower fourth-work-wire alternative separately, run the following. Both variants use exactly 36 qubits, a 24-bit field and seven variable divisor bits.

    python -B build.py --four-bank --folder alternative
    wsl.exe -- bash check.sh alternative fast

The activation test covers sampled measurement outcomes. The independent all-domain branch and integer checks supply separate evidence. No script uploads a submission. See LICENSE, NOTICE and LICENSES for attribution.
