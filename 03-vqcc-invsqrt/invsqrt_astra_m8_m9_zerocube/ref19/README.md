# VQCC inverse square root at 36 qubits

The continued-root circuit scored **64,960.44063** on the two-thread vqk screen. The same screen gave the regenerated starting circuit 68,838.58035. Both used one shot on each of the 3,133,452 legal inputs with zero failures. The new circuit uses 33 arbitrary rotations, four direct T gates, and a sampled mean of 1,567.00212 Toffoli-like gates. Its binary SHA-256 is `9ea185efda381bf9a676b1106a1c6e555ae8d14bb2961bbfc3dc0850d6b68739`.

This misses the 58,597.44 benchmark and the requested 57,000 target. The build stayed above the 62,965 cutoff for three official salts. There is no official score or upload.

## Standalone build

Extract the source archive into a new directory and use CPython 3.13 with NumPy. The tested versions are Python 3.13.7 and NumPy 2.5.5. These commands work offline.

    python -B rebuild.py manifest
    python -B build.py --folder output
    python -B -c "from pathlib import Path as P; import hashlib as h; assert all(h.sha256(P(s[66:]).read_bytes()).hexdigest()==s[:64] for s in P('expected.sha256').read_text().splitlines())"

The generator reads arithmetic parameters, product formulas and integer angles. It emits the original and simplified KMX circuits, a version-2 Kickmix binary and a stage ledger. The portable writer used for this rebuild was byte-checked against the supplied Kickmix module. The generator does not read a stored circuit, input-indexed answer file, cache, absolute project path or network service. An existing output binary is compared before reuse. Use a fresh folder when experimenting.

## Verification

PowerShell 7 users with the competition project and its sibling 00-alphaevolve-arena installed can run the following command at the extraction root. The wrapper accepts -Base and -Python for a custom project path and Windows interpreter.

    pwsh -NoProfile -File .\reproduce.ps1

The external test dependencies are the original Google Kickmix module, the project WSL Python environment, vqk and the unmodified qhdl scripts. The wrapper limits the WSL test processes to 3 GiB of virtual address space. It checks the binary against Kickmix, uses two vqk threads, checks all 14 affine rewrites, tests the sampled branch equivalence of the two KMX files and proves the restricted measurement repairs in the simplified circuit. The independent all-input check compares every phase and rotation mask and verifies input and scratch restoration. See [METHOD.md](METHOD.md) for proof boundaries.

The source archive excludes measurement logs, native binaries, source-external tools and circuit data. The separate evidence archive contains the exact artifacts, their validation reports, the source archive and a clean extraction record. The optional -Official switch uses three distinct salt labels and the pinned official verifier with two workers and 64 shots per input. It was not invoked for this build.

## Search reproducibility

Use a separate extraction for searches. The frozen results are sufficient for the deterministic rebuild. Fresh SAT witnesses may differ, and a solver timeout cannot establish optimality. Windows search uses win_gpu_venv. The additional tested packages are SciPy 1.18.1 and python-sat 1.9.dev27.

* The -Refit switch compiles screen.cpp with MinGW g++ and runs recalibrate.py, rankfit.py, class_opt.py, factor_signs.py, residue_search.py and sat_residue.py. Recalibration runs HiGHS natively and checks the chosen integer angles against all legal inputs. It also evaluates the separate 14/5 correction study. The result is saved under tmp.
* decisions.py and early.py synthesize the short prefix decisions and the two-output lift. resynth.py checks all six original divisor and sign programs on their arithmetic care sets. Add --search w23, for example, to solve a new witness. sat_residue.py --search solves both carry cofactors and validates the frozen factor basis. The scheduler and its search sources are under vendor.
* survey.py and scale_trials.py explore angle counts and earlier scale encodings. solve_carry.py and carry_synth.py contain the alternative multi-cofactor searches. shear_search.cpp and two_shears.cpp are exploratory reversible substitution searches. ghost.py and delay.py are diagnostics for further rewrites. The final compiler only installs the affine rewrites that proof_rewrites.py checks.

The source and notices are distributed under Apache-2.0. See [NOTICE](NOTICE) and LICENSES for provenance.
