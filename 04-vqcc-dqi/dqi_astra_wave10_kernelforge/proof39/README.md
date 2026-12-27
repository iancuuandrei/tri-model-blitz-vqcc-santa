# Rebuild the 889-qubit DQI circuit

Use PowerShell 7 with Windows long paths enabled and a fresh extraction. Use a short path on a Windows drive mounted by WSL. The Windows Python environment needs CPython 3.13, NumPy and python-sat with CaDiCaL 195. The Linux environment needs WSL2 with user systemd enabled, bash, taskset, Python, NumPy and the official Google Kickmix module. Point Data to the local Google distribution containing kickmix/kickmix.so and verifiers/dqi/verify_submission_dqi.py. Both files are checked against pinned digests. The build has no parent checkout or input circuit dependency. A verification run additionally needs the native kickmix-engine 0.6.0 package installed in WSL and g++ for the file-backed allocator. This archive includes dependency source and upstream license notices.

~~~powershell
.\rebuild.ps1 -Data D:\vqcc\data\official -Python D:\env\Scripts\python.exe -WslPython /mnt/d/vqcc/.venv/bin/python -CPUs '0,1'
~~~

Select two CPU indices available in WSL. Run from an environment without other project source directories on PYTHONPATH. The launcher checks every member digest and scans nested inputs, rebuilds the arithmetic coefficients, tests the kernels, emits the circuit, lowers the terminal region and audits the stage and site totals. Negative controls deliberately omit a phase correction and must have errors. The SHA-256 of dqi.kmb, the width, operation count and static Toffoli count must agree with expected.json. Generated files stay in the extraction. Windows build steps have a 1,840 MiB job limit and the WSL build uses a 1,840 MiB scope with a two-CPU quota. This source archive can be rebuilt offline.

## Verification

Run screen.ps1 with the same arguments on a built circuit to execute five Kickmix engine draws. Append -Verify to the original rebuild command to screen and then verify only a qualifying circuit. The independent official step requires 512,000 engine shots with zero value and phase errors and a mean score below 308,412,467,306. It uses three 102,400-shot Google draws with the empty salt, wave10-kf-A and wave10-kf-B. The engine includes wave10-kf-C and wave10-kf-D. Both use two workers. Official verification uses a 3,520 MiB WSL memory limit with swap disabled and an external allocator that backs large arrays with temporary files. Neither checked Google file is modified. Outputs are digest-keyed entries in receipts. The first three draws use the same salts in both implementations and are paired comparisons.

## Arithmetic and provenance

KERNELS.md explains the revised kernels. The upstream METHOD.md and research directories, where present, describe earlier versions. Current costs come from expected.json and the regenerated trace. The upstream compiler, arithmetic sources, notices and third-party licenses are preserved. Changes to the reversible arithmetic, integration, audit and build code are distributed under Apache-2.0. No external submission is part of these scripts.