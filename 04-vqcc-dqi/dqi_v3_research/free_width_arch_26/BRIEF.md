<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Applying all quotient lengths or reducing the input budget

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 26. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read necessary local references in ../../free_width_arch_01 through ../../free_width_arch_25 read-only, especially ../../free_width_arch_25/chair/triple.py and patterns.py, ../../free_width_arch_10/chair/SOLVER.md, ../../free_width_arch_10/max_shift/REPORT.md, ../../free_width_arch_11/max_weave/REPORT.md. Never write into a previous round. Frozen sources in ../../source76 and public DQI benchmark documents already present locally may be read if needed. No generators or full circuit emission. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

R25 reverses the order of the 70 incoming moments by a wire permutation. At z=1/x, the amplitude becomes x^71 e, the exact payment at the scan is z^70 times K(z). For the reversed weighted distribution there are 339 inputs with jumps of two degrees but none larger in 102400, 6 in 664 directed, and 5 triples in a further 10240000 independent supports. The latter are in free_width_arch_25/receipts/further.json. The direct wire code for single/double/triple jumps in triple.py achieves 70122 T per direction and 882 Q. All 42762 patterns of steps 1/2/3 summing to at most 17 at three coefficient choices passed both directions and HMR. Arbitrary lengths occur for constructed valid cases. At the gate port the 71 words are ordered A0,B0,...,A17,B17,U0,V0,...,U16,V16,T. First make C=A mod B. The two payloads U,V have coefficients divisible by X^s, where gcd(B,C) is X^s up to scaling. Solve both Bez(B,C) systems, swap their outputs and restore all other registers. The forward schedule must be reversible including padding. A gate implementation receives no branches from the input oracle, no instance-dependent constants. Include both directions when accounting.

R20 used a different, all-jumps q-adic solver with 157980 T roundtrip and 889 Q. Beating this at the same port would be valuable. HMR sign correction, coherent degree selection, a live width and all cost components must be stated when measuring a gate result. If no complete circuit is achieved, give the strongest independently testable intermediate, not a purported score. No competition file, build or submission. 
To use the existing read-only helpers in check.py
    from pathlib import Path
    import sys
    lab=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(lab/'free_width_arch_11'/'chair'))
    import fold as j
    rows,p=j.dw.data()
rows and p are read-only maps, shapes (103078,106) and (103078,35), in order 14 historical, 664 directed, 102400 weighted. rows[:,:36] is D*, rows[:,71:] K. j.data6()[j.COHORTS['weighted']][:,:70] and analogous slices 'historical' and 'directed' supply the original moments. These three blocks use different order in the data6 file. Process in slices. Do not feed any oracle state to an algorithm claiming conversion from moments.

Verify values and complete reversal on >=100k weighted and appropriate directed cases. A gate result requires exact peak, every HMR sign and clean ancillas. No full score unless fully wired.
Use Apache-2.0 SPDX and clean-room original mathematics. Provide check.py, deterministic receipt.json with VERIFIED and PROJECTED top keys, handoff.json and a short Romanian REPORT.md. Include build=false and net_saving=null in PROJECTED and handoff. Write only these two JSON files from check.py via Path.write_text with no timings in the JSONs. Do not run any previously submitted experiment as a program or write to another folder.
