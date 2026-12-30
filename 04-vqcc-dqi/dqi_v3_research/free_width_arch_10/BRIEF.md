<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Compact solver on the paired data

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 and 09. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read only the necessary files under ../../free_width_arch_09. Start with chair/DUAL.md, chair/dual35.py, chair/dual_frame35.py, max_diff/REPORT.md, and RESULTS.md. The new implementation has a 35-clock reversible forward path from a supplied tape to D*,P* (idle35, 100899 T both, 889 Q) plus two independent terminal frames (dual_frame35, 18048 T both). D*=X^hD true and P*=X^hP true. The raw polynomial support at 0 is artificial. Common factor X^s in the two subrows reaches s=17. At the core, 71 field elements are live, leaving 37 helper qubits. Missing are the joint dual solve, tape preparation, upstream jumps >2 and downstream scan. For 285 B, unchanged archived scan, all missing work has <139803.425 T. There are 356 actual gap-2 solver events in the weighted cohort and no longer gaps there. Directed gaps reach 15. A local cost is not a net saving. Deliver a new constructive result or a sharply qualified obstruction with an actual certificate.

Use in check.py
    from pathlib import Path
    import sys
    lab=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(lab/'free_width_arch_09'/'chair'))
    import dual35 as j
    rows,p=j.data()
rows and p are read-only maps, shapes (103078,106) and (103078,35), in order 14 historical, 664 directed, 102400 weighted. rows[:,:36] is D*, rows[:,71:] K. j.ref.sqrt_table is the componentwise root. j.rem(y,x) computes y mod x. Y from ../free_width_arch_09/tmp/dual35-u16.bin relative to the round folder is memory mapped as dtype '<u2' (103078,35), and its sha256 is recorded in ../free_width_arch_09/receipts/dual35.json. Verify values and complete reversal on >=100k weighted and appropriate directed cases. A gate result requires exact peak, every HMR sign and clean ancillas. No full score unless fully wired.

Use Apache-2.0 SPDX and clean-room original mathematics. Provide check.py, deterministic receipt.json with VERIFIED and PROJECTED top keys, handoff.json and a short Romanian REPORT.md. Include build=false and net_saving=null in PROJECTED and handoff. Write only these two JSON files from check.py via Path.write_text with no timings in the JSONs. Do not run any previously submitted experiment as a program or write to another folder.
