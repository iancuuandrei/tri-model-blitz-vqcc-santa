<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Two connected polynomial maps in the DQI circuit

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08, 09 and 10. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read only the necessary files under ../../free_width_arch_09 and ../../free_width_arch_10. Start with ../../free_width_arch_10/chair/NO_PROJECTION.md and SOLVER.md. The best R10 measured path starts with an externally supplied tape, costs 296374 T both and 889 Q, including a dual terminal of 132382 T both plus two frames at 18048 T both plus 45045 T for the scan. The missing input preparation is still unpriced. You own only the new research task sent in your assignment. Cite conditions of any proposed reductions and keep measured prices separate from estimates. No builds and no score claims.

To use the existing read-only helpers in check.py
    from pathlib import Path
    import sys
    lab=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(lab/'free_width_arch_10'/'chair'))
    import no_projection as j
    rows,p=j.dw.data()
rows and p are read-only maps, shapes (103078,106) and (103078,35), in order 14 historical, 664 directed, 102400 weighted. rows[:,:36] is D*, rows[:,71:] K. j.ref.sqrt_table is the componentwise root. j.rem(y,x) computes y mod x. Y from ../free_width_arch_09/tmp/dual35-u16.bin relative to the round folder is memory mapped as dtype '<u2' (103078,35), and its sha256 is recorded in ../free_width_arch_09/receipts/dual35.json. Verify values and complete reversal on >=100k weighted and appropriate directed cases. A gate result requires exact peak, every HMR sign and clean ancillas. No full score unless fully wired.

Use Apache-2.0 SPDX and clean-room original mathematics. Provide check.py, deterministic receipt.json with VERIFIED and PROJECTED top keys, handoff.json and a short Romanian REPORT.md. Include build=false and net_saving=null in PROJECTED and handoff. Write only these two JSON files from check.py via Path.write_text with no timings in the JSONs. Do not run any previously submitted experiment as a program or write to another folder.
