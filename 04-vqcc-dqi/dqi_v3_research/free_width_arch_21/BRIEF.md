<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Direct composition at the #76 boundary

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 21. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read necessary references in ../../source76 (frozen extracted #76), ../../audit, ../../s3_chien_s2_council_01, ../../direct76_night_01 and earlier ../../free_width_arch_01 through ../../free_width_arch_20 read-only. Work directly at the existing #76 ports where possible. Do not mix inputs and outputs from incompatible representations. Do not re-count common subgraphs. No source generators or full circuit emission. Isolate in memory and cost local slices only. Sources of the fixed public DQI benchmark already present locally can be used read-only. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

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
