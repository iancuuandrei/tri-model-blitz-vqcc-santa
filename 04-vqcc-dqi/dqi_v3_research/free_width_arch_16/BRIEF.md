<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Direct transformations at the synthesis boundary

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08, 09, 10 and 11. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read only the necessary files under ../../free_width_arch_01 through ../../free_width_arch_15 and ../chair. Key references are R12/chair/PLACE.md, R13/chair/TAPE.md, R14/RESULTS.md and R15/chair/DERIVATION.md. The new reversible exceptional kernel costs 175224 T at 889 Q or 153588 T at 917 Q. R15 also needs 68680 T for the first-column synthesis, 5642 T for its four lower digits, 18048 T of frames and 45045 T to scan. A mixed input has 31 already-converted digits. Our goal is a single cheaper exact schedule from the original moments to phase and back. The two new investigations concern removing a whole intermediate representation. Sources of the fixed public DQI benchmark already present locally can be used read-only. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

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
