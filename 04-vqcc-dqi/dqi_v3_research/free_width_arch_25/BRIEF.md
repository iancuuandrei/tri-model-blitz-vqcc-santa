<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Using the Hankel transformation without storing a full column

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 25. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read necessary local references in ../../free_width_arch_01 through ../../free_width_arch_24 read-only, especially ../../free_width_arch_24/max_twisted/REPORT.md and check.py, ../../free_width_arch_24/chair/FRONTIER.md, ../../free_width_arch_11/chair/FOLD.md, ../../free_width_arch_12/chair/EXCEPTIONS.md. Frozen sources in ../../source76 and public DQI benchmark documents already present locally may be read if needed. No generators or full circuit emission. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

At the S3 interface D*=A^2+XB^2, both A and B have <=18 coefficients, B17 nonzero. Put q=X^2+X+2048, C=A+(X+sqrt(2048))B, Q=q^17. Then D*=C^2+qB^2, C mod q is a unit. Strip X^s=gcd(B,C) up to scale, c=C/X^s, b=B/X^s, d=18-s. The central column is r=Q/b mod c. The R24 member uses sigma_j=[X^33](X^j r/C mod Q) and the corresponding Hankel product. It requires an expensive storage or recomputation step. A fully paid pair solve below 105000 T at 889 Q would be useful. R24 main uses the R20 exception-safe solver at 157980 T, plus 18048 T of frames and 43896 T readout. Do not mix supplied inputs from other representations or give global credit to local estimates. Another way to recognize sigma_(s+j) is as [X^(-1)](X^j (1/b mod c)/c). The chair will work on replacing the column generator via the Euclidean quotient at infinity and transposed extraction. Do not duplicate this. No cost-free access to external data. Complete verification for the fixed bounded distance problem only.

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
