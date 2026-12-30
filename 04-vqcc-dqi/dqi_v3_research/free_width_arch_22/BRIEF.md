<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · One numerator-free central discrepancy

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 22. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read only the necessary files under ../../free_width_arch_01 through ../../free_width_arch_20 and ../chair. Read R13/chair/TAPE.md, R14/max_foldjet/check.py and R17/chair/power_four.py. The new interface follows. Over K=GF(4096)[theta]/(theta²+theta+2048), q=X²+X+2048=t/(1+t)², X=theta+t/(1+t), use S=H(X(t))/(1+t), 35 coefficients, as R14/max_foldjet.inputs. After i clocks F of homogeneous degree i and A of degree i-1 are the t-coordinates of the first column with F*S + A = 0 mod t^i. Both are conjugate palindromes. Extend Z_j=S_j for j>=0, Z_{-j-1}=bar S_j. Hence for k>=0
    C_{i,k}=sum_{j=0}^i F_j² Z_{i+k-2j} = [t^{i+k}] (F² S + F A).
The negative subscripts recover F A by reflection of its lower i coefficients. Thus the new q digit is 1/C_{i,0}, or when the first nonzero is k=e the block d satisfies d=(sum C_{i,e+j} t^j)^-1 mod t^(e+1), h=2e+1, the other half of d by conjugate reflection. Update F -> d F+t^(e+1)G, G -> t^e F. Initially F=1, G=0. Chair verifies this identity on all branches. The obstacle is live access to Z prefix alongside F,G. Seek a low-space direct recurrence which retains / reconstructs the needed linear forms after consuming the prefix. Do not treat a simultaneous second long array as free. A partial advance can be a constructive one-window transform with tests and an exact budget. Sources of the fixed public DQI benchmark already present locally can be used read-only. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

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
