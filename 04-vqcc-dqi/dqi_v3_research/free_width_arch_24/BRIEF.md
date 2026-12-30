<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Unweighted readout from the compact pair

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 24. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read only the necessary files under ../../free_width_arch_01 through ../../free_width_arch_23 and ../chair. Read R13/chair/TAPE.md, R14/max_foldjet/check.py and R17/chair/power_four.py. The new interface follows. Work in the original X coordinate and q-adic grid of R13, q=X²+X+2048. H = polynomial part of q^35 times the moment series = sum q^j h_j where h_j has at most two coefficients. At degree i keep F,G of declared degree i,i-1 and unprocessed h_i..h_34. Initially F=1,G=0. Implicit full prefix product is [[F,qG],[A,qB]], determinant q^i, F H+A=0 mod q^i. For i>0 set Hlow=H mod q^i, Q=(F Hlow + A)/q^i and R=(G Hlow+B)/q^(i-1). Then
   F R + q G Q = 1, deg Q < deg F, Q=(qG)^(-1) mod F,
also if F loses its high coefficient (G then has full degree i-1); Q=0 if F constant. The ordinary next digit d is 1/(F (Q + F h_i)) mod q. For odd jump, e=ord_q(Q+F*Htail) where Htail=sum q^k h_{i+k}, h=2e+1 and d=[(F (Q+F Htail)/q^e)^-1] mod q^(e+1). Update F'=d F+q^(e+1)G, G'=q^e F. This yields the input of R16 right product and R19 phase. At the terminal i=m, h=35−m, P=(Q+F Htail)/q^h=(q^(h+1)G)^(-1) mod F. The map G to P is its own inverse. Use X^h times F and P at the unweighted outlet. Test the actual physical scan from those two polynomials. No auxiliary long vectors in an actual gate claim. Read R22/chair/central.py, R13/chair/TAPE.md, R16/chair/DERIVATION.md. Also read the frozen ../../source76 Python or markdown and ../../s3_chien_s2_council_01 if useful. Never run any builders or mains from other folders. Sources of the fixed public DQI benchmark already present locally can be used read-only. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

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
