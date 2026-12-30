<!-- SPDX-License-Identifier: Apache-2.0 -->
# DQI · Product state Y=UV. Remove or fuse explicit low-half operations

Only the fixed Google VQCC DQI public bounded distance Reed–Solomon error correction benchmark. Work in the assigned directory only, under D:\tri-model-blitz. No external files or memory, no network, plugins, GPU, subagents, installs, WSL or upload. Do not start background services, manage processes, invoke prior mains, write to older experiments or other workers, access or generate KMB or KMX files or use competition verifiers. No builds. Do not duplicate queued work.

Always begin shell commands with the CPU prefix in the assignment. Run Python only with python -I -B ..\guard.py check.py from the assigned folder. Our two queues are deliberately shared with rounds 08 through 27. Under 295 MB commit per worker, one thread and under 400 MB RSS. Use read-only memory maps in slices. Make short reproducible runs. The current working directory for code is its own folder.

Read the new R27 chair/product.py, first.py, spine.py, earlier R13/chair/TAPE.md, R16/chair/DERIVATION.md, R23/neon_local/REPORT.md, R23/max_rolling/REPORT.md, R25/chair/DERIVATION.md. Sources in ../../free_width_arch_01 through ../../free_width_arch_26 and ../../source76 plus the public DQI benchmark documents already present locally may be read if needed. No generators or full circuit emission. Work from first principles, cite where each primitive came from, Apache-2.0 clean-room.

Target 280-290 B with real 880 Q, especially 285 B. R26 from D*,P* through the phase and back is 193299 T, R27 combined prototype projects 188559 T pending the full scan. This leaves about 120380 T for everything before it and its return, under the zero-error scoring assumption. R27 public input is 70 reversed moments yielding a reversed support 1/x with a fixed phase weight. Keep the same orientation as chair/product.py. One active block at i has L=35-i. Inputs F,G of declared degree i,i-1 with F a q-unit, ordinary pivots d of degree 1, q=X^2+X+2048. U,V are the full residuals of the R13 word recurrence, U=H and V=1 initially, F V + q G U=1. New physical proposal stores only Y=UV mod q^L with F,G. V is a unit. At e=ord_q Y < L, h=2e+1<=L, W=U/q^e, y=Y/q^e, k=ceil((L-e)/2). Then
   F y = W + q^(e+1) G W^2
   d = 1/(F W) mod q^(e+1)
   Fn = d F + q^(e+1) G, Gn = q^e F
   q^(e+1) Yn = y + d W^2
   q^(e+1) F Yn = W + Fn W^2.
Only W mod q^k is required. All odd jumps and the inverse with no advice are in chair/product.py, passing all 103737 inputs to R26 and back. The two large triangular operations remaining are multiplication of the low k y digits by F and division of the low k-e-1 output by F. Each is paired with an additive square shear with no data-dependent division. The pivot d and changes to F,G use exactly the boundary positions freed from the suffix. At a stop, append R16 padding (F,G) -> (qG,F) for each remaining clock. The resulting terminal pair still needs the R24 involution to make the DP input to R26.

Measured isolated R27 first.py performs the first simple digit at 5756 T roundtrip in 876 Q including raw basis, while spine.py performs 110764 T in total across 34 isolated FG transfers and high updates in 876 Q. These supplied the pivot and lower W digits, excluded the low update and jumps and left L=2 to the low routine. The total 116520 T is not a full front-end! We must reduce further. In particular with 193299+116520 T without all remaining work we are already around 286 B. Look for actual fusion, alternative layout or cancellation, not conditional estimates as a score. A gate result requires all signs, peak Q, values, controls and restored bits.

To import chair/product.py from your own check.py under guard, use
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'chair'))
    import product as m
The CPU reference tranches from m.cohorts(False) are the original 70 moments. Take [:,::-1].T on a short batch of rows to pass to B.h_matrices(). Do not use any oracle information to determine gate selection. Sum the full ledger on the same input/output interface.
Verify values and complete reversal on >=100k weighted and appropriate directed cases. A gate result requires exact peak, every HMR sign and clean ancillas. No full score unless fully wired.
Use Apache-2.0 SPDX and clean-room original mathematics. Provide check.py, deterministic receipt.json with VERIFIED and PROJECTED top keys, handoff.json and a short Romanian REPORT.md. Include build=false and net_saving=null in PROJECTED and handoff. Write only these two JSON files from check.py via Path.write_text with no timings in the JSONs. Do not run any previously submitted experiment as a program or write to another folder.
