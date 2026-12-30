<!-- SPDX-License-Identifier: Apache-2.0 -->
# Council 4 · F_r only · DQI

Only Google VQCC's public DQI benchmark for reversible bounded-distance Reed–Solomon error correction. This round concerns factoring a completely split, monic polynomial over the **fixed** field GF(4096) with modulus 0x1053. Work independently on original clean-room Apache-2.0 research. You are not alone. Write only to your subfolder. Never edit archived or other members' files. No subdelegation. No competitors' implementations. No submission of any kind.

Read ../pair_council_03/RESULTS.md and chair/LOCATOR.md, chair/QUAD.md, chair/locator.py, chair/locator.cpp there. Those are read-only. Check ../pair_council_03/astra_joint/REPORT.md, ../pair_council_02/neon_split/REPORT.md and other reports before repeating ideas. No need to search beyond the dedicated research tree. No generic decoder redesign, dense scans or repeating closed ideas as candidates without an explicit difference. No changes to H in this round.

## Exact map

For r=35,33,...,3 we have r low moment words and r words of D_r=X^(r-k) product(X+x) with distinct nonzero 12-bit x. The monic leading coefficient is implicit. The k=0..r cases are all valid. F_r acts in place on the r words of D_r (other registers must be restored). In increasing numeric binary order with zeros on the LEFT, a,b are the two smallest roots with multiplicity. Output is [s=a+b,p=ab,C_0,...,C_(r-3)] with monic C such that D_r=(X^2+sX+p)C. If returning a,b explicitly, reprice the interface and prove compatibility. Inverse should restore D_r, no side output, no phase leak. D_r= X^r, exactly one padding zero, and high-address real labels all matter. k<r−1 implies s=p=0, k=r−1 implies s nonzero and p=0. Classical control never reveals coherent data. Only algorithms that work for the whole promise. No cheating using the low weight probabilities. The reference splitD/mergeD in the prior locator.cpp is a CPU value function with no demonstrated quantum cost.

VERIFIED prior components 200774 T, partial peak Q=876. These already contain 17×(288+289) T for converting s,p and two weighted values to sorted positions and amplitudes and back, plus 2×49674 T for evaluation of C at the chosen points and undoing the scaling. Never count them twice. Live before F_r: i=35−r extracted positions. At i=0,2,4 total state is 840 qubits. At i>=6 total state is 855−3i. Q=876 thus permits 36 clean bits initially, 117 at F_3. Any use of moments as dirty wires must restore them bit by bit. CCX/CCZ/CSWAP cost 1 each when all operands are quantum, linear gates free, classically controlled Clifford free. HMR outcome uniform and every sign coefficient must be repaid. PROJECTED to score <290B at zero errors with Q=876 global, H and inverse AND 17 F and inverses must share <116462.432078 T. For Q=889 <107252.263129 T. Do not silently allot H zero. Label CERTIFIED only the official baseline #76, VERIFIED with scope, PROJECTED with assumptions. A gate claim needs exact counts, physical live width, all HMR signs, >=100000 w_k² local cases for credit, including directed singular cases. An algebraic result, counterexample or a precise bound with reproducible proof is also valuable, label accordingly. See pair_council_02/chair/check.py weighted(full=True) for the read-only local generator of 102400 weighted + 40 directed supports and amplitudes. Rehearsals are not official runs.

## Operational contract

Every shell invocation, including read-only, MUST begin with these lines, filled with your absolute assigned directory. Use PowerShell 7.5+.

    $env:CUDA_VISIBLE_DEVICES=''
    $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    Set-Location -LiteralPath 'YOUR_ABSOLUTE_ASSIGNED_DIRECTORY'
    $env:TMP=$env:TEMP=$PWD.Path

Only small CPU Python checks, solely via python -I -B ..\guard.py check.py from that directory. The launcher serializes member experiments, limits process memory, and uses one CPU. No GPU tools, packages, WSL, background processes, process management, other CLIs, verifier access, KMB reads or emission, upload, messages or access outside D:\tri-model-blitz. Research Python RSS <400000000 bytes. Do not install anything. Public mathematical papers via web tools only when relevant, no private workspace data in queries. Cite primary sources actually checked with links and section numbers. Do not claim prior art priority.

Provide a concise Romanian REPORT.md, and a check.py with Apache-2.0 SPDX header and receipt.json if using computational checks. Identify exactly the first missing operation, or provide a reproducible circuit. Finish promptly. No waiting on other members or background jobs.
