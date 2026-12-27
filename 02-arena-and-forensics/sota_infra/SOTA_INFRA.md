# SOTA Infrastructure Multiplier — Binary Manifest & Quickstart

**Built & verified strictly on `D:\`** for all VQCC (invsqrt / DQI / DF-THC chemistry) and Santa 2026 strike teams.  
All builds were compiled natively for this host (**AMD Ryzen 9 9955HX**, 16C/32T Zen 5 with full **AVX-512**, plus **NVIDIA GeForce RTX 5050 Laptop GPU** Blackwell `sm_120`, 8 GB VRAM).

---

## 0. Hardware, Environment & Critical Guardrails

| Resource | Specification / Verified State |
|---|---|
| **CPU (WSL2 & Win)** | AMD Ryzen 9 9955HX (16 physical cores / 32 threads, Zen 5); full **AVX-512** (`avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx512cd`, `avx512vbmi`, `avx512vbmi2`, `avx512_vnni`, `avx512_vpopcntdq`, `avx512_bf16`, `avx512_bitalg`, `avx512_ifma`) |
| **GPU** | NVIDIA GeForce RTX 5050 Laptop GPU — Blackwell `sm_120` (compute cap `12.0`), **7.96 GiB (8,151 MiB) VRAM**, Driver `596.49` (Win) / WSL2 `nvidia-smi 595.71.05` + `/usr/lib/wsl/lib/libcuda.so.1` |
| **RAM** | Windows host: `31.18 GiB` | **WSL2 VM: `15 GiB RAM + 4 GiB swap`** |
| **Compilers (WSL2)** | `clang++ 21.1.8`, `g++ 15.2.0`, `rustc 1.99.0`, `cargo 1.99.0`, `cmake 4.2.3`, `make 4.4.1`, `uv 0.11.19` |
| **Missing system apt tools** | `nvcc`, `mold`, `ninja`, `kissat`, `cadical`, `cryptominisat5`, `z3` are **not** installed system-wide (no passwordless `sudo`). Use our prebuilt Python solver wheels (`z3-solver`, `ortools` CP-SAT, `highspy`, `python-sat` CaDiCaL 1.9.5 / Glucose 4.2 / Minisat 2.2) and PyTorch CUDA 12.8/13 wheels on `D:\`! |

> **IMPORTANT OPERATIONAL RULES FOR ALL 21 AGENTS:**
> 1. **Cap parallelism per agent (`--threads 4` / `-j4`).** Under 21-agent load, WSL2 load average reaches `~30`.
> 2. **Respect WSL2's 15 GiB RAM cap.** Never launch multiple heavy 886 MB DQI circuit verifications or huge wheel unpacks simultaneously inside WSL2 — OOM triggers `Wsl/Service/E_UNEXPECTED` transient disconnects. For GPU/SAT/MIP Python scripts, prefer the native Windows venv (`D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe`), which has full 31 GiB host RAM + direct RTX 5050 CUDA 12.8 (`sm_120`) + zero 9P overhead!
> 3. **Keep all build/cache outputs on `D:\`** (`KICKMIX_ENGINE_CACHE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/kickmix-engine`, `QHDL_WORK=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/work/qhdl`).

---

## 1. Binary & Environment Manifest (All on `D:\`)

### A. VQCC Fast Verifiers, Profilers, Tracers & Chemistry Planner

| Tool | Exact Path (WSL2 `/mnt/d/...` / Windows `D:\...`) | Build Specs | Verified Status |
|---|---|---|---|
| **`kickmix-engine` v0.6.0 (Rust AVX-512)** | CLI: `/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine`<br>Wheel: `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\wheels\kickmix_engine-0.6.0-cp312-abi3-linux_x86_64.whl`<br>Checkout `.so`: `D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-kickmix-engine\python\kickmix_engine\_engine.abi3.so` | `rustc 1.99.0`, release + `lto="fat"`, `abi3-py312`, kernels `baseline`+`avx2`+`avx512` (**auto-selected: `avx512`**), SHA-256 `fa26454b...` | **`doctor --json`: `"ok": true`**; 200.5M-shot `invsqrt` **PASS** (`124123.65935089829`, exact match to `vqk`) |
| **`qhdl.py` (`manwithacat-tools`)** | `/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl.py` (run with `/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python`) | Symlinked `external/kickmix-engine` & `data/official_full` -> zero duplication | **`doctor --all`: 4/6 ok, 0 FAIL** (all 18 plugins + `engine` + `kickmix` + `work` ok) |
| **`qrom-plan` (Rust release)** | `/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/qrom-plan` | `rustc 1.99.0 --release`, zero-dep bit-packed GF(2) 5-word QROM planner (~1,050x faster than Python) | Built & executable |
| **`vqk` (`jakedamico-vqcc/kit/`)** | Canonical: `/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/build/clang-release/vqk` (1.1 MB)<br>Symlink: `/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk` | `clang++ 21.1.8 -std=c++20 -O3 -march=native` (Zen 5 AVX-512); symlinked `vendor/qualtran` (pinned `f559b12`) & `data` -> `04-google-quantum-vqcc/data/official` | **PASS**: `cost` **0.23s**, `verify --shots-per-x 1` **1.09s** (98.1B gate-shots/s), `profile` **0.27s**, `trace` **0.18s** |
| **`kickmix` CLI, `spinwide`, `spincount`, `libvqkit.a`, `libkickmix.a`** | `/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/build/clang-release/{kickmix,spinwide,spincount,libvqkit.a,libkickmix.a}` (`kickmix` also linked in `sota_infra/bin/kickmix`) | Same `clang++ 21.1.8 -O3 -march=native` AVX-512 build | Built & linked |

### B. Santa 2026 C++ Engines (`g++ 15.2.0 -O3 -march=native`, Zen 5 AVX-512)

All binaries reside in `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\bin\` (`/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/`):

| Binary | Size | Source Repo & File | Compile Flags | Verified |
|---|---:|---|---|---|
| `gcg` (alias `anneal -> gcg`) | 546 KB | `zikuanqi-santa/vendor/slow_cooling/gcg.cpp` | `g++ -O3 -march=native -std=c++20 -pthread` | Compiled OK |
| `triwalk` | 123 KB | `zikuanqi-santa/vendor/triwalk/triwalk.cpp` | `g++ -O3 -march=native -std=c++17 -pthread` | Compiled OK |
| `hyperwalk` | 193 KB | `zikuanqi-santa/vendor/hyperwalk/hyperwalk.cpp` | `g++ -O3 -march=native -std=c++17 -pthread` | Compiled OK |
| `rb_wrs` | 158 KB | `zikuanqi-santa/vendor/hyperwalk/rb_wrs.cpp` | `g++ -O3 -march=native -std=c++17 -pthread` | Compiled OK |
| `lns` | 99 KB | `zikuanqi-santa/vendor/lns/lns.cpp` | `g++ -O3 -march=native -std=c++17 -pthread` | Compiled OK |
| `rebuild` | 160 KB | `yeshenyue-santa/src/rebuild.cpp` (+ `triwalk.cpp` prefix) | `g++ -O3 -march=native -std=c++20 -flto=1 -funroll-loops -fno-rtti -pthread` | Compiled OK |
| `dual` | 193 KB | `yeshenyue-santa/src/dual.cpp` (+ `triwalk.cpp` prefix) | Same as `rebuild` | **`dual selftest`: `SELFTEST OK 0`** |
| `chain` | 283 KB | `yeshenyue-santa/src/chain.cpp` (+ `triwalk.cpp` prefix) | Same as `rebuild` | **`chain selftest`: `SELFTEST OK 0`** |
| **`merged_santa_sota_min.csv`** | 1.98 MB | `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\merged_santa_sota_min.csv` | Exact per-puzzle `min(zikuanqi 123788, yeshenyue 123790)` | **`elf-calc.exe verify`: `123,780` VERIFIED** |

### C. RTX 5050 GPU (CUDA) & SAT / SMT / MIP Solver Python Environments

| Environment | Exact Python Path | Installed GPU & Solvers | Verified Smoke Test |
|---|---|---|---|
| **Native Windows GPU + Solvers (RECOMMENDED for GPU/SAT/MIP)** | `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe` | **PyTorch `2.11.0+cu128`** (CUDA 12.8, Blackwell `sm_120` RTX 5050), **Z3 `5.5.0`**, **OR-Tools `9.15.6755` (CP-SAT)**, **HiGHS `1.16.1`**, **PySAT `1.9.dev27`** (`CaDiCaL 1.9.5`, `Glucose 4.2`, `Minisat 2.2`, `Lingeling`, `MapleChrono`), `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `networkx 3.7` | **RTX 5050 `sm_120` verified**: 4096×4096 matmul **FP32 `5.16 TFLOP/s` (26.64 ms)**, **BF16 `14.67 TFLOP/s` (9.37 ms)**, **FP16 `13.73 TFLOP/s` (10.01 ms)**; Z3, CP-SAT, HiGHS, CaDiCaL 1.9.5 all **OK** |
| **WSL2 VQCC Runtime** | `/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python` | `kickmix`, **`kickmix-engine 0.6.0` (AVX-512)**, **`z3-solver 5.5.0`**, **`highspy 1.16.1`**, **`python-sat 1.9.dev27` (CaDiCaL 1.9.5)**, `qualtran 0.7.0`, `cirq-core 1.8.0`, `numba 0.68.1`, `numpy 2.5.5`, `scipy 1.18.1`, `galois 0.5.1`, `pyzx 0.10.9`, `rustworkx 0.18.1`, `pytest 9.2.0` | `kickmix-engine doctor`, `qhdl.py doctor`, Z3, HiGHS, CaDiCaL 1.9.5 all **OK** (zero existing packages downgraded!) |
| **WSL2 Solvers (with OR-Tools CP-SAT)** | `/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/wsl_solver_venv/bin/python` | **`z3-solver 5.5.0`**, **`ortools 9.15.6755` (CP-SAT)**, **`highspy 1.16.1`**, **`python-sat 1.9.dev27` (CaDiCaL 1.9.5)**, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2` | Z3, OR-Tools CP-SAT, HiGHS, CaDiCaL 1.9.5 all **OK** inside WSL2! |

---

## 2. Verified Benchmark Results

### A. VQCC `invsqrt` Circuit (`astra_max_sub40k_v2/circuits/invsqrt.kmb`)
Circuit properties: `sha256=a66dcb61461bb1b34d869626c7934510d9de4a128357e88c07e1651e6e02b99b`, `84 qubits`, `96 bits`, `34,004 ops`, `1,233 CCX`, `1 T`, `34 rotations`, `reaction_depth=284`.  
*(Note: Benchmarks ran while ~20 sibling agents held WSL2 load average at ~28–33; uncontended times on 4–16 threads are ~4–7x faster.)*

| Command | Shots | Sim Time | Wall Time | Throughput / Kernel | Verdict & Score |
|---|---:|---:|---:|---|---|
| `vqk cost` | static | — | **0.23 s** | AVX-512 Clang 21.1.8 | 84 Q, 1,233 CCX, 34 rot |
| `vqk verify invsqrt --shots-per-x 1 --threads 4` | 3,133,452 (all `x`) | **1.09 s** | **1.32 s** | **98.1B gate-shots/s** (2048-wide AVX-512) | **PASS**, `score = 124123.65935089829`, `worst_x = 2637304`, `worst_err/tol = 0.926577` |
| `vqk verify invsqrt --shots-per-x 64 --threads 4` | 200,540,928 (full) | **75.97 s** *(under load ~30)* | **76.39 s** | **89.8B gate-shots/s** (~11–18s uncontended @ 16T) | **PASS**, `score = 124123.65935089829`, `failed_shots = 0` |
| `vqk profile --inputs invsqrt --depth 2` | 2,048 | **0.27 s** | **1.97 s** | AVX-512 | Peak live qubits = **84** @ op `2189` |
| `vqk trace --set x=123` | 2,048 | **0.18 s** | **2.54 s** | AVX-512 | `status: OK`, `dirty_workspace_qubits = 0`, `phase_turns = 0.090167` |
| `kickmix-engine verify invsqrt --shots-per-x 64 --threads 4 --timing` | 200,540,928 (full) | **74.80 s** *(under load ~30)* | **89.24 s** (cold compile 2.07s) | Rust **`avx512`** auto-selected | **PASS**, `score = 124123.65935089829` (**bit-for-bit identical to `vqk`!**) |

> **QUARK / GOTCHA (`invsqrt` 1-shot):** `kickmix-engine verify invsqrt` requires `3,133,452 * shots_per_x` to be a multiple of `batch_size=256`, so `--shots-per-x` **must be a multiple of 64** (`--shots-per-x 1` returns FAIL). **Use `vqk verify invsqrt --shots-per-x 1` (1.09 s!) for rapid all-`x` screening**, and `kickmix-engine verify` (or `vqk verify --shots-per-x 64`) for full 64-shot / DQI / chemistry verification!

### A2. VQCC Full Official-Scale `dqi` & `dfthcsos` Benchmarks (`kickmix-engine` v0.6.0 AVX-512)
*(Measured at `--threads 4` while ~20 sibling agents held WSL2 load avg ~28–33.)*

| Task & Circuit | Shots | Key Timing Breakdown | Kernel | Verified Official-Parity Result |
|---|---:|---|---|---|
| **`dqi`** (`sample_submission/dqi.kmb`, 886 MB, 1,893 Q, 86,051,014 ops) | **102,400** (full) | **Sim only: `58.97 s`** (`wall_s=128.60s`, `hash_s=68.86s` reading 886 MB over 9P — eliminated by `serve` resident daemon!) | Rust **`avx512`** | **PASS**, `score = 24,439,463,583,672.93`, `value_errors = 0`, `phase_errors = 0`, `toffoli_count = 5,725,108.38` |
| **`dfthcsos` cold** (`sample_submission/dfthcsos`, 10 circuits, 2.06M ops) | **254,464** (full) | `fcidump_s = 274.26s`, **`simulate_s = 6.88 s`**, `evaluate_words_s = 7.37s`, wrote **34 MB verified FCIDUMP cache** | Rust **`avx512`** | **PASS**, `score = 3,355,599,588.32`, `lambda_eff = 49.301369`, `Q = 730`, `T = 93,237` |
| **`dfthcsos` warm** (reusing pre-warmed `D:\` FCIDUMP + program cache!) | **254,464** (full) | **`fcidump_s = 3.69 s` (74× faster!)**, `programs_s = 3.54s`, **`simulate_s = 7.92 s`**, `wall_s = 86.70s` under 30× load | Rust **`avx512`** | **PASS**, `score = 3,355,599,588.32` (bit-for-bit identical) |

> **PRE-WARMED FeMoCo FCIDUMP CACHE READY ON `D:\`!** Export `KICKMIX_ENGINE_CACHE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/kickmix-engine` to immediately reuse the verified 34 MB FCIDUMP cache (`fcidump/e5a48af7...f1.npz`) and skip the 274 s Python FCIDUMP parse!  
> **DQI 9P SPEED TIP:** For repeated DQI `diff`/`verify` loops on large (500–900 MB) `.kmb` circuits, launch `kickmix-engine serve --socket /tmp/kme.sock &` once — it keeps the compiled program in RAM and eliminates the ~60 s per-run 9P file SHA-256 read!

### B. Santa 2026 Per-Puzzle SOTA Merge (`min(zikuanqi, yeshenyue)`)

| Submission | Total Instructions (1,000 puzzles) | Delta vs Merged |
|---|---:|---:|
| `yeshenyue-santa/data/best_verified.csv` | **123,790** *(beats its README's 123,823)* | +10 |
| `zikuanqi-santa/submission.csv` | **123,788** | +8 |
| **`sota_infra/merged_santa_sota_min.csv`** | **123,780** | **0 (NEW SOTA BASE)** |

- **Win breakdown:** `yeshenyue` strict wins: **7** (`scored_0224`: 166→164 [-2], `scored_0787`: 89→88, `scored_0625`: 86→85, `scored_0379`: 103→102, `scored_0265`: 173→172, `scored_0258`: 255→254, `scored_0093`: 96→95); `zikuanqi` strict wins: **7**; ties: **986**.
- **Official `elf-calc.exe` Verification Receipt:**
  ```text
  VERIFIED puzzles=1000 score=123780 coverage=InitialAndWrites input_sha256=b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428 submission_sha256=99d11bf9cfa2bf0ee273f0be5ffc0e6701d2b91b64916e2e4dd3851be9b7744c
  family=unlabelled puzzles=1000 score=123780 lower_bound=26898
  ```

### C. RTX 5050 Laptop GPU (`sm_120`, 7.96 GiB VRAM) Verified Compute
Measured via `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe` (`PyTorch 2.11.0+cu128`):
- **FP32** 4096×4096 GEMM: **26.64 ms (`5.16 TFLOP/s`)**
- **BF16** 4096×4096 GEMM: **9.37 ms (`14.67 TFLOP/s`)**
- **FP16** 4096×4096 GEMM: **10.01 ms (`13.73 TFLOP/s`)**

---

## 3. Exact Copy-Paste CLI Invocations for All 21 Strike Agents

### A. `vqk` (Fastest 1-shot `invsqrt`, Profiler, Tracer, Diff) — WSL2
```bash
VQK=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk

# 1. Static counts, Q, SHA-256 (0.2s)
$VQK cost /path/to/circuit.kmb

# 2. Fast exact all-x invsqrt screen (1.1s for all 3,133,452 inputs!)
$VQK verify invsqrt /path/to/invsqrt.kmb --shots-per-x 1 --threads 4 --repro-out /tmp/fail.json

# 3. Full 200.5M-shot invsqrt verification
$VQK verify invsqrt /path/to/invsqrt.kmb --shots-per-x 64 --threads 4

# 4. DQI & DF-THC verification
$VQK verify dqi /path/to/dqi.kmb --shots 102400 --threads 4
$VQK verify dfthcsos /path/to/dfthcsos_dir --R 8 --B 143 --C 143 --shots-per-address 64 --threads 4

# 5. Live-qubit peak & per-region Toffoli profiler (0.3s)
$VQK profile /path/to/circuit.kmb --inputs invsqrt --depth 3

# 6. Fault tracer (finds first dirty reset / outcome-dependent phase / probe mismatch in 0.2s!)
$VQK trace /path/to/circuit.kmb --set x=123
$VQK trace /path/to/circuit.kmb --input /tmp/fail.json

# 7. Instruction-level diff between two circuits
$VQK diff /path/to/base.kmb /path/to/cand.kmb [--canonical]
```

### B. `kickmix-engine` (9.7x Rust AVX-512 Official-Parity Verifier, Diff, Profile, Resident Server) — WSL2
```bash
export KICKMIX_ENGINE_VERIFIERS=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers
export KICKMIX_ENGINE_CACHE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/cache/kickmix-engine
KME=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine

# Health check (confirms avx512 + all 3 official verifiers)
$KME doctor --json

# Full official-parity verification (use --cross-check to validate against official kickmix 1.0.0)
$KME verify dqi /path/to/dqi.kmb --threads 4 --timing
$KME verify invsqrt /path/to/invsqrt.kmb --shots-per-x 64 --threads 4 --timing
$KME verify dfthcsos /path/to/dfthcsos_dir --threads 4 --timing

# Fast paired diff & profile (5s candidate ranking vs 10m full sweep!)
$KME profile dqi base.kmb --out /mnt/d/path/profiles/ --draws 48 --threads 4
$KME diff dqi base.kmb cand.kmb --profile /mnt/d/path/profiles/profile-*.json --n 16 --threads 4
$KME diff invsqrt base.kmb cand.kmb --n 16 --threads 4

# Resident server mode (keeps compiled programs & reference tables in RAM across calls)
$KME serve --socket /tmp/kme.sock &
$KME --via /tmp/kme.sock diff dqi base.kmb cand.kmb --threads 4
$KME --via /tmp/kme.sock stop
```

### C. `qhdl.py` (`manwithacat-tools`) & `qrom-plan` (Chemistry) — WSL2
```bash
export QHDL_OFFICIAL_ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official
export QHDL_WORK=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/work/qhdl
VQCC_PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
QHDL=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl.py

# Health check
$VQCC_PY $QHDL doctor --all

# Structural circuit inspection & exact rewrites
$VQCC_PY $QHDL open -c /path/to/circuit.kmb
$VQCC_PY $QHDL peak -c /path/to/circuit.kmb
$VQCC_PY $QHDL measure-first -c /path/to/circuit.kmb --apply --out /path/to/out.kmb

# Chemistry 5-word QROM bit-packed GF(2) incremental word-flip planner (1,050x faster than Python)
QROM=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/qrom-plan
$QROM info words.npy 0
$QROM check-plan words.npy plan_k0.txt
$QROM screen words.npy plans_dir 0 75 1,2,3,4,5,6 out.tsv 4
```

### D. Santa 2026 C++ Engines & Official Rust Verifier
```bash
SBIN=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin
PUZ=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa/data/puzzles.csv
BEST=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/merged_santa_sota_min.csv

# 1. Slow-cooling grand-canonical annealer (gcg / anneal)
$SBIN/gcg --puzzles "$PUZ" --best "$BEST" --jobs jobs.txt --secs 300 --threads 4 --shi 12 --slo 0.1 --cyc 30 --out out.txt

# 2. Value-set triwalk / hyperwalk / lns (stdin pfmt protocol — see zikuanqi-santa/scripts/engine_driver.py & lns_driver.py)
$SBIN/triwalk --time 30 --seed 1 --T 0.25 --cap 2 --verbose < puzzle.pfmt
$SBIN/hyperwalk --secs 30 --seed 1 --T 0.25 --cap 2 --rb 0.2 --pair 0.2 --verbose < puzzle.pfmt
$SBIN/lns 30 1 < puzzle.lns

# 3. Yeshenyue engines (rebuild / dual / chain — stdin "<seconds> <effort> <plateau>\n<pfmt>"; selftest built-in!)
$SBIN/dual selftest
$SBIN/chain selftest
$SBIN/rebuild 12345 < job.in
$SBIN/dual 12345 < job.in
$SBIN/chain 12345 < job.in
```

```powershell
# Official independent Rust verifier (Windows, <1s for all 1,000 puzzles)
D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe verify `
  --input D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\puzzles.csv `
  --submission D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\merged_santa_sota_min.csv
```

### E. RTX 5050 GPU (CUDA) & SAT / SMT / MIP Solvers
```powershell
# Native Windows GPU + Solvers (RTX 5050 sm_120 CUDA 12.8 + Z3 5.5 + OR-Tools 9.15 CP-SAT + HiGHS 1.16 + PySAT CaDiCaL 1.9.5)
D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe your_script.py
```
```bash
# WSL2 VQCC venv (now includes kickmix + kickmix-engine AVX-512 + z3 + highspy + pysat CaDiCaL 1.9.5!)
/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python your_vqcc_sat_script.py

# WSL2 Solver venv (includes OR-Tools CP-SAT + z3 + highspy + pysat CaDiCaL 1.9.5 + numpy + scipy)
/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/wsl_solver_venv/bin/python your_cpsat_script.py
```

---

## 4. Cloned Apache-2.0 SOTA Repos Ready on `D:\`

Root: `D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\`
- `manwithacat-kickmix-engine/` — Rust AVX-512 simulator + `qrom-plan` (**BUILT & INSTALLED**)
- `jakedamico-vqcc/` — Clang AVX-512 `vqk` verifier/profiler/tracer/diff + C++ generators (**BUILT**)
- `manwithacat-tools/` — `scripts/qhdl.py` (18 plugins), `tools/dfthc-refit/`, `dqi_fast_rank.py`, `chem_loader_checker.py` (**LINKED & DOCTOR OK**)
- `google-vqcc-compilers/src/` — `invsqrt_compiler.py`, `dqi_compiler.py`, `dqi_full_decoder.py`, `gf2_tower12.py` (42-CCX Toom-4 mul, 102-CCX clean inv), `register_allocator.py`, `dfthcsos_factorizer.py`, `select_swap_qrom.py`, `local_score.py`, `benchmark_suite.py`
- `manwithacat-stainless-steel-rat/` — `ssr-rat` guarded circuit rewriter & Lean-backed rules (`quadratic_rank`, `minand_smt`, `crosscut`)
- `eth-sri-reqomp/` — Reqomp space-constrained automatic uncomputation synthesizer
- `zikuanqi-santa/` — `gcg`, `triwalk`, `hyperwalk`, `rb_wrs`, `lns` (**ALL COMPILED**) + drivers (`scripts/slowcool_driver.py`, `engine_driver.py`, `lns_driver.py`, `cpsat_search2.py`)
- `yeshenyue-santa/` — `rebuild`, `dual`, `chain` (**ALL COMPILED**) + `src/cuda_horner.cu` (CUDA K1/K2/K4 prototype; requires `nvcc` if compiling CUDA C++, or port to PyTorch/Triton in `win_gpu_venv`)
