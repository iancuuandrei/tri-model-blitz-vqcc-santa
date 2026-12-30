<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo V9-TITAN Turbo

Local research engine for Benchmark III. The archive contains numeric checkpoints and a packed chemistry target. It has no network operations or submission code. Use the detached notebook in an A100 or H100 Colab session. Select **Run all**, then supply the matching archive when prompted. If the archive is already at `/content/colab_v9_turbo.tar.gz`, the prompt is skipped. No mounted Drive is required.

## Linux launch

Use Python 3.11 or newer, g++ with C++17, GNU coreutils, NumPy, SciPy and CUDA PyTorch. CuPy built for the installed CUDA runtime enables NVRTC projector kernels. The PyTorch fallback uses the same differential and adjoint. The runner requires at least 5 GiB free GPU RAM at startup. This check is a minimum preflight and gives no assurance that an arbitrary shape fits. No downloads or pip changes are made.

```bash
cd colab_v9_turbo
bash build.sh
python -B test_cpu.py
python -u -B turbo.py --shapes 15_95_29 24_63_24 --seeds 110 111 --stages 240 --iters 3000 --relations 20 --self-test
```

The notebook runs two seeds on 15/95/29 by default. Change its shapes list to select the other checkpoints. The runner evaluates seeds serially. Each stage allows up to the requested number of L-BFGS iterations. Line search can use additional closure evaluations and tolerance checks can end a stage early. `--iters 6000` selects the higher budget. Set `--graphs` to try CUDA graph capture of the locking objective after a successful basic run. The default runs eagerly. No speedup estimate is used for scheduling.

```bash
# Short GPU integration run, separate from a production search
python -B turbo.py --shapes 15_95_29 --seeds 110 --stages 2 --iters 4 --cg 3 --rounds 2 --self-test --out smoke
# Deep continuous LM followed by a staged mixed suffix
python -B turbo.py --mode both --deep 300 --deep-cg 96 --shapes 9_127_44 9_127_45 --seeds 110 111 --relations 40 --mixed
# Cold continuous search from the packed molecule
python -B turbo.py --mode continuous --cold --shapes 24_63_24 --seeds 110 --deep 300
# External checkpoints, including B=47 or 63, enter through the same shape-inferred path
python -B turbo.py --input /content/seed.npz --mode both --seeds 110 111
# Experimental 6-bit path for an independently qualified seed
python -B turbo.py --input /content/seed6.npz --bits 6 --edges /content/tree.npy --seeds 110
```

## Interfaces and restart

* Continuous files use U of shape (R,B,76), W of shape (R,B,C) and native H2_I of shape (R,C). The lower-case adapter accepts u, w, and optional native o. It re-solves chemistry for uncorrected u,w. Uppercase angle tables contain angle_words, tree_edges and optional brot (default 7). Their H2_I includes the sum of W over B. Do not mix offset conventions. The fixed shifts must agree with the bundled FeMoCo shifts. Experimental inputs require independent qualification.
* The one-body and two-body rows share a 75-edge rooted tree and a carrier per 16 addresses. Scalar `--relations` is a multiple of five from 0 to 70. `--mixed` promotes one transition per four units of five to mod 4, preserving the total relation count. `--levels 1 1 1 1 2 2` sets an explicit right-aligned profile. A supplied `--edges` NPY or NPZ overrides tree selection. The joint optimizer uses a weighted tangent proxy to construct and order trees. The lock phase computes the exact local Schur diagonal on current rows. At exactly zero subtrees the inverse chart can be nonunique.
* The continuous path uses the #105 tilted training target and mixed-precision matrix-free LM. `--self-test` runs the numerical derivative and normal test on the first CUDA shape. The lock phase uses a new fine-grained schedule with #104 StageLM, a masked analytic gradient, FP64 L-BFGS, rank-C covariance updates and CG. A suffix packet comprises all constrained angles for one row and lane. Whole packets or free prefix words are fixed in increasing estimated loss per word. The final correction uses #105 density recovery, copy rotations, FP64 polish and a fresh one-body fit. Metrics use the unmodified packed M.
* The command saves an atomic state after each locking stage and every ten deep LM steps under the selected output directory. Reissue the same command with the same code, inputs and path to resume. Keep the whole job directory when changing machines. Changing arguments or source produces a new job key. A cold start may regenerate its deterministic initializer before loading a saved state. Do not run duplicate jobs against one directory. Colab runtime disk is ephemeral.
* `metrics.json` reports a numerical screen. `candidate.npz` uses the angle-table convention. The continuous mode saves `continuous.npz`. No loader, circuit, eligibility decision, independent raw integral replay or cost is included in this screen. Run the official checks separately. A failed screen remains a failed candidate.

## Standalone floor polish

```bash
python -B lambda_floor_polish.py checkpoints/100.npz checkpoints/60.npz checkpoints/15_95_29.npz checkpoints/24_63_24.npz --out polished --iters 180 --tangent 60
```

The optional tangent phase trades one-body slack for effective normalization on existing physical tables. Its limit is the higher of the starting e1 and 19.5 mHa. Omit it to preserve the less aggressive offset result. The optimizer preserves every direction and per-group W W-transpose. It cannot change the two-body fit. The library function joint_tree_1body.choose returns a tree and proxy losses. solve_one returns physical words, native offsets and measured one-body metrics.

## Source and verification scope

See LICENSE, NOTICE and PROVENANCE.md. SHA256SUMS.txt pins the source and numeric inputs. The Linux build uses `g++ -std=c++17 -O3 -fPIC -shared moves.cpp -o moves.so`. Windows CPU tests used a native MinGW build of the same source. They exercise six- and seven-bit locks and resume, the CPU kernel adjoint, StageLM, three real Schur blocks and the checkpoint adapter. The local verification did not execute a Linux CUDA job. GPU runtime, performance, long-run stability and chemistry outcomes must be measured on the target hardware.
