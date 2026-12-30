# V8-OMEGA integration

**Research only.** Keep the live trainer and every last-good checkpoint unchanged. This package implements the hard CPU projection and a device-local, differentiable fixed-delta step. The runner tested the latter on CPU only. The frozen and recovered angles do not qualify for promotion.

## Files and units

Use `v8_cp_plugin.py`, `cp_solver.py`, `m32_cp_compiler.py`, `kernels.cpp` and the matching `kernels.dll` together. The DLL uses the build host's native instruction set. Rebuild with `python -B build.py` on a different Windows CPU using MinGW g++ and psutil. The compiler and training loss do not need the DLL. The CPU refresh needs NumPy, SciPy and the DLL. Only `train_step` imports PyTorch, inside the function. Importing the plugin never changes a device, process environment or working directory.

- Use physical uint8 words of shape `[A,75]` and integer edges of shape `[75,2]`. The order pairs batch k−1 with k. For K locked transitions the slice begins at `5*(14-K)` and has K+1 five-word endpoints.
- The original weights have shape `[R,127,C]`. Keep the copy offset `o = H2_I - W.sum(1)`. Carry W on its 127-row axis within each rho and every row-indexed optimizer buffer together. The first 76 one-body rows permute separately. Recompute the continuous chart and reset its angle optimizer moments after an orientation change.
- H is a finite nonnegative squared-bin weight for every angle, including the first 76 rows. One bin is π/64. H in the experiment includes the squared angle step. Use float64 for an exact CPU comparison.
- A full35 plan has `s=128` and pays the full basis. Its circular payload has no fixed signs. A full30 or L6/L8/L12 plan has `s=64`. It keeps bit six XOR bit five fixed to the same bank label on every batch, including the preceding leader. There are 30 independent delta bits. Five free signs and 35 independent bits cannot be assumed simultaneously.
- The M32 solver accepts A of 1473, 1346 or 1219. The chemistry study used only A of 1473. M16 product baselines are specialized to A of 1473. Budgets in the public wrapper are 135, 149, 170 and 183.

## Refresh on a CPU worker

The following example uses a 42 or 37 copy base and a compatible official math module `dm`. The array `h0` is the fixed-shift one-body target before subtracting the X and offset contraction. The driver creates it directly from the official reader. To run on an existing chart, call `fit_suffix` on that exact chart and omit the relabeling step.

```python
import numpy as np
import cp_solver as cp
import v8_cp_plugin as v8

K = 2
charts, sign_error = v8.gauge_check(q, tree, dm.reconstruct_u_vectors)
H = cp.stiffness(q, tree, W, o, dm, h0)
src, edges, W_new, offsets, H_new, order = cp.prepare_layout(
    q, tree, W, o, H, K, 32, dm
)
proposal = v8.fit_suffix(src, H_new, locks=K, ccx=183,
                         method="full30", passes=2)
words = proposal["words"]
plans = proposal["plans"]
delta = proposal["delta"]
proof = v8.compile_suffix(words, plans)
```

The ascending and descending passes recompute the whole-chain cost for a replacement XOR. At each row and lane, fix the other transitions. Let L(u) be the total left cost for anchor u and R(v) the right cost for anchor v. The candidate price is min over u of L(u) + R(u XOR d). The CPU fitter accepts a proposal only if the weighted price falls. A final common-word solve searches all 64 or 128 anchors. The unsigned plan arrays use one bit per high or low coordinate in U and V, and five little-endian lane values in W. Here W in a CP plan is an output mask, independent of the chemistry weights.

When all suffix edges are disjoint terminal rotations, `rematch(src, edges, W_new, H_new, delta)` solves each within-rho destination assignment exactly for fixed six-bit deltas. It returns new slot to old slot indices, the transported source, projected words, W and H. Use those returned arrays together. This method checks disjointness. It does not apply to a general long chain. For fractional targets, pass the desired post-chart bins of shape `[A,K+1,5]` to `fit_suffix(target=...)`. The initialization uses the snapped words. Conditional passes and final anchor selection use the fractional target.

## Inner training step

Freeze the discrete plans between refreshes. Move the entire row-aligned delta tensor to the training device once. Gather the same row indices for theta, H and delta. The temporal order in a minibatch must stay intact. The six-bit chart uses signed payload bins in [−32,31], computed as `((q.astype(int)+32)%64)-32` on each physical word. The actual angle includes an additional π times the bank's sign label. Supply the signed payload to the projection. Reapply the sign before computing physical chemistry.

```python
import torch

# All inputs below are aligned tensors on the trainer's selected device.
# theta is in chart bins, H_batch in squared-bin units, D_batch in uint8.
hard, penalty = v8.train_step(theta, H_batch, D_batch, s=64)
physical_radians = hard * (torch.pi / 64) + bank_sign[:, None, :] * torch.pi
loss = chemistry_loss(physical_radians, W_train, offsets_train) + mu * penalty
loss.backward()
```

For full35 use `s=128`, physical bins and no sign addition. The hard forward uses the best shared word for the entire chain. Its backward pass is an identity straight-through estimator. The separate penalty is the sum of H times squared distance to that word path, with H detached. Its derivative away from ties and circular cuts is 2H times the signed residual. Equal costs choose the smallest anchor. Scale mu for a sum over the actual minibatch. The refresh is discrete and has no gradient. Solver masks, shears and row orders are fixed between refreshes. There is no measured GPU speed, memory requirement, recommended training schedule or validated SHL320 convergence here.

## Export and release gates

1. Reconstruct physical integer words with the correct seven-bit chart. Validate the chart at all addresses and both endpoints. A gauge conversion is exact for complete vectors but can change the delta tensor.
2. Run `compile_suffix` and reprice the leader and all untouched loaders on the changed table. A zero-input leader has no borrowed signs. Freeze a plan only with its exact input order, words, checks and shear. Restore the selector at the end of each loader.
3. For each k, use `m32_cp_compiler.compile_cp` on five-lane packed endpoint integers and serialize with `kmx(ops)`. A full-unary plan also accepts `compact_cp` for paired masks. Recheck each emitted circuit with `prove`. The saved suffix proofs alone do not price a trained full pass.
4. Save `H2_I = offsets_train + W_train.sum(1)`. Recompute U from the actual words and tree. Evaluate both errors, Λ, gap and λ_eff on the official raw inputs. A smaller proxy or a complete symbolic trace is insufficient for release. No official salts, live GPU experiments or submissions are included.
