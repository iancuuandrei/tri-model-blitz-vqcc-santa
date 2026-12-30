<!-- SPDX-License-Identifier: Apache-2.0 -->
# Provenance

The package combines authorized in-house research inputs. Apache-2.0 applies to the solver source. No claim is made over the underlying molecular data. See the retained #105 NOTICE. No public fitting archive, external optimizer implementation, circuit or competition submission service is used.

* #104 contributed schur_fast.py, stage_lm.py, shared_residue.py, onebody_residue.py, moves.cpp and v9_quantizer.py. The native wrapper was extended to 6 bits. The V9 quantizer remains available as a reference path. Turbo uses fine4.py.
* #105 contributed M.npy, context.npz, inputs.json, the four continuous checkpoints, the chemistry functions, the coupled continuous LM, CUDA projector formulas and pivoted-Cholesky seeding. The portable adaptation replaces Windows device setup and hard-coded binaries with an optional CuPy NVRTC path and a PyTorch fallback. The supported runner uses read-only mapping for M.npy. The GPU gets a separate tensor.
* Checkpoints 100.npz and 60.npz are the internal seven-bit controls for 11/127/37 and 28/63/24. The 100 checkpoint supplies the fixed shift and bank prefix. Packed input fingerprints in inputs.json refer to the upstream #105 extraction. The manifest in this directory identifies all distributed bytes.
* #110 supplies the reverse joint tree search, eigenpair search, copy-space and native offset polish, Linux adaptation, resumable fine-grained lock schedule, runner, regression checks and packaging. This implementation is independent of any later locking campaign. The notebook and archive are local artifacts. Neither was published.
