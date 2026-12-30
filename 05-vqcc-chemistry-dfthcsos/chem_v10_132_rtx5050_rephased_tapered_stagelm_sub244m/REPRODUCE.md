<!-- SPDX-License-Identifier: Apache-2.0 -->
# Native Windows reproduction

Run from the assigned folder in PowerShell. Use a clean copy of the sources, two input NPZs, two trees, inputs.json and context.npz in an equivalent research layout for a fresh numerical reproduction. The supplied workspace is resumable. Existing checkpoints are retained. The Python drivers and CUDA source carry Apache-2.0 notices. The molecular inputs and official runtime remain external to the source license.

~~~powershell
. .\env.ps1
python -B unit132.py
& $py -B -u pair132.py P1
& $py -B -u branch132.py J1 P2
python -B -u balance_cpu.py P2_k4 J1_k4 P1_k3
python -B promote.py
python -B -u replay_ab.py
& $py -B -u prefix132.py J1_k3
python -B -u check132.py J1_k3
& $py -B -u backup132.py B1_k3
python -B -u check132.py B1_k3
python -B -u floors132.py J1_k3 B1_k3
python -B -u block_floor.py J1_k3 B1_k3
python -B -u bound132.py J1_k3 B1_k3
python -B -u report132.py
python -B -u chart132.py
python -B manifest132.py
python -B manifest132.py --verify
~~~

GPU processes run serially. Numerical CPU work can overlap GPU computation. The device guard reads only aggregate memory and checks free capacity at admission and throughout the stages. It waits in 30-second increments only below 2,400 MiB, for up to 20 minutes. The exact allocator fraction is the smaller of 0.32 and 2,600 MiB divided by the device capacity. A Windows hard working-set cap is applied before numerical imports. All four requested thread settings equal 1. M.npy stays in #106 and is opened as a read-only NumPy mapping. No training script writes to that mapping. The initial Torch read-only-array warning occurs during the host-to-device copy.

The first development attempt in pilot.log stopped during eigenvector rematching. The exception traceback retained tensor references until interpreter teardown. The next process saw the initial 7,910 MiB of free VRAM again. The corrected driver tests each proposed discrete move with a fresh assignment and releases traceback references before allocator cleanup. Only the k0 seed from that attempt was reused. The two adapt scripts record source preparation and are not runtime steps.

The shared kernel, objective and lock code derives from #130 and its Apache-2.0 dependencies. J1 uses the exact projected #106 StageLM and also runs the unmodified #113 FP64 solver at measurements. B1 substitutes the unmodified FP64 solver at every stage. Both optimize against the tilted training target and measure against the physical matrix after gap correction. Earlier dense prefix words may undergo exact sign changes when a later angle crosses the chart boundary. Their integer status is preserved. All previously locked pair words stay byte-identical. Every final export is independently evaluated from raw FCIDUMP. A passing result requires both errors at most 20 mHa, E_gap at least 3.914912 Ha and official acceptance.


The initial #126 handoff used combined advanced indexing in _build_Y. NumPy produced shape (2926, 95), preventing multiplication by the packing scale. snap132.py selects the group first, then the packed columns. resume_snap.py used this correction on the saved J1 pre-snap table after the failure in prefix.log. The final source invokes the corrected routine directly for both runs. The CPU restart verified an exact packed matrix match. The minimum errors in the diagnostics are numerical bounds with the grouping and all words held fixed.
