<!-- SPDX-License-Identifier: Apache-2.0 -->
# Native Windows reproduction

Use PowerShell from this workspace. The supplied paths assume the original research layout. All generated files, caches and temporary files belong under this directory. The official FCIDUMP, fixed shifts, verifier and Windows PyTorch environment remain external. The only packed matrix read by the optimization is the #106 M.npy mapping opened in read-only mode. The exact upstream Python and numeric digests are recorded in [source_pins.json](receipts/source_pins.json).

To verify the delivered files without regenerating results, run

~~~powershell
. .\env.ps1
python -B manifest133.py --verify
~~~

For fresh numerical runs in an equivalent layout, start with the source files, LICENSE, NOTICE, inputs.json, context.npz, inputs, baseline and the B1 and P1 wave files. Retain the empty directories runs, exports, receipts, compiled_best and logs. Existing completed exports are preserved by lock133.ps1. A partial checkpoint includes the active mask, current angles, W, one-body fit, damping, seed, stage count, history and source digest. Numeric reductions and restarting the auxiliary density fit can change the final low bits.

~~~powershell
. .\env.ps1
python -B order133.py
& .\lock133.ps1 -Names @('B1_k3')
$env:CAP133_MIB='1250'
& $py -B -u wave133.py
python -B -u balance_cpu.py T24_k2
& $py -B -u extend133.py
Remove-Item Env:CAP133_MIB
python -B -u replay_ab.py
& .\lock133.ps1 -Names @('D24_k2','D34_k3')
$keys = @('B1_k3','D24_k2','D34_k3')
python -B -u floors132.py @keys
python -B -u block_floor.py @keys
python -B -u bound132.py @keys
python -B report133.py
python -B trajectory133.py
python -B manifest133.py
python -B manifest133.py --verify
~~~

The example runs GPU tasks sequentially. In the recorded run, wave133 and extend133 ran one at a time alongside the B1 prefix, each under a separate 1,250 MiB ceiling. The 24/63/24 locks run sequentially after B1 releases. Each GPU process checks the free-memory threshold at admission and throughout the solve. The default allocator cap is min(0.34 × total capacity, 2,800 MiB). Each process sets a hard Windows working-set limit before numerical imports. All four requested numerical thread limits equal one.

The search uses fine4.lock_batch for every prefix packet. The 76 one-body addresses are optimized separately, with the original committed suffix protected. Physical stage measurements are auxiliary fits and do not replace the two-body objective. The full official molecular replay runs separately in a CPU-only process. The fixed-word lower bounds use FP64 relaxations and do not establish limits on other words.
