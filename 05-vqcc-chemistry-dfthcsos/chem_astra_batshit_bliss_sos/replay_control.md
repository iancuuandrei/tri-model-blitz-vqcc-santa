# Replaying the inherited control

Use this archive for a separate historical control and the fixed-table refit. It contains the supplied strict-source.zip and the original local fast_meet.cc. The control's numerical seed came from Ertuğrul Özer's Apache-2.0 V15 archive. See strict/NOTICE after extraction. No claim is made that the numerical seed can be retrained from the FCIDUMP by the control scripts.

Extract strict-source.zip into the strict directory under this one, preserving the existing hierarchy. Work inside the VQCC root at sota_strike/your-directory on the supplied WSL setup. From a clean extraction run

~~~bash
bash replay_control.sh
bash run_wsl.sh proof strict/rebuilt-strict
bash run_wsl.sh verify strict/rebuilt-strict
../../.venv/bin/python -B check_receipt.py strict/rebuilt-strict
~~~

The supplied strict archive's rebuild.sh tries to compile erase.cc, a file present only in a different branch of the compiler. replay_control.sh drops that one unused compile line in a local copy. The selected strict path calls c4.py and solve143.py, uses the supplied C-4 source plans and compares all emitted member hashes. The wrapper builds fast_meet.so as well. The strict control does not use it. The raw-data generator in source.zip calls its rank-search function and checks the answers by elimination.

For the guarded numerical experiment, in native Windows Python with NumPy and SciPy, set DFTHCSOS to the official package directory and OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. Run the following in sequence.

~~~text
python -B raw.py
python -B metrics.py
python -B guard.py
python -B offset.py
python -B rotate.py interior:7:84
python -B restore.py
~~~

The preliminary interior stage drops slightly below the gap gate. The final step restores the gate and writes refit.npz only if both errors are strictly below 19.95 mHa. This numerical experiment leaves the original word and tree data unchanged. The refit is a local screen and does not have a circuit score. The supplied strict replay uses the original guarded weights.
