# FeMoCo V7-APEX — Google Colab A100 / H100 Co-Training Bundle

100% ALL-GREEN cold-FCIDUMP package (unmodified Google `dfthcsos` verifier + `FeMoCo76o113e.fcidump` + `fixed_shifts.npz` + Apache-2.0 V7-APEX Linux CUDA/NVRTC stack + C++20 kernels + pure `M=16` sign gauge + `#79` 14/14 protected Givens tree). **ZERO `guarded.npz`, ZERO `WSP`.**

## Quick Start in Google Colab
1. Open Google Colab → **File → Open notebook → Google Drive** → select **`Colab Notebooks/FeMoCo_V7_Colab_A100.ipynb`**.
2. Set **Runtime → Change runtime type → A100 GPU** *(best value for native FP64)* or **H100 GPU**.
3. Click **Runtime → Run all** (Cells 1–3).
   - **Cell 1:** Benchmarks native FP64 throughput (A100 ~9–19 TFLOPS, H100 ~30–60 TFLOPS vs RTX 5050 ~0.18 TFLOPS) and mounts Google Drive.
   - **Cell 2:** Unpacks `/content/drive/MyDrive/vqcc_chem_colab/vqcc_chem_colab_v7.tar.gz` to local SSD `/content/vqcc`, compiles all 4 C++20 `.so` kernels (`libtrellis.so`, `libchain.so`, `libplanes.so`, `libhybrid77.so`), verifies all 4 official SHA-256 hashes, and smoke-tests NVRTC CUDA kernels.
   - **Cell 3:** Launches `colab_orchestrator.py` in parallel multi-worker mode (`4` workers on A100 40GB, `6` workers on A100/H100 80GB, ~1 GB VRAM each) and auto-syncs every winning `.npz`, `.official.json`, `.widths.json`, and `colab_scoreboard.csv` to `/content/drive/MyDrive/vqcc_chem_colab/results/`.

## Available Campaigns (dropdown in Cell 3)
- **`sub243_strike` (Recommended first):** Multi-seed sweep of `G948` (`9/127/48`, `A=1,219, Q=405`), `G945` (`9/127/45`, exact `guarded.npz` shape!), `B` (`10/127/43`, `A=1,346, Q=405`), `E` (`11/127/39`, `Q=405`), and `D` (`11/127/37`, `Q=405`) → tree probe (`native/skew/refined/protected`) → 3-pass `SHL320` relock → `focus` → pure-`M16` deep follower co-training (`nf = 8..12`, `m = 24..16`, `L = 15 & L = 12`).
- **`a1219_blitz`:** 6–12 seed blitz strictly on `A = 1,219` (`9/127/45` & `9/127/48`, `Q = 405`).
- **`deep_cotrain`:** Focused deep pure-`M16` follower chains (`m = 24..16`, `L = 15 & L = 12`) on `10/127/43`, `11/127/37`, `10/127/47`, and `11/127/42`.

## Pull Passing Winners Back to Windows PC (for Local `#77` Hybrid Compiler & 3/3 Official WSL Certification)
```powershell
rclone copy gdrive:vqcc_chem_colab/results D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\colab_a100_femoco_v7\pulled_results --progress
```
