<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo · V9 TITAN SUB200M

Deschide **FeMoCo_V9_SUB200M_Colab.ipynb** în Google Colab, selectează un runtime **A100 sau H100**, alege presetul și apasă **Run all**. Autorizează accesul la propriul Drive când îl cere Colab. Arhiva trebuie să rămână în `MyDrive/vqcc_chem_colab_v9_sub200m/`. Notebookul verifică SHA-256 înainte de extracție, compilează două biblioteci C++, rulează testele CPU și verifică tabelele #106 direct pe FCIDUMP. Apoi pornește antrenarea. **Nu trimite nimic la Kaggle.**

| Preset | Ce rulează | Obiectiv experimental |
|---|---|---|
| A · implicit | 24/63/24, două seeduri, LM continuu din 13,471875 mHa, 7 biți, Schur 63×63, patru tranziții M16 | ≤12,4 mHa continuu, 218–232M dacă se confirmă chimia și costul circuitelor |
| B | 15/95/29 din tabelul margin și din factorii continui, trei seeduri pentru fiecare, 8/10/12 tranziții M16 | 230–238M în funcție de circuite |
| C | LM continuu din 26/63/20, 16/95/26 și controlul 24/63/20, două seeduri fiecare | test de fezabilitate sub 200M |

**SUB200M este o țintă.** Nu avem un scor verificat la acest nivel. Cele două tabele pe 7 biți au e₂ de 19,256476 și 19,900879 mHa. Cel mai bun rezultat grupat pe 6 biți din testul CPU a fost 124,737842 mHa. De aceea presetul C folosește doar pornirile continue. Nu include antrenarea experimentală pe 6 biți. 24/63/20 este o comprimare ajustată separat în #109. Celelalte două porniri C folosesc îmbogățirea spectrală.

## Reluare și rezultate

Salvările locale sunt în `runs/<preset>/`. Fiecare job scrie starea LM la 10 pași și starea fine4 la fiecare etapă finalizată. Procesul copiază fișierele modificate la fiecare 600 de secunde, după fiecare job și la ieșirea normală, sub `MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/<versiune>/<preset>/`. O deconectare bruscă poate pierde lucrul de după ultima copie terminată sau din etapa curentă. Pentru reluare, păstrează presetul și setările și rulează din nou. Evită două sesiuni simultane pe aceeași destinație. Rezultatele vechi sunt separate prin semnătura sursei, parametrilor și codului.

- `continuous.npz` păstrează offsetul intern. Pentru tabelele cu unghiuri, `H2_I` include suma ponderilor.
- `candidate.npz` păstrează tabela inițială de 7 biți. `follow*/follower.json` identifică cea mai bună reparare a tranzițiilor. Ambele trec prin verificarea numerică oficială în Colab.
- În `*.raw.json`, verifică `chemistry_pass`, cele două erori în Ha, normalizarea și limitele de CCX. Aceste limite presupun J=5 și lățime maximă 128. Verificarea fizică a loaderelor rămâne separată.
- A și B rulează până la 360 de pași LM, 240 de etape cu până la 4.000 de iterații L-BFGS fiecare și două actualizări StageLM pe etapă. C rulează doar LM. Campaniile pot continua peste mai multe sesiuni. Opțiunea de test rapid folosește un director separat.

## Linux / CUDA

Use Python 3.11+ with NumPy, SciPy, a CUDA build of PyTorch, matching NVRTC, g++ and optionally CuPy. Run from the extracted folder.

```bash
bash build.sh
python -B raw_check.py
python -B campaign113.py A --quick
python -B campaign113.py A
python -B campaign113.py B
python -B campaign113.py C
```

Choose one campaign at a time. Add `--backup /path/to/backup` to enable periodic mirroring on Linux. For strict FP32 normal products add `--strict-fp32`. To disable CUDA graph capture set `TITAN_GRAPHS=0`. The standard presets allow TF32 on eligible FP32 matrix products after the derivative check. Residual acceptance, final chemistry and staged fine4 use FP64. CuPy is optional for projector kernels. The #106 angular path uses NVRTC directly.

The #113 relax98 and follow100 modules implement the block-refit and transition constraints for these sizes. They preserve suffix rows during refinement. They do not synthesize physical circuits or extend the historical fixed-size #100 compiler. The original #106 paired trellis is available through followers.py and codes.py. The deep overlapping suffix uses a separate projection with low-bit equality and exact four-row XOR minimization. A zero-cost padded tail respects incomplete banks. Rank and mask tests are independent of chemistry. The CPU tests and raw packed checks were run locally. CUDA and the hosted Colab environment were not exercised in this CPU-only build.
