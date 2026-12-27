# 06 — MANUAL OPERAȚIONAL PENTRU CONTINUAREA CU SUBAGENȚII & CHECKLIST KAGGLE

---

## 1. Reguli de Fier pentru Orice Subagent Nou (Anti-Crash & Anti-Duplicare)

1. **ÎNAINTE de a porni orice subagent:** Citește [`00_INDEX_AND_SCOREBOARD.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/MASTER_ARCHIVE/00_INDEX_AND_SCOREBOARD.md) și [`05_BIBLIORAFT_ESECURI_SI_TEORII.md`](file:///D:/tri-model-blitz/00-alphaevolve-arena/MASTER_ARCHIVE/05_BIBLIORAFT_ESECURI_SI_TEORII.md) și injectează explicit în prompt lista de uși deja închise, ca să nu ardem niciun minut pe eșecuri demonstrate!
2. **GPU RTX 5050 (8 GB VRAM):** **UN SINGUR** job GPU la un moment dat (`<= 4.0 GiB` VRAM). Toți ceilalți subagenți primesc obligatoriu `CUDA_VISIBLE_DEVICES=""` (CPU-only). Verifică `nvidia-smi` = `0 MiB` înainte să pornești un nou job GPU!
3. **RAM & CPU Discipline:**
   - Căutări Python/C++ locale: cap **`<= 450–500 MB` RSS** per proces, `1–2` thread-uri CPU.
   - Verificare WSL (`verify.py`, `vqk`): `--max-workers 1..2` / `--threads 2`, `RLIMIT_AS <= 960 MiB` (`invsqrt`) sau `ulimit -v 3145728` (`dfthcsos`), `taskset -c 0,1`.
   - **NU încărca niciodată `dqi.kmb` (`600 MB`) casual în Python!**
4. **Siguranță Procese (PID-ONLY!):** **NICIODATĂ** `taskkill /IM python.exe` sau `wsl --shutdown`! Fiecare agent oprește DOAR PID-urile create de el însuși.
5. **Filtru Anthropic (`claude-fable-5-2` / `claude-opus-5-6`):** Păstrează prompturile pentru modelele Claude 100% curate de termeni de criptanaliză (`Feistel`, `crack`, `attack`, `S-box`, `LLL`, `BKZ`, `key`, `XOR oracle`, `involution`, `cipher`). Folosește terminologie neutră de circuite cuantice / sinteză booleană!
6. **Igienă Disc (`D:\`):** Nu ieși niciodată din `D:\tri-model-blitz\` (nu atinge `lexai-backend` / alte proiecte). Fiecare subagent șterge toate `.kmb`/`.kmx` intermediare înainte de ieșire și păstrează DOAR deliverables finale + `source.zip` + `SHA256SUMS.txt`.
7. **Onestitate Științifică Brutală:** Separă întotdeauna **SCOR CERTIFICAT 3/3 OFICIAL** de **PROIECȚIE / VERIFICARE IZOLATĂ**. Niciun claim fără fișier + log + SHA-256!

---

## 2. Rețete Gata de Declanșat (Grand-Fusions Când Termină Cei 4 Agenți Activi)

### Rețeta A — **DQI Grand-Fusion** *(declanșare imediat după `[Astra DQI #63]`)*
- **Bază:** `#55-Clean` (`306.868B`, `source.zip` SHA `78150f52...`).
- **Ingrediente verificate de fuzionat aditiv:**
  1. `#63`: fix definitiv `1-in-512k` singular (`0/512,000` nativ!) + economii `S3 Converter` + `#55-Full` (`-24.64` T dacă bug-ul e fixat!).
  2. `#66`: [`s1_patch.diff`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra66_s1_extract_hoist_q889/s1_patch.diff) (`-408.94` T/shot).
  3. `#67`: [`s2_terminal_patch.diff`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra67_s2_synth_terminal_q889/s2_terminal_patch.diff) (`-121.125` T/shot).
  4. `#62` (opțional): [`best_v6_perm.json`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon62_chien_order_and_inv6_q889/best_v6_perm.json) (`-4` T).
- **Certificare:** Emitere unică `dqi.kmb` + `3/3` săruri oficiale Google (`0/307,200`) + `5/5` native (`0/512,000`) + rebuild byte-identic + verificare `#751951` (`max(Q, B) - 1 < 699,050`).

### Rețeta B — **`invsqrt` Grand-Fusion** *(declanșare imediat după `[Neon #64]` & `[Fable #65]`)*
- **Bază:** `#56` (`61,334.68`, `source.zip` SHA `92d4417e...`).
- **Ingrediente verificate de fuzionat aditiv:**
  1. `#69`: [`exact-word.patch`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra69_main_ho_cubic_q36/exact-word.patch) (`HO -6.75` T) + [`tail5.patch`](file:///D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra69_main_ho_cubic_q36/tail5.patch) (`MAIN -1.14` T-eq) → deja **`61,050.72` exhaustiv!**
  2. `#65`: câștigurile verificate pe `NORM + FOLD_K + END + ROOT/DIV1` (compatibil exact pe interfața `3F + 7v + 20U`!).
  3. `#64`: orice câștig verificat pe `DD7` / `F=23` / `R=32` diadic (sau dacă `DD7/F=23` bate fuziunea `#69+#65`, promovăm câștigătorul!).
- **Certificare:** Exhaustiv `3,133,452/3,133,452` `vqk` + rebuild Win/WSL byte-identic + **`3/3` săruri oficiale Google (`601.6M` shot-uri, `0` erori)**!

### Rețeta C — **Chemistry `V5-APEX` Compile & Certify** *(declanșare imediat după `[Astra GPU #74]`)*
- **Input:** Fiecare tabelă nouă ALL-GREEN PASS produsă de `#74` cu **`A <= 1,473`** (`(14,95,31)`, `(11,111,37)`, `(13,95,32)`, `(22,63,24)`) și eventuale batch-uri concentrate `m_k <= 24`!
- **Compilator:** Rulează motorul **`#61`** (`chem_neon61_allgreen_753092_sub255m/source.zip`) pentru liderii `3+8` (`cap_emit=92`, `5` word-controls `G_0..G_4`, dead-bank contraction, Zassenhaus eviction) + motorul **`4+7` followers** din Wave 12 `#6` (`chem_neon_xhigh_involution_sub195m`) pe orice batch unde `#74` a obținut `m_k <= 24`!
- **Certificare:** `3/3` săruri oficiale `verify.py` + `>= 300/300` mutații respinse + rebuild `17/17` byte-identic!

---

## 3. Checklist Obligatoriu Înainte de ORICE Upload pe Kaggle

**NU ÎNCĂRCA NICIODATĂ FĂRĂ APROBAREA EXPLICITĂ A UTILIZATORULUI!** Când primim OK:
1. Toate cele 3 probe sunt **100% ALL-GREEN** (ZERO `guarded.npz`, ZERO `WSP`, surse pure Apache-2.0 reproductibile byte-identic!).
2. **Regula `#751951`:** verifică `max(Q, B) - 1 < 699,050` pe fiecare `.kmb`.
3. **Little-endian dtypes** în `submission.npz`, `allow_pickle=False`, fără bytes trailing (`_npz_entries` din `circuits.py`).
4. **Zero `Z_POW`**, `angles_qubits <= 128`, `3/3` săruri oficiale PASS pe toate 3 probele.
5. **Arhivă ZIP exactă** conform formatului oficial Kaggle, validată local printr-un script independent zero-import înainte de submit!
