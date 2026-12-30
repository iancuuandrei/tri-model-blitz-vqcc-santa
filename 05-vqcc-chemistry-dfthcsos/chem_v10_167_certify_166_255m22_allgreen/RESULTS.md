# V10-TITAN #167 — Official 3/3 Google WSL Certification of `#166` (`255,221,641.2722467`)

**Status:** **CERTIFIED — 3/3 Official Unmodified Google WSL PASS** (`282,816` total verified shots, `0` errors, `0 Z_POW`, Peak WSL RSS `951,580 KiB = 929.28 MiB`, no upload).

## Summary

| Metric | Certified Result |
|---|---:|
| Exact official score | **255,221,641.2722467** |
| Improvement vs CERTIFIED `#148` (`255,449,772.34824422`) | **−228,131.08** (`0.000000 mHa` chemistry loss) |
| `angles_toffoli_per_pass` | **3,590.0** (`−6.0 CCX/pass` via exact Givens dead cells on `B10/B12/B14`) |
| `toffoli_count` (`T`) | 13,425.0 |
| `num_qubits` (`Q`) | 405 (`angles_qubits = 128`) |
| `lambda_eff` | 46.940550616777564 |
| `verified_shots` (3 salts) | 282,816 (`3 × 94,272`, `0` errors) |
| Peak WSL RSS | 951,580 KiB (`929.28 MiB`) |

## Salt Verification Table

| Salt | Status | Shots | Exact Score | Peak RSS (KiB) | Log |
|---|---|---:|---:|---:|---|
| `""` | PASS | 94,272 | 255,221,641.2722467 | 951,580 | [salt0.json](verify_logs/salt0.json) / [salt0.time.txt](verify_logs/salt0.time.txt) |
| `"allgreen166-A"` | PASS | 94,272 | 255,221,641.2722467 | 951,192 | [salt1.json](verify_logs/salt1.json) / [salt1.time.txt](verify_logs/salt1.time.txt) |
| `"allgreen166-B"` | PASS | 94,272 | 255,221,641.2722467 | 951,172 | [salt2.json](verify_logs/salt2.json) / [salt2.time.txt](verify_logs/salt2.time.txt) |

## Checksums (SHA-256)

- `release/best.zip`: `40b3185bba9fa406604bd2e413740b66f0e360d35f870de9843de81e210c40e3`
- `submission_sha256` (verifier): `101e89f656ed1d35c3ec44edc89ac73234abf929ef24f84d6ff597debc403bd5`
- `dfthcsos/verify.py` (unmodified official): `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`
