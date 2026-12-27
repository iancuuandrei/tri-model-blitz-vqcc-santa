"""Fit the capacity law e2 ~ kappa / (R B^2)^alpha on independently re-measured checkpoints.

Every wave-12 raw-FCIDUMP screening checkpoint is re-evaluated on OUR M_pack (exact e2); the exact
frame decompositions of 03_checkpoint_diagnostics*.json are merged in when available.
"""
import importlib, json
import numpy as np
import fx_common as fx
diag = importlib.import_module("03_checkpoint_diagnostics")

m = fx.build_mpack()
tags = ["s15_63_28", "s15_63_30", "s14_67_30", "s13_72_32", "s12_79_35", "s10_94_42", "s9_105_45",
        "s9_127_40", "s9_127_45", "s10_127_41", "s11_127_37", "s12_127_36", "s13_127_33"]
extra = {}
for f in ("03_checkpoint_diagnostics_10bit.json", "03_checkpoint_diagnostics_light.json"):
    p = fx.HERE / "results" / f
    if p.exists():
        for d in json.loads(p.read_text()):
            extra[(d["R"], d["B"], d["C"])] = d
rows = []
for t in tags:
    e, f = diag.best_screen(t)
    u, w = diag.load_ckpt(f)
    R, B, C = w.shape
    e2 = 1e3 * fx.e2_of(m, fx.unit(u), w)
    row = {"file": f.name, "R": R, "B": B, "C": C, "RB": R * B, "RC": R * C, "RB2": R * B * B, "A": 76 + R * B,
           "e2_mHa": e2, "stored_err2_mHa": 1e3 * e, "e_times_RB2": e2 * R * B * B}
    d = extra.get((R, B, C))
    if d:
        for k in ("e_rankC_mHa", "e_psd_mHa", "e_free_mHa", "e_fullcore_mHa", "rank_sweep_mHa"):
            if k in d:
                row[k] = d[k]
        row["epsd_times_RB2"] = d["e_psd_mHa"] * R * B * B
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "rank_sweep_mHa"})

def fit(xs, ys):
    lx, ly = np.log(xs), np.log(ys)
    a, b = np.polyfit(lx, ly, 1)
    res = ly - (a * lx + b)
    return {"alpha": -a, "kappa_if_alpha_1_geomean": float(np.exp(np.mean(ly + lx))), "log_rms_residual": float(np.sqrt(np.mean(res ** 2))),
            "max_abs_rel_dev_from_alpha1": float(np.max(np.abs(np.exp(ly + lx) / np.exp(np.mean(ly + lx)) - 1.0)))}

ok = [r for r in rows if r["RC"] >= 400]                     # drop the rank-starved (9,127,40)
out = {"rows": rows,
       "fit_e2_all_RC_ge_400": fit(np.array([r["RB2"] for r in ok], float), np.array([r["e2_mHa"] for r in ok])),
       "fit_e2_vs_total_params_RB(75+C)": fit(np.array([r["RB"] * (75 + r["C"]) for r in ok], float), np.array([r["e2_mHa"] for r in ok])),
       "fit_e2_vs_RB": fit(np.array([r["RB"] for r in ok], float), np.array([r["e2_mHa"] for r in ok])),
       "fit_e2_vs_RC": fit(np.array([r["RC"] for r in ok], float), np.array([r["e2_mHa"] for r in ok]))}
okp = [r for r in ok if "e_psd_mHa" in r]
if okp:
    out["fit_epsd_RC_ge_400"] = fit(np.array([r["RB2"] for r in okp], float), np.array([r["e_psd_mHa"] for r in okp]))
fx.dump_json(fx.HERE / "results" / "13_law_fit.json", out)
for k, v in out.items():
    if k != "rows":
        print(k, {a: round(b, 4) for a, b in v.items()})
