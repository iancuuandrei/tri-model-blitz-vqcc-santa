"""Independent re-measurement + exact frame-capacity decomposition of trained continuous factorizations.

For every checkpoint (frames u (R,B,76), weights w (R,B,C)) this script reports, on OUR M_pack built from
the official FCIDUMP:

  e2_stored      : ||M - M(u,w)||_F                                      (re-measured, not trusted)
  e_rankC        : best rank-C PSD weights for the SAME frames            (BCD from stored weights)
  e_psd          : PSD weights of any rank (C = B relaxation)             (convex optimum for these frames)
  e_free         : any symmetric block core                               (linear least squares)
  e_fullcore     : ordinary THC on the union of all R*B vectors           (no block-diagonal restriction)
  rank sweep     : e_rankC'(frames) for several C'

so the residual is split exactly into  frame deficit (B, R)  vs  rank deficit (C)  vs  block structure.

usage: python 03_checkpoint_diagnostics.py [tag ...]
"""
import sys
import time
from pathlib import Path

import numpy as np

import fx_common as fx
from fx_frame import Frames

W12 = fx.ROOT / "sota_strike" / "chem_astra_wave12_allgreen_b7_sub220m" / "work"
OP56 = fx.ROOT / "sota_strike" / "chem_opus56_femoco_physics_basin" / "work"


def load_ckpt(path: Path):
    z = np.load(path, allow_pickle=False)
    if "V" in z.files:
        return np.array(z["V"]), np.array(z["W"])
    if "theta" in z.files:                              # sibling format: angles (radians/pi?) + edges
        w = np.array(z["w"])
        th = np.array(z["theta"])
        u = fx.reconstruct_u_vectors(th / np.pi if np.abs(th).max() > 1.0001 else th, np.array(z["edges"]))
        return u.reshape(w.shape[0], w.shape[1], -1), w
    return np.array(z["U"]), np.array(z["W"])


def best_screen(tag: str):
    """Best (lowest stored err2) screening checkpoint of a wave-12 shape tag such as 's9_127_45'."""
    best = None
    for f in sorted(W12.glob(tag + "*.npz")):
        try:
            z = np.load(f, allow_pickle=False)
            if "V" not in z.files or "err2" not in z.files:
                continue
            e = float(z["err2"])
        except Exception:
            continue
        if best is None or e < best[0]:
            best = (e, f)
    return best


def diagnose(name: str, u: np.ndarray, w: np.ndarray, m: np.ndarray, sweep_c=True, light=False):
    t0 = time.time()
    R, B, C = w.shape
    u = fx.unit(u)
    out = {"name": name, "R": R, "B": B, "C": C, "RB": R * B, "RC": R * C, "RB2": R * B * B}
    out["e2_stored_mHa"] = 1e3 * fx.e2_of(m, u, w)
    fr = Frames(m, u)
    out["frame_dims"] = fr.dims
    out["frame_cond_max"] = max(fr.cond)
    # warm start from stored weights: H = L^T (w w^T) L
    h0 = [fr.l[r].T @ (w[r] @ w[r].T) @ fr.l[r] for r in range(R)]
    out["e2_check_kernel_mHa"] = 1e3 * fr.err(h0)
    nsw = 60 if light else 300
    hc, hist = fr.bcd(rank=C, init=h0, sweeps=nsw, tol=1e-6 if light else 1e-7)
    out["e_rankC_mHa"] = 1e3 * hist[-1]
    out["bcd_sweeps_rankC"] = len(hist) - 1
    hp, histp = fr.bcd(rank=None, init=hc, sweeps=nsw, tol=1e-6 if light else 1e-7)
    out["e_psd_mHa"] = 1e3 * histp[-1]
    out["psd_ranks"] = [int((np.linalg.eigvalsh(h) > 1e-9).sum()) for h in hp]
    if not light:
        hf, ef, itf = fr.solve_free(iters=600)
        out["e_free_mHa"] = 1e3 * ef
        out["free_cg_iters"] = itf
    efc, rk = fr.full_core_error()
    out["e_fullcore_mHa"] = 1e3 * efc
    out["union_rank"] = rk
    if sweep_c:
        sweep = {}
        ranks = {max(8, C - 8), max(8, C - 4), C + 8} if light else {max(8, C - 12), max(8, C - 8), max(8, C - 4), C, C + 4, C + 8, C + 16, C + 32}
        for c2 in sorted(ranks):
            if c2 > B:
                continue
            _, hh = fr.bcd(rank=c2, init=hc, sweeps=40 if light else 200)   # rank-C solution is feasible for c2 >= C
            best = hh[-1]
            if c2 > C and not light:                              # non-convex: also try from the PSD optimum
                _, hh2 = fr.bcd(rank=c2, init=hp, sweeps=200)
                best = min(best, hh2[-1])
            sweep[str(c2)] = 1e3 * best
        out["rank_sweep_mHa"] = sweep
    # spectral concentration of the PSD-optimal cores: how many eigen-directions carry the mass
    ev = [np.sort(np.linalg.eigvalsh(h))[::-1] for h in hp]
    out["psd_core_eig_top"] = [e[:3].tolist() for e in ev]
    out["psd_core_participation"] = [float(e.clip(0).sum() ** 2 / (e.clip(0) ** 2).sum()) for e in ev]
    out["law_product_e2_RB2"] = out["e2_stored_mHa"] * out["RB2"]
    out["law_product_epsd_RB2"] = out["e_psd_mHa"] * out["RB2"]
    out["seconds"] = time.time() - t0
    return out


def main():
    m = fx.build_mpack()
    light = "--light" in sys.argv
    out_name = "03_checkpoint_diagnostics_light.json" if light else "03_checkpoint_diagnostics.json"
    tags = [t for t in sys.argv[1:] if t != "--light"] or [
        "s15_63_28", "s15_63_30", "s14_67_30", "s13_72_32", "s12_79_35", "s10_94_42", "s9_105_45",
        "s9_127_40", "s9_127_45", "s10_127_41", "s11_127_37", "s12_127_36", "s13_127_33",
    ]
    res = []
    resfile = fx.HERE / "results" / out_name
    for tag in tags:
        if tag.startswith("@"):                           # explicit path:  @name=path
            name, p = tag[1:].split("=", 1)
            u, w = load_ckpt(Path(p))
        else:
            b = best_screen(tag)
            if b is None:
                print("no checkpoint for", tag)
                continue
            name = b[1].name
            u, w = load_ckpt(b[1])
        d = diagnose(name, u, w, m, light=light)
        res.append(d)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()
               if k not in ("frame_dims", "psd_core_eig_top", "psd_ranks", "psd_core_participation")}, flush=True)
        fx.dump_json(resfile, res)


if __name__ == "__main__":
    main()
