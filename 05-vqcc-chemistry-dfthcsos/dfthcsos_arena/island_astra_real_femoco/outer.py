# SPDX-License-Identifier: Apache-2.0
"""Joint factor/circuit search. No access to surrogate Hamiltonians."""

import argparse
import json
import numpy as np
from scipy.optimize import brentq
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from model import N, load_sample, decode, get_reference, factors, energy, ref
from refine import gauged, shrink
from rotation import optimize


def price(w, bits, j, angle_t):
    model = SpinFreeData_V1(*w.shape, N, 10, bits)
    o = model.outer_state_prep_qubit_cost()
    i = model.inner_state_prep_qubit_cost()
    tofs = model.outer_state_prep() + model.inner_state_prep() + model.givens_rotations()
    qubits = o["persistent"] + i["persistent"] + max(o["temporary"], i["temporary"])
    return int(tofs + angle_t), int(qubits + j * bits)


def calibrate(v, w, h, t, h0, g0, goal=3.91525):
    # Shift the scale of the projectors, preserving the native offsets.
    # This changes the residual. Explicitly charge that change to epsilon_2.
    off = h - w.sum(1)
    coeff = (w @ off[..., None]).reshape(-1)
    q = v.reshape(-1, N)
    block = q.T @ (q * coeff[:, None])
    gap_constant = g0 + 0.5 * np.sum(off**2)

    def gap(shift):
        eig = np.linalg.eigvalsh(h0 - (1.0 + shift) * block)
        return gap_constant - 2 * np.minimum(eig, 0.0).sum()

    delta = 0.0
    for sign in [1, -1]:
        endpoint = sign * 0.0007
        if (gap(endpoint) - goal) * (gap(0.0) - goal) <= 0:
            delta = brentq(lambda x: gap(x) - goal, *sorted((0.0, endpoint)), xtol=1e-14)
            break
    return (1.0 + delta) * w, h + delta * w.sum(1), float(delta)


def fit(angles, cs, cutoffs=(0.0,), sweeps=7, prune=0, out="runs/best.npz", j=5):
    u, w0, h0_sample, _ = load_sample()
    p = np.load(angles)
    tree = p["tree"]
    bits = int(p["bits"])
    words = p["words"]
    v = decode(words, tree, bits).reshape(u.shape)
    t, h0, g0 = get_reference()
    if prune:
        strength = np.linalg.norm(w0, axis=2)
        take = np.argsort(-strength, axis=1)[:, :-prune]
        v = np.take_along_axis(v, take[:, :, None], axis=1)
        old_sum = w0.sum(1)
        w0 = np.take_along_axis(w0, take[:, :, None], axis=1)
        h0_sample = h0_sample + w0.sum(1) - old_sum
        words = np.take_along_axis(
            words.reshape(u.shape[0], u.shape[1], -1), take[:, :, None], axis=1
        ).reshape(-1, N - 1)
    log = []
    best = np.inf
    for c in cs:
        w, h = shrink(v, w0, h0_sample, c)
        w, h, history = optimize(w, h, sweeps)
        print(f"C={c} lambda2 by sweep {history}", flush=True)
        for threshold in cutoffs:
            # Drop small entries, preserving W_native by retuning the stored offset.
            ww = np.where(abs(w) < threshold, 0.0, w)
            hh = h + (ww - w).sum(1)
            ww, hh, scale = calibrate(v, ww, hh, t, h0, g0)
            gap, lam, e, q = energy(h0, g0, v, ww, hh)
            one = gauged(q, tree, bits)
            dec = decode(one, tree, bits)
            err1 = float(np.linalg.norm(dec.T @ (dec * e[:, None]) - q.T @ (q * e[:, None])))
            x = factors(v, ww)
            err2 = float(np.linalg.norm(x.T @ x - t))
            del x
            eff = float(np.sqrt(gap * (2 * lam - gap)))
            valid = err1 <= 0.020 and err2 <= 0.020 and 3.914898 < gap < 2 * lam and lam > 49.0
            # Exact for the five-word signed differential family when all columns
            # have the expected rank. Recompute from the emitted files at certification.
            n = len(v) * v.shape[1] + N
            batch_cost = (n + 1) // 2 - 2 + (bits - 1) * j + ((n + 63) // 64 - 2) + 26
            tot, qubits = price(ww, bits, j, 2 * ((75 + j - 1) // j) * batch_cost)
            estimate = eff * tot * qubits
            report = dict(
                bits=bits,
                R=ww.shape[0],
                B=ww.shape[1],
                C=c,
                threshold=threshold,
                error_1=err1,
                error_2=err2,
                Lambda=lam,
                E_gap=gap,
                lambda_eff=eff,
                scale_adjustment=scale,
                valid=bool(valid),
                rotation_curve=history,
                predicted_score=estimate,
                projected_T=tot,
                projected_Q=qubits,
            )
            print({k: v for k, v in report.items() if k != "rotation_curve"}, flush=True)
            log.append(report)
            if valid and estimate < best:
                best = estimate
                np.savez(
                    out,
                    U=v,
                    W=ww,
                    H2_I=hh,
                    tree_edges=tree,
                    angle_words=np.concatenate([one, words]) % (1 << bits),
                    **ref.load_fixed_shifts(),
                )
            with open(str(out) + ".json", "w") as f:
                json.dump(log, f, indent=2)
    return log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--angles", default="runs/angle11.npz")
    p.add_argument("--ranks", nargs="+", type=int, default=[30, 29, 28, 32, 36])
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.0])
    p.add_argument("--sweeps", type=int, default=7)
    p.add_argument("--prune", type=int, default=0)
    p.add_argument("--out", default="runs/best.npz")
    opts = p.parse_args()
    fit(opts.angles, opts.ranks, opts.thresholds, opts.sweeps, opts.prune, opts.out)
