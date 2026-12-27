# SPDX-License-Identifier: Apache-2.0
"""Curvature-weighted integer steps against the packed tensor loss."""
import argparse
from pathlib import Path
import numpy as np
from model import Reference, decode, factors, phi, unpack, save_json, D, N


def approximate(x0, code, edges, bits, w, h):
    u, amp = decode(code, edges, bits, amplitude=True)
    x = np.empty_like(x0)
    for i, block in enumerate(u):
        x[i] = w[i].T @ phi(block).astype(np.float32)
    y = x.reshape(-1, D)
    residual = y.T @ y - h
    return float(np.linalg.norm(residual)), residual, x, u, amp


def steps(code, bits, edges, w, residual, x, u, amp):
    # b_i is row i of w X. If projector i changes by d, the first-order
    # perturbation is d b_i^T + b_i d^T. 4 ||b_i||^2 amp^2 dt^2 gives
    # a diagonal model of the local squared cost.
    xf = (x.reshape(-1, D) @ residual).reshape(x.shape)
    norm2 = np.sum((w @ (x @ x.swapaxes(-1,-2)))*w, axis=2)
    g = np.empty_like(u)
    for i in range(len(x)):
        mat = unpack(w[i] @ xf[i])
        g[i] = 8*np.einsum("bij,bj->bi", mat, u[i])
    dt = np.pi / (1 << (bits-1))
    phi0 = code * dt
    c,s = np.cos(phi0), np.sin(phi0)
    derivative = np.empty_like(amp)
    for k in reversed(range(len(edges))):
        p,q = edges[k]
        derivative[...,k] = dt*amp[...,k]*(c[...,k]*g[...,q] - s[...,k]*g[...,p])
        g[...,p] = c[...,k]*g[...,p] + s[...,k]*g[...,q]
    quadratic = np.maximum(4*norm2[...,None]*(dt*amp)**2, 1.e-18)
    return np.where(np.abs(derivative)>quadratic*1.03, -np.sign(derivative), 0).astype(np.int16)


def train(source, stem, rounds, fraction):
    ref = Reference()
    rng = np.random.default_rng(1285)
    with np.load(source) as d:
        code, weights, off, bits = d["words"], d["w"], d["off"], int(d["bits"])
        lengths = d["lengths"]
    w = weights.astype(np.float32)
    h = ref.h.astype(np.float32)
    x = np.empty((len(w),w.shape[2],D), dtype=np.float32)
    value, f, x, u, amp = approximate(x,code,ref.edges,bits,w,h)
    print("start",value,flush=True)
    history = []
    for iteration in range(rounds):
        movement = steps(code,bits,ref.edges,w,f,x,u,amp)
        movement[rng.random(size=movement.shape) >= fraction] = 0
        proposed = (code + movement) % (1 << bits)
        val2, f2, x2, u2, amp2 = approximate(x,proposed,ref.edges,bits,w,h)
        accepted = val2 < value
        if accepted:
            value, f, x, u, amp = val2, f2, x2, u2, amp2
            code = proposed
            fraction = min(.55,fraction*1.08)
        else:
            fraction *= .55
        record = dict(step=iteration,approx_error_2=value,accepted=accepted,changes=int(np.count_nonzero(movement)))
        history.append(record)
        print(record,flush=True)
        if value < .01905 or fraction < .002:
            break
    metrics = ref.metrics(factors(u,weights),weights,off)
    print(metrics,flush=True)
    np.savez(stem + ".npz", words=code, w=weights, off=off, bits=bits, lengths=lengths)
    save_json(stem+".json",dict(metrics=metrics, history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("stem")
    parser.add_argument("--steps",type=int,default=16)
    parser.add_argument("--fraction",type=float,default=.32)
    args = parser.parse_args()
    train(args.source,args.stem,args.steps,args.fraction)
