# SPDX-License-Identifier: Apache-2.0
"""Optimize augmented copy rotations and use remaining Frobenius slack for gap tuning."""
import argparse
import numpy as np
from scipy.optimize import brentq
from model import Reference, decode, factors, save_json, D
from align import gap_val_grad, tune_gap


def jacobi(w, off, count):
    # The two rotated 1-norms change formula only at a zero of a rotated
    # coefficient. Evaluate those breakpoints for all groups in parallel.
    q = np.concatenate((w, (off+w.sum(1))[:,None]), axis=1)
    r, n, c = q.shape
    g = np.arange(r)
    for sweep in range(count):
        for j in range(c):
            for k in range(j):
                a, b = q[:,:,j].copy(), q[:,:,k].copy()
                same = (a*b >= 0)
                den = np.hypot(a,b)
                angle = np.arctan2(np.where(same,abs(b),abs(a)),np.where(same,abs(a),abs(b)))
                cs, sn = np.cos(angle), np.sin(angle)
                # Sorted clockwise crossings. Start just to the right of zero.
                order = np.argsort(sn,axis=1)
                def sorted_values(z):
                    return np.take_along_axis(z,order,axis=1)
                cs, sn = sorted_values(cs), sorted_values(sn)
                fa = np.where(a==0,np.sign(b),np.sign(a))
                fb = np.where(b==0,-np.sign(a),np.sign(b))
                def cumulative(x, sign, cross):
                    return (sign*x).sum(1,keepdims=True) - 2*sorted_values(sign*x*cross).cumsum(1)
                # With a or b exactly zero there is no interior sign crossing.
                both = (a!=0) & (b!=0)
                left = cs*cumulative(a,fa,both & ~same) + sn*cumulative(b,fa,both & ~same)
                right = cs*cumulative(b,fb,both & same) - sn*cumulative(a,fb,both & same)
                cost = left**2 + right**2
                idx = cost.argmin(1)
                u,v = cs[g,idx,None], sn[g,idx,None]
                x,y = u*a+v*b,u*b-v*a
                good = (abs(x).sum(1)**2+abs(y).sum(1)**2 < abs(a).sum(1)**2+abs(b).sum(1)**2)
                q[good,:,j],q[good,:,k] = x[good],y[good]
        print("sweep",sweep, .25*(abs(q).sum(1)**2).sum(),flush=True)
    weights = q[:,:-1]
    np.testing.assert_allclose(weights @ weights.swapaxes(1,2), w @ w.swapaxes(1,2), rtol=1e-11, atol=1e-12)
    return weights,q[:,-1]-weights.sum(1)


def polish(source, output, sweeps):
    ref = Reference()
    with np.load(source) as d:
        words,w,off,bits = d["words"],d["w"],d["off"],int(d["bits"])
        if "lengths" in d:
            unused = np.arange(w.shape[1]) >= d["lengths"][:,None]
            assert np.linalg.norm(w[unused]) < 1.e-10
            w[unused] = 0.
    u = decode(words,ref.edges,bits)
    x = factors(u,w)
    before = ref.metrics(x,w,off)
    print("before",before,flush=True)
    if before["error_2"] >= .01999:
        raise ValueError("No accuracy margin for scaling")
    off = tune_gap(ref,x,off,goal=3.920)
    w,off = jacobi(w,off,sweeps)
    x = factors(u,w)
    y = x.reshape(-1,D)
    gram = y.T @ y
    residual = gram - ref.h
    a,b,c = np.vdot(gram,gram), np.vdot(gram,residual), np.vdot(residual,residual)
    scale = 1.
    goal = 3.918
    if c > .01997**2:
        raise ValueError("Orthogonal copy rotations exceeded the error budget")
    room = .01997**2-c
    upper = np.sqrt(1 + (np.sqrt(b*b+a*room)-b)/a)
    gap = lambda scale: gap_val_grad(ref,x*scale,off)[0]
    if gap(1.) > goal and gap(upper) < gap(1.):
        scale = upper if gap(upper) > goal else brentq(lambda z:gap(z)-goal,1.,upper)
    w *= scale
    after = ref.metrics(factors(u,w),w,off)
    assert after["error_2"] <= .019970001
    print("after",scale,after,flush=True)
    np.savez(output+".npz", words=words,w=w,off=off,bits=bits)
    save_json(output+".json",dict(before=before,after=after,scale=float(scale)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--sweeps",type=int,default=2)
    args = parser.parse_args()
    polish(args.source,args.output,args.sweeps)
