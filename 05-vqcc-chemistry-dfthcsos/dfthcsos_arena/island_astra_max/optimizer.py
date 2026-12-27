"""DFTHC rank truncation, SOS offset refinement, and amplitude-aware angle rounding."""
import numpy as np
from scipy.optimize import minimize
from model import E_UPPER, ETA, LIMIT, N, Factors, spectrum, pack, unpack


def truncate(f, r, b, c):
    """Prune the weakest groups/columns. Compress copies in the pair metric."""
    R, B, C = f.ranks
    if not (1 <= r <= R and 1 <= b <= B and 1 <= c <= C):
        raise ValueError("Ranks may only decrease")
    u, w, W = f.u, f.w, f.W
    if r < R:
        gram = (u @ u.swapaxes(1, 2))**2
        score = np.linalg.norm((w @ gram) @ w.swapaxes(1, 2), axis=(1, 2))
        keep = np.sort(np.argsort(-score)[:r])
        u, w, W = u[keep], w[keep], W[keep]
    if b < B:
        keep = np.sort(np.argsort(-np.sum(w*w, axis=1), axis=1)[:, :b], axis=1)
        u = np.take_along_axis(u, keep[:, :, None], 1)
        w = np.take_along_axis(w, keep[:, None, :], 2)
    if c < C:
        gram = (u @ u.swapaxes(1, 2))**2
        _, V = np.linalg.eigh((w @ gram) @ w.swapaxes(1, 2))
        left = V[:, :, -c:].swapaxes(1, 2)
        w, W = left @ w, (left @ W[..., None])[..., 0]
    return Factors(u, w, W)


def rotate_copies(f, sweeps=3):
    """Jacobi sweeps in copy space. Rotate offsets too, preserving both tensors and SOS."""
    r, b, c = f.ranks
    if c == 1:
        return f
    # Last column is the *shifted* identity weight. Its absolute value enters Lambda.
    coeff = np.concatenate((f.w, (f.W+f.w.sum(-1))[..., None]), axis=2)
    # Parallel disjoint pairs, round-robin tennis schedule with a bye if C is odd.
    order = np.arange(c + c % 2)
    for sweep in range(sweeps):
        t = np.linspace(-np.pi/4, np.pi/4, 17) / 2**max(0,sweep-2)
        cs, sn = np.cos(t)[:, None], np.sin(t)[:, None]
        for turn in range(len(order)-1):
            pairs = order.reshape(2,-1).copy()
            i, j = pairs[0], pairs[1, ::-1]
            use = (i < c) & (j < c)
            i, j = i[use], j[use]
            a, d = coeff[:, i, None], coeff[:, j, None]
            norms = np.sum(abs(cs*a + sn*d), axis=-1)**2 + np.sum(abs(cs*d - sn*a), axis=-1)**2
            theta = t[np.argmin(norms, axis=-1)][..., None]
            ca, sa = np.cos(theta), np.sin(theta)
            a, d = a[:, :, 0], d[:, :, 0]
            coeff[:, i], coeff[:, j] = ca*a + sa*d, ca*d - sa*a
            order[1:] = np.roll(order[1:], 1)
    return Factors(f.u, coeff[..., :-1], coeff[..., -1] - coeff[..., :-1].sum(-1))


def offsets(problem, f, X, maxiter=90):
    """Minimize the square of lambda_eff with smooth absolute values. Score nonsmoothed."""
    s = f.w.sum(-1).ravel()
    t = abs(f.w).sum(-1).ravel()
    e0 = E_UPPER - problem.core + ETA*problem.beta1_0
    trace_x = X @ pack(np.eye(N))
    def fun(y):
        h = problem.one(X, y)
        d, V = np.linalg.eigh(h)
        ds = np.hypot(d, 1e-6)
        z = np.hypot(y+s, 1e-6)
        L = ds.sum() + .25*np.sum((t+z)**2)
        g = e0 + ds.sum() - np.trace(h) + .5*(y@y)
        grad = -(X @ pack((V*(d/ds)) @ V.T))
        dg = grad + trace_x + y
        dL = grad + .5*(t+z)*(y+s)/z
        return g*(2*L-g), 2*((L-g)*dg + g*dL)
    y0 = f.W.ravel()
    best, choice = np.inf, None
    for start in [y0, -s]:
        result = minimize(fun, start, jac=True, method='L-BFGS-B',
                          options={"maxiter": maxiter, "ftol": 1e-11, "maxcor": 12})
        for frac in [0., .5, .8, .95, 1.]:
            trial = Factors(f.u, f.w, (start + frac*(result.x-start)).reshape(f.W.shape))
            eff = spectrum(problem, trial, X)[2]['lambda_eff']
            if eff is not None and eff < best:
                best, choice = eff, trial
    return choice


def balanced_tree(n=N, depth_first=False):
    """Split contiguous supports recursively. A split induces a Givens edge."""
    def generate(lo, hi, depth):
        if hi-lo > 1:
            mid = (lo + hi + 1)//2
            yield depth, lo, mid
            yield from generate(lo, mid, depth+1)
            yield from generate(mid, hi, depth+1)
    e = list(generate(0, n, 0))
    if depth_first:
        return [(p,q) for _,p,q in e]
    return [(p,q) for _,p,q in sorted(e)]


def local_tree(n=N):
    # Separate the first 3 levels (routing) from the 8 local subtrees.
    top = balanced_tree(n)[:7]
    return top + [edge for edge in balanced_tree(n, True) if edge not in top]


def check_tree(tree, n=N):
    seen = {0}
    for p,q in tree:
        if p not in seen or q in seen or not 0 <= q < n:
            raise ValueError("Expected a parent-first tree rooted at zero")
        seen.add(q)
    if len(seen) != n:
        raise ValueError("Incomplete tree")


def encode(vectors, tree, beta):
    """Reverse planar elimination, fixed-point grid in turns. Canonicalize signed zeros."""
    a = vectors.copy()
    ang = np.empty((len(a), len(tree)))
    for i in reversed(range(len(tree))):
        p, q = tree[i]
        ang[:, i] = np.arctan2(a[:, q]+0., a[:, p]+0.)
        a[:, p] = np.hypot(a[:, p], a[:, q])
    return np.rint(ang * ((1 << beta)/(2*np.pi))).astype(np.int64) % (1 << beta)


def decode(words, tree, beta, with_masks=False):
    """Eq. 67, including exact reachability on multiples of a quarter turn."""
    if words.shape[1] != len(tree) or np.any((words<0) | (words >= 1 << beta)):
        raise ValueError("Word dimensions or precision")
    x = words * (2*np.pi/(1 << beta))
    s, c = np.sin(x), np.cos(x)
    s[words % (1 << (beta-1)) == 0] = 0.
    c[words % (1 << (beta-1)) == 1 << (beta-2)] = 0.
    a = np.zeros((len(words), len(tree)+1))
    a[:, 0] = 1.
    live = np.empty_like(words, dtype=bool)
    for i,(p,q) in enumerate(tree):
        live[:, i] = a[:, p] != 0.
        a[:, q] = a[:, p] * s[:, i]
        a[:, p] *= c[:, i]
    return (a, live) if with_masks else a


def organize(f):
    """Align the sparse supports of different groups with the same address suffixes."""
    mass = np.stack([np.sum(a*a,axis=-1) for a in np.split(f.u, [10,19,29,38,48,57,67], axis=-1)],axis=-1)
    # Highest mass or 'broad'. Stable ordering preserves original within-centre order.
    labels = np.where(mass.max(-1)>.999, mass.argmax(-1), 8)
    idx = np.argsort(labels,axis=1,kind="stable")
    return Factors(np.take_along_axis(f.u,idx[:,:,None],axis=1),
                   np.take_along_axis(f.w,idx[:,None,:],axis=2), f.W)


def localize(f, cutoff):
    """Prune small spatial tails relative to the column's coefficient leverage."""
    if not cutoff:
        return f
    norms = np.linalg.norm(f.w, axis=1)
    weight = np.sqrt(np.median(norms)/np.maximum(norms, 1e-12))
    throw = np.minimum(.2, cutoff*weight)
    # Discard the smallest components whose total L2 mass is <= throw.
    a = f.u.copy()
    order = np.argsort(abs(a), axis=-1)
    values = np.take_along_axis(a, order, axis=-1)
    values[np.cumsum(values*values, axis=-1) <= throw[..., None]**2] = 0.
    np.put_along_axis(a, order, values, axis=-1)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    return Factors(a, f.w, f.W)


def quantize(problem, f, tree, beta, refine=False):
    two = encode(f.u.reshape(-1, N), tree, beta)
    q = Factors(decode(two, tree, beta).reshape(f.u.shape), f.w, f.W)
    X = q.matrices()
    eps2 = problem.eps2(X)
    if not np.isfinite(eps2) or eps2 > LIMIT:
        return None, None, dict(eps_2=eps2)
    if refine:
        q = offsets(problem, q, X)
        if q is None:
            return None, None, dict(eps_2=eps2, floors=False)
    lam, V, metrics = spectrum(problem, q, X)
    one = encode(V, tree, beta)
    u = decode(one, tree, beta)
    eps1 = float(np.linalg.norm((u.T*lam) @ u - problem.one(X, q.W)))
    metrics.update(eps_1=eps1, eps_2=eps2)
    if not np.isfinite(eps1) or eps1 > LIMIT or metrics["lambda_eff"] is None:
        return None, None, metrics
    return q, np.vstack((one,two)), metrics
