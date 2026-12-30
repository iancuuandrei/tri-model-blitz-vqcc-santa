# SPDX-License-Identifier: Apache-2.0
"""Omega CPU lock engine and differentiable trainer functions.

Importing does not load Torch, a native library, a compiler or training code.
Discrete arguments are NumPy arrays. Words are post-sign uint8. The continuous
API uses signed bins (one bin is pi/64). Rows map new address to old address.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
import bank_solver82 as bank


@lru_cache(None)
def _native():
    root = Path(__file__).parent
    lib = ct.CDLL(str(root / ('omega_perm85.dll' if hasattr(ct, 'WinDLL') else 'omega_perm85.so')))
    i, p, u = ct.c_int, ct.c_void_p, ct.c_uint32
    lib.perm85.argtypes = [i]*3 + [p]*5 + [i, i, u, p, p]
    lib.project85.argtypes = [i]*5 + [p]*5 + [i, u, p, p]
    lib.perm85.restype = lib.project85.restype = i
    return lib


def _ptr(arr):
    return None if arr is None else arr.ctypes.data


def replant(q, tree, gauge):
    """Change row sign conventions exactly, propagating child flips upward."""
    w = np.asarray(q, dtype=np.int64).copy()
    g = np.asarray(gauge, dtype=np.int64)
    if w.ndim != 2 or g.shape != (len(w), 5) or np.any((g < 0) | (g > 1)):
        raise ValueError('input or gauge shape')
    if np.shape(tree) != (w.shape[1], 2):
        raise ValueError('tree shape')
    state = np.zeros((len(w), w.shape[1]+1), dtype=np.int64)
    for k in range(w.shape[1]-1, -1, -1):
        i, j = tree[k]
        v = (w[:, k]*(1-2*(state[:, i] ^ state[:, j]))) % 128
        flip = (v >> 6) ^ ((v >> 5) & 1) ^ g[:, k % 5]
        state[:, i] ^= flip
        w[:, k] = v ^ (flip << 6)
    return w.astype('u1')


def _bounds(w):
    r, b, _ = w.shape
    return np.r_[0, 76+np.arange(r+1)*b].astype('i4')


def _check_order(order, w):
    bounds = _bounds(w)
    n = bounds[-1]
    if order.dtype.kind not in 'iu' or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError('not a permutation')
    group = np.repeat(np.arange(len(bounds)-1), np.diff(bounds))
    if not np.array_equal(group, group[order]):
        raise ValueError('order crosses a rho or a one-body boundary')


def carry(q, tree, w, gauge, order):
    """Carry all physical words and W. The copy offsets are invariant."""
    order = np.asarray(order)
    _check_order(order, w)
    return (replant(q[order], tree, gauge),
            w.reshape(-1, w.shape[-1])[order[76:]-76].reshape(w.shape))


def _paircost(q, h):
    n = len(q)
    costs = np.empty((n, 5, 64))
    a = np.arange(64)
    y = bank.signed(q)
    for t in range(0, n, 32):
        sl = slice(t, t+32)
        x0 = bank.angle_costs(y[sl, 0], h[sl, 0])
        x1 = bank.angle_costs(y[sl, 1], h[sl, 1])
        costs[sl] = (x0[:, :, None, :] + x1[:, :, a[:, None]^a]).min(-1)
    return costs


def joint_order(q, tree, w, H, gauge, locks=2, L=12, sweeps=3, seed=85, initial=None):
    """Joint full-rho swaps. Price the low checks before output compression.

    H is a squared-bin weight. For L6, invariant endpoint pairs use exact
    pair costs. Longer chains and gauge-dependent pairs price one changed
    endpoint per cycle. The final singleton bank has no constraints.
    """
    n = len(q)
    if (q.shape != (n, 75) or np.shape(H) != q.shape or n % 16 not in (0, 1)
            or n < 16 or n != _bounds(w)[-1] or not 1 <= locks <= 14
            or L not in (6, 12) or sweeps < 0):
        raise ValueError('expected full banks plus at most one tail slot, valid code and W')
    if np.shape(gauge) != (n, 5) or not np.array_equal(gauge, gauge[np.arange(n)//16*16]):
        raise ValueError('must use bank-constant M16 gauges')
    d = 1+locks
    h = np.ascontiguousarray(H[:, -5*d:].reshape(n, d, 5), 'f8')
    if not np.isfinite(h).all() or h.min() < 0:
        raise ValueError('invalid curvature')
    signs, inv = np.unique(gauge, axis=0, return_inverse=True)
    inv = np.ascontiguousarray(inv.ravel(), 'u1')
    variants = np.empty((len(signs), n, d, 5), 'u1')
    for k, g in enumerate(signs):
        v = replant(q, tree, np.broadcast_to(g, (n, 5)))
        variants[k] = (v[:, -5*d:] & 63).reshape(n, d, 5)
    paired = None
    if L == 6 and locks == 1 and not np.any(variants != variants[0]):
        paired = _paircost(variants[0], h)
    p = np.arange(n, dtype='i4')
    if initial is not None:
        _check_order(np.asarray(initial), w)
        p[:] = initial
    history = np.empty(sweeps+1)
    bounds = _bounds(w)
    if _native().perm85(n, d, L, *map(_ptr, (variants, inv, h, paired, bounds)),
                        len(bounds)-1, sweeps, seed, _ptr(p), _ptr(history)):
        raise ValueError('invalid permutation inputs')
    if np.any(np.diff(history) > 1e-14):
        raise ArithmeticError('order regression')
    q2, w2 = carry(q, tree, w, gauge, p)
    return dict(order=p, q=q2, W=w2, H=H[p], history=history)


def low_checks(L):
    """Each row is a parity check on the 16 low addresses."""
    mat = np.zeros((15-L, 16), dtype='u1')
    if L == 12:
        for i, t in enumerate(((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13))):
            mat[i, list(t)] = 1
    elif L == 6:
        for i in range(1, 4):
            for j in range(1, 4):
                mat[3*(i-1)+j-1, [0, i, 4*j, 4*j+i]] = 1
    else:
        raise ValueError('code must be 6 or 12')
    return mat


def validate_chain(words, P, L, zero=False):
    """Independently recover every product-code factor through #82."""
    if zero:
        a = words[:len(words)//16*16].reshape(-1, 16, *words.shape[1:])
        for row in low_checks(L):
            if np.bitwise_xor.reduce(a[:, row.astype(bool)], axis=1).any():
                raise ValueError('nonzero word check')
    return [bank.materialize(bank.pack5(x ^ y), P, L)
            for x, y in zip(words.transpose(1, 0, 2), words.transpose(1, 0, 2)[1:])]


def project_chain(words, H, P, L=12, *, zero=False, trials=4, seed=85, target=None, initial=None):
    """Joint physical projection [addresses, nodes, 5] with shared P.

    zero=True imposes the (stronger) zero syndrome on each node. A warm
    start must already obey the same code. Every trial fits all nodes.
    """
    w = np.asarray(words)
    if w.ndim != 3 or w.shape[2] != 5 or w.dtype.kind not in 'ui' or w.min() < 0 or w.max() > 127:
        raise ValueError('expected 7-bit words in [A, nodes, 5]')
    n, d, _ = w.shape
    g = (w >> 6) ^ ((w >> 5) & 1)
    if (n % 16 not in (0, 1) or not 2 <= d <= 15 or np.any(g != g[:, :1])
            or trials < 1 or L not in (6, 12)):
        raise ValueError('unsupported tail, gauge or projection dimensions')
    h = np.ascontiguousarray(H, 'f8')
    y = np.ascontiguousarray(bank.signed(w) if target is None else target, 'f8')
    if (h.shape != w.shape or y.shape != w.shape or not np.isfinite(h).all()
            or not np.isfinite(y).all() or h.min() < 0 or y.min() < -32 or y.max() > 31):
        raise ValueError('nonnegative H and signed targets required')
    P = np.asarray(P)
    if P.ndim != 2 or not 14 <= len(P) <= 30 or P.shape[1] != 30 or not np.isin(P, [0, 1]).all():
        raise ValueError('invalid output basis')
    P = P.astype('u1')
    if len(bank.null(P)) != 30-len(P):
        raise ValueError('rank-deficient output basis')
    f = np.ascontiguousarray(bank.features(L) @ (1 << np.arange(L)), 'u2')
    p = np.ascontiguousarray(P @ (1 << np.arange(30)), 'u4')
    start = None
    if initial is not None:
        if np.shape(initial) != w.shape:
            raise ValueError('warm-start shape')
        start = np.ascontiguousarray(initial, 'u1') & 63
        validate_chain(start, P, L, zero)
    out = np.empty(w.shape, 'u1')
    bill = np.empty((n+15)//16)
    if _native().project85(n, d, len(P), L, int(zero), *map(_ptr, (f, p, h, y, start)),
                           trials, seed, _ptr(out), _ptr(bill)):
        raise ValueError('invalid projection')
    result = bank.physical(out, w)
    factors = validate_chain(result, P, L, zero)
    cost = h*(bank.signed(result)-y)**2
    if not np.isclose(cost.sum(), bill.sum(), rtol=1e-10, atol=1e-22):
        raise ArithmeticError('projection objective mismatch')
    return dict(words=result, factors=factors, cost=cost, bill=bill, loss=float(cost.sum()))


@lru_cache(None)
def _series(b):
    """Cardinal Fejer interpolant of the periodic sign of bit b."""
    n = 2 << b
    j = np.arange(n)
    k = np.arange(1, n, 2)
    a = np.fft.fft(1.-2.*(j >> b))[k] * (2./n) * (1.-k/n)
    return 2*np.pi*k/n, a.real, -a.imag


def soft_bits(theta, *, derivative=False):
    """Return all six bit signs. Integer bins give exact signs to roundoff.

    The interpolant is a nonnegative partition-of-unity average of ±1.
    NumPy supports explicit derivatives. Torch uses native autograd and
    keeps the input dtype and device. Avoid half precision for the series.
    """
    torch_mode = type(theta).__module__.startswith('torch')
    if torch_mode:
        import torch
        if derivative or not theta.is_floating_point():
            raise TypeError('pass floating tensors and use autograd')
    else:
        theta = np.asarray(theta, dtype=np.float64)
    signs, grad = [], []
    for b in range(6):
        k, a, c = _series(b)
        if torch_mode:
            k, a, c = (theta.new_tensor(z) for z in (k, a, c))
            u = theta[..., None]*k
            signs.append((torch.cos(u)*a+torch.sin(u)*c).sum(-1))
        else:
            u = theta[..., None]*k
            co, si = np.cos(u), np.sin(u)
            signs.append((co*a+si*c).sum(-1))
            if derivative:
                grad.append(((co*c-si*a)*k).sum(-1))
    if torch_mode:
        return torch.stack(signs, dim=-1)
    vals = np.stack(signs, axis=-1)
    return (vals, np.stack(grad, axis=-1)) if derivative else vals


def _parity(theta, L, P, rank_weight, zero, return_grad):
    """Compute means of low checks and adjacent-row syndrome checks.

    theta has shape [A,nodes,5] or [A,5*nodes]. A single node implies
    a zero word check. Otherwise zero=False constrains adjacent deltas.
    P is a fixed binary NumPy basis. Adjacent row differences eliminate
    the free bank offset without singling out one physically expensive row.
    """
    torch_mode = type(theta).__module__.startswith('torch')
    if torch_mode and return_grad:
        raise ValueError('use Tensor.backward() for tensors')
    if not torch_mode:
        theta = np.asarray(theta, dtype=np.float64)
    shape = theta.shape
    if len(shape) == 2 and shape[1] % 5 == 0:
        theta = theta.reshape(shape[0], -1, 5)
    if (theta.ndim != 3 or theta.shape[-1] != 5 or theta.shape[1] == 0
            or len(theta) < 16 or len(theta) % 16 not in (0, 1)):
        raise ValueError('supply full banks and optionally one unconstrained final slot')
    nb, d = len(theta)//16, theta.shape[1]
    vals = soft_bits(theta[:nb*16], derivative=return_grad)
    if return_grad:
        vals, ds = vals
    x = vals.reshape(nb, 16, d, 30)
    delta = x[:, :, 1:]*x[:, :, :-1]
    low = x if zero or d == 1 else delta
    checks = low_checks(L)
    loss = 0.
    if return_grad:
        gx = np.zeros_like(x)
        gd = np.zeros_like(delta)
        gl = gx if zero or d == 1 else gd
    for check in checks:
        ix = np.flatnonzero(check).tolist()
        v = low[:, ix]
        prod = v.prod(1)
        loss = loss + .5*(1-prod).mean()/len(checks)
        if return_grad:
            for j, i in enumerate(ix):
                gl[:, i] -= (.5/(len(checks)*prod.size))*np.delete(v, j, axis=1).prod(1)
    if P is not None and d > 1 and rank_weight:
        P = np.asarray(P)
        if P.ndim != 2 or P.shape[1] != 30 or not np.isin(P, [0, 1]).all():
            raise ValueError('P must be a binary [rank,30] basis')
        relations = bank.null(P)
        if len(relations) != 30-len(P):
            raise ValueError('rank-deficient output basis')
        link = delta[:, 1:]*delta[:, :-1]
        if return_grad:
            adj = np.zeros_like(link)
        for check in relations:
            ix = np.flatnonzero(check).tolist()
            v = link[..., ix]
            prod = v.prod(-1)
            w = .5*rank_weight/len(relations)
            loss = loss + w*(1-prod).mean()
            if return_grad:
                # Division-free product gradient, including exact zeros.
                left = np.ones_like(v)
                left[..., 1:] = np.cumprod(v[..., :-1], -1)
                left[..., :-1] *= np.cumprod(v[..., :0:-1], -1)[..., ::-1]
                adj[..., ix] -= (w/prod.size)*left
        if return_grad:
            gd[:, 1:] += adj*delta[:, :-1]
            gd[:, :-1] += adj*delta[:, 1:]
    if not return_grad:
        return loss
    gx[:, :, 1:] += gd*x[:, :, :-1]
    gx[:, :, :-1] += gd*x[:, :, 1:]
    grad = np.zeros_like(theta)
    grad[:nb*16] = (gx.reshape(ds.shape)*ds).sum(-1)
    return float(loss), grad.reshape(shape)


def parity_loss_l12(theta, P=None, *, rank_weight=1., zero=False, return_grad=False):
    """Three disjoint low checks plus optional soft output syndromes."""
    return _parity(theta, 12, P, rank_weight, zero, return_grad)


def parity_loss_l6(theta, P=None, *, rank_weight=1., zero=False, return_grad=False):
    """Nine independent rectangle checks plus optional soft output syndromes."""
    return _parity(theta, 6, P, rank_weight, zero, return_grad)


def grid_recover(words, H, target=None, passes=4):
    """Uncompressed L6, physical endpoint fit with exact cut updates.

    Represent D_ij as row_i XOR column_j. An arbitrary bipartition of
    these eight labels is a cut. Optimize all nontrivial cuts in turn,
    enumerating every possible shift and both endpoints' best common XOR.
    """
    words = np.asarray(words)
    if words.shape != np.shape(H) or words.shape[1:] != (2, 5) or len(words) % 16 not in (0, 1):
        raise ValueError('expected paired endpoints and matching curvature')
    n = len(words)
    nb = n//16
    y = bank.signed(words) if target is None else np.asarray(target)
    a = np.arange(64)
    price = np.empty((n, 5, 64))
    back = np.empty((n, 5, 64), 'u1')
    for t in range(0, n, 32):
        sl = slice(t, t+32)
        p = bank.angle_costs(y[sl, 0], H[sl, 0])
        q = bank.angle_costs(y[sl, 1], H[sl, 1])
        z = p[:, :, None, :] + q[:, :, a[:, None]^a]
        price[sl] = z.min(-1)
        back[sl] = z.argmin(-1)
    def by_lane(x):
        return x[:16*nb].reshape(nb, 16, 5, -1).transpose(0, 2, 1, 3).reshape(nb*5, 16, -1)
    loss = by_lane(price)
    stiff = by_lane(H.min(1)).reshape(-1, 16)
    # Maximum spanning forest with per-component XOR potentials.
    group = np.broadcast_to(np.arange(8), (nb*5, 8)).copy()
    value = np.zeros_like(group)
    ix = np.arange(nb*5)
    for slot in np.argsort(-stiff, axis=1, kind='stable').T:
        u, v = slot % 4, 4+slot//4
        x, z = group[ix, u], group[ix, v]
        update = (x != z)[:, None] & (group == z[:, None])
        diff = value[ix, u] ^ value[ix, v] ^ loss[ix, slot].argmin(-1)
        value ^= update*diff[:, None]
        group[:] = np.where(update, x[:, None], group)
    u, v = np.arange(16) % 4, 4+np.arange(16)//4
    d = value[:, u] ^ value[:, v]
    cuts = [(np.flatnonzero((((mask >> u) ^ (mask >> v)) & 1))) for mask in range(1, 128)]
    for _ in range(passes):
        changed = 0
        for take in sorted(cuts, key=len):
            cand = d[:, take, None] ^ a
            scores = np.take_along_axis(loss[:, take], cand, axis=-1).sum(1)
            shift = scores.argmin(-1)
            d[:, take] ^= shift[:, None]
            changed += np.count_nonzero(shift)
        if not changed:
            break
    diff = price.argmin(-1)
    diff[:16*nb] = d.reshape(nb, 5, 16).transpose(0, 2, 1).reshape(-1, 5)
    left = np.take_along_axis(back, diff[..., None], -1)[..., 0]
    result = bank.physical(np.stack((left, left ^ diff), 1), words)
    validate_chain(result, np.eye(30, dtype='u1'), 6)
    cost = H*(bank.signed(result)-y)**2
    return dict(words=result, cost=cost, loss=float(cost.sum()))


def lock_suffix(q, tree, W, H, gauge, locks, m, L=12, *, zero=False,
                sweeps=3, trials=6, seed=85, basis_seeds=(82,), relax=None,
                refit=None, initial_order=None):
    """Run a complete discrete step with optional trainer callbacks.

    relax(theta, H_suffix, P, order) gets signed bins [A,locks+1,5]
    already in the destination gauge. Return real signed bins. The callback
    may optimize either parity loss with a physical objective. refit(q, W,
    order) receives the chosen legal integer table, transported W and the
    destination-to-source order, and returns application-specific state.
    No trainer state is modified implicitly. Pass source W and H from the
    same physical iteration. Permute other row-indexed buffers using order.
    """
    perm = joint_order(q, tree, W, H, gauge, locks, L, sweeps, seed, initial_order)
    head = 75-5*(locks+1)
    src = perm['q'][:, head:].reshape(len(q), locks+1, 5)
    h = perm['H'][:, head:].reshape(src.shape)
    if not basis_seeds:
        raise ValueError('at least one output basis is required')
    best = None
    prices = []
    for rank_seed in basis_seeds:
        P = bank.output_basis(m, rank_seed)
        theta = bank.signed(src).astype(float)
        if relax is not None:
            theta = np.asarray(relax(theta, h.copy(), P.copy(), perm['order'].copy()), dtype=float)
        r = project_chain(src, h, P, L, zero=zero, target=theta, trials=trials, seed=seed)
        # Compare different relaxed targets against the same physical anchor.
        score = float((h*(bank.signed(r['words'])-bank.signed(src))**2).sum())
        prices.append((rank_seed, score))
        if best is None or score < best[0]:
            best = (score, P, r)
    score, P, r = best
    perm['q'][:, head:] = r['words'].reshape(len(q), -1)
    perm.update(P=P, factors=r['factors'], anchor_cost=score, prices=prices)
    if refit is not None:
        perm['refit'] = refit(perm['q'].copy(), perm['W'].copy(), perm['order'].copy())
    return perm


def compile_chain(words, P, L, *, beam=0):
    """CPU validation via #80's isolated chains80 / trace80 child.

    Only the requested interior transitions are verified. No process
    configuration changes in the trainer. The experiment driver emit85
    separately saves all gate lists and also offers the static L6 emitter.
    """
    from v7_tools80 import compile_transition
    words = np.asarray(words)
    if words.ndim != 3 or words.shape[2] != 5 or words.shape[1] < 2:
        raise ValueError('expected a chain of five-word batches')
    validate_chain(words, P, L)
    receipts = []
    for x, y in zip(words.transpose(1, 0, 2), words.transpose(1, 0, 2)[1:]):
        v = compile_transition(x, y, narrow=(L == 6), beam=beam)
        if (v['nq'] > 128 or v['killed'] != 6 or not v['hmr']
                or v['checked'] != 2*len(words) or v['peak'] >= 450000000):
            raise RuntimeError('emitted circuit failed a resource or replay gate')
        receipts.append(v)
    return receipts
