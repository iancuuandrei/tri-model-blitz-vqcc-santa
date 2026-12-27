"""Reversible inverse square root compilers and independent integer model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from engine import Circuit
from engine.arithmetic import add, cxcopy, normalize, phase, product
from engine.lookup import erase, select


@dataclass(frozen=True)
class Spec:
    n_p: int = 10
    epsilon: float = 2.0**-24

    def __post_init__(self):
        if not (2 <= self.n_p <= 16 and 0 < self.epsilon < 1):
            raise ValueError("supported n_p is 2..16 and epsilon is relative")

    @property
    def width(self):
        return 2*self.n_p + 2

    @property
    def maximum(self):
        return 3*((1 << self.n_p)-2)**2

    @property
    def precision(self):
        return math.ceil(-math.log2(self.epsilon))


@dataclass(frozen=True)
class Plan:
    variant: str
    degree: int
    k: int
    b: int
    lam: int = 1
    guard: int = 2
    eager: bool = False
    measure: bool = False

    @property
    def compact(self):
        return self.variant.startswith("v3")

    @property
    def newton(self):
        return self.variant.startswith("v0")


def baseline(spec):
    return Plan("v0_newton_standard", 0, min(max(7, (spec.precision+3)//4 + 1), spec.width), spec.precision+6, guard=0)


@lru_cache(maxsize=24)
def minimax(n_p, k, degree):
    """Vectorized Remez exchange seeded at Chebyshev extrema.

    Fit on the *discrete grid hull* [left, right] in each bin.
    Remove Taylor terms up to degree first, then divide the remainder by
    z**(degree+1) for conditioning. z <= 1/5 for k>=4. Bisection finds
    the unique interior extrema between adjacent alternation midpoints.
    """
    count = 1 << k
    step = 2.0**(2-k)
    delta = step - 2.0**(-2*n_p)
    right = (np.arange(count//4, count)+1)*step - 2.0**(-2*n_p)
    left = right - delta
    if degree == 0:
        return [(left**-0.5 + right**-0.5)*0.5]
    if k < 4 or delta <= 0 or degree not in (1, 2):
        raise ValueError("minimax needs k>=4 and nonempty residual")
    z = delta/right
    series = [1.]
    for j in range(1, 34):
        series.append(series[-1]*(2*j-1)/(2*j))

    # Obtain the normalized tail near small z from its convergent series.
    def tail(t, derivative=False):
        zz = z if t.ndim == 1 else z[:, None]
        u = t*zz
        v = 0.
        for j in range(len(series)-1, degree, -1):
            v = v*u + series[j]*(j if derivative else 1)
        return v * t**(degree+1-int(derivative))

    d = degree
    nodes = (1 - np.cos(np.pi*np.arange(d+2)/(d+1)))/2
    t = np.tile(nodes, (len(z), 1))
    for step_id in range(4):
        matrix = np.stack([t**i for i in range(d+1)] +
                          [np.broadcast_to((-1.)**np.arange(d+2), t.shape)], axis=-1)
        fit = np.linalg.solve(matrix, tail(t)[..., None])[..., 0]
        if step_id == 3:
            break
        for j in range(1, d+1):
            lo = (t[:, j-1]+t[:, j])/2
            hi = (t[:, j]+t[:, j+1])/2
            for _ in range(31):
                mid = (lo + hi)/2
                deriv = tail(mid, True) - fit[:, 1]
                if d == 2:
                    deriv -= 2*fit[:, 2]*mid
                below = (deriv < 0) if j == d else (deriv > 0)
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            t[:, j] = (lo + hi)/2
    return [(series[i]*z**i + fit[:, i]*z**(d+1)) *
            (step/delta)**i / np.sqrt(right) for i in range(d+1)]


@lru_cache(maxsize=128)
def coefficients(n_p, k, degree, b, guard, newton):
    raw = minimax(n_p, k, degree)
    coeff = []
    f = 2*n_p+2-k
    for i, a in enumerate(raw):
        # Compensate the mean dropped partial columns, including final floor.
        bias = max(0, f-guard)/(4*2**guard) + (1-2.**-guard)/2 if i < degree else 0
        values = np.rint(a*(1 << b) + bias).astype(np.uint64)
        coeff.append(np.pad(values, (1 << (k-2), 0)))
    sizes = [int(a.max()).bit_length() or 1 for a in coeff]
    sizes[0] = b+1
    if degree == 2:
        sizes[1] = max(1, int((coeff[1]+coeff[2]).max()).bit_length())
    if int(sum(coeff).max()) >= 1 << (b+1):
        raise OverflowError("Horner accumulator overflow")
    return coeff, sizes


def lookup_info(spec, plan):
    if not (4 <= plan.k <= min(spec.width, 18)
            and 1 <= plan.b <= 45 and plan.b+spec.n_p < 64 and
            0 <= plan.guard <= 8 and plan.lam > 0 and
            not (plan.lam & (plan.lam-1)) and plan.lam < (1 << plan.k)):
        raise ValueError("unsupported fixed-point/table configuration")
    if plan.measure and plan.lam != 1:
        raise ValueError("split erasure requires a single lane")
    return coefficients(spec.n_p, plan.k, plan.degree, plan.b, plan.guard, plan.newton)


def _horner(c, terms, u, plan):
    for i in range(plan.degree, 0, -1):
        src, dst = terms[i], terms[i-1]
        mark = len(c.gates)
        guard = min(plan.guard, len(u))
        prod = product(c, src, u, len(u)-guard)
        compute = c.gates[mark:]
        add(c, prod[guard:], dst)
        if i > 1 and plan.eager:
            c.undo(compute)
    return terms[0]


def _newton(c, seed, b):
    """Naive Bennett. Retain all products in y*(3-m*y*y)/2 for two steps."""
    y = seed
    for _ in range(2):
        duplicate = c.allocate(len(y))
        cxcopy(c, y, duplicate)
        square = product(c, y, duplicate)[b:]
        myy = product(c, c.x, square)[len(c.x)-2:]
        factor = c.allocate(b+2)
        cxcopy(c, myy[:b+2], factor)
        for t in factor:
            c.emit("X", t)
        offset = c.allocate(b+2)
        for j in (0, b, b+1):
            c.emit("X", offset[j])
        add(c, offset, factor)
        y = product(c, factor, y)[b+1:2*b+2]
    return y


def compile_circuit(spec, plan, *, payload=True, probes=None):
    """With payload=False omit only cost-free lookup CX/CZ_IF for search."""
    c = Circuit(spec.width, probes)
    coeff, sizes = lookup_info(spec, plan)
    data = [0]*(1 << plan.k)
    if payload:
        start = 0
        for term, size in zip(coeff, sizes):
            for i, x in enumerate(term):
                data[i] |= int(x) << start
            start += size
    shifts = normalize(c, plan.compact)
    norm = c.gates[:]
    address = c.x[-plan.k:]
    mark = len(c.gates)
    lanes = [c.allocate(sum(sizes)) for _ in range(plan.lam)]
    select(c, address, data, lanes, payload)
    loader = c.gates[mark:]
    starts = [0]
    for w in sizes:
        starts.append(starts[-1]+w)
    terms = [lanes[0][i:j] for i, j in zip(starts, starts[1:])]
    mark = len(c.gates)
    if plan.newton:
        result = _newton(c, terms[0], plan.b)
    else:
        u = c.x[:-plan.k]
        if plan.degree:
            for t in u:
                c.emit("X", t)
        result = _horner(c, terms, u, plan)
    arithmetic = c.gates[mark:]
    phase(c, result, shifts)
    c.undo(arithmetic)
    if plan.measure:
        erase(c, address, data, lanes[0], payload)
    else:
        c.undo(loader)
    c.undo(norm)
    c.check.finish()
    return c


def normalized(inputs, spec):
    x = np.asarray(inputs, dtype=np.uint64)
    # Exact for the supported <=34-bit integers. frexp(0) is handled separately.
    exponent = np.maximum(0, (np.frexp(x)[1]-1)//2)
    shift = (spec.n_p - exponent).astype(np.uint64)
    return x << (2*shift), shift


def trunc_mul(a, u, f, guard):
    """Independent model: start with full product, subtract omitted row tails."""
    drop = max(0, f-guard)
    total = a*u
    for j in range(drop):
        total -= ((u >> j) & 1) * ((a & ((1 << (drop-j))-1)) << j)
    return total >> f


def fixed(spec, plan, x):
    m, shift = normalized(x, spec)
    f = spec.width - plan.k
    addr = m >> f
    coeff, sizes = lookup_info(spec, plan)
    terms = [a[addr] for a in coeff]
    b = plan.b
    if plan.newton:
        y = terms[0]
        if max(2*b+2, spec.width+b+1) > 64:
            m, y = m.astype(object), y.astype(object)
        for _ in range(2):
            square = y*y >> b
            z = (m*square) >> (2*spec.n_p)
            y = (y*((3 << b)-z)) >> (b+1)
        y = y.astype(np.uint64)
    else:
        u = ((1 << f)-1) - (m & ((1 << f)-1))
        if f+b > 64:
            u = u.astype(object)
        y = terms[-1]
        for i in reversed(range(plan.degree)):
            y = terms[i] + trunc_mul(y, u, f, plan.guard)
            if np.any(y >= 1 << sizes[i]):
                raise OverflowError("model accumulator overflow")
        y = y.astype(np.uint64)
    # Unwrapped numerator. Preserve the integer bit until the phase comparison.
    return y << shift


def ticks(spec, plan, x):
    return fixed(spec, plan, x) << (64-plan.b-spec.n_p)

