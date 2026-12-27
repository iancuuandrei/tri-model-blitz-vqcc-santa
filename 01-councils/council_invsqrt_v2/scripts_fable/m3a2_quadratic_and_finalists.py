# SPDX-License-Identifier: Apache-2.0
"""M3(a) follow-up: m3a showed that a flat table over the top bits of (|r|, s) fails up to 1,024
entries.  Here: (1) how many address bits the quadratic term really needs, as a midpoint table and
as a separable product  sq(|r| top a bits) * g(s top b bits);  (2) exact uint64 verifier check of
complete words with the verifier's rotation price.  All 3,133,452 inputs.
"""
import time
import numpy as np
import v2lib as L

t0 = time.time()
OUT = {}


def split(n, var):
    sf = L.isqrt_vec(n)
    s = sf + ((n - sf * sf) > sf) if var == "round" else sf | 1
    return s, n - s * s


def run(var, b1, ar, as_, qbits, lead_bits, word_lsb, sep=False):
    """theta(k=0) = lead(s) - sign(r) * ((|r| c1(s)) >> .) + quad;  quad from midpoints of the
    top-ar bits of |r| and top-as_ bits of s; sep=True rounds the square and the s-factor
    separately (what a squarer times a small table would produce)."""
    chk = L.ExactCheck()
    rbits = 12 if var == "round" else 13
    for lo, x, k, n in L.chunks():
        s, r = split(n, var)
        sf = s.astype(np.float64)
        lead = np.round(np.exp2(float(lead_bits)) / sf).astype(np.int64) << np.int64(64 - lead_bits)
        ra = np.abs(r)
        c1 = np.exp2(63.0) / (2 * sf ** 3)
        e1 = np.floor(np.log2(c1))
        q1 = np.exp2(e1 - b1 + 1)
        lin = np.floor(ra * (np.round(c1 / q1) * q1)).astype(np.int64) << 1
        shr = rbits - 1 - ar
        rm = ((ra >> shr) + 0.5) * (1 << shr)
        shs = 10 - as_
        sm = 1024 + ((np.minimum(s - 1024, 1023) >> shs) + 0.5) * (1 << shs)
        if sep:
            sq = np.round(rm * rm / 2.0 ** (2 * shr)) * 2.0 ** (2 * shr)      # integer square of the top bits
            g = 0.375 * np.exp2(64.0) / sm ** 5
            eg = np.floor(np.log2(g))
            g = np.round(g / np.exp2(eg - qbits + 1)) * np.exp2(eg - qbits + 1)   # qbits significant bits
            quad = np.floor(sq * g).astype(np.int64)
        else:
            quad = np.round(0.375 * np.exp2(64.0) * rm * rm / sm ** 5).astype(np.int64)
        ti = lead - np.sign(r) * lin + quad
        if word_lsb:
            ti = ((ti + (1 << (word_lsb - 1))) >> np.int64(word_lsb)) << np.int64(word_lsb)
        chk.add(lo, ti.astype(np.uint64) << k.astype(np.uint64))
    return chk


Q = {}
for var, grid in (("round", ((5, 5), (6, 5), (6, 6), (7, 6), (7, 7))),
                  ("odd", ((6, 6), (7, 6), (7, 7), (8, 7), (8, 8)))):
    for ar, as_ in grid:
        for sep in (False, True):
            r_ = run(var, 16, ar, as_, 5, 60, 0, sep).result()
            Q[f"{var}: |r| top {ar} bits x s top {as_} bits ({'squarer x %d-entry table' % (1 << as_) if sep else 'flat %d-entry table' % (1 << (ar + as_))})"] = r_
            print(var, ar, as_, sep, r_, flush=True)
OUT["quadratic_address_bits"] = Q

E = {}
for var, b1, ar, as_ in (("round", 14, 6, 6), ("round", 15, 7, 6), ("odd", 15, 8, 7), ("odd", 16, 8, 8)):
    for word_lsb in (27, 28, 29):
        n_rot = 64 - word_lsb - 3
        r_ = run(var, b1, ar, as_, 5, 40, word_lsb, True).result(n_rot=n_rot)
        E[f"{var} c1={b1}b quad=sq({ar}b)*g({as_}b) word LSB 2^-{64 - word_lsb} at k=0"] = r_
        print("E", var, b1, ar, as_, word_lsb, r_, flush=True)
OUT["exact_uint64_finalists"] = E
OUT["seconds"] = round(time.time() - t0, 1)
L.dump("m3a2_results.json", OUT)
