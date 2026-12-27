# SPDX-License-Identifier: Apache-2.0
"""Strike 1 (Part A Bugfix): Exact monotone head_ripple at Q <= 889 (+44 T, 0 extra Q).

Root cause of Shots 1 (w=30, s+1=18) and 4 (w=31, s+1=20) in qv2_failure_census.json:
  In confluent_ext.head_ripple, each slot sl in (31, 29, ..., 15) tested
  z = [heads[sl+1] == 0] independently and applied cswap(z, heads[sl], heads[sl+2]).
  When an active node has an accidental mid-stream zero x = e/n + sqrt(c1) == 0
  (ISOLATED_x = 0, probability ~8 * 2^-24 per shot), heads[sl+1] == 0 even though
  higher even slots are nonzero, causing a spurious cswap that corrupts active heads.

Fix:
  Compute all 9 predicates z[k] = [heads[sl_k + 1] == 0] (sl_k = 31 - 2k, k = 0..8)
  into 9 qubits using exact split-and-HMR bounded-workspace zero_xor (23 + k T,
  peak = 866 + 23 = 889 Q, 0 dirty ancillas!). Form the monotone prefix conjunction
    t[0] = z[0],   t[k] = t[k-1] AND z[k]   (8 init_and = 8 T, peak 883 Q).
  Apply cswap(t[k], heads[sl_k], heads[sl_k + 2]) in descending slot order, uncompute
  t[8..1] with 0-T del_and, then pay ripple_mask_handoff on z[k] and HMR z[k] into
  masks[sl_k + 1] (100% phase-compatible with norm_zero_payment in ext.closing!).

Total static overhead: sum_{k=0..8} k + 8 = 36 + 8 = +44 T, 0 extra qubits (Q = 889).
"""
import kickmix as km

RIPPLE_SLOTS = tuple(range(31, 14, -2))  # (31, 29, 27, 25, 23, 21, 19, 17, 15)


def zero_xor_bounded(b, Tail, word, target, max_work):
    """XOR [word == 0] into target using at most max_work clean helper qubits (0 dirty ancillas).
    For n = len(word) = 24 and m = (n - 2) - max_work >= 1:
      Split word into part1 = word[:m+2] and part2 = word[m+2:].
      1. h1 = [part1 == 0] via Tail.zero_xor (m+1 T, m work qubits)
      2. target ^= [~h1 == 0 and part2 == 0] via Tail.zero_xor (22-m T, max_work-1 work + h1 = max_work!)
      3. erase h1 via Tail.erase_zero_flag (m T, m work qubits)
    Total cost: 23 + m Toffolis, 0 phase error, exact peak <= max_work helpers!
    """
    n = len(word)
    assert n >= 2
    if max_work >= n - 2:
        Tail.zero_xor(b, word, target)
        return
    m = (n - 2) - max_work
    s = m + 2
    assert 2 <= s <= n - 2 and max_work >= s, (n, max_work, m, s)
    part1, part2 = word[:s], word[s:]
    h1 = b.alloc_qubits(1)[0]
    Tail.zero_xor(b, part1, h1)
    b.x(h1)
    combined = km.array([h1, *part2])
    Tail.zero_xor(b, combined, target)
    b.x(h1)
    Tail.erase_zero_flag(b, part1, h1)
    b.free(km.array([h1]))


def monotone_head_ripple(b, Tail, heads, masks=None, width=889):
    """Drop-in replacement for confluent_ext.head_ripple with exact monotone in_tail guard."""
    import ripple_mask_handoff as _rm
    zs = []
    for sl in RIPPLE_SLOTS:
        z = b.alloc_qubits(1)[0]
        avail = width - b.num_allocated_qubits
        zero_xor_bounded(b, Tail, heads[sl + 1], z, avail)
        zs.append(z)
    # Build monotone prefix conjunction t[k] = AND_{j <= k} z[j]
    ts = [zs[0]]
    for k in range(1, len(zs)):
        tk = b.alloc_qubits(1)[0]
        b.init_and(ts[k - 1], zs[k], tk)
        ts.append(tk)
    # Monotone cswap down the odd head chain
    for k, sl in enumerate(RIPPLE_SLOTS):
        b.cswap(ts[k], heads[sl], heads[sl + 2])
    # Uncompute t[8..1] at 0 T
    for k in reversed(range(1, len(zs))):
        b.del_and(ts[k - 1], zs[k], ts[k])
        b.free(km.array([ts[k]]))
    # Settle ripple_mask_handoff and retire z[0..8] into masks[sl + 1]
    for k, sl in enumerate(RIPPLE_SLOTS):
        z = zs[k]
        _rm.pay(b, sl + 1, z)
        if masks is None:
            # Uncompute z cleanly if masks dict not provided (e.g. standalone test without masks)
            avail = width - b.num_allocated_qubits
            # Simple HMR + bounded zero_phase:
            m = b.alloc_bits(1)
            b.hmr(km.array([z]), m)
            b.free(km.array([z]))
            # Only used in masks=None test mode when avail >= 22
            Tail.zero_phase(b, heads[sl + 1], m[0])
            b.free(m)
        else:
            m = b.alloc_bits(1)
            b.hmr(km.array([z]), m)
            b.free(km.array([z]))
            masks[sl + 1] = m


def install(CE, width=889):
    """Patch CE.head_ripple in place (exact same signature)."""
    CE.head_ripple = lambda b, Tail, heads, masks=None: monotone_head_ripple(b, Tail, heads, masks, width=width)
