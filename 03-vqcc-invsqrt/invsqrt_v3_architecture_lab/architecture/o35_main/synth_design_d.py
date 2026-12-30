# SPDX-License-Identifier: Apache-2.0
"""Measure exact non-LUT shared XOR-AND / algebraic costs for:
  - Design B: init_B = -(7 - v4 - 2*v5)*d mod 128 (7 bits)
  - Design C1: init_C1 = (q - 30)*d mod 512 (9 bits)
  - Design D: C_even(u) (5 bits -> 9 bits) + h4(u) (5 bits -> 4 bits),
              and direct C(v) (6 bits -> 9 bits) with optimal choice of the 49 free bits!
  - Design D2: What about R14_hi = (X - (2h+1)*d) mod 512 directly?
"""
import sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, gf2_solve_all, eval_aff


def greedy_shared_xor_and(X_cols, targets, max_ands=30, beam=1):
    """Find a small shared XOR-AND DAG (pure polynomial/bilinear steps, NO minterm LUT)
    such that every target bit in `targets` is in the GF(2) linear span of
    {1} U X_cols U {g_0..g_{k-1}}.
    Uses exact rank-progress + remaining-target-distance heuristic!
    """
    M = 1 << 0
    ones = (1 << len(X_cols[0])) - 1 if isinstance(X_cols[0], (list, np.ndarray)) else None
    # Inputs passed as integer bitvectors over M points
    raise NotImplementedError


def bits_to_int(arr):
    w = 0
    for i, b in enumerate(arr):
        if b:
            w |= 1 << i
    return w


def shared_and_search(name, M, xs, targets, max_ands=25, seed=0):
    """Greedy/lookahead shared multiplicative-complexity DAG synthesis for multi-output F_2^n -> F_2^m.
    At each step, chooses a product g = L1 & L2 of existing linear combinations that maximizes
    the number of targets solved (and minimizes total remaining linear-space codimension / degree).
    """
    ones = (1 << M) - 1
    n = len(xs)
    basis_vecs = [ones] + list(xs)
    # Build linear span echelon
    def make_echelon(vecs):
        b = {}
        for w in vecs:
            while w:
                p = w.bit_length() - 1
                if p not in b:
                    b[p] = w
                    break
                w ^= b[p]
        return b

    def in_span(ech, z):
        while z:
            p = z.bit_length() - 1
            if p not in ech:
                return False
            z ^= ech[p]
        return True

    def reduce_vec(ech, z):
        while z:
            p = z.bit_length() - 1
            if p not in ech:
                break
            z ^= ech[p]
        return z

    def unsolved(ech):
        return [i for i, t in enumerate(targets) if not in_span(ech, t)]

    # Count how many targets are solved by adding vector g to span, AND how many targets become
    # expressible as ONE MORE product from the new span (1-step lookahead)!
    ech = make_echelon(basis_vecs)
    gates = []
    # Check initial
    rem = unsolved(ech)
    if not rem:
        return dict(name=name, n_ands=0, gates=[], solved=len(targets), total=len(targets))

    # Maintain all linear combinations of small weight, or for dim <= 12 enumerate!
    import random
    rng = random.Random(seed)

    for step in range(max_ands):
        dim = len(basis_vecs)
        # Generate candidate linear forms
        if dim <= 9:
            # All non-constant linear forms (exclude 0 and 1)
            forms = []
            # Build via Gray / loop
            lvals = [0] * (1 << dim)
            for i in range(dim):
                bi = 1 << i
                vi = basis_vecs[i]
                for m in range(bi):
                    lvals[m | bi] = lvals[m] ^ vi
            # Deduplicate by vector value (keep smallest mask)
            seen_v = {0, ones}
            for m in range(2, 1 << dim):
                v = lvals[m]
                if v not in seen_v:
                    seen_v.add(v)
                    forms.append((m, v))
        else:
            # Sample weight <= 3 + random forms
            forms = []
            seen_v = {0, ones}
            # All weight 1 and 2 + const
            for i in range(1, dim):
                for c in (0, 1):
                    m = c | (1 << i)
                    v = (ones if c else 0) ^ basis_vecs[i]
                    if v not in seen_v:
                        seen_v.add(v); forms.append((m, v))
            for i in range(1, dim):
                for j in range(i + 1, dim):
                    for c in (0, 1):
                        m = c | (1 << i) | (1 << j)
                        v = (ones if c else 0) ^ basis_vecs[i] ^ basis_vecs[j]
                        if v not in seen_v:
                            seen_v.add(v); forms.append((m, v))
            for _ in range(300):
                m = rng.randrange(2, 1 << dim)
                v = 0
                mm = m
                while mm:
                    lsb = mm & -mm
                    v ^= basis_vecs[lsb.bit_length() - 1]
                    mm ^= lsb
                if v not in seen_v:
                    seen_v.add(v); forms.append((m, v))

        # Check if any single product solves >= 1 remaining target!
        # Even better: also score how many remaining targets lie in span(basis + [g])
        # or have their reduced target vector shortened (Wait: compute rank of [basis + targets] vs [basis + g + targets]!)
        # Actually: adding g reduces dim(span(basis + targets)) - dim(span(basis)) by 1 iff g is in span(basis + targets) \ span(basis)!!
        # WHOA!! THAT'S AN EXACT ALGEBRAIC CRITERION!!
        # Wait: let T_space = span(basis_vecs + targets).
        # Any vector g in T_space \ span(basis_vecs) reduces the gap dim(T_space) - dim(span(basis)) by 1!
        # Better yet: if we pick g such that some target t is DIRECTLY in span(basis + [g]), gap drops by 1 AND solved increases!
        t_ech = make_echelon(basis_vecs + [targets[i] for i in rem])

        # Score candidate products g = va & vb:
        #   primary: number of newly solved targets
        #   secondary: is g in T_space \ span(basis) (directly reduces target codimension!)
        #   tertiary: number of pairs (g, f) that hit T_space!
        best_score = (-1, -1, -1)
        best_pick = None

        # To keep fast, subsample pairs if len(forms) > 160
        if len(forms) > 160:
            rng.shuffle(forms)
            f_sub = forms[:160]
        else:
            f_sub = forms

        seen_g = set()
        # Check direct hits first!
        rem_reds = [(i, reduce_vec(ech, targets[i])) for i in rem]
        rem_red_set = {}
        for i, rv in rem_reds:
            rem_red_set.setdefault(rv, []).append(i)

        for a_idx in range(len(f_sub)):
            ma, va = f_sub[a_idx]
            for b_idx in range(a_idx + 1, len(f_sub)):
                mb, vb = f_sub[b_idx]
                g = va & vb
                if g in seen_g:
                    continue
                seen_g.add(g)
                rg = reduce_vec(ech, g)
                if rg == 0:
                    continue
                # Newly solved targets: those whose reduced vector equals rg!
                # Wait: more generally, check if targets[i] in span(ech + [rg])!
                # Since ech is echelonized, targets[i] is in span(ech + [rg]) iff
                # reduce(ech, targets[i]) == 0 or reduce(ech + {p:rg}, targets[i]) == 0!
                p_rg = rg.bit_length() - 1
                n_sol = 0
                for _, rv in rem_reds:
                    rv2 = rv ^ rg if ((rv >> p_rg) & 1) else rv
                    if rv2 == 0 or in_span(ech, rv2):
                        n_sol += 1
                in_t = 1 if in_span(t_ech, g) else 0
                # Also prefer lower-weight / smaller-support products that help decompose higher degrees
                sc = (n_sol, in_t, -g.bit_count())
                if sc > best_score:
                    best_score = sc
                    best_pick = (ma, mb, g)
                    if n_sol >= 2:
                        break
            if best_score[0] >= 2:
                break

        if best_pick is None:
            break
        ma, mb, g = best_pick
        gates.append((ma, mb))
        basis_vecs.append(g)
        ech = make_echelon(basis_vecs)
        rem = unsolved(ech)
        if not rem:
            return dict(name=name, n_ands=len(gates), gates=gates, solved=len(targets), total=len(targets))

    return dict(name=name, n_ands=len(gates), gates=gates, solved=len(targets) - len(rem), total=len(targets))


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    h_sets = [sorted(set(h[v == vv].tolist())) for vv in range(64)]
    h_lo = np.array([hs[1] if len(hs) == 2 else hs[0] for hs in h_sets], dtype=np.int64)
    h_hi = np.array([hs[1] if len(hs) == 2 else hs[0] + 1 for hs in h_sets], dtype=np.int64)

    v64 = np.arange(64, dtype=np.int64)
    d64 = 129 + 2 * v64
    xs6 = [bits_to_int((v64 >> i) & 1) for i in range(6)]

    # 1. Design B: cb(v) = -(7 - v4 - 2*v5)*d mod 128 (7 bits)
    cb = (-(7 - (v64 >> 4)) * d64) & 127
    cb_tgts = [bits_to_int((cb >> b) & 1) for b in range(7)]
    res_b = shared_and_search("Design B cb[0..6]", 64, xs6, cb_tgts, max_ands=25)
    print(f"Design B cb[0..6] (7 bits): solved={res_b['solved']}/{res_b['total']} in {res_b['n_ands']} ANDs", flush=True)

    # 2. Design C1: cc1(v) = (q - 30)*d mod 512 (9 bits)
    cc1 = (((v64 >> 2) - 30) * d64) & 511
    cc1_tgts = [bits_to_int((cc1 >> b) & 1) for b in range(9)]
    res_c1 = shared_and_search("Design C1 cc1[0..8]", 64, xs6, cc1_tgts, max_ands=30)
    print(f"Design C1 cc1[0..8] (9 bits): solved={res_c1['solved']}/{res_c1['total']} in {res_c1['n_ands']} ANDs", flush=True)

    # 3. Design D: h_cut(u) on 5 bits u = v >> 1!
    u32 = np.arange(32, dtype=np.int64)
    xs5 = [bits_to_int((u32 >> i) & 1) for i in range(5)]
    h_u_lo = np.array([max(h_lo[2*u : 2*u+2]) for u in range(32)], dtype=np.int64)
    h_u_hi = np.array([min(h_hi[2*u : 2*u+2]) for u in range(32)], dtype=np.int64)
    assert np.all(h_u_lo <= h_u_hi)
    n_free_u = int(np.sum(h_u_lo < h_u_hi))
    print(f"\nDesign D u = v[1..5] (32 states): {n_free_u} free 2-choice states!", flush=True)
    # Check h4(u) = h_u_lo - 16 (4 bits)
    h4_tgts = [bits_to_int(((h_u_lo - 16) >> b) & 1) for b in range(4)]
    res_h4 = shared_and_search("Design D h4(u)[0..3]", 32, xs5, h4_tgts, max_ands=15)
    print(f"Design D h4(u) (4 bits of 5-bit u): solved={res_h4['solved']}/{res_h4['total']} in {res_h4['n_ands']} ANDs", flush=True)

    # Check C_even(u) = (4096 - h_u_lo * (129 + 4*u)) mod 512 (9 bits of 5-bit u!)
    ceven = (4096 - h_u_lo * (129 + 4 * u32)) & 511
    ceven_tgts = [bits_to_int((ceven >> b) & 1) for b in range(9)]
    res_ce = shared_and_search("Design D C_even(u)[0..8]", 32, xs5, ceven_tgts, max_ands=25)
    print(f"Design D C_even(u) (9 bits of 5-bit u): solved={res_ce['solved']}/{res_ce['total']} in {res_ce['n_ands']} ANDs", flush=True)

    # Also check C_even(u)[0..5] (low 6 bits only, for reverse!)
    res_ce6 = shared_and_search("Design D C_even(u)[0..5]", 32, xs5, ceven_tgts[:6], max_ands=20)
    print(f"Design D C_even(u)[0..5] (6 bits of 5-bit u): solved={res_ce6['solved']}/{res_ce6['total']} in {res_ce6['n_ands']} ANDs", flush=True)

    # Also check C_even(u) + h4(u) JOINTLY (13 bits of 5-bit u)!
    res_joint = shared_and_search("Design D C_even+h4(u)", 32, xs5, ceven_tgts + h4_tgts, max_ands=25)
    print(f"Design D C_even+h4(u) (13 bits of 5-bit u): solved={res_joint['solved']}/{res_joint['total']} in {res_joint['n_ands']} ANDs", flush=True)

    # Check direct C(v) = (4096 - h_lo*d) mod 512 (9 bits of 6-bit v!)
    cv_lo = (4096 - h_lo * d64) & 511
    cv_tgts = [bits_to_int((cv_lo >> b) & 1) for b in range(9)]
    res_cv = shared_and_search("Design D C_lo(v)[0..8]", 64, xs6, cv_tgts, max_ands=30)
    print(f"Design D C_lo(v) (9 bits of 6-bit v): solved={res_cv['solved']}/{res_cv['total']} in {res_cv['n_ands']} ANDs", flush=True)

if __name__ == "__main__":
    main()
