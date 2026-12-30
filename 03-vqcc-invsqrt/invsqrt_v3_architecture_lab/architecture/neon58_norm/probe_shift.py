"""Probe zero-supported shift networks for L=11, L=10, k in 0..9 (and k in 0..8)."""
import itertools

def test_butterfly_orders(L, K):
    """Test all permutations of butterfly stages d in {1, 2, 4, 8} and also arbitrary cyclic/non-cyclic shifts."""
    nst = max(1, K.bit_length())
    best = (999, None)
    for perm in itertools.permutations(range(nst)):
        # In stage order perm, does a simple butterfly work for arbitrary k?
        # Wait: butterfly routing for shift-by-k works for ANY stage order because
        # shift by k = sum k_j 2^j decomposes into carry-aware sub-shifts!
        # Let's test exact shift-by-k decomposition:
        # Actually for shift by k, in MSB-first (d=8,4,2,1) vs LSB-first (d=1,2,4,8):
        # Let's compute the exact Benes / barrel / omega routing for each stage order!
        pass

def test_barrel_orders(L, K):
    """Standard barrel shifter: shift by d_j if (k >> j) & 1, using cyclic/zero-supported transpositions."""
    nst = max(1, K.bit_length())
    print(f"=== Barrel / Omega / Butterfly networks for L={L}, K={K} ===")
    # 1. Exact butterfly in any stage order via Omega/Benes routing?
    # Note: A butterfly stage j pairs (p, p ^ (1<<j)).
    # Can a 4-stage butterfly in order (j0, j1, j2, j3) realize ALL shifts x -> (x + k) mod 16?
    # Let's check for all 24 permutations of (0, 1, 2, 3) on N=16!
    N = 1 << nst
    for perm in itertools.permutations(range(nst)):
        # Try to route shift-by-k on 0..N-1 through butterfly stages perm[0..3]
        ok_all = True
        switches = [] # list of (stage_idx, a, b, truth_mask_over_k)
        # For each k in 0..K, find unique routing on N=16 (if it exists: butterfly is banyan, unique path per pair!)
        stage_pairs = []
        for s_idx, j in enumerate(perm):
            d = 1 << j
            pairs = [(p, p ^ d) for p in range(N) if (p & d) == 0]
            stage_pairs.append(pairs)
        # For each k, route i -> (i + k) % N (or only live i in 0..L-1-k -> i + k!)
        # Wait: on N=16, in a banyan network, the path from src to dst is UNIQUELY determined by src ^ dst!
        # Let's check if all live paths for a fixed k are edge-disjoint (no switch conflict)!
        truths = [ [0]*len(stage_pairs[s]) for s in range(nst) ]
        live_sw = [ [False]*len(stage_pairs[s]) for s in range(nst) ]
        for k in range(K + 1):
            # Only care about moving i -> i + k for i in 0..L-1-k (and outputs 0..k-1 receive 0s from L-k..L-1!)
            # Wait: in a reversible circuit, all N wires must stay within 0..L-1!
            # So we CANNOT use wires >= L! Any pair with q >= L is FORBIDDEN!
            # Let's check if a valid switch setting exists using only pairs with a < L and b < L!
            # Actually, for a banyan network on N=16, the bit j of position changes at stage j.
            # So at stage s, the bit perm[s] MUST change from bit(i, perm[s]) to bit(i+k, perm[s]).
            # Wait: if we route i -> i+k, intermediate position after stage s has bits perm[0..s] from (i+k) and remaining from i!
            # Let's check whether intermediate positions stay < L and have no conflict!
            pos = list(range(L))
            # Check each live i in 0..L-1-k
            conflict = False
            sw_setting = [{} for _ in range(nst)]
            for i in range(L - k):
                cur = i
                dst = i + k
                for s_idx, j in enumerate(perm):
                    d = 1 << j
                    want_swap = (((cur ^ dst) >> j) & 1)
                    nxt = cur ^ (d if want_swap else 0)
                    if nxt >= L:
                        conflict = True
                        break
                    a, b = (cur, cur ^ d) if (cur & d) == 0 else (cur ^ d, cur)
                    if b < L:
                        p_idx = a - ((a >> (j+1)) << j) # simpler: lookup
                        key = (a, b)
                        if key in sw_setting[s_idx] and sw_setting[s_idx][key] != want_swap:
                            conflict = True
                            break
                        sw_setting[s_idx][key] = want_swap
                    else:
                        if want_swap:
                            conflict = True
                            break
                    cur = nxt
                if conflict:
                    break
            if conflict:
                ok_all = False
                break
            for s_idx, j in enumerate(perm):
                for p_i, (a, b) in enumerate(stage_pairs[s_idx]):
                    if (a, b) in sw_setting[s_idx]:
                        if sw_setting[s_idx][(a, b)]:
                            truths[s_idx][p_i] |= (1 << k)
                            live_sw[s_idx][p_i] = True
        if ok_all:
            cnt = sum(sum(row) for row in live_sw)
            # Also check if any switch has truth == 0 (never swaps!)
            sw_list = []
            for s_idx, j in enumerate(perm):
                for p_i, (a, b) in enumerate(stage_pairs[s_idx]):
                    if live_sw[s_idx][p_i] and truths[s_idx][p_i] != 0:
                        sw_list.append((j, a, b, truths[s_idx][p_i]))
            print(f"  perm {perm} (d={[1<<j for j in perm]}): {len(sw_list)} switches")
            # Verify!
            for k in range(K + 1):
                st = list(range(L - k)) + [None] * k
                for j, a, b, tr in sw_list:
                    if (tr >> k) & 1:
                        st[a], st[b] = st[b], st[a]
                assert st == [None] * k + list(range(L - k)), (perm, k, st)

def test_mod_butterfly(L, K):
    """What if we conjugate positions by an arbitrary permutation pi of 0..L-1 (or use a different index mapping)?
    Wait: butterfly swaps (p, p^d) depend on the index labels!
    Wait: we can map physical position i -> slot phi(i) in 0..15 (a subset of size L of 0..15)!
    For example, shifting labels by an offset c: label(i) = i + c (for c in 0..16-L)!"""
    nst = 4
    N = 16
    print(f"\n=== Offset-labeled butterfly networks for L={L}, K={K} ===")
    best = []
    for c in range(N - L + 1):
        for perm in itertools.permutations(range(nst)):
            ok_all = True
            # Allowed labels are c .. c + L - 1
            valid = set(range(c, c + L))
            sw_truth = [{} for _ in range(nst)]
            for k in range(K + 1):
                sw_set = [{} for _ in range(nst)]
                conflict = False
                for i in range(L - k):
                    cur = i + c
                    dst = i + k + c
                    for s_idx, j in enumerate(perm):
                        d = 1 << j
                        want = ((cur ^ dst) >> j) & 1
                        nxt = cur ^ (d if want else 0)
                        if nxt not in valid:
                            conflict = True
                            break
                        a, b = min(cur, cur ^ d), max(cur, cur ^ d)
                        if want:
                            key = (a - c, b - c)
                            if key in sw_set[s_idx] and sw_set[s_idx][key] != 1:
                                conflict = True
                                break
                            sw_set[s_idx][key] = 1
                        else:
                            if (cur ^ d) in valid:
                                key = (a - c, b - c)
                                if key in sw_set[s_idx] and sw_set[s_idx][key] != 0:
                                    conflict = True
                                    break
                                sw_set[s_idx][key] = 0
                        cur = nxt
                    if conflict:
                        break
                if conflict:
                    ok_all = False
                    break
                for s_idx in range(nst):
                    for key, val in sw_set[s_idx].items():
                        if val:
                            sw_truth[s_idx][key] = sw_truth[s_idx].get(key, 0) | (1 << k)
            if ok_all:
                sw_list = [(perm[s], a, b, tr) for s in range(nst) for (a, b), tr in sorted(sw_truth[s].items()) if tr]
                # verify
                for k in range(K + 1):
                    st = list(range(L - k)) + [None] * k
                    for j, a, b, tr in sw_list:
                        if (tr >> k) & 1:
                            st[a], st[b] = st[b], st[a]
                    assert st == [None] * k + list(range(L - k))
                best.append((len(sw_list), c, perm, sw_list))
    best.sort(key=lambda x: x[0])
    for cnt, c, perm, sw_list in best[:10]:
        print(f"  offset c={c}, perm={perm}: {cnt} switches")
        if cnt == best[0][0]:
            # count distinct control truth tables
            tr_set = set(tr for _, _, _, tr in sw_list)
            print(f"    distinct controls: {len(tr_set)}, switches: {[(a,b,bin(tr)) for _,a,b,tr in sw_list]}")

test_barrel_orders(11, 9)
test_barrel_orders(10, 9)
test_mod_butterfly(11, 9)
test_mod_butterfly(10, 9)
