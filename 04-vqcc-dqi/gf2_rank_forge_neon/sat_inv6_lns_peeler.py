#!/usr/bin/env python3
"""
sat_inv6_lns_peeler.py — Exact CaDiCaL 1.9.5 SAT-LNS Subcircuit Peeler for GF(2^6) Inversion!
Starts from verified algebraic/public seeds:
  - Seed A: Voodoo 19-AND inv6 (extracted directly from gf64_inverse19_records.kmb!)
  - Seed B: GF((2^3)^2) Norm-tower 21-AND inv6 (6 for x^9 + 3 for inv3 + 12 for 2*mul3)
  - Seed C: Syed cubic_inverse130 20-AND inv6 (8 + 3 + 9)
And peels k -> k-1 (k = 3, 4, 5, 6, 7) with k -> k diversification jumps to crush:
  19 -> 18 -> 17 -> 16 -> 15 -> 14 ANDs!
Every single step is exhaustively verified 64/64!
"""

import sys
import os
import time
import json
import random
from pathlib import Path

# Allow numpy from system Python 3.13 if running inside .win_sat_venv
SYS_SP = r"C:\Users\Andrei\AppData\Local\Programs\Python\Python313\Lib\site-packages"
if os.path.isdir(SYS_SP) and SYS_SP not in sys.path:
    sys.path.append(SYS_SP)

from sat_forge_core import (
    OUT_DIR, CNFBuilder, gf6_mul, gf6_inv, gf6_pow, gf4_inv,
    nb_inv6, nb_pow6, NB_TO_STD, STD_TO_NB
)

# ============================================================================
# SLP representation & exhaustive verifier
# ============================================================================
class SLP:
    """Straight-Line Program over GF(2): n_in inputs (wires 0..n_in-1),
    M AND gates (wires n_in..n_in+M-1), n_out linear output masks."""
    def __init__(self, n_in: int, L: list, R: list, O: list, const_out: int = 0):
        self.n_in = n_in
        self.L = list(L)
        self.R = list(R)
        self.O = list(O)
        self.const_out = const_out

    @property
    def M(self):
        return len(self.L)

    def eval_all(self):
        N = 1 << self.n_in
        wire_tt = [0] * (self.n_in + self.M)
        for i in range(self.n_in):
            tt = 0
            for x in range(N):
                if (x >> i) & 1:
                    tt |= (1 << x)
            wire_tt[i] = tt
        for g in range(self.M):
            ltt = 0
            lm = self.L[g]
            while lm:
                b = (lm & -lm).bit_length() - 1
                ltt ^= wire_tt[b]
                lm &= lm - 1
            rtt = 0
            rm = self.R[g]
            while rm:
                b = (rm & -rm).bit_length() - 1
                rtt ^= wire_tt[b]
                rm &= rm - 1
            wire_tt[self.n_in + g] = ltt & rtt
        outs = [0] * N
        for b, om in enumerate(self.O):
            ott = 0
            m = om
            while m:
                bit = (m & -m).bit_length() - 1
                ott ^= wire_tt[bit]
                m &= m - 1
            if (self.const_out >> b) & 1:
                ott ^= ((1 << N) - 1)
            for x in range(N):
                if (ott >> x) & 1:
                    outs[x] |= (1 << b)
        return outs, wire_tt

    def verify(self, target_table: list) -> bool:
        outs, _ = self.eval_all()
        return outs == target_table

    def topological_reorders(self, subset_set: set):
        """Check if subset_set is sink-closed (no gate outside subset reads a gate inside subset).
        If sink-closed, return (prefix_indices, suffix_indices) where prefix is all gates not in subset_set."""
        for g in range(self.M):
            if g in subset_set:
                continue
            mask = self.L[g] | self.R[g]
            for s in subset_set:
                if (mask >> (self.n_in + s)) & 1:
                    return None
        prefix = [g for g in range(self.M) if g not in subset_set]
        suffix = [g for g in range(self.M) if g in subset_set]
        return prefix, suffix

    def all_sink_subsets(self, k: int, max_count: int = 200):
        """Find sink-closed subsets of size k (always valid to peel without touching prefix!)."""
        # Build dependency DAG: g depends on h if h < g and bit (n_in + h) in (L[g] | R[g])
        children = [set() for _ in range(self.M)]
        for g in range(self.M):
            mask = self.L[g] | self.R[g]
            for h in range(g):
                if (mask >> (self.n_in + h)) & 1:
                    children[h].add(g)
        # A subset S is sink-closed iff for every u in S, children[u] subset S!
        # Start from sinks and expand backward!
        res = []
        seen = set()

        def dfs(cur: frozenset):
            if len(res) >= max_count:
                return
            if len(cur) == k:
                res.append(sorted(cur))
                return
            # Any node u not in cur whose children are ALL in cur can be added!
            for u in range(self.M - 1, -1, -1):
                if u not in cur and children[u].issubset(cur):
                    nxt = cur | {u}
                    if nxt not in seen:
                        seen.add(nxt)
                        dfs(nxt)
                        if len(res) >= max_count:
                            return

        dfs(frozenset())
        return res

    def reorder_with_prefix(self, prefix: list, suffix: list):
        """Return an equivalent SLP with gates ordered as prefix + suffix."""
        order = prefix + suffix
        old_to_new = {old: new for new, old in enumerate(order)}
        def remap(mask):
            nm = mask & ((1 << self.n_in) - 1)
            for old_g, new_g in old_to_new.items():
                if (mask >> (self.n_in + old_g)) & 1:
                    nm |= (1 << (self.n_in + new_g))
            return nm
        new_L = [remap(self.L[g]) for g in order]
        new_R = [remap(self.R[g]) for g in order]
        new_O = [remap(om) for om in self.O]
        return SLP(self.n_in, new_L, new_R, new_O, self.const_out)

# ============================================================================
# Seed Extractors: Voodoo 19-AND inv6 & GF((2^3)^2) 21-AND inv6 & GF(2^4) 9-AND inv4
# ============================================================================
def extract_voodoo_19_inv6():
    """Extract exact 19-AND SLP directly from Voodoo gf64_inverse19_records.kmb!"""
    voodoo_dir = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-voodoo\qv")
    sys.path.insert(0, str(voodoo_dir))
    import qhdl_kmb as K
    kmb = K.read(str(voodoo_dir / "templates" / "gf64_inverse19_records.kmb"))
    dec = K.Decoder(kmb)
    # Symbolically track every qubit's Boolean expression as a bitmask over:
    #   wires 0..5 = input qubits q0..q5
    #   wires 6..6+g-1 = CCX AND outputs!
    #   const bit tracked separately!
    # Wait: in gf64_inverse19_records.kmb, inputs are q0..q5, outputs are q6..q11 (let's verify via 64-input sim!)
    # Simulate symbolically over all 64 inputs!
    n_q = int(kmb.num_qubits)
    # Track linear-mask representation for every qubit until HMR (HMR resets qubit to 0!)
    q_mask = [0] * n_q
    q_const = [0] * n_q
    for i in range(6):
        q_mask[i] = 1 << i
    L, R = [], []
    # Also simulate exact truth table on all 64 inputs to verify wire semantics
    q_tt = [0] * n_q
    for i in range(6):
        tt = 0
        for x in range(64):
            if (x >> i) & 1:
                tt |= (1 << x)
        q_tt[i] = tt
    ALL1 = (1 << 64) - 1

    # Find when outputs are finalized (check q6..q11 at end!)
    for i in range(len(kmb.op_types)):
        txt = dec.text(i)
        parts = txt.split()
        op = parts[0]
        if op == "X" and "if" not in parts:
            q = int(parts[1][1:])
            q_const[q] ^= 1
            q_tt[q] ^= ALL1
        elif op == "CX" and "if" not in parts:
            c, t = int(parts[1][1:]), int(parts[2][1:])
            q_mask[t] ^= q_mask[c]
            q_const[t] ^= q_const[c]
            q_tt[t] ^= q_tt[c]
        elif op == "CCX" and "if" not in parts:
            c0, c1, t = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            # Record AND gate (c0_mask & c1_mask) — handle constants cleanly!
            # (L ^ lc) & (R ^ rc) = (L & R) ^ (rc*L) ^ (lc*R) ^ (lc*rc)
            lm, lc = q_mask[c0], q_const[c0]
            rm, rc = q_mask[c1], q_const[c1]
            g_idx = len(L)
            L.append(lm)
            R.append(rm)
            q_mask[t] ^= (1 << (6 + g_idx)) ^ (lm if rc else 0) ^ (rm if lc else 0)
            q_const[t] ^= (lc & rc)
            q_tt[t] ^= (q_tt[c0] & q_tt[c1])
        elif op == "SWAP" and "if" not in parts:
            a, b = int(parts[1][1:]), int(parts[2][1:])
            q_mask[a], q_mask[b] = q_mask[b], q_mask[a]
            q_const[a], q_const[b] = q_const[b], q_const[a]
            q_tt[a], q_tt[b] = q_tt[b], q_tt[a]
        elif op in ("HMR", "R"):
            q = int(parts[1][1:])
            q_mask[q] = 0
            q_const[q] = 0
            q_tt[q] = 0
        # Ignore Z, CZ, CCZ, INFO_TAG, classically conditioned phase fixes (don't change computational basis!)

    # Identify the 6 output qubits (non-zero non-input truth tables at end)
    out_qs = [q for q in range(6, n_q) if q_tt[q] != 0]
    O = [q_mask[q] for q in out_qs]
    const_out = sum((q_const[q] << b) for b, q in enumerate(out_qs))
    slp = SLP(6, L, R, O, const_out)
    outs, _ = slp.eval_all()
    # Verify outs is a GF(2^6) inverse (up to linear basis isomorphism — in fact it's exact in Syed's basis!)
    # Check involution property: outs[outs[x]] == x for all x in 0..63!
    is_involution = all(outs[outs[x]] == x for x in range(64)) and outs[0] == 0
    print(f"[Voodoo 19-AND extracted] M={slp.M}, out_qs={out_qs}, involution={is_involution}, distinct={len(set(outs))}", flush=True)
    assert is_involution and len(set(outs)) == 64
    return slp, outs

def build_gf4_9and_seed():
    """Naive GF((2^2)^2) tower inv4 = 9 ANDs (3 for norm, 0 for inv2, 6 for 2*mul2) — sanity test for peeler -> 5 ANDs!"""
    # Actually let's test peeling 9 -> 5 on GF(2^4) mod 0x13!
    # Build naive GF((2^2)^2) directly from truth table? Even easier: build a 9-AND seed using exact formulas!
    # GF(4)[w]/(w^2 + w + 2): x = a + b w, a=(x0,x1), b=(x2,x3)
    # N = a^2 + a*b + 2*b^2:
    #   m0=a0*b0 (w4), m1=a1*b1 (w5), m2=(a0+a1)(b0+b1) (w6)
    #   ab = (m0+m1, m0+m2); a^2=(a0+a1, a1); 2*b^2 = 2*(b0+b1, b1) = (b1, b0)
    #   N0 = a0+a1+b1+m0+m1, N1 = a1+b0+m0+m2
    # u = N^2 = (N0+N1, N1) = (a0+b0+b1+m1+m2, a1+b0+m0+m2)
    # out_a = u*(a+b): 3 ANDs (w7, w8, w9)
    # out_b = u*b: 3 ANDs (w10, w11, w12)
    # Wait: compute target table of this tower inverse directly!
    u0 = (1<<0)|(1<<2)|(1<<3)|(1<<5)|(1<<6)
    u1 = (1<<1)|(1<<2)|(1<<4)|(1<<6)
    L = [
        1<<0, 1<<1, (1<<0)|(1<<1),            # w4, w5, w6
        u0, u1, u0 ^ u1,                      # w7, w8, w9: u*(a+b)
        u0, u1, u0 ^ u1,                      # w10, w11, w12: u*b
    ]
    R = [
        1<<2, 1<<3, (1<<2)|(1<<3),
        (1<<0)|(1<<2), (1<<1)|(1<<3), (1<<0)|(1<<1)|(1<<2)|(1<<3),
        1<<2, 1<<3, (1<<2)|(1<<3),
    ]
    O = [
        (1<<7)|(1<<8),   # out_a0 = m0'+m1'
        (1<<7)|(1<<9),   # out_a1 = m0'+m2'
        (1<<10)|(1<<11), # out_b0
        (1<<10)|(1<<12), # out_b1
    ]
    slp = SLP(4, L, R, O)
    outs, _ = slp.eval_all()
    assert outs[0] == 0 and all(outs[outs[x]] == x for x in range(16))
    return slp, outs

# ============================================================================
# Exact CaDiCaL 1.9.5 SAT-LNS Sink-Window Peeler (k -> k-1 AND k -> k diversify!)
# ============================================================================
def peel_sink_window(slp: SLP, target: list, prefix: list, k_new: int,
                     max_conflicts: int = 80000, ban_tts: list = None,
                     init_rows_count: int = 24):
    """
    Keep the `len(prefix)` gates in `prefix` FIXED (exact known truth tables on all 2^n_in inputs!).
    Synthesize `k_new` replacement AND gates + output masks `O` to match `target` on ALL 2^n_in inputs!
    Uses incremental CEGAR on CaDiCaL 1.9.5!
    """
    t0 = time.time()
    n_in = slp.n_in
    N = 1 << n_in
    # Reorder SLP so prefix is 0..p-1 and compute exact truth tables of base wires (inputs + prefix)!
    suffix = [g for g in range(slp.M) if g not in set(prefix)]
    reord = slp.reorder_with_prefix(prefix, suffix)
    _, wire_tt = reord.eval_all()
    p = len(prefix)
    n_base = n_in + p
    base_tts = wire_tt[:n_base]
    # Also compute per-input base_rows[x] (bitmask of length n_base)
    base_rows = [0] * N
    for w in range(n_base):
        tt = base_tts[w]
        for x in range(N):
            if (tt >> x) & 1:
                base_rows[x] |= (1 << w)

    # Deduplicate linearly dependent base wires? No, keep n_base wires so masks map 1-to-1 back to prefix!
    cnf = CNFBuilder("cadical195")
    L_vars, R_vars = [], []
    for g in range(k_new):
        nw = n_base + g
        Lv = cnf.new_vars(nw)
        Rv = cnf.new_vars(nw)
        L_vars.append(Lv)
        R_vars.append(Rv)
        cnf.add_clause(Lv)
        cnf.add_lex_lt(Lv, Rv)
    O_vars = [cnf.new_vars(n_base + k_new) for _ in range(n_in)]
    # Allow constant bit on outputs if slp.const_out != 0 (though inv(0)=0 means const_out=0!)
    assert target[0] == 0

    added = set([0])

    def add_row(x: int):
        if x in added:
            return
        added.add(x)
        brow = base_rows[x]
        y = target[x]
        wvals = []
        for g in range(k_new):
            l_terms = [L_vars[g][i] for i in range(n_base) if (brow >> i) & 1]
            r_terms = [R_vars[g][i] for i in range(n_base) if (brow >> i) & 1]
            for j in range(g):
                l_terms.append(cnf.make_and(L_vars[g][n_base + j], wvals[j]))
                r_terms.append(cnf.make_and(R_vars[g][n_base + j], wvals[j]))
            lv = cnf.make_xor_list(l_terms, 0)
            rv = cnf.make_xor_list(r_terms, 0)
            wvals.append(cnf.make_and(lv, rv))
        for b in range(n_in):
            oterms = [O_vars[b][i] for i in range(n_base) if (brow >> i) & 1]
            for g in range(k_new):
                oterms.append(cnf.make_and(O_vars[b][n_base + g], wvals[g]))
            cnf.assert_xor_eq(oterms, (y >> b) & 1)

    # Optional: ban exact old L,R masks if doing diversification (k_new == len(suffix))
    if ban_tts:
        for (old_Lm, old_Rm) in ban_tts:
            # Clause banning ALL gates matching old_Lm, old_Rm simultaneously
            cl = []
            for g in range(min(k_new, len(old_Lm))):
                for i, v in enumerate(L_vars[g]):
                    cl.append(-v if ((old_Lm[g] >> i) & 1) else v)
                for i, v in enumerate(R_vars[g]):
                    cl.append(-v if ((old_Rm[g] >> i) & 1) else v)
            if cl:
                cnf.add_clause(cl)

    # Seed diverse rows
    seed_xs = list(range(1, N))
    random.shuffle(seed_xs)
    for x in seed_xs[:min(init_rows_count, N - 1)]:
        add_row(x)

    rnd = 0
    while True:
        rnd += 1
        if max_conflicts > 0:
            cnf.solver.conf_budget(max_conflicts)
            res = cnf.solver.solve_limited()
        else:
            res = cnf.solve()
        if res is False:
            return False, time.time() - t0, "UNSAT"
        if res is None:
            return None, time.time() - t0, "BUDGET"
        m = cnf.get_model()
        new_L = [sum(m[v] << i for i, v in enumerate(Lv)) for Lv in L_vars]
        new_R = [sum(m[v] << i for i, v in enumerate(Rv)) for Rv in R_vars]
        new_O = [sum(m[v] << i for i, v in enumerate(Ov)) for Ov in O_vars]
        cand = SLP(n_in, reord.L[:p] + new_L, reord.R[:p] + new_R, new_O, 0)
        outs, _ = cand.eval_all()
        errs = [x for x in range(N) if outs[x] != target[x]]
        if not errs:
            return cand, time.time() - t0, "SAT"
        for ex in errs[:4]:
            add_row(ex)

def run_peeler_campaign(name: str, slp: SLP, target: list, target_M: int,
                        max_sec: float = 120.0, max_k: int = 5, budget: int = 50000):
    t0 = time.time()
    cur = slp
    print(f"\n=== SAT-LNS PEELER: {name} | start M={cur.M} -> target M={target_M} | max_k={max_k} | budget={budget} ===", flush=True)
    assert cur.verify(target), "Initial SLP failed verification!"

    step = 0
    while cur.M > target_M and (time.time() - t0) < max_sec:
        step += 1
        improved = False
        # Try k = 2, 3, 4, ..., max_k sink-closed subsets!
        for k in range(2, min(max_k, cur.M) + 1):
            subs = cur.all_sink_subsets(k, max_count=60)
            random.shuffle(subs)
            # Limit windows per k so we cycle fast!
            limit = 20 if k <= 3 else (12 if k == 4 else 8)
            for S in subs[:limit]:
                if (time.time() - t0) >= max_sec:
                    break
                prefix = [g for g in range(cur.M) if g not in set(S)]
                res, dt, status = peel_sink_window(cur, target, prefix, k_new=k - 1,
                                                   max_conflicts=budget,
                                                   init_rows_count=20 if cur.n_in == 6 else 15)
                if isinstance(res, SLP):
                    assert res.verify(target)
                    cur = res
                    improved = True
                    el = time.time() - t0
                    print(f"  [{name} t={el:.2f}s] *** PEELED k={k}->{k-1}! NEW BEST M = {cur.M} (VERIFIED {1<<cur.n_in}/{1<<cur.n_in}!) ***", flush=True)
                    out_json = {
                        "name": name, "n_in": cur.n_in, "M": cur.M,
                        "L": cur.L, "R": cur.R, "O": cur.O, "const_out": cur.const_out,
                        "target": target, "elapsed_s": el
                    }
                    (OUT_DIR / f"peeled_{name}_M{cur.M}.json").write_text(json.dumps(out_json, indent=2))
                    break
            if improved:
                break

        if not improved and (time.time() - t0) < max_sec:
            # Diversification jump: k -> k (k=3 or 4) banning current suffix!
            div_k = min(4, cur.M)
            subs = cur.all_sink_subsets(div_k, max_count=40)
            if subs:
                S = random.choice(subs)
                prefix = [g for g in range(cur.M) if g not in set(S)]
                reord = cur.reorder_with_prefix(prefix, S)
                p = len(prefix)
                ban = [(reord.L[p:], reord.R[p:])]
                res, dt, status = peel_sink_window(cur, target, prefix, k_new=div_k,
                                                   max_conflicts=budget // 2, ban_tts=ban,
                                                   init_rows_count=20 if cur.n_in == 6 else 15)
                if isinstance(res, SLP):
                    assert res.verify(target)
                    cur = res
                    print(f"  [{name} t={time.time()-t0:.2f}s] diversified k={div_k}->{div_k} (M={cur.M})", flush=True)
                else:
                    print(f"  [{name} t={time.time()-t0:.2f}s] round {step} no hit (div={status}, M={cur.M})", flush=True)

    print(f"[{name} DONE] final M={cur.M} in {time.time()-t0:.2f}s (verified={cur.verify(target)})", flush=True)
    return cur

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "inv4_test"
    random.seed(42)
    if mode == "inv4_test":
        slp4, tgt4 = build_gf4_9and_seed()
        run_peeler_campaign("inv4", slp4, tgt4, target_M=5, max_sec=20.0, max_k=4, budget=50000)
    elif mode == "voodoo_peel":
        sec = float(sys.argv[2]) if len(sys.argv) > 2 else 180.0
        max_k = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        budget = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
        slp19, tgt19 = extract_voodoo_19_inv6()
        run_peeler_campaign("voodoo_inv6", slp19, tgt19, target_M=14, max_sec=sec, max_k=max_k, budget=budget)

if __name__ == "__main__":
    main()
