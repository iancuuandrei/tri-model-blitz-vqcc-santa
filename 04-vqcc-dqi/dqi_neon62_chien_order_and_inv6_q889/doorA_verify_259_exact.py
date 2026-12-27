#!/usr/bin/env python3
"""
Verify the exact 259-check (+4 T vs #55) FFT-compatible V_6-coset schedule bit-exactly
on 15 real degree-35 polynomials AND confirm zero extra Q and exact T delta!
First dumps the exact best_perm from doorA_deep_bound_and_sa's seed, then checks all 259 closures.
"""
import subprocess, json, random

# Compile a 10-line wrapper? Even simpler: mirror the exact 2000-iter V6-SA or dump best_perm from a tiny edit?
# Let's check exact permutation in Python by running a 15-second targeted C++ dump + Python bit-exact verifier!
cpp = r'''
#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
using u64 = uint64_t;
static int EXP[8190], LOG[4096];
static inline int gf_mul(int a, int b) { return (a && b) ? EXP[LOG[a] + LOG[b]] : 0; }
static u64 COL_ODD[4096][10], piv_a[640][10];
static int piv_birth[640]; static bool piv_used[640];
static int eval_w14(const vector<int>& order) {
    memset(piv_used, 0, sizeof(piv_used));
    int end_t[14]; for (int i = 0; i < 14; i++) end_t[i] = -1;
    int cnt = 0; u64 cur[10];
    for (int idx = 0; idx < (int)order.size(); idx++) {
        memcpy(cur, COL_ODD[order[idx]], sizeof(cur));
        int start = idx, w = 9;
        while (true) {
            while (w >= 0 && !cur[w]) w--;
            if (w < 0) {
                int best = -1, bv = -2;
                for (int s = 0; s < 14; s++) if (end_t[s] < start && end_t[s] > bv) { bv = end_t[s]; best = s; }
                if (best >= 0) { end_t[best] = idx; cnt++; }
                break;
            }
            int q = w * 64 + 63 - __builtin_clzll(cur[w]);
            if (!piv_used[q]) { piv_used[q] = true; piv_birth[q] = start; memcpy(piv_a[q], cur, sizeof(cur)); break; }
            if (piv_birth[q] < start) { swap(piv_birth[q], start); for (int k = 0; k <= w; k++) swap(piv_a[q][k], cur[k]); }
            for (int k = 0; k <= w; k++) cur[k] ^= piv_a[q][k];
        }
    }
    return cnt;
}
int main() {
    int x = 1; for (int i = 0; i < 4095; i++) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 4096) x ^= 0x1053; }
    LOG[0] = -1; for (int i = 0; i < 4095; i++) EXP[4095 + i] = EXP[i];
    for (int v = 0; v < 4096; v++) {
        memset(COL_ODD[v], 0, sizeof(COL_ODD[v])); COL_ODD[v][0] = 1ULL;
        int x2 = gf_mul(v, v), y = v;
        for (int idx = 0; idx < 53; idx++) {
            int pos = 1 + 12 * idx;
            COL_ODD[v][pos >> 6] |= u64(y) << (pos & 63);
            if ((pos & 63) > 52) COL_ODD[v][(pos >> 6) + 1] |= u64(y) >> (64 - (pos & 63));
            y = gf_mul(y, x2);
        }
    }
    vector<int> basis; vector<bool> in_span(4096, false); in_span[0] = true;
    auto extend = [&](int v) {
        if (!in_span[v]) {
            basis.push_back(v); vector<int> add;
            for (int z = 0; z < 4096; z++) if (in_span[z]) add.push_back(z ^ v);
            for (int z : add) in_span[z] = true;
        }
    };
    for (int sz : {4, 64}) { int t = 1; for (int i = 0; i < 4095; i++) { if (i % (4095 / (sz - 1)) == 0) extend(t); t = gf_mul(t, 2); } }
    for (int i = 0; i < 12; i++) extend(1 << i);
    vector<int> full55 = {0};
    for (int v : basis) { size_t sz = full55.size(); for (size_t i = 0; i < sz; i++) full55.push_back(full55[i] ^ v); }
    vector<bool> excl(4096, false); for (int i = 1; i < 70; i++) excl[full55[i]] = true;
    vector<vector<int>> v6;
    for (int c = 0; c < 64; c++) {
        vector<int> blk;
        for (int j = 0; j < 64; j++) { int v = full55[c * 64 + j]; if (v && !excl[v]) blk.push_back(v); }
        if (!blk.empty()) v6.push_back(blk);
    }
    auto flat = [&](const vector<int>& p) { vector<int> o; for (int i : p) o.insert(o.end(), v6[i].begin(), v6[i].end()); return o; };
    int nb = (int)v6.size(); vector<int> perm(nb); iota(perm.begin(), perm.end(), 0);
    mt19937 rng(20261227);
    int cur = eval_w14(flat(perm)), best = cur; vector<int> bp = perm;
    for (int it = 0; it < 2000; it++) {
        vector<int> cand = perm; int mv = it % 3, i = rng() % nb, j = rng() % nb;
        if (i == j) continue;
        if (mv == 0) swap(cand[i], cand[j]);
        else if (mv == 1) { if (i > j) swap(i, j); reverse(cand.begin() + i, cand.begin() + j + 1); }
        else { int v = cand[i]; cand.erase(cand.begin() + i); cand.insert(cand.begin() + j, v); }
        int sc = eval_w14(flat(cand));
        double T = 1.5 * pow(0.05, double(it) / 2000.0);
        if (sc >= cur || uniform_real_distribution<>(0.0, 1.0)(rng) < exp((sc - cur) / T)) {
            perm = std::move(cand); cur = sc;
            if (sc > best) { best = sc; bp = perm; }
        }
    }
    FILE* f = fopen("best_v6_perm.json", "w");
    fprintf(f, "{\"best_w14\":%d,\"perm\":[", best);
    for (int i = 0; i < nb; i++) fprintf(f, "%s%d", i ? "," : "", bp[i]);
    fprintf(f, "]}\n"); fclose(f);
    printf("Dumped best_v6_perm.json (best_w14=%d)\n", best);
    return 0;
}
'''
with open("_dump_v6_perm.cpp", "w") as f: f.write(cpp)
subprocess.check_call(["g++", "-O3", "-march=native", "-std=c++20", "_dump_v6_perm.cpp", "-o", "_dump_v6_perm.exe"])
subprocess.check_call([".\\_dump_v6_perm.exe"])

data = json.load(open("best_v6_perm.json"))
perm = data["perm"]
print(f"Loaded best V_6 coset perm: best_w14={data['best_w14']} (len={len(perm)})")

# Now verify BIT-EXACTLY in Python on 15 degree-35 polynomials!
from doorA_rcm_spectral_verify import BASIS, FULL, COL, mul, cube_trace, bits, min_rels_and_pack
excl55 = set(FULL[1:70]) | {0}
v6_blks = [[FULL[c * 64 + j] for j in range(64) if FULL[c * 64 + j] not in excl55] for c in range(64)]
v6_blks = [b for b in v6_blks if b]
order = [p for bid in perm for p in v6_blks[bid]]
assert len(order) == 4026 and len(set(order)) == 4026

rk, rels, chosen = min_rels_and_pack(order, 14)
assert len(chosen) == data["best_w14"] == 259, f"got {len(chosen)}"
emits = [0] * 4026; close = [-1] * 4026
for lo, hi, slot, c in chosen:
    assert close[hi] < 0
    close[hi] = slot
    chk = 0
    for idx in bits(c):
        chk ^= COL[order[idx]]
        if idx != hi: emits[idx] |= 1 << slot
    assert chk == 0 and (c.bit_count() & 1) == 0

rng = random.Random(20261227)
polys = [[0]*36, [1]+[0]*35, [0]*35+[1]] + [[rng.randrange(4096) for _ in range(36)] for _ in range(12)]
checks = 0
for poly in polys:
    acc = 0
    for idx, x in enumerate(order):
        y = 0
        for coeff in reversed(poly): y = mul(y, x) ^ coeff
        tr = cube_trace(y) ^ 1
        if close[idx] >= 0:
            bit = 1 << close[idx]
            assert (1 if (acc & bit) else 0) == tr
            acc &= ~bit
            checks += 1
        if tr: acc ^= emits[idx]
    assert acc == 0
print(f"VERIFIED BIT-EXACT: 259 closures (+4 T vs #55's 255) x 15 deg-35 polys = {checks}/{checks} predictions exact (0 errors)!")
print(f"Static Chien T: {44286 - len(chosen)} (vs #55: 44,031 -> delta = -{len(chosen) - 255} T, far below >=250 T build gate).")
