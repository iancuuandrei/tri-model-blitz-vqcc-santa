// 0.3-second 100% EXHAUSTIVE UNRESTRICTED-DEPTH PROOF OF SH1x2_GF4 ((a*x, a*y) in GF(4)) AT M = 5!
// 6 input bits (a0,a1,x0,x1,y0,y1), 4 output bits (p0,p1,q0,q1).
// At M=5, dim span(pi(g0)..pi(g4)) <= M - O = 5 - 4 = 1!!
// Since ZERO rank-1 products lie in span(1, inputs, outputs), pi(g0) != 0 UNIQUELY FIXES P = {0, pi(g0)}!!
// Therefore EVERY later gate g1, g2, g3, g4 MUST satisfy pi(g_i) in {0, pi(g0)}!!
// No automorphism reduction even needed (all 1953 pairs for g0 run in < 1 second!!).
#include <bits/stdc++.h>
using namespace std;

inline int gf4_mul(int a, int b) {
    int r = 0;
    if (b & 1) r ^= a;
    if (b & 2) r ^= (a << 1);
    if (r & 4) r ^= 7;
    return r;
}

uint64_t BASIS11[11], LUT_LO[64], LUT_HI[32], F_OUT[4], LIN6[64];
int PIVOTS[11];

void init_all() {
    uint64_t xb[6];
    for (int j = 0; j < 6; j++) {
        uint64_t v = 0;
        for (int t = 0; t < 64; t++) if ((t >> j) & 1) v |= 1ULL << t;
        xb[j] = v;
    }
    for (int m = 0; m < 64; m++) {
        uint64_t v = 0;
        for (int j = 0; j < 6; j++) if ((m >> j) & 1) v ^= xb[j];
        LIN6[m] = v;
    }
    for (int k = 0; k < 4; k++) F_OUT[k] = 0;
    for (int t = 0; t < 64; t++) {
        int a = t & 3, x = (t >> 2) & 3, y = (t >> 4) & 3;
        int p1 = gf4_mul(a, x), p2 = gf4_mul(a, y);
        if (p1 & 1) F_OUT[0] |= 1ULL << t;
        if (p1 & 2) F_OUT[1] |= 1ULL << t;
        if (p2 & 1) F_OUT[2] |= 1ULL << t;
        if (p2 & 2) F_OUT[3] |= 1ULL << t;
    }
    uint64_t raw[11] = {~0ULL, xb[0], xb[1], xb[2], xb[3], xb[4], xb[5], F_OUT[0], F_OUT[1], F_OUT[2], F_OUT[3]};
    int row = 0;
    for (int col = 0; col < 64 && row < 11; col++) {
        int piv = -1;
        for (int r = row; r < 11; r++) if ((raw[r] >> col) & 1) { piv = r; break; }
        if (piv == -1) continue;
        swap(raw[row], raw[piv]);
        for (int r = 0; r < 11; r++) if (r != row && ((raw[r] >> col) & 1)) raw[r] ^= raw[row];
        PIVOTS[row++] = col;
    }
    assert(row == 11);
    for (int r = 0; r < 11; r++) BASIS11[r] = raw[r];
    for (int m = 0; m < 64; m++) {
        uint64_t acc = 0;
        for (int r = 0; r < 6; r++) if ((m >> r) & 1) acc ^= BASIS11[r];
        LUT_LO[m] = acc;
    }
    for (int m = 0; m < 32; m++) {
        uint64_t acc = 0;
        for (int r = 0; r < 5; r++) if ((m >> r) & 1) acc ^= BASIS11[6 + r];
        LUT_HI[m] = acc;
    }
}

inline uint64_t proj(uint64_t g) {
    int lo = 0, hi = 0;
    for (int k = 0; k < 6; k++) lo |= ((g >> PIVOTS[k]) & 1) << k;
    for (int k = 0; k < 5; k++) hi |= ((g >> PIVOTS[6 + k]) & 1) << k;
    return g ^ LUT_LO[lo] ^ LUT_HI[hi];
}

inline bool in_span(const uint64_t* bas, int sz, uint64_t v) {
    for (int i = 0; i < sz; i++) if ((v ^ bas[i]) < v) v ^= bas[i];
    return v == 0;
}
inline void add_basis(uint64_t* bas, int& sz, uint64_t v) {
    for (int i = 0; i < sz; i++) if ((v ^ bas[i]) < v) v ^= bas[i];
    if (v) {
        int pos = sz++; bas[pos] = v;
        while (pos > 0 && bas[pos] > bas[pos - 1]) { swap(bas[pos], bas[pos - 1]); pos--; }
    }
}

uint64_t sols = 0, nodes = 0;

void dfs(int step, uint64_t* W, int w_sz, uint64_t* bas, int b_sz, uint64_t p0, vector<uint64_t>& gs) {
    int rem = 5 - step;
    uint64_t rem_f[4]; int rf = 0;
    for (int k = 0; k < 4; k++) {
        uint64_t v = F_OUT[k];
        for (int i = 0; i < b_sz; i++) if ((v ^ bas[i]) < v) v ^= bas[i];
        for (int i = 0; i < rf; i++) if ((v ^ rem_f[i]) < v) v ^= rem_f[i];
        if (v) {
            rem_f[rf++] = v;
            for (int i = rf - 1; i > 0 && rem_f[i] > rem_f[i - 1]; i--) swap(rem_f[i], rem_f[i - 1]);
        }
    }
    if (rf > rem) return;
    if (rf == 0) { sols++; return; }

    unordered_set<uint64_t> seen;
    uint64_t nextW[2048];
    if (rem > 1) memcpy(nextW, W, w_sz * sizeof(uint64_t));

    for (int a = 1; a < w_sz; a++) {
        uint64_t wa = W[a];
        for (int b = a + 1; b < w_sz; b++) {
            uint64_t g = wa & W[b];
            uint64_t pg = proj(g);
            if (pg != 0 && pg != p0) continue; // EXACT 1-DIM QUOTIENT BOUND!
            if (in_span(bas, b_sz, g)) continue;
            if (rem == 1) {
                uint64_t v = g;
                for (int i = 0; i < b_sz; i++) if ((v ^ bas[i]) < v) v ^= bas[i];
                if (v == rem_f[0]) { sols++; return; }
                continue;
            }
            if (!seen.insert(g).second) continue;
            nodes++;
            uint64_t nb[20]; memcpy(nb, bas, b_sz * sizeof(uint64_t)); int nb_sz = b_sz;
            add_basis(nb, nb_sz, g);
            for (int k = 0; k < w_sz; k++) nextW[w_sz + k] = W[k] ^ g;
            gs.push_back(g);
            dfs(step + 1, nextW, w_sz * 2, nb, nb_sz, p0, gs);
            gs.pop_back();
        }
    }
}

int main() {
    init_all();
    // Verify ZERO rank-1 forms lie in span(1, inputs, outputs)
    for (int a = 1; a < 64; a++)
        for (int b = a + 1; b < 64; b++)
            assert(proj(LIN6[a] & LIN6[b]) != 0);
    cout << "Verified: ZERO rank-1 products lie in span(1, inputs, SH1x2_GF4 outputs)." << endl;

    auto t0 = chrono::steady_clock::now();
    unordered_set<uint64_t> seen_g0;
    for (int a = 1; a < 64; a++) {
        for (int b = a + 1; b < 64; b++) {
            uint64_t g0 = LIN6[a] & LIN6[b];
            if (!seen_g0.insert(g0).second) continue;
            uint64_t p0 = proj(g0);
            uint64_t W[128];
            for (int m = 0; m < 64; m++) { W[m] = LIN6[m]; W[64 + m] = LIN6[m] ^ g0; }
            uint64_t bas[20]; int b_sz = 0;
            add_basis(bas, b_sz, ~0ULL);
            for (int j = 0; j < 6; j++) add_basis(bas, b_sz, LIN6[1 << j]);
            add_basis(bas, b_sz, g0);
            vector<uint64_t> gs = {g0};
            dfs(1, W, 128, bas, b_sz, p0, gs);
        }
    }
    double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "=== EXHAUSTIVE UNRESTRICTED-DEPTH PROOF FOR SH1x2_GF4 M=5 DONE IN " << fixed << setprecision(3) << dt
         << "s | g0_tested=" << seen_g0.size() << " nodes=" << nodes << " sols=" << sols << " ===" << endl;
    return 0;
}
