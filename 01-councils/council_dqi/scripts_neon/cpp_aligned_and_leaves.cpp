#include <bits/stdc++.h>
using namespace std;

// High-speed C++20 Flip-Graph + Plus-Transitions for:
// 1) GF(4) aligned leaf F(x,y;u,v) = (xu, yv, x^2 u, y^2 v, x^2 v + y^2 u)  (4x4 -> 10, naive 11)
// 2) GF(8) aligned leaf F(x,y;u,v) = (xu, yv, x^2 u, y^2 v, x^2 v + y^2 u)  (6x6 -> 15, naive 20)
// 3) GF(8) aligned 4-output leaf (xu, yv, (x^2+y^2 w)*(u+v w)) in GF(64)    (6x6 -> 12, naive 20 -> hunt <= 17!!)
// 4) GF(16) Wronskian (xy, x^2 y) starting from our 12-term witness         (4x4 -> 8, hunt 11 or 10!!)
// 5) GF(64) Wronskian (xy, x^2 y) seeded from 27-term GF(8) lift            (6x6 -> 12, hunt <= 21!!)

struct Term64 { uint32_t u, v; uint64_t w; };

static inline int mul4(int a, int b) {
    int r = 0; for (int i = 0; i < 2; ++i) if ((b >> i) & 1) r ^= (a << i);
    return (r & 4) ? (r ^ 7) : r;
}
static inline int mul8(int a, int b) {
    int r = 0; for (int i = 0; i < 3; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 4; i >= 3; --i) if ((r >> i) & 1) r ^= (0xB << (i - 3));
    return r;
}
static inline int mul16(int a, int b) {
    int r = 0; for (int i = 0; i < 4; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 6; i >= 4; --i) if ((r >> i) & 1) r ^= (0x13 << (i - 4));
    return r;
}
static inline int mul64(int a, int b) {
    int r = 0; for (int i = 0; i < 6; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 10; i >= 6; --i) if ((r >> i) & 1) r ^= (0x43 << (i - 6));
    return r;
}

bool reduce_exact(vector<Term64>& T) {
    bool changed = false;
    while (true) {
        bool step = false;
        for (size_t i = 0; i < T.size(); ) {
            if (!T[i].u || !T[i].v || !T[i].w) { T[i] = T.back(); T.pop_back(); step = true; changed = true; }
            else ++i;
        }
        int n = (int)T.size();
        for (int i = 0; i < n && !step; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (T[i].u == T[j].u && T[i].v == T[j].v) { T[i].w ^= T[j].w; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
                if (T[i].u == T[j].u && T[i].w == T[j].w) { T[i].v ^= T[j].v; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
                if (T[i].v == T[j].v && T[i].w == T[j].w) { T[i].u ^= T[j].u; T[j] = T.back(); T.pop_back(); step = true; changed = true; break; }
            }
        }
        if (!step) break;
    }
    return changed;
}

vector<Term64> optimize_tensor(const string& name, int n1, int n2, const vector<vector<uint64_t>>& target,
                               vector<Term64> seed, int seconds, uint64_t rng_seed) {
    auto verify = [&](const vector<Term64>& T) {
        for (int i = 0; i < n1; ++i)
            for (int j = 0; j < n2; ++j) {
                uint64_t g = 0;
                for (auto &t : T) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) g ^= t.w;
                if (g != target[i][j]) return false;
            }
        return true;
    };
    assert(verify(seed));
    reduce_exact(seed);
    assert(verify(seed));
    vector<Term64> best = seed;
    vector<vector<Term64>> pool = {seed};
    mt19937_64 rng(rng_seed);
    auto t0 = chrono::steady_clock::now();
    uint64_t flips = 0;
    int restarts = 0;
    cout << "=== [" << name << "] start rank=" << best.size() << " (" << n1 << "x" << n2 << ") ===" << endl;

    vector<tuple<int,int,int>> moves;
    moves.reserve(512);
    while (true) {
        double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (el >= seconds) break;
        restarts++;
        vector<Term64> cur = (restarts % 3 == 0 && pool.size() > 1) ? pool[rng() % pool.size()] : best;
        // Apply 1 or 2 Plus transitions every other restart to jump flip components!
        int nplus = (restarts % 4 == 0) ? 2 : ((restarts % 2 == 0) ? 1 : 0);
        for (int pl = 0; pl < nplus; ++pl) {
            int n = (int)cur.size();
            if (n < 2) break;
            int i = rng() % n, j = rng() % (n - 1); if (j >= i) j++;
            Term64 a = cur[i], b = cur[j];
            int ax = rng() % 3;
            if (ax == 0) { cur[i] = {a.u, a.v, a.w ^ b.w}; cur[j] = {a.u ^ b.u, b.v, b.w}; cur.push_back({a.u, a.v ^ b.v, b.w}); }
            else if (ax == 1) { cur[i] = {a.u ^ b.u, a.v, a.w}; cur[j] = {b.u, a.v ^ b.v, b.w}; cur.push_back({b.u, a.v, a.w ^ b.w}); }
            else { cur[i] = {a.u, a.v ^ b.v, a.w}; cur[j] = {b.u, b.v, a.w ^ b.w}; cur.push_back({a.u ^ b.u, b.v, a.w}); }
            reduce_exact(cur);
        }
        int wlen = 25000;
        for (int step = 0; step < wlen; ++step) {
            if ((step & 4095) == 0 && chrono::duration<double>(chrono::steady_clock::now() - t0).count() >= seconds) break;
            moves.clear();
            int n = (int)cur.size();
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j) {
                    if (cur[i].u == cur[j].u) moves.emplace_back(0, i, j);
                    if (cur[i].v == cur[j].v) moves.emplace_back(1, i, j);
                    if (cur[i].w == cur[j].w) moves.emplace_back(2, i, j);
                }
            if (moves.empty()) break;
            auto [ax, i, j] = moves[rng() % moves.size()];
            int ori = rng() & 1;
            if (ax == 0) { if (ori) { cur[i].v ^= cur[j].v; cur[j].w ^= cur[i].w; } else { cur[j].v ^= cur[i].v; cur[i].w ^= cur[j].w; } }
            else if (ax == 1) { if (ori) { cur[i].u ^= cur[j].u; cur[j].w ^= cur[i].w; } else { cur[j].u ^= cur[i].u; cur[i].w ^= cur[j].w; } }
            else { if (ori) { cur[i].u ^= cur[j].u; cur[j].v ^= cur[i].v; } else { cur[j].u ^= cur[i].u; cur[i].v ^= cur[j].v; } }
            flips++;
            if (!cur[i].u || !cur[i].v || !cur[i].w || !cur[j].u || !cur[j].v || !cur[j].w) {
                reduce_exact(cur);
            } else {
                bool hit = false;
                for (int k = 0; k < n && !hit; ++k) {
                    if (k != i && ((cur[k].u==cur[i].u)+(cur[k].v==cur[i].v)+(cur[k].w==cur[i].w) >= 2)) hit = true;
                    if (k != j && ((cur[k].u==cur[j].u)+(cur[k].v==cur[j].v)+(cur[k].w==cur[j].w) >= 2)) hit = true;
                }
                if (hit) reduce_exact(cur);
            }
            if (cur.size() < best.size()) {
                assert(verify(cur));
                best = cur;
                pool.clear(); pool.push_back(best);
                double el2 = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                cout << "  [" << name << " NEW BEST] rank=" << best.size() << " at " << fixed << setprecision(2) << el2 << "s (flips=" << flips << ")" << endl;
            } else if (cur.size() == best.size() && step == wlen - 1 && pool.size() < 20) {
                pool.push_back(cur);
            }
        }
    }
    assert(verify(best));
    cout << "  [" << name << " FINAL] rank=" << best.size() << " (flips=" << flips << ", verified=1)" << endl;
    if (best.size() <= 24) {
        cout << "  Witness:";
        for (auto &t : best) cout << " (" << t.u << "," << t.v << "," << t.w << ")";
        cout << endl;
    }
    return best;
}

vector<Term64> naive_seed(int n1, int n2, const vector<vector<uint64_t>>& T) {
    vector<Term64> s;
    for (int i = 0; i < n1; ++i)
        for (int j = 0; j < n2; ++j)
            if (T[i][j]) s.push_back({1u << i, 1u << j, T[i][j]});
    return s;
}

int main() {
    // 1) GF(16) Wronskian (xy, x^2 y) from 12 -> hunt 11 or 10!
    {
        vector<vector<uint64_t>> T(4, vector<uint64_t>(4));
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            T[i][j] = mul16(1<<i, 1<<j) | (uint64_t(mul16(mul16(1<<i, 1<<i), 1<<j)) << 4);
        vector<Term64> s12 = {
            {13,10,111},{4,3,237},{5,15,178},{2,4,53},{11,14,220},{3,12,137},
            {10,8,116},{12,13,41},{9,5,163},{14,9,66},{6,6,88},{1,2,35}
        };
        optimize_tensor("GF16_Wronskian", 4, 4, T, s12, 12, 101);
    }
    // 2) GF(4) Aligned Leaf (xu, yv, x^2 u + delta*y^2 v, x^2 v + y^2 u + y^2 v) (4x4 -> 8)!
    //    Wait: over GF(4), delta = 2 (omega) has Tr_2(omega) = 1 -> irreducible!
    //    Naive: (xu, x^2 u) = 4, (yv, y^2 v) = 4, (x^2+y^2)(u+v) = 3 -> 11!
    {
        vector<vector<uint64_t>> T(4, vector<uint64_t>(4));
        for (int i = 0; i < 4; ++i) {
            int x = (i < 2) ? (1 << i) : 0, y = (i >= 2) ? (1 << (i - 2)) : 0;
            int x2 = mul4(x, x), y2 = mul4(y, y);
            for (int j = 0; j < 4; ++j) {
                int u = (j < 2) ? (1 << j) : 0, v = (j >= 2) ? (1 << (j - 2)) : 0;
                uint64_t o0 = mul4(x, u);
                uint64_t o1 = mul4(y, v);
                uint64_t o2 = mul4(x2, u) ^ mul4(2, mul4(y2, v)); // GF(16) lo
                uint64_t o3 = mul4(x2, v) ^ mul4(y2, u) ^ mul4(y2, v); // GF(16) hi
                T[i][j] = o0 | (o1 << 2) | (o2 << 4) | (o3 << 6);
            }
        }
        optimize_tensor("GF4_Aligned_4out", 4, 4, T, naive_seed(4, 4, T), 12, 202);
    }
    // 3) GF(8) Aligned 4-output Leaf (xu, yv, (x^2 + y^2*w)*(u + v*w) in GF(64), w^2+w+1=0) (6x6 -> 12)!
    //    Naive = 7 + 7 + 6 = 20! IF THIS DROPS TO <= 17 -> MASSIVE BREAKTHROUGH ON aligned166!!
    {
        // Note: over GF(8), Tr_3(1) = 1, so w^2 + w + 1 = 0 is IRREDUCIBLE over GF(8) -> gives GF(64)!!
        vector<vector<uint64_t>> T(6, vector<uint64_t>(6));
        for (int i = 0; i < 6; ++i) {
            int x = (i < 3) ? (1 << i) : 0, y = (i >= 3) ? (1 << (i - 3)) : 0;
            int x2 = mul8(x, x), y2 = mul8(y, y);
            for (int j = 0; j < 6; ++j) {
                int u = (j < 3) ? (1 << j) : 0, v = (j >= 3) ? (1 << (j - 3)) : 0;
                uint64_t o0 = mul8(x, u);
                uint64_t o1 = mul8(y, v);
                uint64_t o2 = mul8(x2, u) ^ mul8(y2, v);
                uint64_t o3 = mul8(x2, v) ^ mul8(y2, u) ^ mul8(y2, v);
                T[i][j] = o0 | (o1 << 3) | (o2 << 6) | (o3 << 9);
            }
        }
        optimize_tensor("GF8_Aligned_4out", 6, 6, T, naive_seed(6, 6, T), 25, 303);
    }
    // 4) GF(8) Aligned 5-output Universal Leaf (xu, yv, x^2 u, y^2 v, x^2 v + y^2 u) (6x6 -> 15)!
    {
        vector<vector<uint64_t>> T(6, vector<uint64_t>(6));
        for (int i = 0; i < 6; ++i) {
            int x = (i < 3) ? (1 << i) : 0, y = (i >= 3) ? (1 << (i - 3)) : 0;
            int x2 = mul8(x, x), y2 = mul8(y, y);
            for (int j = 0; j < 6; ++j) {
                int u = (j < 3) ? (1 << j) : 0, v = (j >= 3) ? (1 << (j - 3)) : 0;
                uint64_t o0 = mul8(x, u);
                uint64_t o1 = mul8(y, v);
                uint64_t o2 = mul8(x2, u);
                uint64_t o3 = mul8(y2, v);
                uint64_t o4 = mul8(x2, v) ^ mul8(y2, u);
                T[i][j] = o0 | (o1 << 3) | (o2 << 6) | (o3 << 9) | (o4 << 12);
            }
        }
        optimize_tensor("GF8_Aligned_5out", 6, 6, T, naive_seed(6, 6, T), 25, 404);
    }
    // 5) GF(64) Wronskian (xy, x^2 y) (6x6 -> 12, hunt <= 22!)
    {
        vector<vector<uint64_t>> T(6, vector<uint64_t>(6));
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j)
            T[i][j] = mul64(1<<i, 1<<j) | (uint64_t(mul64(mul64(1<<i, 1<<i), 1<<j)) << 6);
        optimize_tensor("GF64_Wronskian", 6, 6, T, naive_seed(6, 6, T), 25, 505);
    }
    return 0;
}
