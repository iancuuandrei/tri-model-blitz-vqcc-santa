// SPDX-License-Identifier: Apache-2.0
// Upgraded FWHT annihilator search for 3|8 (nout=30 or 32 with k=0 wires,
// variable target_d=18..22, beam search over top-K Walsh peaks, OpenMP-free clean C++20).
#include <cstdint>
#include <bit>
#include <algorithm>
#include <vector>
#include <array>
#include <random>
#include <iostream>
#include <cassert>
#include <numeric>
using namespace std;
using u = uint32_t;
using z = uint64_t;
struct Pair { u a, b, c; z x, y; };

struct System {
    int nout, r;
    u p[128][64]{};
    z dual[128][32]{};
    // Optional forbidden mask per low vector i (bits in 0..nout-1 that are structurally zero)
    u zeromask[128]{};
    mt19937_64 rng;
    z chosen[32]{};
    u table[128][32]{};
    vector<Pair> points;

    System(z seed) : rng(seed) {
        cin >> nout >> r;
        assert(nout <= 32 && r > 20 && r < 64);
        for (int i = 0; i < 7; i++) {
            u zm = 0;
            cin >> zm;
            zeromask[1 << i] = zm;
        }
        // For general low vector i, output j is forbidden (must have c_j = 0) if ANY bit in i has cell zero?
        // WAIT: if cell (l, j) is identically 0 for l in Z_j, then e_{l,j} is in Phi, so a feature a*fan has
        // <a*fan, e_{l,j}> = a_l * fan_j = 0! That means for low vector i, fan_j must be 0 whenever (i & Z_j) != 0!
        u Z_out[32]{};
        for (int b = 0; b < 7; b++)
            for (int j = 0; j < nout; j++)
                if ((zeromask[1 << b] >> j) & 1) Z_out[j] |= (1u << b);
        for (int i = 1; i < 128; i++) {
            u fm = 0;
            for (int j = 0; j < nout; j++)
                if (i & Z_out[j]) fm |= (1u << j);
            zeromask[i] = fm;
        }
        for (int i = 0; i < 7; i++)
            for (int j = 0; j < r; j++)
                cin >> p[1 << i][j];
        for (int i = 1; i < 128; i++) {
            for (int j = 0; j < r; j++) {
                if (i & (i - 1)) p[i][j] = p[i & (i - 1)][j] ^ p[i & -i][j];
                for (u m = p[i][j]; m; m &= m - 1) dual[i][__builtin_ctz(m)] |= 1ull << j;
            }
        }
    }

    void addrow(int d, z m) {
        chosen[d] = m;
        for (int i = 1; i < 128; i++) {
            u row = 0;
            for (z a = m; a; a &= a - 1) row ^= p[i][__builtin_ctzll(a)];
            table[i][d] = row;
        }
    }

    z syndrome(u i, u c) const {
        z x = 0;
        for (; c; c &= c - 1) x ^= dual[i][__builtin_ctz(c)];
        return x;
    }

    void pairs(int d) {
        points.clear();
        u allmask = (nout == 32) ? 0xffffffffu : ((1u << nout) - 1u);
        for (int i = 1; i < 128; i++) {
            for (int j = i + 1; j < 128; j++) {
                if ((i ^ j) <= j) continue;
                u forbid = zeromask[i] | zeromask[j];
                u e[32]{}, basis[32]{};
                int m = 0;
                auto push = [&](u v) {
                    while (v) {
                        int q = __builtin_ctz(v);
                        if (!e[q]) { e[q] = v; return; }
                        v ^= e[q];
                    }
                };
                // Enforce c_bit = 0 for every forbidden output bit
                for (u fm = forbid; fm; fm &= fm - 1) push(1u << __builtin_ctz(fm));
                for (int t = 0; t < d; t++) {
                    push(table[i][t]);
                    push(table[j][t]);
                }
                for (int t = 0; t < nout; t++) {
                    if (!e[t]) {
                        u c = 1u << t;
                        for (int s = t - 1; s >= 0; s--)
                            if (__builtin_parity(e[s] & c)) c |= 1u << s;
                        basis[m++] = c;
                    }
                }
                if (m >= 20) continue;
                for (int t = 1; t < (1 << m); t++) {
                    u c = 0;
                    for (int s = t; s; s &= s - 1) c ^= basis[__builtin_ctz(s)];
                    if (c & forbid) continue;
                    points.push_back({u(i), u(j), c, syndrome(i, c), syndrome(j, c)});
                }
            }
        }
    }

    int improve(int d, int bits, int top_pick = 0) {
        z v[32]{}, B[64]{};
        auto insert = [&](z x) {
            while (x) {
                int j = __builtin_ctzll(x);
                if (!B[j]) { B[j] = x; return true; }
                x ^= B[j];
            }
            return false;
        };
        for (int i = 0; i < d; i++) assert(insert(chosen[i]));
        int avail = r - d;
        int use_bits = min(bits, avail);
        for (int i = 0; i < use_bits; i++) {
            do { v[i] = rng() & ((1ull << r) - 1); } while (!insert(v[i]));
        }
        auto proj = [&](z x) {
            u a = 0;
            for (int i = 0; i < use_bits; i++) a |= __builtin_parityll(x & v[i]) << i;
            return a;
        };
        int n = 1 << use_bits;
        vector<int> h(n, 0);
        for (auto &f : points) {
            int a = proj(f.x), b = proj(f.y);
            h[a]++; h[b]++; h[a ^ b]++;
        }
        for (int k = 1; k < n; k *= 2) {
            for (int j = 0; j < n; j += k + k) {
                for (int i = j; i < j + k; i++) {
                    int a = h[i], b = h[i + k];
                    h[i] = a + b; h[i + k] = a - b;
                }
            }
        }
        int best = 1;
        if (top_pick == 0) {
            for (int j = 2; j < n; j++) if (h[j] > h[best]) best = j;
        } else {
            // pick top_pick-th best among non-zero
            vector<pair<int,int>> top;
            top.reserve(top_pick + 2);
            for (int j = 1; j < n; j++) {
                if ((int)top.size() <= top_pick || h[j] > top.back().first) {
                    top.push_back({h[j], j});
                    sort(top.begin(), top.end(), greater<>());
                    if ((int)top.size() > top_pick + 1) top.pop_back();
                }
            }
            best = top[min(top_pick, (int)top.size() - 1)].second;
        }
        z m = 0;
        for (int y = best; y; y &= y - 1) m ^= v[__builtin_ctz(y)];
        addrow(d, m);
        int score = (h[best] + int(points.size())) / 4;
        erase_if(points, [&](auto &f) { return __builtin_parityll(f.x & m) || __builtin_parityll(f.y & m); });
        assert(int(points.size()) == score);
        return score;
    }
};

int main(int argc, char **argv) {
    // usage: relation_deep trials bits start target_d seed [min_pts]
    int trials = atoi(argv[1]);
    int bits = atoi(argv[2]);
    int start = atoi(argv[3]);
    int target_d = atoi(argv[4]);
    z seed = stoull(argv[5]);
    int min_pts = argc > 6 ? atoi(argv[6]) : 100;
    System s(seed);
    for (int t = 0; t < trials; t++) {
        // Ensure linearly independent start rows
        z B[64]{};
        auto insert = [&](z x) {
            while (x) {
                int j = __builtin_ctzll(x);
                if (!B[j]) { B[j] = x; return true; }
                x ^= B[j];
            }
            return false;
        };
        for (int i = 0; i < start; i++) {
            z row;
            do { row = s.rng() & ((1ull << s.r) - 1); } while (!insert(row));
            s.addrow(i, row);
        }
        s.pairs(start);
        vector<int> stats;
        stats.push_back(t);
        bool ok = true;
        for (int i = start; i < target_d; i++) {
            stats.push_back((int)s.points.size());
            if ((int)s.points.size() < min_pts) { ok = false; break; }
            int b_use = (i < target_d - 2) ? min(18, bits) : bits;
            s.improve(i, b_use, 0);
        }
        stats.push_back((int)s.points.size());
        if (!ok || (int)s.points.size() < min_pts) {
            // Print summary line with 0 points so caller tracks progress
            cerr << "t=" << t << " pts=" << s.points.size() << " hist=";
            for (size_t i = 1; i < stats.size(); i++) cerr << (i > 1 ? "," : "") << stats[i];
            cerr << "\n";
            continue;
        }
        for (int v : stats) cout << v << " ";
        cout << "PTS";
        for (auto &p : s.points) cout << " " << p.a << " " << p.b << " " << p.c;
        cout << endl;
    }
}
