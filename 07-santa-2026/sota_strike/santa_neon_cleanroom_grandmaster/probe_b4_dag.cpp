// Test Breakthrough #4 (2-factor & 3-factor Modular Residue Matching into F0 U F1)
// directly on the actual DAGs of scored_0182 (164), scored_0369 (260), scored_0744 (307)
// to measure EXACT per-target compression potential!
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using u128 = unsigned __int128;

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u64 eval_op(u8 op, u64 a, u64 b, u64 vl) {
    if (!a || !b || a > vl || b > vl) return 0;
    if (op == 0) { u128 r = (u128)a + b; return r <= vl ? (u64)r : 0; }
    if (op == 1) return a > b ? a - b : 0;
    if (op == 2) { u128 r = (u128)a * b; return r <= vl ? (u64)r : 0; }
    return (a % b == 0) ? (a / b) : 0;
}

struct F1Hash {
    static constexpr u32 HSIZE = 1U << 20; // 1M slots
    static constexpr u32 HMASK = HSIZE - 1;
    static constexpr u32 BWORDS = 1U << 17; // 1MB Bloom
    static constexpr u32 BMASK = BWORDS - 1;
    std::vector<u64> bloom, key;
    std::vector<u8> dep; // 0=F0, 1=F1
    int count = 0;
    F1Hash() : bloom(BWORDS, 0), key(HSIZE, 0), dep(HSIZE, 0) {}

    inline void badd(u64 h) {
        u32 idx = (u32)(h >> 32) & BMASK;
        bloom[idx] |= (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
    }
    inline bool bmay(u64 h) const {
        u32 idx = (u32)(h >> 32) & BMASK;
        u64 m = (1ULL << (h & 63)) | (1ULL << ((h >> 6) & 63)) | (1ULL << ((h >> 12) & 63));
        return (bloom[idx] & m) == m;
    }
    inline void insert(u64 v, u8 d) {
        if (v == 0) return;
        u64 h = splitmix64(v);
        u32 s = (u32)h & HMASK;
        while (key[s] != 0) { if (key[s] == v) return; s = (s + 1) & HMASK; }
        badd(h); key[s] = v; dep[s] = d; ++count;
    }
    inline int lookup(u64 v) const {
        u64 h = splitmix64(v);
        if (!bmay(h)) return -1;
        u32 s = (u32)h & HMASK;
        while (key[s] != 0) { if (key[s] == v) return dep[s]; s = (s + 1) & HMASK; }
        return -1;
    }
    void build(const std::vector<u64>& f0, u64 vl) {
        memset(bloom.data(), 0, BWORDS * sizeof(u64));
        memset(key.data(), 0, HSIZE * sizeof(u64));
        count = 0;
        for (u64 a : f0) insert(a, 0);
        int m = (int)f0.size();
        for (int i = 0; i < m; ++i) {
            u64 a = f0[i];
            if (a <= vl - a) insert(a + a, 1);
            if ((u128)a * a <= vl) insert(a * a, 1);
            insert(1, 1);
            for (int j = i + 1; j < m; ++j) {
                u64 b = f0[j];
                if (a <= vl - b) insert(a + b, 1);
                if (a > b) { insert(a - b, 1); if (a % b == 0) insert(a / b, 1); }
                else if (b > a) { insert(b - a, 1); if (b % a == 0) insert(b / a, 1); }
                if ((u128)a * b <= vl) insert(a * b, 1);
            }
        }
    }
};

struct MultItem {
    u64 D, inv;
    u8 k;
    inline u64 rem(u64 x) const {
        u64 q = (u64)(((u128)x * inv) >> 64);
        u64 r = x - q * D;
        if (r >= D) r -= D;
        if (r >= D) r -= D;
        return r;
    }
};

static std::vector<u64> parse_arr(const std::string& s) {
    std::vector<u64> v; u64 c = 0; bool in = false;
    for (char ch : s) {
        if (ch >= '0' && ch <= '9') { c = c * 10 + (u64)(ch - '0'); in = true; }
        else if (in) { v.push_back(c); c = 0; in = false; }
    }
    if (in) v.push_back(c);
    return v;
}

int main() {
    // Load puzzles & baseline programs
    std::unordered_map<std::string, std::tuple<std::vector<u64>, std::vector<u64>, u64>> puzs;
    {
        std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\data\\official\\puzzles.csv");
        std::string line; std::getline(in, line);
        while (std::getline(in, line)) {
            std::vector<std::string> cols; std::string cur; bool q = false;
            for (char c : line) { if (c == '"') q = !q; else if (c == ',' && !q) { cols.push_back(cur); cur.clear(); } else if (c != '\r') cur.push_back(c); }
            cols.push_back(cur);
            if (cols[0] == "scored_0182" || cols[0] == "scored_0369" || cols[0] == "scored_0744")
                puzs[cols[0]] = {parse_arr(cols[1]), parse_arr(cols[2]), std::stoull(cols[3])};
        }
    }
    std::unordered_map<std::string, std::string> progs;
    {
        std::ifstream in("D:\\tri-model-blitz\\03-santa-2026-elf-calc\\official_arena\\sub_official_superfusion_v8.csv");
        std::string line; std::getline(in, line);
        while (std::getline(in, line)) {
            auto p = line.find(',');
            std::string id = line.substr(0, p);
            if (puzs.count(id)) progs[id] = line.substr(p + 1);
        }
    }

    F1Hash fh;
    for (std::string pid : {"scored_0182", "scored_0369", "scored_0744"}) {
        auto& [sv, tg, vl] = puzs[pid];
        // Replay baseline into DAG
        std::vector<u64> val = sv;
        std::vector<std::pair<int,int>> par(sv.size(), {-1, -1});
        int reg[48]; memset(reg, -1, sizeof(reg));
        for (size_t i = 0; i < sv.size(); ++i) reg[i] = (int)i;
        const std::string& ps = progs[pid];
        for (size_t i = 0; i < ps.size(); ) {
            if (ps[i]=='+'||ps[i]=='-'||ps[i]=='*'||ps[i]=='/') {
                u8 op = ps[i]=='+'?0:(ps[i]=='-'?1:(ps[i]=='*'?2:3));
                ++i; int nums[3]={0,0,0}, k=0;
                while (i < ps.size() && k < 3) {
                    while (i < ps.size() && !(ps[i]>='0'&&ps[i]<='9')) ++i;
                    int v = 0; while (i < ps.size() && ps[i]>='0'&&ps[i]<='9') { v = v*10+(ps[i]-'0'); ++i; }
                    nums[k++] = v;
                }
                int ai = reg[nums[0]], bi = reg[nums[1]];
                u64 v = eval_op(op, val[ai], val[bi], vl);
                int nid = (int)val.size(); val.push_back(v); par.push_back({ai, bi});
                reg[nums[2]] = nid;
            } else ++i;
        }
        int n = (int)val.size();
        int ns = (int)sv.size();
        std::unordered_map<u64, int> tg_map;
        for (size_t i = 0; i < tg.size(); ++i) tg_map[tg[i]] = (int)i;

        // Compute descendants for each node
        std::vector<std::vector<int>> ch(n);
        for (int i = ns; i < n; ++i) { ch[par[i].first].push_back(i); if (par[i].second != par[i].first) ch[par[i].second].push_back(i); }

        int total_saved_pot = 0;
        std::cout << "=== " << pid << " (n_comp=" << (n-ns) << ") ===\n";
        for (size_t ti = 0; ti < tg.size(); ++ti) {
            u64 T = tg[ti];
            int tid = -1;
            for (int i = ns; i < n; ++i) if (val[i] == T) { tid = i; break; }
            if (tid < 0) continue;

            // Exclusive inputs of tid
            std::vector<bool> needed(n, false);
            for (int i = n - 1; i >= 0; --i) {
                if (tg_map.count(val[i]) && i != tid) needed[i] = true;
                if (needed[i] && i >= ns && i != tid) { needed[par[i].first] = true; needed[par[i].second] = true; }
            }
            // Descendants of tid
            std::vector<bool> desc(n, false);
            desc[tid] = true;
            for (int i = tid; i < n; ++i) if (desc[i]) for (int c : ch[i]) desc[c] = true;

            int old_cost = 1;
            std::vector<u64> f0;
            for (int i = 0; i < n; ++i) {
                if (i >= ns && !needed[i] && i != tid) { ++old_cost; continue; }
                if (desc[i]) continue;
                f0.push_back(val[i]);
            }
            if (old_cost <= 2) continue;
            std::sort(f0.begin(), f0.end());
            f0.erase(std::unique(f0.begin(), f0.end()), f0.end());

            fh.build(f0, vl);

            // Build m1 (all f0) and m2 (pairs of small/medium f0 <= 10^6)!
            std::vector<MultItem> m1, m2;
            std::vector<u64> f0_small;
            for (u64 v : f0) {
                if (v >= 2) m1.push_back({v, (~0ULL) / v, 1});
                if (v >= 2 && v <= 500000) f0_small.push_back(v);
            }
            int ns0 = (int)f0_small.size();
            for (int i = 0; i < ns0; ++i) {
                for (int j = i; j < ns0; ++j) {
                    u128 p = (u128)f0_small[i] * f0_small[j];
                    if (p > vl || p > 100000000000ULL) break;
                    if (p >= 10000) m2.push_back({(u64)p, (~0ULL) / (u64)p, 2});
                }
            }

            // Close q in <= max_rem ops using m1 + F0/F1!
            auto close_q = [&](u64 q, int max_rem) -> int {
                if (max_rem < 0) return 99;
                int d0 = fh.lookup(q);
                if (d0 >= 0) return d0 <= max_rem ? d0 : 99;
                if (max_rem < 2) return 99;
                int best = max_rem + 1;
                // q = a +- r (a in F1, r in F0) -> 2 ops!
                for (u64 r : f0) {
                    if (q > r) { int da = fh.lookup(q - r); if (da >= 0 && da + 1 < best) best = da + 1; }
                    if (q <= vl - r) { int da = fh.lookup(q + r); if (da >= 0 && da + 1 < best) best = da + 1; }
                    if (r > q) { int da = fh.lookup(r - q); if (da >= 0 && da + 1 < best) best = da + 1; }
                    if (best <= 2) return best;
                }
                if (best <= 2) return best;
                // q = a * d +- r  (d in m1, r in F0/F1, a in F0/F1)
                for (const auto& mi : m1) {
                    if (mi.D >= q) continue;
                    u64 rem = mi.rem(q);
                    if (rem == 0) {
                        int da = fh.lookup(q / mi.D);
                        if (da >= 0 && 1 + da < best) best = 1 + da;
                        continue;
                    }
                    int dr = fh.lookup(rem);
                    if (dr >= 0 && 2 + dr < best) {
                        int da = fh.lookup((q - rem) / mi.D);
                        if (da >= 0 && 2 + dr + da < best) best = 2 + dr + da;
                    }
                    u64 neg = mi.D - rem;
                    if (q <= vl - neg) {
                        int dn = fh.lookup(neg);
                        if (dn >= 0 && 2 + dn < best) {
                            int da = fh.lookup((q + neg) / mi.D);
                            if (da >= 0 && 2 + dn + da < best) best = 2 + dn + da;
                        }
                    }
                }
                return best <= max_rem ? best : 99;
            };

            int best = old_cost;
            // Search T = q * D +- r  with D in m1 or m2, r in F0/F1, and close_q(q)!
            auto scan = [&](const std::vector<MultItem>& ms) {
                for (const auto& mi : ms) {
                    if (mi.D >= T || mi.k >= best) continue;
                    u64 rem = mi.rem(T);
                    if (rem == 0) {
                        int cq = close_q(T / mi.D, best - 1 - mi.k);
                        if (cq < 99) best = std::min(best, mi.k + cq);
                        continue;
                    }
                    int dr = fh.lookup(rem);
                    if (dr >= 0 && mi.k + 1 + dr < best) {
                        int cq = close_q((T - rem) / mi.D, best - 1 - mi.k - 1 - dr);
                        if (cq < 99) best = std::min(best, mi.k + 1 + dr + cq);
                    }
                    u64 neg = mi.D - rem;
                    if (T <= vl - neg) {
                        int dn = fh.lookup(neg);
                        if (dn >= 0 && mi.k + 1 + dn < best) {
                            int cq = close_q((T + neg) / mi.D, best - 1 - mi.k - 1 - dn);
                            if (cq < 99) best = std::min(best, mi.k + 1 + dn + cq);
                        }
                    }
                }
            };
            scan(m1);
            scan(m2);
            if (best < old_cost) {
                int sv_op = old_cost - best;
                total_saved_pot += sv_op;
                std::cout << "  HIT t[" << ti << "] (" << (64-std::countl_zero(T)) << "b): old=" << old_cost << " -> NEW=" << best << " (SAVED " << sv_op << "!!)\n";
            }
        }
        std::cout << "  => TOTAL SINGLE-PASS UNRELAXED POTENTIAL SAVED ON " << pid << ": -" << total_saved_pot << " ops!!\n";
    }
    return 0;
}
