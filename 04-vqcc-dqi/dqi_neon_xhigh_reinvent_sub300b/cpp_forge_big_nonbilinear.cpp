// C++20 BIG-KERNEL ALTERNATING NON-BILINEAR & NEW-BASIN BILINEAR FLIP-GRAPH FORGE!
// Attacks:
//   1. mul12 (42 -> <42) via Alternating Non-Bilinear Flip-Graph + Plus-transitions!
//   2. paired62 (62 -> <62) via Alternating Non-Bilinear Flip-Graph + Plus-transitions!
//   3. mul24 (99 -> <99) via Alternating Non-Bilinear Flip-Graph + Plus-transitions!
//   4. aligned166 from NEW GF(2^24) 99-basin (183 -> <166?) via BOTH Bilinear AND Alternating Non-Bilinear!
// Uses fast hash-indexed matching on shared vectors / outputs so we get MILLIONS of flips in seconds!
#include <bits/stdc++.h>
using namespace std;

struct BilTerm { uint64_t u, v, w; };
struct AltTerm {
    uint64_t p, q, w;
    void canon() {
        uint64_t r = p ^ q;
        uint64_t a[3] = {p, q, r};
        if (a[0] > a[1]) swap(a[0], a[1]);
        if (a[1] > a[2]) swap(a[1], a[2]);
        if (a[0] > a[1]) swap(a[0], a[1]);
        p = a[0]; q = a[1];
    }
    inline bool has(uint64_t v) const { return v == p || v == q || v == (p ^ q); }
    inline uint64_t other(uint64_t v) const { return (v == p) ? q : p; }
};

void load_seed(const string& path, int& A, int& B, int& C, vector<BilTerm>& terms) {
    ifstream in(path);
    int R;
    in >> A >> B >> C >> R;
    terms.resize(R);
    for (int i = 0; i < R; i++) in >> terms[i].u >> terms[i].v >> terms[i].w;
}

bool verify_alt_against_bil(const vector<AltTerm>& alt, const vector<BilTerm>& ref, int A, int B) {
    int N = A + B;
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            uint64_t got = 0;
            for (const auto& t : alt) {
                int pi = (t.p >> i) & 1, pj = (t.p >> j) & 1;
                int qi = (t.q >> i) & 1, qj = (t.q >> j) & 1;
                if ((pi & qj) ^ (pj & qi)) got ^= t.w;
            }
            uint64_t exp = 0;
            if (i < A && j >= A) {
                int jj = j - A;
                for (const auto& r : ref) {
                    if (((r.u >> i) & 1) && ((r.v >> jj) & 1)) exp ^= r.w;
                }
            }
            if (got != exp) return false;
        }
    }
    return true;
}

bool verify_bil_against_bil(const vector<BilTerm>& cur, const vector<BilTerm>& ref, int A, int B) {
    for (int i = 0; i < A; i++) {
        for (int j = 0; j < B; j++) {
            uint64_t got = 0, exp = 0;
            for (const auto& t : cur) if (((t.u >> i) & 1) && ((t.v >> j) & 1)) got ^= t.w;
            for (const auto& r : ref) if (((r.u >> i) & 1) && ((r.v >> j) & 1)) exp ^= r.w;
            if (got != exp) return false;
        }
    }
    return true;
}

// Fast Alternating Flip Graph (uses O(R) hash buckets instead of O(R^2) scans!)
struct FastAltFG {
    vector<AltTerm> terms;
    mt19937_64 rng;

    FastAltFG(vector<AltTerm> init, uint64_t seed) : terms(move(init)), rng(seed) {
        for (auto& t : terms) t.canon();
    }

    bool reduce_once() {
        int R = (int)terms.size();
        for (int i = 0; i < R; i++) {
            if (!terms[i].p || !terms[i].q || terms[i].p == terms[i].q || !terms[i].w) {
                terms[i] = terms.back(); terms.pop_back(); return true;
            }
            terms[i].canon();
        }
        // Check same 2-plane via hash map
        unordered_map<uint64_t, int> plane_map;
        plane_map.reserve(R * 2);
        for (int i = 0; i < R; i++) {
            uint64_t key = terms[i].p * 0x9e3779b97f4a7c15ULL ^ (terms[i].q * 0xbf58476d1ce4e5b9ULL);
            auto it = plane_map.find(key);
            if (it != plane_map.end() && terms[it->second].p == terms[i].p && terms[it->second].q == terms[i].q) {
                int j = it->second;
                terms[j].w ^= terms[i].w;
                terms[i] = terms.back(); terms.pop_back();
                if (!terms[j].w) { terms[j] = terms.back(); terms.pop_back(); }
                return true;
            }
            plane_map[key] = i;
        }
        // Check same w + intersecting 2-planes via bucketed w
        unordered_map<uint64_t, vector<int>> w_map;
        w_map.reserve(R);
        for (int i = 0; i < R; i++) w_map[terms[i].w].push_back(i);
        for (auto& [w, idxs] : w_map) {
            if (idxs.size() < 2) continue;
            for (size_t a = 0; a < idxs.size(); a++) {
                int i = idxs[a];
                uint64_t cand[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                for (size_t b = a + 1; b < idxs.size(); b++) {
                    int j = idxs[b];
                    for (uint64_t v : cand) {
                        if (terms[j].has(v)) {
                            uint64_t nq = terms[i].other(v) ^ terms[j].other(v);
                            terms[i].p = v; terms[i].q = nq;
                            terms[j] = terms.back(); terms.pop_back();
                            if (!nq || nq == v) { terms[i] = terms.back(); terms.pop_back(); }
                            else terms[i].canon();
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    void full_reduce() { while (reduce_once()) {} }

    pair<int, int> run(int steps, int plus_every, int max_extra, int& plus_cnt) {
        full_reduce();
        int best = (int)terms.size();
        vector<AltTerm> best_terms = terms;
        int flips_done = 0;

        unordered_map<uint64_t, vector<int>> buckets;
        buckets.reserve(512);
        vector<pair<uint64_t, vector<int>*>> active_keys;
        active_keys.reserve(256);

        for (int s = 1; s <= steps; s++) {
            int R = (int)terms.size();
            int mode = rng() % 3;
            buckets.clear();
            active_keys.clear();

            if (mode == 0) {
                for (int i = 0; i < R; i++) buckets[terms[i].w].push_back(i);
                for (auto& [k, vec] : buckets) if (vec.size() >= 2) active_keys.push_back({k, &vec});
                if (!active_keys.empty()) {
                    auto& vec = *active_keys[rng() % active_keys.size()].second;
                    int a = rng() % vec.size(), b = rng() % (vec.size() - 1);
                    if (b >= a) b++;
                    int i = vec[a], j = vec[b];
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    uint64_t vj[3] = {terms[j].p, terms[j].q, terms[j].p ^ terms[j].q};
                    int i1 = rng() % 3, i2 = (i1 + 1 + (rng() % 2)) % 3;
                    int j1 = rng() % 3, j2 = (j1 + 1 + (rng() % 2)) % 3;
                    terms[i].p = vi[i1]; terms[i].q = vi[i2] ^ vj[j1];
                    terms[j].p = vj[j1]; terms[j].q = vj[j2] ^ vi[i1];
                    flips_done++;
                    full_reduce();
                }
            } else {
                for (int i = 0; i < R; i++) {
                    buckets[terms[i].p].push_back(i);
                    buckets[terms[i].q].push_back(i);
                    buckets[terms[i].p ^ terms[i].q].push_back(i);
                }
                for (auto& [k, vec] : buckets) if (vec.size() >= 2) active_keys.push_back({k, &vec});
                if (!active_keys.empty()) {
                    auto [v, vp] = active_keys[rng() % active_keys.size()];
                    auto& vec = *vp;
                    int a = rng() % vec.size(), b = rng() % (vec.size() - 1);
                    if (b >= a) b++;
                    int i = vec[a], j = vec[b];
                    if (rng() & 1) swap(i, j);
                    uint64_t ri = terms[i].other(v), rj = terms[j].other(v);
                    if (rng() & 1) ri ^= v;
                    if (rng() & 1) rj ^= v;
                    terms[i].p = v; terms[i].q = ri ^ rj;
                    terms[j].p = v; terms[j].q = rj;
                    terms[j].w ^= terms[i].w;
                    flips_done++;
                    full_reduce();
                }
            }

            if ((int)terms.size() < best) {
                best = (int)terms.size();
                best_terms = terms;
            }
            if (plus_every > 0 && (s % plus_every == 0)) {
                if ((int)terms.size() < best + max_extra && R >= 2) {
                    int i = rng() % R, j = rng() % (R - 1);
                    if (j >= i) j++;
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    uint64_t vj[3] = {terms[j].p, terms[j].q, terms[j].p ^ terms[j].q};
                    int i1 = rng() % 3, i2 = (i1 + 1 + (rng() % 2)) % 3;
                    int j1 = rng() % 3, j2 = (j1 + 1 + (rng() % 2)) % 3;
                    uint64_t p1 = vi[i1], q1 = vi[i2], w1 = terms[i].w;
                    uint64_t p2 = vj[j1], q2 = vj[j2], w2 = terms[j].w;
                    terms[i] = {p1 ^ p2, q1, w1};
                    terms[j] = {p2, q1 ^ q2, w1};
                    terms.push_back({p2, q2, w1 ^ w2});
                    plus_cnt++;
                    full_reduce();
                    if ((int)terms.size() < best) {
                        best = (int)terms.size();
                        best_terms = terms;
                    }
                } else {
                    terms = best_terms;
                }
            }
        }
        terms = best_terms;
        return {best, flips_done};
    }
};

// Fast Bilinear Flip Graph (for aligned166 from NEW 99-basin!)
struct FastBilFG {
    vector<BilTerm> terms;
    mt19937_64 rng;
    FastBilFG(vector<BilTerm> init, uint64_t seed) : terms(move(init)), rng(seed) {}

    bool reduce_once() {
        int R = (int)terms.size();
        for (int i = 0; i < R; i++) {
            if (!terms[i].u || !terms[i].v || !terms[i].w) {
                terms[i] = terms.back(); terms.pop_back(); return true;
            }
        }
        unordered_map<uint64_t, int> mp;
        mp.reserve(R * 2);
        // uv
        for (int i = 0; i < R; i++) {
            uint64_t k = terms[i].u * 0x9e3779b97f4a7c15ULL ^ (terms[i].v * 0xbf58476d1ce4e5b9ULL);
            auto it = mp.find(k);
            if (it != mp.end() && terms[it->second].u == terms[i].u && terms[it->second].v == terms[i].v) {
                int j = it->second; terms[j].w ^= terms[i].w;
                terms[i] = terms.back(); terms.pop_back();
                if (!terms[j].w) { terms[j] = terms.back(); terms.pop_back(); }
                return true;
            }
            mp[k] = i;
        }
        mp.clear();
        // uw
        for (int i = 0; i < R; i++) {
            uint64_t k = terms[i].u * 0x9e3779b97f4a7c15ULL ^ (terms[i].w * 0x94d049bb133111ebULL);
            auto it = mp.find(k);
            if (it != mp.end() && terms[it->second].u == terms[i].u && terms[it->second].w == terms[i].w) {
                int j = it->second; terms[j].v ^= terms[i].v;
                terms[i] = terms.back(); terms.pop_back();
                if (!terms[j].v) { terms[j] = terms.back(); terms.pop_back(); }
                return true;
            }
            mp[k] = i;
        }
        mp.clear();
        // vw
        for (int i = 0; i < R; i++) {
            uint64_t k = terms[i].v * 0xbf58476d1ce4e5b9ULL ^ (terms[i].w * 0x94d049bb133111ebULL);
            auto it = mp.find(k);
            if (it != mp.end() && terms[it->second].v == terms[i].v && terms[it->second].w == terms[i].w) {
                int j = it->second; terms[j].u ^= terms[i].u;
                terms[i] = terms.back(); terms.pop_back();
                if (!terms[j].u) { terms[j] = terms.back(); terms.pop_back(); }
                return true;
            }
            mp[k] = i;
        }
        return false;
    }
    void full_reduce() { while (reduce_once()) {} }

    pair<int,int> run(int steps, int plus_every, int max_extra, int& plus_cnt) {
        full_reduce();
        int best = (int)terms.size();
        vector<BilTerm> best_terms = terms;
        int flips = 0;
        unordered_map<uint64_t, vector<int>> buckets;
        buckets.reserve(512);
        vector<vector<int>*> act;
        act.reserve(256);
        for (int s = 1; s <= steps; s++) {
            int R = (int)terms.size();
            int mode = rng() % 3;
            buckets.clear(); act.clear();
            for (int i = 0; i < R; i++) {
                uint64_t key = (mode == 0 ? terms[i].u : (mode == 1 ? terms[i].v : terms[i].w));
                buckets[key].push_back(i);
            }
            for (auto& [k, vec] : buckets) if (vec.size() >= 2) act.push_back(&vec);
            if (!act.empty()) {
                auto& vec = *act[rng() % act.size()];
                int a = rng() % vec.size(), b = rng() % (vec.size() - 1);
                if (b >= a) b++;
                int i = vec[a], j = vec[b];
                if (mode == 0) {
                    if (rng() & 1) { terms[i].v ^= terms[j].v; terms[j].w ^= terms[i].w; }
                    else           { terms[i].w ^= terms[j].w; terms[j].v ^= terms[i].v; }
                } else if (mode == 1) {
                    if (rng() & 1) { terms[i].u ^= terms[j].u; terms[j].w ^= terms[i].w; }
                    else           { terms[i].w ^= terms[j].w; terms[j].u ^= terms[i].u; }
                } else {
                    if (rng() & 1) { terms[i].u ^= terms[j].u; terms[j].v ^= terms[i].v; }
                    else           { terms[i].v ^= terms[j].v; terms[j].u ^= terms[i].u; }
                }
                flips++;
                full_reduce();
            }
            if ((int)terms.size() < best) { best = (int)terms.size(); best_terms = terms; }
            if (plus_every > 0 && (s % plus_every == 0)) {
                if ((int)terms.size() < best + max_extra && R >= 2) {
                    int i = rng() % R, j = rng() % (R - 1);
                    if (j >= i) j++;
                    BilTerm a = terms[i], b = terms[j];
                    terms[i] = {a.u ^ b.u, a.v, a.w};
                    terms[j] = {b.u, a.v ^ b.v, a.w};
                    terms.push_back({b.u, b.v, a.w ^ b.w});
                    plus_cnt++;
                    full_reduce();
                    if ((int)terms.size() < best) { best = (int)terms.size(); best_terms = terms; }
                } else {
                    terms = best_terms;
                }
            }
        }
        terms = best_terms;
        return {best, flips};
    }
};

void run_alt_file(const string& name, const string& path, int trials, int steps, int plus_every) {
    int A, B, C; vector<BilTerm> ref;
    load_seed(path, A, B, C, ref);
    vector<AltTerm> init;
    for (auto& r : ref) init.push_back({r.u, r.v << A, r.w});
    assert(verify_alt_against_bil(init, ref, A, B));

    int best = (int)init.size();
    vector<AltTerm> best_t = init;
    long long tot_flips = 0; int tot_plus = 0;
    for (int tr = 0; tr < trials; tr++) {
        FastAltFG fg(init, 100003ULL * tr + 777 + A * 19 + best * 3);
        int pc = 0;
        auto [b, fl] = fg.run(steps, plus_every, 2, pc);
        tot_flips += fl; tot_plus += pc;
        if (b < best) { best = b; best_t = fg.terms; }
    }
    bool ok = verify_alt_against_bil(best_t, ref, A, B);
    cout << "[ALT-NONBIL " << name << "] start=" << init.size() << " -> BEST=" << best
         << " | flips=" << tot_flips << " plus=" << tot_plus << " verified=" << ok << endl;
    if (best < (int)init.size()) {
        ofstream out(path + ".best_alt.txt");
        out << A << " " << B << " " << C << " " << best << "\n";
        for (auto& t : best_t) out << t.p << " " << t.q << " " << t.w << "\n";
        cout << "  !!! NUCLEAR REDUCTION SAVED TO " << path << ".best_alt.txt !!!" << endl;
    }
}

void run_bil_file(const string& name, const string& path, int trials, int steps, int plus_every) {
    int A, B, C; vector<BilTerm> ref;
    load_seed(path, A, B, C, ref);
    int best = (int)ref.size();
    vector<BilTerm> best_t = ref;
    long long tot_flips = 0; int tot_plus = 0;
    for (int tr = 0; tr < trials; tr++) {
        FastBilFG fg(ref, 200003ULL * tr + 999 + A * 23);
        int pc = 0;
        auto [b, fl] = fg.run(steps, plus_every, 3, pc);
        tot_flips += fl; tot_plus += pc;
        if (b < best) { best = b; best_t = fg.terms; }
    }
    bool ok = verify_bil_against_bil(best_t, ref, A, B);
    cout << "[BIL-NEWBASIN " << name << "] start=" << ref.size() << " -> BEST=" << best
         << " | flips=" << tot_flips << " plus=" << tot_plus << " verified=" << ok << endl;
    if (best < 166) {
        ofstream out(path + ".best_bil.txt");
        out << A << " " << B << " " << C << " " << best << "\n";
        for (auto& t : best_t) out << t.u << " " << t.v << " " << t.w << "\n";
        cout << "  !!! NUCLEAR REDUCTION BELOW 166 SAVED !!!" << endl;
    }
}

int main() {
    string ws = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_neon_xhigh_reinvent_sub300b\\";
    cout << "=== C++20 BIG-KERNEL NON-BILINEAR & NEW-BASIN FORGE ===" << endl;
    run_alt_file("mul12_42",  ws + "seed_mul12_42.txt",  20, 40000, 600);
    run_alt_file("paired62",  ws + "seed_paired62.txt",  15, 35000, 600);
    run_alt_file("mul24_99",  ws + "seed_mul24_99.txt",  10, 25000, 500);
    run_bil_file("aligned166_basin99", ws + "seed_aligned166_basin99.txt", 12, 30000, 400);
    run_alt_file("aligned166_basin99_alt", ws + "seed_aligned166_basin99.txt", 8, 20000, 400);
    return 0;
}
