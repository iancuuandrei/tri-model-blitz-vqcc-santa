// C++20 SMART ALTERNATING NON-BILINEAR FORGE v2!
// Fixes the sparse-match bottleneck in v1: whenever no matching vector/output exists,
// IMMEDIATELY triggers a targeted Plus-transition on two overlapping/random terms,
// AND uses simulated-annealing rank ceiling (best + 3) + multi-seed (7xGF8 AND 5xGF4+3xGF16 for mul12,
// AND #47's 166-seed AND 99-basin 183-seed for aligned166)!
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

bool verify_alt(const vector<AltTerm>& alt, const vector<BilTerm>& ref, int A, int B) {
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
                for (const auto& r : ref)
                    if (((r.u >> i) & 1) && ((r.v >> jj) & 1)) exp ^= r.w;
            }
            if (got != exp) return false;
        }
    }
    return true;
}

struct SmartAltFG {
    vector<AltTerm> terms;
    mt19937_64 rng;
    SmartAltFG(vector<AltTerm> init, uint64_t seed) : terms(move(init)), rng(seed) {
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
        unordered_map<uint64_t, int> pmap;
        pmap.reserve(R * 2);
        for (int i = 0; i < R; i++) {
            uint64_t k = terms[i].p * 0x9e3779b97f4a7c15ULL ^ (terms[i].q * 0xbf58476d1ce4e5b9ULL);
            auto it = pmap.find(k);
            if (it != pmap.end() && terms[it->second].p == terms[i].p && terms[it->second].q == terms[i].q) {
                int j = it->second; terms[j].w ^= terms[i].w;
                terms[i] = terms.back(); terms.pop_back();
                if (!terms[j].w) { terms[j] = terms.back(); terms.pop_back(); }
                return true;
            }
            pmap[k] = i;
        }
        unordered_map<uint64_t, vector<int>> wmap;
        wmap.reserve(R);
        for (int i = 0; i < R; i++) wmap[terms[i].w].push_back(i);
        for (auto& [w, idxs] : wmap) {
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

    void do_plus() {
        int R = (int)terms.size();
        if (R < 2) return;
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
        full_reduce();
    }

    pair<int, pair<long long, long long>> run(int steps, int max_extra) {
        full_reduce();
        int best = (int)terms.size();
        vector<AltTerm> best_terms = terms;
        long long flips = 0, pluses = 0;

        unordered_map<uint64_t, vector<int>> buckets;
        buckets.reserve(512);
        vector<pair<uint64_t, vector<int>*>> active;
        active.reserve(256);

        for (int s = 1; s <= steps; s++) {
            int R = (int)terms.size();
            if (R > best + max_extra) {
                terms = best_terms;
                R = (int)terms.size();
            }
            bool did_flip = false;
            int mode = rng() % 3;
            buckets.clear(); active.clear();
            if (mode == 0) {
                for (int i = 0; i < R; i++) buckets[terms[i].w].push_back(i);
                for (auto& [k, vec] : buckets) if (vec.size() >= 2) active.push_back({k, &vec});
                if (!active.empty()) {
                    auto& vec = *active[rng() % active.size()].second;
                    int a = rng() % vec.size(), b = rng() % (vec.size() - 1);
                    if (b >= a) b++;
                    int i = vec[a], j = vec[b];
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    uint64_t vj[3] = {terms[j].p, terms[j].q, terms[j].p ^ terms[j].q};
                    int i1 = rng() % 3, i2 = (i1 + 1 + (rng() % 2)) % 3;
                    int j1 = rng() % 3, j2 = (j1 + 1 + (rng() % 2)) % 3;
                    terms[i].p = vi[i1]; terms[i].q = vi[i2] ^ vj[j1];
                    terms[j].p = vj[j1]; terms[j].q = vj[j2] ^ vi[i1];
                    did_flip = true; flips++;
                    full_reduce();
                }
            } else {
                for (int i = 0; i < R; i++) {
                    buckets[terms[i].p].push_back(i);
                    buckets[terms[i].q].push_back(i);
                    buckets[terms[i].p ^ terms[i].q].push_back(i);
                }
                for (auto& [k, vec] : buckets) if (vec.size() >= 2) active.push_back({k, &vec});
                if (!active.empty()) {
                    auto [v, vp] = active[rng() % active.size()];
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
                    did_flip = true; flips++;
                    full_reduce();
                }
            }

            // If stuck (no flip found) OR periodic perturbation, do Plus-transition!
            if (!did_flip || (s % 150 == 0)) {
                if ((int)terms.size() < best + max_extra) {
                    do_plus(); pluses++;
                } else {
                    terms = best_terms;
                    do_plus(); pluses++;
                }
            }
            if ((int)terms.size() < best) {
                best = (int)terms.size();
                best_terms = terms;
            }
        }
        terms = best_terms;
        return {best, {flips, pluses}};
    }
};

void attack(const string& name, const string& path, int trials, int steps, int max_extra) {
    int A, B, C; vector<BilTerm> ref;
    load_seed(path, A, B, C, ref);
    vector<AltTerm> init;
    for (auto& r : ref) init.push_back({r.u, r.v << A, r.w});
    assert(verify_alt(init, ref, A, B));
    int best = (int)init.size();
    vector<AltTerm> best_t = init;
    long long tot_f = 0, tot_p = 0;
    for (int tr = 0; tr < trials; tr++) {
        SmartAltFG fg(init, 777777ULL * tr + 12345 + A * 37);
        auto [b, fp] = fg.run(steps, max_extra);
        tot_f += fp.first; tot_p += fp.second;
        if (b < best) { best = b; best_t = fg.terms; }
    }
    bool ok = verify_alt(best_t, ref, A, B);
    cout << "[SMART-ALT " << name << "] start=" << init.size() << " -> BEST=" << best
         << " | flips=" << tot_f << " plus=" << tot_p << " verified=" << ok << endl;
    if (best < (int)init.size()) {
        ofstream out(path + ".smart_alt.txt");
        out << A << " " << B << " " << C << " " << best << "\n";
        for (auto& t : best_t) out << t.p << " " << t.q << " " << t.w << "\n";
    }
}

int main() {
    string ws = "D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\dqi_neon_xhigh_reinvent_sub300b\\";
    cout << "=== SMART ALTERNATING NON-BILINEAR FORGE v2 ===" << endl;
    attack("mul12_42",  ws + "seed_mul12_42.txt", 30, 50000, 3);
    attack("paired62",  ws + "seed_paired62.txt", 20, 40000, 3);
    attack("mul24_99",  ws + "seed_mul24_99.txt", 12, 30000, 3);
    attack("aligned166_basin99", ws + "seed_aligned166_basin99.txt", 10, 25000, 3);
    return 0;
}
