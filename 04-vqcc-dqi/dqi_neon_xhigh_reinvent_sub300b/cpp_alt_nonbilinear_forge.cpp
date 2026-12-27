// C++20 ALTERNATING-TENSOR (DEPTH-1 NON-BILINEAR) FLIP-GRAPH FORGE!
// Searches the FULL non-bilinear space of rank-2 alternating forms (p ^ q) * w where p, q in F_2^{2m}
// can freely mix x and y! Pure-x and pure-y quadratic terms cancel in the sum!
// Every term (p, q, w) compiles to EXACTLY 1 CCX and 0 ancillas in Kickmix!
//
// Targets:
//   1. GF(64) mul: 15 -> <15?  (13 -> mul12 = 39 -> 297.9B!!)
//   2. IP2_GF8 (c0*y0 + c1*y1): 12 -> 11? (Plotkin = 11!)
//   3. IP2_GF16 (c0*y0 + c1*y1): 18 -> 15..17? (Plotkin = 15!)
//   4. WRON16 (xy, x^2y): 12 -> 11?
//   5. WRON64 (xy, x^2y): 25 -> <25?
//   6. OUT2x2_GF8: 24 -> <24?  OUT2x2_GF16: 36 -> <36?
//   7. mul12 (GF(2^12) mul): 42 -> <42?  (41 -> -3,373 T -> 304.29B BEATS SOTA!!)
//   8. paired62: 62 -> <62?
#include <bits/stdc++.h>
using namespace std;

int gf_mul(int a, int b, int m, int poly) {
    int r = 0;
    for (int i = 0; i < m; i++) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 2 * m - 2; i >= m; i--) if ((r >> i) & 1) r ^= (poly << (i - m));
    return r;
}

// Each term represents ((p . z) & (q . z)) * w, where z = (x, y) has N bits (N <= 64), w has O bits (O <= 64).
// Canonicalize 2-plane span(p, q): p < q < (p^q) (smallest two nonzero vectors in the 2-plane!)
struct AltTerm {
    uint64_t p, q, w;
    void canon() {
        uint64_t r = p ^ q;
        uint64_t a = min({p, q, r});
        uint64_t c = max({p, q, r});
        uint64_t b = p ^ q ^ r ^ a ^ c; // middle? Wait: p^q^r = 0!
        // Actually sort the 3 elements {p, q, r}:
        uint64_t arr[3] = {p, q, r};
        if (arr[0] > arr[1]) swap(arr[0], arr[1]);
        if (arr[1] > arr[2]) swap(arr[1], arr[2]);
        if (arr[0] > arr[1]) swap(arr[0], arr[1]);
        p = arr[0]; q = arr[1];
    }
    // Check if nonzero v lies in 2-plane {p, q, p^q}
    inline bool has(uint64_t v) const { return v == p || v == q || v == (p ^ q); }
    // Return the other basis vector paired with v (assuming has(v))
    inline uint64_t other(uint64_t v) const { return (v == p) ? q : p; }
};

// Verify alternating tensor over ALL pairs of basis vectors (i < j) of z in F_2^N!
// The coefficient of z_i z_j (i < j) in (p.z)(q.z) is ((p>>i)&1)*((q>>j)&1) ^ ((p>>j)&1)*((q>>i)&1)
bool verify_alt(const vector<AltTerm>& terms, int N, const vector<vector<uint64_t>>& target_sym) {
    for (int i = 0; i < N; i++) {
        for (int j = i + 1; j < N; j++) {
            uint64_t got = 0;
            for (const auto& t : terms) {
                int pi = (t.p >> i) & 1, pj = (t.p >> j) & 1;
                int qi = (t.q >> i) & 1, qj = (t.q >> j) & 1;
                if ((pi & qj) ^ (pj & qi)) got ^= t.w;
            }
            if (got != target_sym[i][j]) return false;
        }
    }
    return true;
}

// Compute target_sym[i][j] (i < j) from bilinear reference: z = (x[0..A-1], y[0..B-1])
vector<vector<uint64_t>> make_bil_target(int A, int B, function<uint64_t(int,int)> ref) {
    int N = A + B;
    vector<vector<uint64_t>> sym(N, vector<uint64_t>(N, 0));
    for (int i = 0; i < A; i++)
        for (int j = 0; j < B; j++)
            sym[i][A + j] = ref(i, j);
    return sym;
}

struct AltFlipGraph {
    vector<AltTerm> terms;
    mt19937_64 rng;

    AltFlipGraph(vector<AltTerm> init, uint64_t seed) : terms(move(init)), rng(seed) {
        for (auto& t : terms) t.canon();
    }

    bool reduce_once() {
        int R = (int)terms.size();
        for (int i = 0; i < R; i++) {
            if (!terms[i].p || !terms[i].q || terms[i].p == terms[i].q || !terms[i].w) {
                terms[i] = terms.back(); terms.pop_back();
                return true;
            }
            terms[i].canon();
        }
        for (int i = 0; i < R; i++) {
            for (int j = i + 1; j < R; j++) {
                // Rule 1: Same 2-plane -> merge w!
                if (terms[i].p == terms[j].p && terms[i].q == terms[j].q) {
                    terms[i].w ^= terms[j].w;
                    terms[j] = terms.back(); terms.pop_back();
                    if (!terms[i].w) { terms[i] = terms.back(); terms.pop_back(); }
                    return true;
                }
                // Rule 2: Same w AND intersecting 2-planes -> merge into ONE 2-plane!
                if (terms[i].w == terms[j].w) {
                    uint64_t cand[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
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

    int run(int steps, int plus_every = 2000, int max_plus_extra = 2) {
        full_reduce();
        int best = (int)terms.size();
        vector<AltTerm> best_terms = terms;

        // Index for fast vector lookup
        vector<pair<int,int>> cand;
        vector<uint64_t> shared_vec;
        cand.reserve(1024);
        shared_vec.reserve(1024);

        for (int s = 1; s <= steps; s++) {
            int R = (int)terms.size();
            int mode = rng() % 3;
            cand.clear();
            shared_vec.clear();
            if (mode == 0) {
                // Match on w: symplectic shear on two terms with SAME w!
                // (p1 ^ q1) + (p2 ^ q2) = ((p1) ^ (q1 ^ p2)) + ((p2) ^ (q2 ^ p1)) (valid because p1^p2 + p2^p1 = 0 in char 2!)
                for (int i = 0; i < R; i++)
                    for (int j = i + 1; j < R; j++)
                        if (terms[i].w == terms[j].w) cand.push_back({i, j});
                if (!cand.empty()) {
                    auto [i, j] = cand[rng() % cand.size()];
                    // Pick random basis (a1, b1) of plane i and (a2, b2) of plane j
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    uint64_t vj[3] = {terms[j].p, terms[j].q, terms[j].p ^ terms[j].q};
                    int i1 = rng() % 3, i2 = (i1 + 1 + (rng() % 2)) % 3;
                    int j1 = rng() % 3, j2 = (j1 + 1 + (rng() % 2)) % 3;
                    uint64_t a1 = vi[i1], b1 = vi[i2];
                    uint64_t a2 = vj[j1], b2 = vj[j2];
                    // Symplectic flip: (a1, b1^a2) + (a2, b2^a1)
                    terms[i].p = a1; terms[i].q = b1 ^ a2;
                    terms[j].p = a2; terms[j].q = b2 ^ a1;
                    full_reduce();
                }
            } else {
                // Match on ANY shared nonzero vector v in plane_i intersect plane_j!
                // (v ^ r_i) w_i + (v ^ r_j) w_j = (v ^ (r_i ^ r_j)) w_i + (v ^ r_j) (w_i ^ w_j)
                for (int i = 0; i < R; i++) {
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    for (int j = i + 1; j < R; j++) {
                        for (int k = 0; k < 3; k++) {
                            if (terms[j].has(vi[k])) {
                                cand.push_back({i, j});
                                shared_vec.push_back(vi[k]);
                                break;
                            }
                        }
                    }
                }
                if (!cand.empty()) {
                    int idx = rng() % cand.size();
                    auto [i, j] = cand[idx];
                    uint64_t v = shared_vec[idx];
                    if (rng() & 1) swap(i, j);
                    uint64_t ri = terms[i].other(v), rj = terms[j].other(v);
                    // Wait: we can replace ri by ri ^ v too (same plane), giving 2 choices
                    if (rng() & 1) ri ^= v;
                    if (rng() & 1) rj ^= v;
                    terms[i].p = v; terms[i].q = ri ^ rj;
                    terms[j].p = v; terms[j].q = rj;
                    terms[j].w ^= terms[i].w;
                    full_reduce();
                }
            }
            if ((int)terms.size() < best) {
                best = (int)terms.size();
                best_terms = terms;
            }
            if (plus_every > 0 && (s % plus_every == 0)) {
                if ((int)terms.size() < best + max_plus_extra && R >= 2) {
                    int i = rng() % R, j = rng() % (R - 1);
                    if (j >= i) j++;
                    uint64_t vi[3] = {terms[i].p, terms[i].q, terms[i].p ^ terms[i].q};
                    uint64_t vj[3] = {terms[j].p, terms[j].q, terms[j].p ^ terms[j].q};
                    int i1 = rng() % 3, i2 = (i1 + 1 + (rng() % 2)) % 3;
                    int j1 = rng() % 3, j2 = (j1 + 1 + (rng() % 2)) % 3;
                    uint64_t p1 = vi[i1], q1 = vi[i2], w1 = terms[i].w;
                    uint64_t p2 = vj[j1], q2 = vj[j2], w2 = terms[j].w;
                    // Plus-transition: (p1^q1)w1 + (p2^q2)w2
                    // = ((p1+p2)^q1)w1 + (p2^(q1+q2))w1 + (p2^q2)(w1+w2)
                    // Notice p1^q1 + p2^q2 = (p1+p2)^q1 + p2^(q1+q2) IDENTICALLY in alternating algebra!
                    terms[i] = {p1 ^ p2, q1, w1};
                    terms[j] = {p2, q1 ^ q2, w1};
                    terms.push_back({p2, q2, w1 ^ w2});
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
        return best;
    }
};

// Build known optimal bilinear tensors as seeds!
// GF(4) (3 terms)
vector<AltTerm> bil_gf4(int xs, int ys, int ws) {
    // mod x^2+x+1: (x0,y0,w0^w1), (x1,y1,w1), (x0^x1, y0^y1, w1) -> wait:
    // (x0+x1 t)(y0+y1 t) = x0 y0 + (x0 y1 + x1 y0)t + x1 y1 (1+t)
    // = (x0 y0 + x1 y1) + ((x0+x1)(y0+y1) + x0 y0) t
    return {
        {1ULL << xs, 1ULL << ys, 3ULL << ws},
        {1ULL << (xs+1), 1ULL << (ys+1), 1ULL << ws},
        {3ULL << xs, 3ULL << ys, 2ULL << ws}
    };
}

// GF(8) (6 terms, mod x^3+x+1)
vector<AltTerm> bil_gf8(int xs, int ys, int ws) {
    // Karatsuba / schoolbook symmetric 6 terms:
    // x0 y0 -> 1, x1 y1 -> x^2, x2 y2 -> x^4=x^2+x
    // (x0+x1)(y0+y1) -> x, (x0+x2)(y0+y2) -> x^2, (x1+x2)(y1+y2) -> x^3=x+1
    // Adjust diagonal outputs!
    // x0 y0 * (1 ^ x ^ x^2) = 7
    // x1 y1 * (x^2 ^ x ^ (x+1)) = 5
    // x2 y2 * ((x^2+x) ^ x^2 ^ (x+1)) = 1
    // (x0+x1)(y0+y1) * x = 2
    // (x0+x2)(y0+y2) * x^2 = 4
    // (x1+x2)(y1+y2) * (x+1) = 3
    return {
        {1ULL << xs, 1ULL << ys, 7ULL << ws},
        {1ULL << (xs+1), 1ULL << (ys+1), 5ULL << ws},
        {1ULL << (xs+2), 1ULL << (ys+2), 1ULL << ws},
        {3ULL << xs, 3ULL << ys, 2ULL << ws},
        {5ULL << xs, 5ULL << ys, 4ULL << ws},
        {6ULL << xs, 6ULL << ys, 3ULL << ws}
    };
}

// GF(16) (9 terms, mod x^4+x+1, using 3x3 Karatsuba over GF(4)?)
// Quick: embed GF(4) into GF(16): w = x^2+x (since w^2+w+1 = (x^4+x^2)+(x^2+x)+1 = 0!)
// Better: build directly from 3x3 Karatsuba over GF(4) in basis {1, w, x, w*x} and transform to poly basis!
vector<AltTerm> bil_gf16(int xs, int ys, int ws) {
    // Basis of GF(16) over GF(4) with w = x^2+x (6): b0=1, b1=6, b2=2 (x), b3=gf_mul(6,2)=12?
    // Check x^2 = x + w (wait: w = x^2+x -> x^2 = x + w!).
    // So (a + b x)(c + d x) = (ac + w bd) + (ad + bc + bd) x = (ac + w bd) + ((a+b)(c+d) + ac) x!
    // 3 GF(4) muls: m0 = a*c (out: 1 + x), m1 = b*d (out: w + 0), m2 = (a+b)*(c+d) (out: x)!
    // Basis cols: e0=1, e1=6, e2=2, e3=gf_mul(6,2)=12 (0b1100).
    // Check linear map from poly basis {1,2,4,8} to {1,6,2,12}:
    // 1=1, 2=x=e2, 4=x^2=w+x=e1+e2, 8=x^3=x(w+x)=wx+x^2=e3+e1+e2.
    // So in {e0,e1,e2,e3} coords:
    //   a0 = bit0
    //   a1 = bit2 ^ bit3
    //   b0 = bit1 ^ bit2 ^ bit3
    //   b1 = bit3
    uint64_t a0 = 1, a1 = 4|8, b0 = 2|4|8, b1 = 8;
    uint64_t c0 = 1, c1 = 4|8, d0 = 2|4|8, d1 = 8;
    // Output map:
    // m0_0 -> e0+e2 = 1^2=3, m0_1 -> e1+e3 = 6^12=10
    // m1_0 -> w*1 = 6, m1_1 -> w^2 = w+1 = 7
    // m2_0 -> e2 = 2, m2_1 -> e3 = 12
    auto add_gf4_mul = [&](vector<AltTerm>& out, uint64_t x0, uint64_t x1, uint64_t y0, uint64_t y1, uint64_t o0, uint64_t o1) {
        out.push_back({x0 << xs, y0 << ys, (o0 ^ o1) << ws});
        out.push_back({x1 << xs, y1 << ys, o0 << ws});
        out.push_back({(x0 ^ x1) << xs, (y0 ^ y1) << ys, o1 << ws});
    };
    vector<AltTerm> out;
    add_gf4_mul(out, a0, a1, c0, c1, 3, 10);
    add_gf4_mul(out, b0, b1, d0, d1, 6, 7);
    add_gf4_mul(out, a0^b0, a1^b1, c0^d0, c1^d1, 2, 12);
    return out;
}

// GF(64) (15 terms, mod x^6+x+1 = 0x43, 5 places of GF(4) x 3!)
vector<AltTerm> bil_gf64(int xs, int ys, int ws) {
    // Find w in GF(64) with w^2+w+1=0
    int P = 0x43;
    int w = 0;
    for (int c = 2; c < 64; c++) if ((gf_mul(c, c, 6, P) ^ c ^ 1) == 0) { w = c; break; }
    // Basis {1, w, x, w*x, x^2, w*x^2}
    int cols[6] = {1, w, 2, gf_mul(w, 2, 6, P), 4, gf_mul(w, 4, 6, P)};
    // Invert 6x6 over GF(2)
    uint16_t mat[6];
    for (int r = 0; r < 6; r++) {
        uint16_t row = 1 << (6 + r);
        for (int c = 0; c < 6; c++) if ((cols[c] >> r) & 1) row |= (1 << c);
        mat[r] = row;
    }
    for (int i = 0; i < 6; i++) {
        int piv = i;
        while (!((mat[piv] >> i) & 1)) piv++;
        swap(mat[i], mat[piv]);
        for (int r = 0; r < 6; r++) if (r != i && ((mat[r] >> i) & 1)) mat[r] ^= mat[i];
    }
    int to_poly[6];
    for (int i = 0; i < 6; i++) to_poly[i] = mat[i] >> 6; // mask on input bits for coord i
    // 5 places of P^1(GF(4)): 0, 1, w, w+1, inf
    int gf4_el[4] = {0, 1, w, w ^ 1};
    // Build eval forms (f0, f1) at each of 5 places
    pair<uint64_t,uint64_t> ev[5];
    for (int p = 0; p < 5; p++) {
        uint64_t f0 = 0, f1 = 0;
        for (int bit = 0; bit < 6; bit++) {
            // coords in GF(4)^3
            int c0 = ((to_poly[0] >> bit) & 1) | (((to_poly[1] >> bit) & 1) << 1);
            int c1 = ((to_poly[2] >> bit) & 1) | (((to_poly[3] >> bit) & 1) << 1);
            int c2 = ((to_poly[4] >> bit) & 1) | (((to_poly[5] >> bit) & 1) << 1);
            int val = 0;
            if (p == 4) val = c2;
            else {
                int pv = p; // in GF(4): 0,1,2,3
                int p2 = gf_mul(pv, pv, 2, 7);
                val = c0 ^ gf_mul(c1, pv, 2, 7) ^ gf_mul(c2, p2, 2, 7);
            }
            if (val & 1) f0 |= 1ULL << bit;
            if (val >> 1) f1 |= 1ULL << bit;
        }
        ev[p] = {f0, f1};
    }
    // Solve for 10 output weights W[0..9] in GF(64) from 36 basis pairs
    uint64_t sys[36]; int rhs[36];
    int idx = 0;
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) {
        uint64_t row = 0;
        for (int p = 0; p < 5; p++) {
            int ap = ((ev[p].first >> i) & 1) | (((ev[p].second >> i) & 1) << 1);
            int bp = ((ev[p].first >> j) & 1) | (((ev[p].second >> j) & 1) << 1);
            int ab = gf_mul(ap, bp, 2, 7);
            if (ab & 1) row |= 1ULL << (2 * p);
            if (ab >> 1) row |= 1ULL << (2 * p + 1);
        }
        sys[idx] = row; rhs[idx] = gf_mul(1 << i, 1 << j, 6, P); idx++;
    }
    // Gaussian elim on 10 columns
    uint64_t prow[10] = {}; int prhs[10] = {};
    for (int k = 0; k < 36; k++) {
        uint64_t rv = sys[k]; int rh = rhs[k];
        for (int c = 0; c < 10; c++) if ((rv >> c) & 1) {
            if (prow[c]) { rv ^= prow[c]; rh ^= prhs[c]; }
            else { prow[c] = rv; prhs[c] = rh; break; }
        }
    }
    int W[10] = {};
    for (int c = 9; c >= 0; c--) {
        int rh = prhs[c];
        for (int d = c + 1; d < 10; d++) if ((prow[c] >> d) & 1) rh ^= W[d];
        W[c] = rh;
    }
    vector<AltTerm> out;
    for (int p = 0; p < 5; p++) {
        uint64_t f0 = ev[p].first, f1 = ev[p].second;
        uint64_t o0 = W[2 * p], o1 = W[2 * p + 1];
        out.push_back({f0 << xs, f0 << ys, (o0 ^ o1) << ws});
        out.push_back({f1 << xs, f1 << ys, o0 << ws});
        out.push_back({(f0 ^ f1) << xs, (f0 ^ f1) << ys, o1 << ws});
    }
    return out;
}

void run_alt_experiment(const string& name, vector<AltTerm> init, int N, const vector<vector<uint64_t>>& target,
                        int trials, int steps, int plus_every = 1500) {
    assert(verify_alt(init, N, target));
    int start_r = (int)init.size();
    int best_r = start_r;
    vector<AltTerm> best_t = init;
    for (int tr = 0; tr < trials; tr++) {
        AltFlipGraph fg(init, 99991ULL * tr + 314159 + start_r * 17);
        int b = fg.run(steps, plus_every, 2);
        if (b < best_r) {
            best_r = b;
            best_t = fg.terms;
        }
    }
    bool ok = verify_alt(best_t, N, target);
    cout << "[ALT-NONBIL " << name << "] start=" << start_r << " -> BEST=" << best_r
         << " (verified=" << ok << ")" << endl;
    if (best_r < start_r) {
        cout << "  !!! STRICT REDUCTION FOUND: " << start_r << " -> " << best_r << " !!!" << endl;
        for (auto& t : best_t) cout << "    (" << t.p << ", " << t.q << ", " << t.w << ")" << endl;
    }
}

int main() {
    cout << "=== C++20 ALTERNATING-TENSOR (NON-BILINEAR DEPTH-1) FLIP-GRAPH FORGE ===" << endl;

    // 1. GF(64) mul: 15 -> <15?
    {
        auto init = bil_gf64(0, 6, 0);
        auto tgt = make_bil_target(6, 6, [](int i, int j) { return (uint64_t)gf_mul(1 << i, 1 << j, 6, 0x43); });
        run_alt_experiment("GF64_mul", init, 12, tgt, 40, 80000, 1200);
    }

    // 2. IP2_GF8 (c0*y0 + c1*y1): 12 -> 11?
    {
        auto t0 = bil_gf8(0, 6, 0), t1 = bil_gf8(3, 9, 0);
        t0.insert(t0.end(), t1.begin(), t1.end());
        auto tgt = make_bil_target(6, 6, [](int i, int j) -> uint64_t {
            if (i/3 != j/3) return 0;
            return (uint64_t)gf_mul(1 << (i%3), 1 << (j%3), 3, 0b1011);
        });
        run_alt_experiment("IP2_GF8", t0, 12, tgt, 40, 80000, 1000);
    }

    // 3. IP2_GF16 (c0*y0 + c1*y1): 18 -> 15..17?
    {
        auto t0 = bil_gf16(0, 8, 0), t1 = bil_gf16(4, 12, 0);
        t0.insert(t0.end(), t1.begin(), t1.end());
        auto tgt = make_bil_target(8, 8, [](int i, int j) -> uint64_t {
            if (i/4 != j/4) return 0;
            return (uint64_t)gf_mul(1 << (i%4), 1 << (j%4), 4, 0b10011);
        });
        run_alt_experiment("IP2_GF16", t0, 16, tgt, 40, 100000, 1200);
    }

    // 4. OUT2x2_GF8: 24 -> <24?
    {
        vector<AltTerm> init;
        for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) {
            auto s = bil_gf8(3*r, 6 + 3*c, 3*(2*r + c));
            init.insert(init.end(), s.begin(), s.end());
        }
        auto tgt = make_bil_target(6, 6, [](int i, int j) -> uint64_t {
            return ((uint64_t)gf_mul(1 << (i%3), 1 << (j%3), 3, 0b1011)) << (3*(2*(i/3) + (j/3)));
        });
        run_alt_experiment("OUT2x2_GF8", init, 12, tgt, 30, 80000, 1500);
    }

    // 5. OUT2x2_GF16: 36 -> <36?
    {
        vector<AltTerm> init;
        for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) {
            auto s = bil_gf16(4*r, 8 + 4*c, 4*(2*r + c));
            init.insert(init.end(), s.begin(), s.end());
        }
        auto tgt = make_bil_target(8, 8, [](int i, int j) -> uint64_t {
            return ((uint64_t)gf_mul(1 << (i%4), 1 << (j%4), 4, 0b10011)) << (4*(2*(i/4) + (j/4)));
        });
        run_alt_experiment("OUT2x2_GF16", init, 16, tgt, 25, 100000, 1500);
    }

    // 6. SH1x2_GF16 (a*x, a*y): 18 -> <18?
    {
        auto t0 = bil_gf16(0, 4, 0), t1 = bil_gf16(0, 8, 4);
        t0.insert(t0.end(), t1.begin(), t1.end());
        auto tgt = make_bil_target(4, 8, [](int i, int j) -> uint64_t {
            return ((uint64_t)gf_mul(1 << i, 1 << (j%4), 4, 0b10011)) << (4*(j/4));
        });
        run_alt_experiment("SH1x2_GF16", t0, 12, tgt, 30, 80000, 1200);
    }

    // 7. WRON16 (x*y, x^2*y): 12 -> 11?
    {
        // Seed with our verified 12-term WRON16_12 from ROUND1_NEON.md
        int raw[12][3] = {
            {13,10,111},{4,3,237},{5,15,178},{2,4,53},{11,14,220},{3,12,137},
            {10,8,116},{12,13,41},{9,5,163},{14,9,66},{6,6,88},{1,2,35}
        };
        vector<AltTerm> init;
        for (auto& r : raw) init.push_back({(uint64_t)r[0], ((uint64_t)r[1]) << 4, (uint64_t)r[2]});
        auto tgt = make_bil_target(4, 4, [](int i, int j) -> uint64_t {
            int x = 1 << i, y = 1 << j;
            int p1 = gf_mul(x, y, 4, 0b10011);
            int p2 = gf_mul(gf_mul(x, x, 4, 0b10011), y, 4, 0b10011);
            return (uint64_t)(p1 | (p2 << 4));
        });
        run_alt_experiment("WRON16", init, 8, tgt, 40, 80000, 1000);
    }
    return 0;
}
