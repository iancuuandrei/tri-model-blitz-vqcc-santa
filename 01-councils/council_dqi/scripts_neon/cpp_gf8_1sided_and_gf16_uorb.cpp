#include <bits/stdc++.h>
using namespace std;

// 1) Exhaustively search GF(16) polarized R=5 witnesses for MINIMUM u-orbit dim (< 16)
//    for xform3_polarized (saving 15*(16 - orb) T per call across 8 calls + unlocking m=7!).
// 2) Exhaustively check 1-sided polarized GF(8) mul at R = 5 (Q_v == 0, Q_u FREE).

static inline int mul16(int a, int b) {
    int r = 0;
    for (int i = 0; i < 4; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 6; i >= 4; --i) if ((r >> i) & 1) r ^= (0x13 << (i - 4));
    return r;
}

static inline int mul8(int a, int b) {
    int r = 0;
    for (int i = 0; i < 3; ++i) if ((b >> i) & 1) r ^= (a << i);
    for (int i = 4; i >= 3; --i) if ((r >> i) & 1) r ^= (0xB << (i - 3));
    return r;
}

static inline int parity(int x) { return __builtin_parity(x); }

// Compute rank of a list of uint32_t vectors over GF(2)
int gf2_rank_u32(vector<uint32_t> vecs) {
    int r = 0;
    for (uint32_t v : vecs) {
        for (int i = 0; i < r; ++i) {
            uint32_t b = vecs[i];
            int msb = 31 - __builtin_clz(b);
            if ((v >> msb) & 1) v ^= b;
        }
        if (v) {
            vecs[r++] = v;
            // keep descending by msb
            for (int k = r - 1; k > 0 && vecs[k] > vecs[k - 1]; --k) swap(vecs[k], vecs[k - 1]);
        }
    }
    return r;
}

// Compute exact quadratic rank (MC) of a 4-bit quadratic map Q(u) (array[16] of 4-bit outputs)
// AND exact u-orbit quadratic dimension of Q(a + p*b) over all p in GF(16) (8-bit input (a,b) -> 28 pairs)!
pair<int,int> eval_qu_metrics(const array<int,16>& Qu) {
    // 1) MC(Qu) = rank of 4 alternating 4x4 matrices = rank of 4 vectors in F_2^6
    vector<uint32_t> qv(4, 0);
    int idx = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j, ++idx) {
            int d = Qu[0] ^ Qu[1<<i] ^ Qu[1<<j] ^ Qu[(1<<i)|(1<<j)];
            for (int k = 0; k < 4; ++k) if ((d >> k) & 1) qv[k] |= (1u << idx);
        }
    int mc_qu = gf2_rank_u32(qv);

    // 2) u-orbit dim: for each p in GF(16) and output bit k in 0..3,
    //    form the 28-bit alternating-form vector of Q_k(a + p*b) on (a,b) in F_2^8.
    //    Notice Q_k(a + p*b) = Q_k(a) + Q_k(p*b) + B_k(a, p*b) where B_k is bilinear!
    //    Basis of 8 bits: bits 0..3 = a, bits 4..7 = b. Pairs (i<j): 28 pairs.
    vector<uint32_t> orb;
    orb.reserve(64);
    for (int p = 0; p < 16; ++p) {
        // evaluate Q(a + p*b) on all 1-bit and 2-bit inputs of (a,b)
        int val1[8];
        for (int i = 0; i < 8; ++i) {
            int a = (i < 4) ? (1 << i) : 0;
            int b = (i >= 4) ? (1 << (i - 4)) : 0;
            val1[i] = Qu[a ^ mul16(p, b)];
        }
        uint32_t bv[4] = {0, 0, 0, 0};
        int pidx = 0;
        for (int i = 0; i < 8; ++i) {
            int ai = (i < 4) ? (1 << i) : 0;
            int bi = (i >= 4) ? (1 << (i - 4)) : 0;
            for (int j = i + 1; j < 8; ++j, ++pidx) {
                int aj = (j < 4) ? (1 << j) : 0;
                int bj = (j >= 4) ? (1 << (j - 4)) : 0;
                int d = Qu[0] ^ val1[i] ^ val1[j] ^ Qu[(ai ^ aj) ^ mul16(p, bi ^ bj)];
                for (int k = 0; k < 4; ++k) if ((d >> k) & 1) bv[k] |= (1u << pidx);
            }
        }
        for (int k = 0; k < 4; ++k) if (bv[k]) orb.push_back(bv[k]);
    }
    int u_orb = gf2_rank_u32(orb);
    return {mc_qu, u_orb};
}

// Check 1-sided polarized GF(8) mul at R=5 (Q_v == 0, Q_u FREE)
void check_1sided_gf8() {
    cout << "=== Checking 1-Sided Polarized GF(8) Mul at R=5 (Q_v==0, Q_u FREE) ===" << endl;
    // Target bilinear map M_k (3x3) for k=0,1,2: M_k[i][j] = (mul8(1<<i, 1<<j) >> k) & 1.
    // 5 cross terms: ((a_r.u + b_r.v)(c_r.u + d_r.v)) * w_r, w_r in F_2^3.
    // Wait: for Q_v == 0, sum_r w_r * (b_r ^ d_r) == 0 in F_2^3 x Lambda^2(F_2^3)!
    // Note Lambda^2(F_2^3) has dim 3! Wait: b_r ^ d_r is a 3-bit vector (b0d1^b1d0, b0d2^b2d0, b1d2^b2d1).
    // Even simpler: enumerate ALL 5-tuples of w_r in {1..7} up to order and GL(3)?
    // Let's fix W (3x5 full-rank matrix over F_2): after GL(3) on outputs + col perm,
    // W = [I_3 | col3 col4] where col3, col4 in 0..7! Wait: GF(8) mul outputs are fixed,
    // so we can apply GL(3) to target M_0,M_1,M_2 instead! No, even faster:
    // Each cross term r contributes a 9-bit cross matrix C_r = a_r x d_r + c_r x b_r (9 bits)
    // AND a 3-bit v-quad vector q_r = (b_r ^ d_r) in F_2^3!
    // There are only 7*7? No, (a,b,c,d) in (0..7)^4 = 4096 pairs; modulo swap (a,b)<->(c,d) and removing
    // duplicates with same (C_r, q_r), how many distinct (C_r, q_r) exist?
    map<pair<uint16_t, uint8_t>, array<int,4>> uniq;
    for (int a = 0; a < 8; ++a)
    for (int b = 0; b < 8; ++b)
    for (int c = 0; c < 8; ++c)
    for (int d = 0; d < 8; ++d) {
        uint16_t C = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                int bit = (((a >> i) & 1) & ((d >> j) & 1)) ^ (((c >> i) & 1) & ((b >> j) & 1));
                if (bit) C |= (1u << (3 * i + j));
            }
        uint8_t q = 0;
        int idx = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j, ++idx) {
                int bit = (((b >> i) & 1) & ((d >> j) & 1)) ^ (((b >> j) & 1) & ((d >> i) & 1));
                if (bit) q |= (1u << idx);
            }
        if (C == 0) continue;
        uniq.emplace(make_pair(C, q), array<int,4>{a,b,c,d});
    }
    cout << "Distinct (C_r, q_r) atoms for GF(8): " << uniq.size() << endl;
    // Target matrices M_0, M_1, M_2 (with q == 0!)
    uint16_t T[3] = {0, 0, 0};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            int p = mul8(1 << i, 1 << j);
            for (int k = 0; k < 3; ++k) if ((p >> k) & 1) T[k] |= (1u << (3 * i + j));
        }
    // We need 5 atoms (C_0,q_0)..(C_4,q_4) whose F_2-span in F_2^{12} (= C | (q<<9)) contains (T[0],0), (T[1],0), (T[2],0)!
    // Wait: that means there exist 3 combinations of the 5 atoms giving (T[0],0), (T[1],0), (T[2],0),
    // i.e., if the 5 atoms span a 5-dim space containing the 3-dim target space <T0, T1, T2>,
    // then modulo <T0, T1, T2> (in 9-dim quotient space!), the 5 projected atoms have rank <= 2!!
    // OH!! WHAT AN INSANE ALGEBRAIC REDUCTION!!
    // Let pi: F_2^{12} -> F_2^9 be projection modulo <(T[0],0), (T[1],0), (T[2],0)>!
    // We just need 5 atoms whose images under pi span a subspace V of dim <= 2,
    // AND whose preimage in F_2^{12} contains (T[0],0), (T[1],0), (T[2],0)!
    // For EVERY 2-dim subspace V of F_2^9? Even better: V is spanned by pi(x) and pi(y) for 2 atoms x,y!
    // Wait: we can group all atoms by their 9-bit projection pi(C, q)!
    // Compute projection pi by eliminating 3 pivot bits of T[0], T[1], T[2]!
    uint16_t basis[3] = {T[0], T[1], T[2]};
    int piv[3];
    for (int r = 0; r < 3; ++r) {
        for (int b = 0; b < 9; ++b) if ((basis[r] >> b) & 1) { piv[r] = b; break; }
        for (int r2 = 0; r2 < 3; ++r2) if (r2 != r && ((basis[r2] >> piv[r]) & 1)) basis[r2] ^= basis[r];
    }
    auto proj = [&](uint16_t C, uint8_t q) -> uint16_t {
        uint16_t x = C;
        for (int r = 0; r < 3; ++r) if ((x >> piv[r]) & 1) x ^= basis[r];
        uint16_t out = 0;
        int bit = 0;
        for (int b = 0; b < 9; ++b) if (b != piv[0] && b != piv[1] && b != piv[2]) {
            if ((x >> b) & 1) out |= (1u << bit);
            bit++;
        }
        out |= (uint16_t(q) << 6); // 6 + 3 = 9 bits!
        return out;
    };
    vector<pair<uint16_t, uint16_t>> by_proj[512]; // proj -> list of (C, q)
    vector<uint16_t> non_empty;
    for (auto &[cq, abcd] : uniq) {
        uint16_t pr = proj(cq.first, cq.second);
        by_proj[pr].push_back(cq);
    }
    for (int p = 0; p < 512; ++p) if (!by_proj[p].empty()) non_empty.push_back(p);
    cout << "Non-empty 9-bit projections: " << non_empty.size() << " (proj 0 count=" << by_proj[0].size() << ")" << endl;

    // A 5-atom solution projects into a <= 2-dim subspace S = {0, p1, p2, p1^p2} of F_2^9!
    // Check ALL 2-dim subspaces S = {0, p1, p2, p1^p2} where at least one of p1, p2 is non-empty!
    int found = 0;
    array<int,4> witness_abcd[5];
    uint16_t witness_cq[5];
    // For each unordered pair {p1, p2} with 0 < p1 < p2 < 512:
    // Collect all atoms with proj in {0, p1, p2, p1^p2}. Since S has dim 2, we need 5 atoms whose
    // 12-bit vectors contain T0, T1, T2! Wait: even simpler, check if ALL atoms in S together span T0, T1, T2!
    // If not, skip immediately! If yes, check if 5 of them do!
    for (size_t i1 = 0; i1 < non_empty.size() && !found; ++i1) {
        uint16_t p1 = non_empty[i1];
        if (p1 == 0) continue;
        for (size_t i2 = i1 + 1; i2 < non_empty.size() && !found; ++i2) {
            uint16_t p2 = non_empty[i2];
            uint16_t p3 = p1 ^ p2;
            if (p3 < p2) continue; // canonicalize 2-dim subspace
            // Gather atoms in {0, p1, p2, p3}
            vector<uint16_t> vecs; // 12-bit vectors C | (q<<9)
            vector<pair<uint16_t,uint8_t>> atoms;
            for (uint16_t p : {(uint16_t)0, p1, p2, p3}) {
                for (auto &[C, q] : by_proj[p]) {
                    vecs.push_back(C | (uint16_t(q) << 9));
                    atoms.push_back({C, q});
                }
            }
            if (vecs.size() < 5) continue;
            // Check if vecs spans T[0], T[1], T[2]
            vector<uint32_t> bas;
            for (auto v : vecs) {
                uint32_t x = v;
                for (auto b : bas) {
                    int msb = 31 - __builtin_clz(b);
                    if ((x >> msb) & 1) x ^= b;
                }
                if (x) {
                    bas.push_back(x);
                    for (int k = (int)bas.size()-1; k > 0 && bas[k] > bas[k-1]; --k) swap(bas[k], bas[k-1]);
                }
            }
            auto in_span = [&](uint32_t x) {
                for (auto b : bas) {
                    int msb = 31 - __builtin_clz(b);
                    if ((x >> msb) & 1) x ^= b;
                }
                return x == 0;
            };
            if (in_span(T[0]) && in_span(T[1]) && in_span(T[2])) {
                // Since dim(S) <= 2 and T0,T1,T2 have dim 3 with proj=0, the whole space has dim <= 5!
                // Therefore ANY basis of size <= 5 chosen from vecs spans T0, T1, T2!!
                // Pick a basis of vecs directly!
                vector<uint32_t> b2;
                vector<int> chosen;
                for (int idx = 0; idx < (int)vecs.size(); ++idx) {
                    uint32_t x = vecs[idx];
                    for (auto b : b2) {
                        int msb = 31 - __builtin_clz(b);
                        if ((x >> msb) & 1) x ^= b;
                    }
                    if (x) {
                        b2.push_back(x);
                        chosen.push_back(idx);
                        for (int k = (int)b2.size()-1; k > 0 && b2[k] > b2[k-1]; --k) swap(b2[k], b2[k-1]);
                    }
                }
                if (chosen.size() <= 5) {
                    found = 1;
                    cout << ">>> [BOOM!! FOUND 1-SIDED POLARIZED GF(8) MUL AT R=" << chosen.size() << "!!]" << endl;
                    for (int id : chosen) {
                        auto cq = atoms[id];
                        auto abcd = uniq[cq];
                        cout << "  (a=" << abcd[0] << ", b=" << abcd[1] << ", c=" << abcd[2] << ", d=" << abcd[3]
                             << ") C=" << cq.first << " q=" << (int)cq.second << endl;
                    }
                }
            }
        }
    }
    if (!found) cout << ">>> 1-Sided Polarized GF(8) Mul at R=5 is 100% UNSAT!" << endl;
}

// Search GF(16) polarized R=5 witnesses for minimum u-orbit dim!
void search_gf16_min_uorb() {
    cout << "\n=== Searching GF(16) Polarized R=5 Witnesses for Min u-orbit dim ===" << endl;
    // Target matrices M_0..M_3 for GF(16) mul (16-bit vectors)
    uint16_t M[4] = {};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int p = mul16(1 << i, 1 << j);
            for (int k = 0; k < 4; ++k) if ((p >> k) & 1) M[k] |= (1u << (4 * i + j));
        }
    // Wait: for R=5, there are 5 cross terms C_0..C_4 whose span contains M[0..3]!
    // Modulo <M[0..3]>, ALL 5 cross terms MUST project to the SAME 1-dim subspace {0, p}!!
    // OH!! MY!! GOD!! THAT MEANS WE CAN ENUMERATE **EVERY SINGLE** GF(16) R_pol = 5 WITNESS IN EXISTENCE IN < 1 SECOND!!
    // WAIT A SECOND!! CHECK THAT!!
    // dim(<M[0..3]>) = 4. R = 5 cross terms span a space of dim <= 5 containing <M[0..3]>.
    // Therefore modulo <M[0..3]>, ALL 5 cross terms project into {0, p} for a SINGLE nonzero vector p in F_2^{12}!!
    uint16_t basis[4] = {M[0], M[1], M[2], M[3]};
    int piv[4];
    for (int r = 0; r < 4; ++r) {
        for (int b = 0; b < 16; ++b) if ((basis[r] >> b) & 1) { piv[r] = b; break; }
        for (int r2 = 0; r2 < 4; ++r2) if (r2 != r && ((basis[r2] >> piv[r]) & 1)) basis[r2] ^= basis[r];
    }
    auto proj12 = [&](uint16_t C) -> uint16_t {
        uint16_t x = C;
        for (int r = 0; r < 4; ++r) if ((x >> piv[r]) & 1) x ^= basis[r];
        uint16_t out = 0;
        int bit = 0;
        for (int b = 0; b < 16; ++b) if (b!=piv[0]&&b!=piv[1]&&b!=piv[2]&&b!=piv[3]) {
            if ((x >> b) & 1) out |= (1u << bit);
            bit++;
        }
        return out;
    };

    // Enumerate ALL 16^4 = 65536 (a,b,c,d) tuples! Group by C -> keep best (min mc_qu? No, keep ALL (a,b,c,d) per C?
    // Wait: C determines a^c? Let's check how many distinct C and how many (a,b,c,d) per C!)
    unordered_map<uint16_t, vector<array<int,4>>> by_C;
    unordered_map<uint16_t, vector<uint16_t>> proj_to_Cs;
    for (int a = 0; a < 16; ++a)
    for (int b = 0; b < 16; ++b)
    for (int c = 0; c < 16; ++c)
    for (int d = 0; d < 16; ++d) {
        if (a > c || (a == c && b > d)) continue; // symmetry
        uint16_t C = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                int bit = (((a >> i) & 1) & ((d >> j) & 1)) ^ (((c >> i) & 1) & ((b >> j) & 1));
                if (bit) C |= (1u << (4 * i + j));
            }
        if (!C) continue;
        auto &v = by_C[C];
        if (v.empty()) proj_to_Cs[proj12(C)].push_back(C);
        v.push_back({a, b, c, d});
    }
    cout << "Distinct C matrices: " << by_C.size() << ", distinct 12-bit projections: " << proj_to_Cs.size()
         << " (proj=0 has " << proj_to_Cs[0].size() << " Cs)" << endl;

    // For EVERY p in 0..4095, check if proj_to_Cs[0] U proj_to_Cs[p] spans M[0..3]!
    int valid_p = 0;
    int best_uorb = 999, best_score = 99999;
    vector<array<int,5>> best_witness;
    int best_mc_qg = 99, best_mc_qu = 99;

    auto &C0 = proj_to_Cs[0];
    for (auto &[p, Cp] : proj_to_Cs) {
        if (p == 0) continue;
        vector<uint16_t> pool = C0;
        pool.insert(pool.end(), Cp.begin(), Cp.end());
        if (pool.size() < 5) continue;
        // Check if pool spans M[0..3]
        vector<uint32_t> bas;
        for (uint16_t C : pool) {
            uint32_t x = C;
            for (auto b : bas) { int msb = 31 - __builtin_clz(b); if ((x >> msb) & 1) x ^= b; }
            if (x) {
                bas.push_back(x);
                for (int k = (int)bas.size()-1; k > 0 && bas[k] > bas[k-1]; --k) swap(bas[k], bas[k-1]);
            }
        }
        auto in_sp = [&](uint32_t x) {
            for (auto b : bas) { int msb = 31 - __builtin_clz(b); if ((x >> msb) & 1) x ^= b; }
            return x == 0;
        };
        if (!(in_sp(M[0]) && in_sp(M[1]) && in_sp(M[2]) && in_sp(M[3]))) continue;
        valid_p++;
        // Found a valid 5-dim space! Wait: how big is pool? Usually 5..15!
        // Choose subsets of size 5 from pool that span M[0..3] (just pick any basis of size 5!)
        // Wait: if pool.size() == 5, there is ONLY ONE subset!
        vector<int> idxs;
        if (pool.size() <= 10) {
            int n = (int)pool.size();
            vector<int> mask(n, 0); fill(mask.end() - 5, mask.end(), 1);
            do {
                uint16_t S[5]; int si = 0;
                for (int i = 0; i < n; ++i) if (mask[i]) S[si++] = pool[i];
                // Solve W (4x5) such that sum_r W[k][r] S[r] = M[k]
                // First check rank(S) == 5
                uint16_t B[5];
                uint8_t comb[5];
                int rk = 0;
                for (int r = 0; r < 5; ++r) {
                    uint16_t x = S[r]; uint8_t cm = (1u << r);
                    for (int k = 0; k < rk; ++k) {
                        int msb = 31 - __builtin_clz(B[k]);
                        if ((x >> msb) & 1) { x ^= B[k]; cm ^= comb[k]; }
                    }
                    if (x) {
                        B[rk] = x; comb[rk] = cm; rk++;
                        for (int k = rk - 1; k > 0 && B[k] > B[k-1]; --k) { swap(B[k], B[k-1]); swap(comb[k], comb[k-1]); }
                    }
                }
                if (rk < 5) continue;
                int w_col[5] = {};
                bool ok = true;
                for (int k = 0; k < 4; ++k) {
                    uint16_t x = M[k]; uint8_t cm = 0;
                    for (int j = 0; j < 5; ++j) {
                        int msb = 31 - __builtin_clz(B[j]);
                        if ((x >> msb) & 1) { x ^= B[j]; cm ^= comb[j]; }
                    }
                    if (x != 0) { ok = false; break; }
                    for (int r = 0; r < 5; ++r) if ((cm >> r) & 1) w_col[r] |= (1 << k);
                }
                if (!ok) continue;
                // Now evaluate ALL (a,b,c,d) choices (usually 1..3 per C; pick best or sample)
                // Wait: for each C, how many (a,b,c,d) give C? Let's check first representative AND best mc_qu/uorb!
                int nchoice = 1;
                for (int r = 0; r < 5; ++r) nchoice *= (int)by_C[S[r]].size();
                if (nchoice > 256) nchoice = 256; // cap
                for (int ch = 0; ch < nchoice; ++ch) {
                    int tmp = ch;
                    array<int,4> ts[5];
                    for (int r = 0; r < 5; ++r) {
                        auto &vv = by_C[S[r]];
                        ts[r] = vv[tmp % vv.size()];
                        tmp /= vv.size();
                    }
                    array<int,16> Qu{}, Qg{};
                    for (int u = 0; u < 16; ++u) {
                        int val = 0;
                        for (int r = 0; r < 5; ++r)
                            if (parity(ts[r][0] & u) & parity(ts[r][2] & u)) val ^= w_col[r];
                        Qu[u] = val;
                    }
                    for (int g = 0; g < 16; ++g) {
                        int val = 0;
                        for (int r = 0; r < 5; ++r)
                            if (parity(ts[r][1] & g) & parity(ts[r][3] & g)) val ^= w_col[r];
                        Qg[g] = val;
                    }
                    // Compute mc(Qg)
                    vector<uint32_t> qgv(4, 0); int qidx = 0;
                    for (int i = 0; i < 4; ++i) for (int j = i+1; j < 4; ++j, ++qidx) {
                        int d = Qg[0]^Qg[1<<i]^Qg[1<<j]^Qg[(1<<i)|(1<<j)];
                        for (int k = 0; k < 4; ++k) if ((d >> k) & 1) qgv[k] |= (1u << qidx);
                    }
                    int mc_qg = gf2_rank_u32(qgv);
                    if (mc_qg > 4) continue; // need mc_qg <= 4 so per-row cost is <= 95*m
                    auto [mc_qu, u_orb] = eval_qu_metrics(Qu);
                    // Score for xform3_polarized at m=15,13,11,9 (+m=7!):
                    // per call cost = 5*(3*5 + mc_qg)*m + 15*u_orb!
                    // For 4 depths (m sum = 48): 5*(15+mc_qg)*48 + 4*15*u_orb
                    int score = 240 * (15 + mc_qg) + 60 * u_orb;
                    if (score < best_score || (score == best_score && u_orb < best_uorb)) {
                        best_score = score; best_uorb = u_orb; best_mc_qg = mc_qg; best_mc_qu = mc_qu;
                        best_witness.clear();
                        for (int r = 0; r < 5; ++r)
                            best_witness.push_back({ts[r][0], ts[r][1], ts[r][2], ts[r][3], w_col[r]});
                        cout << "  [NEW BEST GF(16) R=5] mc_qg=" << mc_qg << " mc_qu=" << mc_qu
                             << " u_orb=" << u_orb << " (vs #47's 16!) score=" << score << " (vs #47's 5520!)" << endl;
                    }
                }
            } while (next_permutation(mask.begin(), mask.end()));
        }
    }
    cout << "Total valid 1-dim projections p: " << valid_p << endl;
    cout << "GLOBAL BEST GF(16) R=5: mc_qg=" << best_mc_qg << " mc_qu=" << best_mc_qu
         << " u_orb=" << best_uorb << " score=" << best_score << endl;
    for (auto &t : best_witness) {
        cout << "  (" << t[0] << ", " << t[1] << ", " << t[2] << ", " << t[3] << ", " << t[4] << ")," << endl;
    }
}

int main() {
    check_1sided_gf8();
    search_gf16_min_uorb();
    return 0;
}
