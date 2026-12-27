// SPDX-License-Identifier: Apache-2.0
// kmbsim: bit-parallel (256 shots / pass) classical-reversible simulator for kickmix .kmb v2 DQI circuits.
//
// Semantics (as documented in manwithacat-tools qhdl_bitsim.py, validated there against kickmix):
//   * an op runs only where every bit on the condition stack and its own `if bN` are 1; PUSH_CONDITION pushes the
//     bit's current value and, like POP, ignores the stack; an inactive HMR does not write its bit;
//   * HMR q b: outcome m (uniform random); b := m; sign ^= q & m; q := 0.   R q: q := 0;
//   * Z/CZ/CCZ/NEG flip the sign where all their qubits are 1 (NEG: everywhere active);
//   * BIT_STORE0/1 set, BIT_INVERT flips a classical bit.
// There is no H gate in these circuits, so computational-basis values plus a sign bit are an exact model
// (the HMR outcome distribution is the X-basis measurement of a basis state: uniform).
//
// Modes:
//   verify  CIRCUIT.kmb INPUTS.bin [nbatches]          -> value/phase errors and mean Toffoli-like count
//   zero    CIRCUIT.kmb INPUTS.bin OUT.bin [nbatches]   -> per-reference "wire zero after this op in every shot"
//                                                         bits (AND over all simulated shots), for semantic liveness
// INPUTS.bin: "DQIB" u32 n_shots u32 n u32 m u32 degree, then per shot: n x u16 syndromes, m x u16 mbuc, u8 phase.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <windows.h>

template <class T> static T rd(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }
static const uint8_t MAGIC[16] = {0xd7,0x50,0xc7,0xd5,0xc3,0x29,0xd3,0x26,0xe3,0xcc,0x9f,0x68,0x34,0xf2,0xb8,0xbf};

struct Map {
    const uint8_t* p = nullptr; size_t n = 0; HANDLE f, m;
    explicit Map(const char* path) {
        f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw std::runtime_error(std::string("open ") + path);
        LARGE_INTEGER sz; GetFileSizeEx(f, &sz); n = (size_t)sz.QuadPart;
        m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        p = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!p) throw std::runtime_error("map");
    }
};

struct Kmb {
    uint32_t nq, nb, nregs; uint64_t c[9];
    std::vector<std::pair<std::string, std::vector<std::pair<bool, uint32_t>>>> regs;
    const uint8_t* ops; const uint32_t *q30, *q31, *q32, *q20, *q21, *q10, *b0, *bc;
};
static Kmb parse(const Map& mp) {
    Kmb k{}; const uint8_t* p = mp.p; size_t pos = 16;
    if (memcmp(p, MAGIC, 16)) throw std::runtime_error("magic");
    if (rd<uint32_t>(p + pos) != 2) throw std::runtime_error("version");
    k.nq = rd<uint32_t>(p + pos + 4); k.nb = rd<uint32_t>(p + pos + 8); k.nregs = rd<uint32_t>(p + pos + 12); pos += 16;
    for (int i = 0; i < 9; i++) k.c[i] = rd<uint64_t>(p + pos + 8 * i); pos += 72;
    for (uint32_t r = 0; r < k.nregs; r++) {
        pos += 16; uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8;
        std::string name((const char*)p + pos, nl); pos += nl;
        std::vector<std::pair<bool, uint32_t>> v;
        for (uint32_t j = 0; j < rl; j++) { uint32_t x = rd<uint32_t>(p + pos); pos += 4; v.push_back({(x & 0x80000000u) != 0, x & 0x7fffffffu}); }
        k.regs.push_back({name, v});
    }
    auto pk = [&](uint64_t type, uint64_t nn, size_t isz) {
        if (rd<uint64_t>(p + pos) != type || rd<uint64_t>(p + pos + 8) != nn * isz) throw std::runtime_error("packet");
        const uint8_t* d = p + pos + 16; pos += 16 + nn * isz; return d; };
    k.ops = pk(1, k.c[0], 1);
    k.q30 = (const uint32_t*)pk(2, k.c[1], 4); k.q31 = (const uint32_t*)pk(3, k.c[1], 4); k.q32 = (const uint32_t*)pk(4, k.c[1], 4);
    k.q20 = (const uint32_t*)pk(5, k.c[2], 4); k.q21 = (const uint32_t*)pk(6, k.c[2], 4); k.q10 = (const uint32_t*)pk(7, k.c[3], 4);
    k.b0 = (const uint32_t*)pk(8, k.c[4], 4); k.bc = (const uint32_t*)pk(9, k.c[5], 4);
    if (k.c[6] != 0) throw std::runtime_error("angles present (Z_POW) unsupported");
    return k;
}

// Pareto modification. Eight independent 256-shot streams in lockstep.
static const int W=32, SH=64*W;
typedef uint64_t V[W];

struct Rng { uint64_t s[4];
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit Rng(uint64_t seed) { for (int i = 0; i < 4; i++) { seed += 0x9e3779b97f4a7c15ull; uint64_t z = seed; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; s[i] = z ^ (z >> 31); } }
    uint64_t next() { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
};

struct Inputs { uint32_t nshots, n, m, deg; const uint8_t* base; size_t stride; };

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: kmbsim verify|zero CIRCUIT.kmb INPUTS.bin [OUT.bin] [nbatches]\n"); return 2; }
    std::string mode = argv[1]; if(mode!="verify" || getenv("KMBSIM_STOP")) return 2;
    Map cm(argv[2]); Kmb k = parse(cm);
    Map im(argv[3]);
    Inputs in{}; if (memcmp(im.p, "DQIB", 4)) throw std::runtime_error("inputs magic");
    in.nshots = rd<uint32_t>(im.p + 4); in.n = rd<uint32_t>(im.p + 8); in.m = rd<uint32_t>(im.p + 12); in.deg = rd<uint32_t>(im.p + 16);
    in.base = im.p + 20; in.stride = (size_t)in.n * 2 + (size_t)in.m * 2 + 1;
    const char* outpath = nullptr; int argi = 4;
    std::vector<uint64_t> snapops; FILE* snapf = nullptr;
    if (mode == "zero" || mode == "fire") { outpath = argv[4]; argi = 5; }
    if (mode == "snap") { outpath = argv[4]; argi = 6; std::string s = argv[5]; size_t st = 0;
        while (st < s.size()) { size_t e = s.find(',', st); if (e == std::string::npos) e = s.size(); snapops.push_back(strtoull(s.substr(st, e - st).c_str(), 0, 10)); st = e + 1; }
        snapf = fopen(outpath, "wb"); uint32_t hdr[3] = {(uint32_t)snapops.size(), 0, 0}; fwrite(hdr, 4, 3, snapf); }
    if (in.nshots%SH || im.n != 20 + in.nshots*in.stride) throw std::runtime_error("invalid input size"); uint32_t nbatches = in.nshots / SH; if (argc > argi) nbatches = std::min<uint32_t>(nbatches, (uint32_t)atoi(argv[argi]));
    // register maps
    std::vector<uint32_t> Sq(in.n * in.deg), Eb(in.m * in.deg);
    std::vector<uint8_t> isreg(k.nq, 0);
    for (auto& r : k.regs) {
        const std::string& nm = r.first;
        if (nm[0] == 'S') { int i = atoi(nm.c_str() + 1); for (uint32_t j = 0; j < in.deg; j++) { Sq[i * in.deg + j] = r.second[j].second; isreg[r.second[j].second] = 1; } }
        else if (nm[0] == 'E') { int i = atoi(nm.c_str() + 1); for (uint32_t j = 0; j < in.deg; j++) Eb[i * in.deg + j] = r.second[j].second; }
    }
    const uint64_t N = k.c[0];
    // reference count (for zero mode)
    const uint64_t NREF = 3 * k.c[1] + 2 * k.c[2] + k.c[3];
    std::vector<uint64_t> zero_all;  // bitset over references: 1 = wire zero after op in all shots so far
    if (mode == "zero") zero_all.assign((NREF + 63) / 64, ~0ull);
    std::vector<uint64_t> Qs((size_t)k.nq * W), Bs((size_t)k.nb * W);
    std::vector<uint64_t> stack; stack.reserve(64 * W);
    uint64_t val_err = 0, ph_err = 0; double tof_total = 0; uint64_t shots_done = 0;
    std::vector<double> stage_tof(64, 0.0);
    std::vector<uint8_t> fire; if (mode == "fire") { fire.assign(k.c[1], 0); outpath = argv[4]; }
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t bt = 0; bt < nbatches; bt++) {
        std::fill(Qs.begin(), Qs.end(), 0); std::fill(Bs.begin(), Bs.end(), 0);
        V expect_phase = {0, 0, 0, 0};
        // load inputs
        for (int s = 0; s < SH; s++) {
            const uint8_t* rec = in.base + (size_t)(bt * SH + s) * in.stride;
            int w = s >> 6; uint64_t bit = 1ull << (s & 63);
            for (uint32_t i = 0; i < in.n; i++) { uint16_t v = rd<uint16_t>(rec + 2 * i); for (uint32_t j = 0; j < in.deg; j++) if ((v >> j) & 1) Qs[(size_t)Sq[i * in.deg + j] * W + w] |= bit; }
            const uint8_t* mb = rec + 2 * in.n;
            for (uint32_t i = 0; i < in.m; i++) { uint16_t v = rd<uint16_t>(mb + 2 * i); if (!v) continue; for (uint32_t j = 0; j < in.deg; j++) if ((v >> j) & 1) Bs[(size_t)Eb[i * in.deg + j] * W + w] |= bit; }
            if (rec[2 * in.n + 2 * in.m]) expect_phase[w] |= bit;
        }
        std::vector<uint64_t> S0(Qs); // syndrome snapshot (whole qubit array copy, fine)
        V sign = {0, 0, 0, 0}; V ones; memset(ones,255,sizeof ones);
        V act; memcpy(act, ones, sizeof act);
        stack.clear();
        std::vector<Rng> rng;
        uint64_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, iref = 0;
        uint64_t tofcount = 0; int stage_idx = 0; uint64_t stage_base = 0;
        auto Q = [&](uint32_t q) { return &Qs[(size_t)q * W]; };
        auto B = [&](uint32_t b) { return &Bs[(size_t)b * W]; };
        auto recompute_act = [&]() { memcpy(act, ones, sizeof act); size_t d = stack.size() / W; for (size_t x = 0; x < d; x++) for (int w = 0; w < W; w++) act[w] &= stack[x * W + w]; };
        auto markzero = [&](uint32_t q) { iref++; };
        size_t snapi = 0;
        static const uint64_t stop_at = getenv("KMBSIM_STOP") ? strtoull(getenv("KMBSIM_STOP"), 0, 10) : UINT64_MAX;
        static const uint64_t seed_off = getenv("KMBSIM_SEED_OFFSET") ? strtoull(getenv("KMBSIM_SEED_OFFSET"), 0, 10) : 0;
        for(int j=0;j<W/4;j++) rng.emplace_back(0x5eed0000ull+(bt*(W/4)+seed_off+j)*7919ull+13);
        bool stopped = false;
        for (uint64_t i = 0; i < N; i++) {
            if (i >= stop_at) { stopped = true; break; }
            if (snapf && snapi < snapops.size() && snapops[snapi] == i) { fwrite(Qs.data(), 8, Qs.size(), snapf); snapi++; }
            uint8_t t = k.ops[i];
            if (t==0x21) {
               auto * __restrict__ x=Q(k.q20[i2]); auto * __restrict__ y=Q(k.q21[i2++]);
               if (stack.empty()) {for(int j=0;j<W;++j)y[j]^=x[j];}
               else {for(int j=0;j<W;++j)y[j]^=x[j]&act[j];}
               iref+=2;continue;
            }
            if (t==0xc2 && stack.empty()) {
                auto *x=B(k.bc[ic++]);auto *y=B(k.b0[ib++]);
                for(int j=0;j<W;++j)y[j]^=x[j];
                continue;
            }
            uint8_t cls = t & 0x30;
            uint32_t qa = 0, qb = 0, qc = 0, bb = 0, cb = 0;
            if (cls == 0x30) { qa = k.q30[i3]; qb = k.q31[i3]; qc = k.q32[i3]; i3++; }
            else if (cls == 0x20) { qa = k.q20[i2]; qb = k.q21[i2]; i2++; }
            else if (cls == 0x10) { qa = k.q10[i1]; i1++; }
            if (t & 0x40) bb = k.b0[ib++];
            if (t & 0x80) cb = k.bc[ic++];
            if (t == 0x81) { // PUSH_CONDITION
                uint64_t* v = B(cb); for (int w = 0; w < W; w++) stack.push_back(v[w]);
                for (int w = 0; w < W; w++) act[w] &= v[w];
                continue;
            }
            if (t == 0x01) { stack.resize(stack.size() - W); recompute_act(); continue; }
            if (t == 0x06) { stage_tof[stage_idx] += (double)(tofcount - stage_base); stage_base = tofcount; if (stage_idx < 63) stage_idx++; continue; }
            V a; memcpy(a, act, sizeof a);
            if (t & 0x80) { uint64_t* v = B(cb); for (int w = 0; w < W; w++) a[w] &= v[w]; }
            uint8_t base = t & 0x7f;
            switch (base) {
                case 0x00: for (int w = 0; w < W; w++) sign[w] ^= a[w]; break;            // NEG
                case 0x40: { uint64_t* v = B(bb); for (int w = 0; w < W; w++) v[w] &= ~a[w]; } break; // BIT_STORE0
                case 0x41: { uint64_t* v = B(bb); for (int w = 0; w < W; w++) v[w] |= a[w]; } break;  // BIT_STORE1
                case 0x42: { uint64_t* v = B(bb); for (int w = 0; w < W; w++) v[w] ^= a[w]; } break;  // BIT_INVERT
                case 0x10: { uint64_t* __restrict__ x = Q(qa); for (int w = 0; w < W; w++) sign[w] ^= x[w] & a[w]; markzero(qa); } break; // Z
                case 0x11: { uint64_t* __restrict__ x = Q(qa); for (int w = 0; w < W; w++) x[w] ^= a[w]; markzero(qa); } break;           // X
                case 0x12: { uint64_t* __restrict__ x = Q(qa); for (int w = 0; w < W; w++) x[w] &= ~a[w]; markzero(qa); } break;          // R
                case 0x50: { uint64_t* __restrict__ x = Q(qa); uint64_t* v = B(bb);
                    for (int w = 0; w < W; w++) { uint64_t mm = rng[w/4].next(); sign[w] ^= x[w] & mm & a[w]; v[w] = (v[w] & ~a[w]) | (mm & a[w]); x[w] &= ~a[w]; }
                    markzero(qa); } break; // HMR
                case 0x20: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); for (int w = 0; w < W; w++) sign[w] ^= x[w] & y[w] & a[w]; markzero(qa); markzero(qb); } break; // CZ
                case 0x21: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); for (int w = 0; w < W; w++) y[w] ^= x[w] & a[w]; markzero(qa); markzero(qb); } break;         // CX
                case 0x22: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); for (int w = 0; w < W; w++) { uint64_t d = (x[w] ^ y[w]) & a[w]; x[w] ^= d; y[w] ^= d; } markzero(qa); markzero(qb); } break; // SWAP
                case 0x30: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); uint64_t* __restrict__ z = Q(qc); if (!fire.empty()) { uint8_t f = fire[i3 - 1]; for (int w = 0; w < W; w++) { if (a[w]) f |= 1; if (x[w] & y[w] & a[w]) f |= 2; if (a[w] & ~x[w]) f |= 4; if (a[w] & ~y[w]) f |= 8; if (a[w] & ~z[w]) f |= 16; } fire[i3 - 1] = f; } for (int w = 0; w < W; w++) { sign[w] ^= x[w] & y[w] & z[w] & a[w]; tofcount += __builtin_popcountll(a[w]); } markzero(qa); markzero(qb); markzero(qc); } break; // CCZ
                case 0x31: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); uint64_t* __restrict__ z = Q(qc); if (!fire.empty()) { uint8_t f = fire[i3 - 1]; for (int w = 0; w < W; w++) { if (a[w]) f |= 1; if (x[w] & y[w] & a[w]) f |= 2; if (a[w] & ~x[w]) f |= 4; if (a[w] & ~y[w]) f |= 8; if (a[w] & ~z[w]) f |= 16; } fire[i3 - 1] = f; } for (int w = 0; w < W; w++) { z[w] ^= x[w] & y[w] & a[w]; tofcount += __builtin_popcountll(a[w]); } markzero(qa); markzero(qb); markzero(qc); } break; // CCX
                case 0x32: { uint64_t* __restrict__ x = Q(qa); uint64_t* __restrict__ y = Q(qb); uint64_t* __restrict__ z = Q(qc); if (!fire.empty()) { uint8_t f = fire[i3 - 1]; for (int w = 0; w < W; w++) { if (a[w]) f |= 1; if (x[w] & (y[w] ^ z[w]) & a[w]) f |= 2; if (a[w] & ~x[w]) f |= 4; if (a[w] & ~(y[w] ^ z[w])) f |= 8; } fire[i3 - 1] = f; } for (int w = 0; w < W; w++) { uint64_t d = (y[w] ^ z[w]) & x[w] & a[w]; y[w] ^= d; z[w] ^= d; tofcount += __builtin_popcountll(a[w]); } markzero(qa); markzero(qb); markzero(qc); } break; // CSWAP
                default: fprintf(stderr, "unsupported op 0x%02x at %llu\n", t, (unsigned long long)i); return 1;
            }
        }
        if (stopped) { shots_done += SH; continue; }
        if (iref != NREF) { fprintf(stderr, "ref count mismatch\n"); return 1; }
        stage_tof[stage_idx] += (double)(tofcount - stage_base);
        // check contract
        V bad = {0, 0, 0, 0};
        for (uint32_t q = 0; q < k.nq; q++) {
            uint64_t* x = Q(q); uint64_t* x0 = &S0[(size_t)q * W];
            for (int w = 0; w < W; w++) bad[w] |= isreg[q] ? (x[w] ^ x0[w]) : x[w];
        }
        uint64_t ve = 0, pe = 0;
        for (int w = 0; w < W; w++) { ve += __builtin_popcountll(bad[w]); pe += __builtin_popcountll((sign[w] ^ expect_phase[w]) & ~bad[w]); }
        val_err += ve; ph_err += pe; tof_total += (double)tofcount; shots_done += SH;
        if (ve || pe) {
            for (int s = 0; s < SH; s++) { int w = s >> 6; uint64_t bit = 1ull << (s & 63);
                if (bad[w] & bit) fprintf(stderr, "  value error: batch %u shot %d\n", bt, s);
                else if ((sign[w] ^ expect_phase[w]) & bit) fprintf(stderr, "  phase error: batch %u shot %d\n", bt, s); }
        }
        if ((bt + 1) % 1 == 0 || bt + 1 == nbatches) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "batch %u/%u shots=%llu val=%llu phase=%llu meanT=%.4f (%.1fs)\n", bt + 1, nbatches, (unsigned long long)shots_done,
                    (unsigned long long)val_err, (unsigned long long)ph_err, tof_total / shots_done, el);
        }
    }
    printf("{\"shots\":%llu,\"value_errors\":%llu,\"phase_errors\":%llu,\"mean_toffoli\":%.6f,\"num_qubits\":%u,\"static_toffoli\":%llu}\n",
           (unsigned long long)shots_done, (unsigned long long)val_err, (unsigned long long)ph_err, tof_total / shots_done, k.nq, (unsigned long long)k.c[1]);
    if (snapf) { fclose(snapf); }
    if (!fire.empty()) { FILE* f = fopen(outpath, "wb"); fwrite(fire.data(), 1, fire.size(), f); fclose(f); }
    fprintf(stderr, "per-stage mean toffoli (index = INFO_TAGs seen):");
    for (int s = 0; s < 64; s++) if (stage_tof[s] > 0) fprintf(stderr, " [%d] %.10f", s, stage_tof[s] / shots_done);
    fprintf(stderr, "\n");
    if (mode == "zero") {
        FILE* f = fopen(outpath, "wb"); uint64_t nr = NREF; fwrite(&nr, 8, 1, f); fwrite(zero_all.data(), 8, zero_all.size(), f); fclose(f);
    }
    return 0;
}
