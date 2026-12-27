// SPDX-License-Identifier: Apache-2.0
// Streaming live-width profiler for kickmix .kmb (format v2) circuits.
//
// Interval model (same as qhdl_lifetime_allocator.py, cond_rule=False):
//   * register qubits are live for the whole circuit (constant base);
//   * any other wire is live from its first reference after an unconditional R/HMR (or circuit start)
//     until the next unconditional R/HMR on it (inclusive) or, if none follows, its last reference.
//   * "unconditional" = op type exactly R (0x12) or HMR (0x50) at PUSH/POP condition depth 0.
// Output: JSON with global histogram, per-stage statistics, threshold-run census and peak snapshots.
//
// Build: g++ -O2 -std=c++20 -o kmb_width_profile.exe kmb_width_profile.cpp
// Usage: kmb_width_profile.exe CIRCUIT.kmb OUT.json [snapshot_level] [max_snapshots_per_stage]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif

struct Mapped {
    const uint8_t* p = nullptr; size_t n = 0;
#ifdef _WIN32
    HANDLE f = INVALID_HANDLE_VALUE, m = nullptr;
#endif
    explicit Mapped(const char* path) {
#ifdef _WIN32
        f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("open failed");
        LARGE_INTEGER sz; GetFileSizeEx(f, &sz); n = (size_t)sz.QuadPart;
        m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        p = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!p) throw std::runtime_error("map failed");
#endif
    }
    ~Mapped() {
#ifdef _WIN32
        if (p) UnmapViewOfFile(p); if (m) CloseHandle(m); if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
#endif
    }
};

template <class T> static T rd(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }

static const uint8_t MAGIC[16] = {0xd7,0x50,0xc7,0xd5,0xc3,0x29,0xd3,0x26,0xe3,0xcc,0x9f,0x68,0x34,0xf2,0xb8,0xbf};

struct Kmb {
    uint32_t version, nq, nb, nregs;
    uint64_t c_ops, c_qqq, c_qq, c_q, c_b, c_c, c_angle, c_tags, c_tagchars;
    std::vector<uint32_t> regq;       // register qubit ids
    std::vector<std::pair<std::string, std::vector<uint32_t>>> regs;
    const uint8_t* ops; const uint32_t *qqq0, *qqq1, *qqq2, *qq0, *qq1, *q0, *b0, *bc;
    std::vector<std::string> tags;
};

static Kmb parse(const Mapped& m) {
    Kmb k{}; const uint8_t* p = m.p; size_t pos = 0;
    if (m.n < 104 || memcmp(p, MAGIC, 16)) throw std::runtime_error("bad magic");
    pos = 16;
    k.version = rd<uint32_t>(p + pos); k.nq = rd<uint32_t>(p + pos + 4); k.nb = rd<uint32_t>(p + pos + 8); k.nregs = rd<uint32_t>(p + pos + 12);
    pos += 16;
    uint64_t c[9]; for (int i = 0; i < 9; i++) c[i] = rd<uint64_t>(p + pos + 8 * i);
    pos += 72;
    k.c_ops = c[0]; k.c_qqq = c[1]; k.c_qq = c[2]; k.c_q = c[3]; k.c_b = c[4]; k.c_c = c[5]; k.c_angle = c[6]; k.c_tags = c[7]; k.c_tagchars = c[8];
    for (uint32_t r = 0; r < k.nregs; r++) {
        uint64_t pt = rd<uint64_t>(p + pos); pos += 16; if (pt != 0) throw std::runtime_error("reg packet");
        uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8;
        std::string name((const char*)p + pos, nl); pos += nl;
        std::vector<uint32_t> qs;
        for (uint32_t j = 0; j < rl; j++) { uint32_t v = rd<uint32_t>(p + pos); pos += 4; if (v & 0x80000000u) { k.regq.push_back(v & 0x7fffffffu); qs.push_back(v & 0x7fffffffu); } }
        k.regs.push_back({name, qs});
    }
    auto packet = [&](uint64_t type, uint64_t n, size_t isz) -> const uint8_t* {
        uint64_t pt = rd<uint64_t>(p + pos), sz = rd<uint64_t>(p + pos + 8);
        if (pt != type || sz != n * isz) throw std::runtime_error("stream packet");
        const uint8_t* d = p + pos + 16; pos += 16 + sz; return d;
    };
    k.ops = packet(1, k.c_ops, 1);
    k.qqq0 = (const uint32_t*)packet(2, k.c_qqq, 4); k.qqq1 = (const uint32_t*)packet(3, k.c_qqq, 4); k.qqq2 = (const uint32_t*)packet(4, k.c_qqq, 4);
    k.qq0 = (const uint32_t*)packet(5, k.c_qq, 4); k.qq1 = (const uint32_t*)packet(6, k.c_qq, 4);
    k.q0 = (const uint32_t*)packet(7, k.c_q, 4); k.b0 = (const uint32_t*)packet(8, k.c_b, 4); k.bc = (const uint32_t*)packet(9, k.c_c, 4);
    packet(10, k.c_angle, 16);
    uint64_t pt = rd<uint64_t>(p + pos), sz = rd<uint64_t>(p + pos + 8); if (pt != 11) throw std::runtime_error("tags");
    uint64_t nt = rd<uint64_t>(p + pos + 16);
    const uint8_t* ends = p + pos + 24; const char* chars = (const char*)(ends + 8 * nt);
    uint64_t st = 0; for (uint64_t i = 0; i < nt; i++) { uint64_t e = rd<uint64_t>(ends + 8 * i); k.tags.emplace_back(chars + st, e - st); st = e; }
    pos += 16 + sz; if (pos != m.n) throw std::runtime_error("trailing bytes");
    return k;
}

static inline int nqubits(uint8_t t) { uint8_t c = t & 0x30; return c == 0x30 ? 3 : c == 0x20 ? 2 : c == 0x10 ? 1 : 0; }
static inline bool toffoli_like(uint8_t t) { return (t & 0x30) == 0x30; }

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s CIRCUIT.kmb OUT.json [snap_level] [snaps_per_stage]\n", argv[0]); return 2; }
    int snap_level = argc > 3 ? atoi(argv[3]) : -1;
    int snaps_per_stage = argc > 4 ? atoi(argv[4]) : 6;
    const char* runfile = argc > 5 ? argv[5] : nullptr; FILE* rf = runfile ? fopen(runfile, "w") : nullptr;
    Mapped m(argv[1]); Kmb k = parse(m);
    const uint64_t N = k.c_ops; const uint32_t NQ = k.nq;
    std::vector<uint8_t> isreg(NQ, 0); for (auto q : k.regq) isreg[q] = 1;
    const int base = (int)k.regq.size();
    fprintf(stderr, "ops=%llu nq=%u regq=%d qqq=%llu qq=%llu q=%llu tags=%llu angles=%llu\n", (unsigned long long)N, NQ, base,
            (unsigned long long)k.c_qqq, (unsigned long long)k.c_qq, (unsigned long long)k.c_q, (unsigned long long)k.c_tags, (unsigned long long)k.c_angle);
    // ---- pass 1: last reference of every wire, tag positions
    std::vector<uint64_t> lastref(NQ, UINT64_MAX);
    std::vector<uint64_t> tagpos;
    {
        uint64_t iq3 = 0, iq2 = 0, iq1 = 0;
        for (uint64_t i = 0; i < N; i++) {
            uint8_t t = k.ops[i];
            switch (nqubits(t)) {
                case 3: lastref[k.qqq0[iq3]] = i; lastref[k.qqq1[iq3]] = i; lastref[k.qqq2[iq3]] = i; iq3++; break;
                case 2: lastref[k.qq0[iq2]] = i; lastref[k.qq1[iq2]] = i; iq2++; break;
                case 1: lastref[k.q0[iq1]] = i; iq1++; break;
                default: break;
            }
            if (t == 0x06) tagpos.push_back(i);
        }
        if (iq3 != k.c_qqq || iq2 != k.c_qq || iq1 != k.c_q) { fprintf(stderr, "stream count mismatch\n"); return 1; }
    }
    // stage index of each op: tags are stage marks (last tag at or before op).
    std::vector<std::string> stage_names; std::vector<uint64_t> stage_start;
    stage_names.push_back("(pre)"); stage_start.push_back(0);
    for (size_t j = 0; j < tagpos.size(); j++) { stage_names.push_back(k.tags[j]); stage_start.push_back(tagpos[j]); }
    const int S = (int)stage_names.size();
    // ---- pass 2: profile
    std::vector<uint8_t> live(NQ, 0);
    std::vector<uint64_t> ivstart(NQ, 0);
    int count = base;
    const int L = (int)NQ + 2;
    std::vector<uint64_t> hist_ops(L, 0), hist_tof(L, 0);
    std::vector<std::vector<uint64_t>> st_hist_ops(S, std::vector<uint64_t>(L, 0)), st_hist_tof(S, std::vector<uint64_t>(L, 0));
    std::vector<int> st_max(S, 0);
    // runs above each level: count transitions (prev < lvl <= cur)
    std::vector<uint64_t> runs_at(L, 0);
    std::vector<std::vector<uint64_t>> st_runs_at(S, std::vector<uint64_t>(L, 0));
    int prev = base;
    int depth = 0; int stage = 0;
    uint64_t iq3 = 0, iq2 = 0, iq1 = 0;
    // snapshots
    std::vector<int> snaps_taken(S, 0);
    std::string snaps = "[";
    bool first_snap = true;
    // condition-depth-aware toffoli classification
    std::vector<uint64_t> st_tof_cond(S, 0);
    uint32_t qs[3];
    for (uint64_t i = 0; i < N; i++) {
        while (stage + 1 < S && stage_start[stage + 1] <= i) stage++;
        uint8_t t = k.ops[i];
        int nqq = nqubits(t);
        if (nqq == 3) { qs[0] = k.qqq0[iq3]; qs[1] = k.qqq1[iq3]; qs[2] = k.qqq2[iq3]; iq3++; }
        else if (nqq == 2) { qs[0] = k.qq0[iq2]; qs[1] = k.qq1[iq2]; iq2++; }
        else if (nqq == 1) { qs[0] = k.q0[iq1]; iq1++; }
        for (int j = 0; j < nqq; j++) { uint32_t q = qs[j]; if (!isreg[q] && !live[q]) { live[q] = 1; ivstart[q] = i; count++; } }
        // record the profile value at op i (intervals inclusive)
        hist_ops[count]++; st_hist_ops[stage][count]++;
        if (nqq == 3) { hist_tof[count]++; st_hist_tof[stage][count]++; if (depth > 0 || (t & 0x80)) st_tof_cond[stage]++; }
        if (count > st_max[stage]) st_max[stage] = count;
        if (count > prev) { for (int l = prev + 1; l <= count; l++) { runs_at[l]++; st_runs_at[stage][l]++; } }
        if (rf && count >= snap_level && prev < snap_level) fprintf(rf, "%llu %d %d\n", (unsigned long long)i, stage, count);
        if (snap_level >= 0 && count >= snap_level && prev < snap_level && snaps_taken[stage] < snaps_per_stage) {
            snaps_taken[stage]++;
            // dump live non-register wires with interval start and last reference
            char buf[256];
            snprintf(buf, sizeof buf, "%s{\"op\":%llu,\"stage\":\"%s\",\"live\":%d,\"wires\":[", first_snap ? "" : ",", (unsigned long long)i, stage_names[stage].c_str(), count);
            snaps += buf; first_snap = false;
            bool fw = true;
            for (uint32_t q = 0; q < NQ; q++) if (live[q]) {
                int st2 = 0; while (st2 + 1 < S && stage_start[st2 + 1] <= ivstart[q]) st2++;
                snprintf(buf, sizeof buf, "%s[%u,%llu,%d]", fw ? "" : ",", q, (unsigned long long)ivstart[q], st2);
                snaps += buf; fw = false;
            }
            snaps += "]}";
        }
        prev = count;
        // end of intervals after op i
        bool uncond_reset = (t == 0x12 || t == 0x50) && depth == 0;
        for (int j = 0; j < nqq; j++) {
            uint32_t q = qs[j];
            if (isreg[q] || !live[q]) continue;
            if (uncond_reset || lastref[q] == i) { live[q] = 0; count--; }
        }
        if (t == 0x81) depth++; else if (t == 0x01) depth--;
    }
    snaps += "]";
    // ---- output
    FILE* f = fopen(argv[2], "w");
    fprintf(f, "{\n\"file\":\"%s\",\"num_ops\":%llu,\"num_qubits\":%u,\"register_qubits\":%d,\n", argv[1], (unsigned long long)N, NQ, base);
    auto dumphist = [&](const std::vector<uint64_t>& h) { std::string s = "{"; bool fs = true; for (int l = 0; l < L; l++) if (h[l]) { s += (fs ? "" : ",") + std::string("\"") + std::to_string(l) + "\":" + std::to_string(h[l]); fs = false; } return s + "}"; };
    fprintf(f, "\"hist_ops\":%s,\n\"hist_tof\":%s,\n\"runs_at\":%s,\n", dumphist(hist_ops).c_str(), dumphist(hist_tof).c_str(), dumphist(runs_at).c_str());
    fprintf(f, "\"stages\":[\n");
    for (int s = 0; s < S; s++) {
        uint64_t stop = s + 1 < S ? stage_start[s + 1] : N;
        fprintf(f, "%s{\"name\":\"%s\",\"start\":%llu,\"stop\":%llu,\"max_live\":%d,\"tof_cond\":%llu,\"hist_ops\":%s,\"hist_tof\":%s,\"runs_at\":%s}\n", s ? "," : "", stage_names[s].c_str(),
                (unsigned long long)stage_start[s], (unsigned long long)stop, st_max[s], (unsigned long long)st_tof_cond[s], dumphist(st_hist_ops[s]).c_str(), dumphist(st_hist_tof[s]).c_str(), dumphist(st_runs_at[s]).c_str());
    }
    fprintf(f, "],\n\"snapshots\":%s\n}\n", snaps.c_str());
    fclose(f); if (rf) fclose(rf);
    fprintf(stderr, "done\n");
    return 0;
}
