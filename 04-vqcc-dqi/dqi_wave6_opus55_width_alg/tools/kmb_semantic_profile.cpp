// SPDX-License-Identifier: Apache-2.0
// Semantic live-width profile: a non-register wire occupies a qubit during op i iff op i references it, or its value
// after its previous reference was nonzero in at least one simulated shot (zero-after bits from `kmbsim zero`).
// This is a sampled (not proven) liveness: it shows what a re-colouring could reach if the sampled zeros hold.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <windows.h>
template <class T> static T rd(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }
static const uint8_t* mapfile(const char* path, size_t* n) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    LARGE_INTEGER sz; GetFileSizeEx(f, &sz); *n = (size_t)sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    return (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
}
int main(int argc, char** argv) {
    size_t n, zn; const uint8_t* p = mapfile(argv[1], &n); const uint8_t* zp = mapfile(argv[2], &zn);
    const char* out = argv[3]; int snap_level = argc > 4 ? atoi(argv[4]) : 100000; int snaps_per_stage = argc > 5 ? atoi(argv[5]) : 4;
    size_t pos = 16; uint32_t nq = rd<uint32_t>(p + pos + 4), nregs = rd<uint32_t>(p + pos + 12); pos += 16;
    uint64_t c[9]; for (int i = 0; i < 9; i++) c[i] = rd<uint64_t>(p + pos + 8 * i); pos += 72;
    std::vector<uint8_t> isreg(nq, 0); int base = 0;
    for (uint32_t r = 0; r < nregs; r++) { pos += 16; uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8 + nl;
        for (uint32_t j = 0; j < rl; j++) { uint32_t v = rd<uint32_t>(p + pos); pos += 4; if (v & 0x80000000u) { isreg[v & 0x7fffffffu] = 1; base++; } } }
    auto packet = [&](uint64_t nn, size_t isz) { const uint8_t* d = p + pos + 16; pos += 16 + nn * isz; return d; };
    const uint8_t* ops = packet(c[0], 1);
    const uint32_t* q30 = (const uint32_t*)packet(c[1], 4); const uint32_t* q31 = (const uint32_t*)packet(c[1], 4); const uint32_t* q32 = (const uint32_t*)packet(c[1], 4);
    const uint32_t* q20 = (const uint32_t*)packet(c[2], 4); const uint32_t* q21 = (const uint32_t*)packet(c[2], 4); const uint32_t* q10 = (const uint32_t*)packet(c[3], 4);
    uint64_t nref = rd<uint64_t>(zp); const uint64_t* zb = (const uint64_t*)(zp + 8);
    if (nref != 3 * c[1] + 2 * c[2] + c[3]) { fprintf(stderr, "nref mismatch\n"); return 1; }
    std::vector<uint64_t> stagestart; std::vector<std::string> names; names.push_back("(pre)"); stagestart.push_back(0);
    for (uint64_t i = 0; i < c[0]; i++) if (ops[i] == 0x06) { stagestart.push_back(i); names.push_back("s" + std::to_string(stagestart.size() - 1)); }
    int S = (int)stagestart.size(); int L = nq + 2;
    std::vector<std::vector<uint64_t>> hops(S, std::vector<uint64_t>(L, 0)), htof(S, std::vector<uint64_t>(L, 0));
    std::vector<int> smax(S, 0);
    std::vector<uint8_t> live(nq, 0); std::vector<uint64_t> since(nq, 0);
    int cnt = base; uint64_t i3 = 0, i2 = 0, i1 = 0, iref = 0; int s = 0; int prev = base;
    std::vector<int> taken(S, 0); std::string snaps = "["; bool fs = true;
    uint32_t qs[3];
    for (uint64_t i = 0; i < c[0]; i++) {
        while (s + 1 < S && stagestart[s + 1] <= i) s++;
        uint8_t t = ops[i], cl = t & 0x30; int k = 0;
        if (cl == 0x30) { qs[0] = q30[i3]; qs[1] = q31[i3]; qs[2] = q32[i3]; i3++; k = 3; }
        else if (cl == 0x20) { qs[0] = q20[i2]; qs[1] = q21[i2]; i2++; k = 2; }
        else if (cl == 0x10) { qs[0] = q10[i1]; i1++; k = 1; }
        int extra = 0;
        for (int j = 0; j < k; j++) if (!isreg[qs[j]] && !live[qs[j]]) extra++;
        int here = cnt + extra;
        hops[s][here]++; if (k == 3) htof[s][here]++; if (here > smax[s]) smax[s] = here;
        if (here >= snap_level && prev < snap_level && taken[s] < snaps_per_stage) {
            taken[s]++; char buf[200]; snprintf(buf, sizeof buf, "%s{\"op\":%llu,\"stage\":%d,\"live\":%d,\"wires\":[", fs ? "" : ",", (unsigned long long)i, s, here); snaps += buf; fs = false;
            bool fw = true; for (uint32_t q = 0; q < nq; q++) { bool l = live[q]; for (int j = 0; j < k; j++) if (qs[j] == q) l = true; if (l && !isreg[q]) { snprintf(buf, sizeof buf, "%s[%u,%llu]", fw ? "" : ",", q, (unsigned long long)since[q]); snaps += buf; fw = false; } }
            snaps += "]}";
        }
        prev = here;
        for (int j = 0; j < k; j++) {
            uint32_t q = qs[j]; bool z = (zb[iref >> 6] >> (iref & 63)) & 1; iref++;
            if (isreg[q]) continue;
            if (z) { if (live[q]) { live[q] = 0; cnt--; } }
            else { if (!live[q]) { live[q] = 1; cnt++; since[q] = i; } }
        }
    }
    snaps += "]";
    FILE* f = fopen(out, "w");
    fprintf(f, "{\"base\":%d,\"stages\":[", base);
    for (int x = 0; x < S; x++) {
        fprintf(f, "%s{\"stage\":%d,\"start\":%llu,\"max\":%d,\"hist_ops\":{", x ? "," : "", x, (unsigned long long)stagestart[x], smax[x]);
        bool f1 = true; for (int l = 0; l < L; l++) if (hops[x][l]) { fprintf(f, "%s\"%d\":%llu", f1 ? "" : ",", l, (unsigned long long)hops[x][l]); f1 = false; }
        fprintf(f, "},\"hist_tof\":{"); f1 = true; for (int l = 0; l < L; l++) if (htof[x][l]) { fprintf(f, "%s\"%d\":%llu", f1 ? "" : ",", l, (unsigned long long)htof[x][l]); f1 = false; }
        fprintf(f, "}}");
    }
    fprintf(f, "],\"snapshots\":%s}\n", snaps.c_str()); fclose(f);
    return 0;
}
