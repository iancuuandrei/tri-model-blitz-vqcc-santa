// SPDX-License-Identifier: Apache-2.0
// Per-wire, per-stage reference counts (all refs / Toffoli refs / reset refs) for a kickmix .kmb v2.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>
#include <windows.h>
template <class T> static T rd(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }
int main(int argc, char** argv) {
    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    LARGE_INTEGER sz; GetFileSizeEx(f, &sz); size_t n = (size_t)sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t* p = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    size_t pos = 16; uint32_t nq = rd<uint32_t>(p + pos + 4), nregs = rd<uint32_t>(p + pos + 12); pos += 16;
    uint64_t c[9]; for (int i = 0; i < 9; i++) c[i] = rd<uint64_t>(p + pos + 8 * i); pos += 72;
    std::vector<uint8_t> isreg(nq, 0);
    for (uint32_t r = 0; r < nregs; r++) { pos += 16; uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8 + nl;
        for (uint32_t j = 0; j < rl; j++) { uint32_t v = rd<uint32_t>(p + pos); pos += 4; if (v & 0x80000000u) isreg[v & 0x7fffffffu] = 1; } }
    auto packet = [&](uint64_t nn, size_t isz) { const uint8_t* d = p + pos + 16; pos += 16 + nn * isz; return d; };
    const uint8_t* ops = packet(c[0], 1);
    const uint32_t* q30 = (const uint32_t*)packet(c[1], 4); const uint32_t* q31 = (const uint32_t*)packet(c[1], 4); const uint32_t* q32 = (const uint32_t*)packet(c[1], 4);
    const uint32_t* q20 = (const uint32_t*)packet(c[2], 4); const uint32_t* q21 = (const uint32_t*)packet(c[2], 4); const uint32_t* q10 = (const uint32_t*)packet(c[3], 4);
    std::vector<uint64_t> stagestart; for (uint64_t i = 0; i < c[0]; i++) if (ops[i] == 0x06) stagestart.push_back(i);
    int S = (int)stagestart.size();
    // counts[q][s][kind] kinds: 0 any ref, 1 toffoli control, 2 toffoli target, 3 reset/HMR, 4 cx/2q
    std::vector<uint64_t> cnt((size_t)nq * S * 5, 0);
    uint64_t i3 = 0, i2 = 0, i1 = 0; int s = -1;
    for (uint64_t i = 0; i < c[0]; i++) {
        while (s + 1 < S && stagestart[s + 1] <= i) s++;
        uint8_t t = ops[i]; uint8_t cl = t & 0x30; int ss = s < 0 ? 0 : s;
        auto add = [&](uint32_t q, int kind) { cnt[((size_t)q * S + ss) * 5 + kind]++; };
        if (cl == 0x30) { uint32_t a = q30[i3], b = q31[i3], d = q32[i3]; i3++; add(a,0); add(b,0); add(d,0); add(a,1); add(b,1); add(d,2); }
        else if (cl == 0x20) { uint32_t a = q20[i2], b = q21[i2]; i2++; add(a,0); add(b,0); add(a,4); add(b,4); }
        else if (cl == 0x10) { uint32_t a = q10[i1]; i1++; add(a,0); if (t == 0x12 || t == 0x50 || t == 0x92 || t == 0xD0) add(a,3); }
    }
    printf("wire");
    for (int k = 0; k < S; k++) printf("\ts%d", k);
    printf("\n");
    for (uint32_t q = 0; q < nq; q++) { if (isreg[q]) continue; printf("q%u", q);
        for (int k = 0; k < S; k++) { size_t b = ((size_t)q * S + k) * 5; printf("\t%llu/%llu/%llu/%llu", (unsigned long long)cnt[b], (unsigned long long)(cnt[b+1]), (unsigned long long)cnt[b+2], (unsigned long long)cnt[b+3]); }
        printf("\n"); }
    return 0;
}
