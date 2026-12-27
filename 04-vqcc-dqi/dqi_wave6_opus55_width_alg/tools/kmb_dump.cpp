// SPDX-License-Identifier: Apache-2.0
// Dump ops [start, stop) of a kickmix .kmb v2 as text, optionally with the semantic live count (zero bits file).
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
static const char* name(uint8_t t) {
    switch (t & 0x7f) { case 0x00: return "NEG"; case 0x01: return "POP"; case 0x06: return "TAG"; case 0x40: return "BST0"; case 0x41: return "BST1"; case 0x42: return "BINV";
        case 0x10: return "Z"; case 0x11: return "X"; case 0x12: return "R"; case 0x50: return "HMR"; case 0x20: return "CZ"; case 0x21: return "CX"; case 0x22: return "SWAP";
        case 0x30: return "CCZ"; case 0x31: return "CCX"; case 0x32: return "CSWAP"; default: return "?"; }
}
int main(int argc, char** argv) {
    size_t n, zn = 0; const uint8_t* p = mapfile(argv[1], &n);
    uint64_t start = strtoull(argv[2], 0, 10), stop = strtoull(argv[3], 0, 10);
    const uint8_t* zp = argc > 4 ? mapfile(argv[4], &zn) : nullptr;
    int filter_tof = argc > 5 ? atoi(argv[5]) : 0;
    size_t pos = 16; uint32_t nq = rd<uint32_t>(p + pos + 4), nregs = rd<uint32_t>(p + pos + 12); pos += 16;
    uint64_t c[9]; for (int i = 0; i < 9; i++) c[i] = rd<uint64_t>(p + pos + 8 * i); pos += 72;
    std::vector<uint8_t> isreg(nq, 0); int base = 0;
    for (uint32_t r = 0; r < nregs; r++) { pos += 16; uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8 + nl;
        for (uint32_t j = 0; j < rl; j++) { uint32_t v = rd<uint32_t>(p + pos); pos += 4; if (v & 0x80000000u) { isreg[v & 0x7fffffffu] = 1; base++; } } }
    auto packet = [&](uint64_t nn, size_t isz) { const uint8_t* d = p + pos + 16; pos += 16 + nn * isz; return d; };
    const uint8_t* ops = packet(c[0], 1);
    const uint32_t* q30 = (const uint32_t*)packet(c[1], 4); const uint32_t* q31 = (const uint32_t*)packet(c[1], 4); const uint32_t* q32 = (const uint32_t*)packet(c[1], 4);
    const uint32_t* q20 = (const uint32_t*)packet(c[2], 4); const uint32_t* q21 = (const uint32_t*)packet(c[2], 4); const uint32_t* q10 = (const uint32_t*)packet(c[3], 4);
    const uint32_t* b0 = (const uint32_t*)packet(c[4], 4); const uint32_t* bc = (const uint32_t*)packet(c[5], 4);
    const uint64_t* zb = zp ? (const uint64_t*)(zp + 8) : nullptr;
    std::vector<uint8_t> live(nq, 0); int cnt = base;
    uint64_t i3 = 0, i2 = 0, i1 = 0, ib = 0, ic = 0, iref = 0; int depth = 0;
    uint32_t qs[3];
    for (uint64_t i = 0; i < stop && i < c[0]; i++) {
        uint8_t t = ops[i], cl = t & 0x30; int k = 0;
        if (cl == 0x30) { qs[0] = q30[i3]; qs[1] = q31[i3]; qs[2] = q32[i3]; i3++; k = 3; }
        else if (cl == 0x20) { qs[0] = q20[i2]; qs[1] = q21[i2]; i2++; k = 2; }
        else if (cl == 0x10) { qs[0] = q10[i1]; i1++; k = 1; }
        uint32_t bb = (t & 0x40) ? b0[ib++] : 0, cb = (t & 0x80) ? bc[ic++] : 0;
        int extra = 0; for (int j = 0; j < k; j++) if (!isreg[qs[j]] && !live[qs[j]]) extra++;
        if (i >= start && (!filter_tof || k == 3)) {
            printf("%llu [%d] d%d %s", (unsigned long long)i, cnt + extra, depth, t == 0x81 ? "PUSH" : name(t));
            for (int j = 0; j < k; j++) printf(" q%u%s", qs[j], zb && ((zb[(iref + j) >> 6] >> ((iref + j) & 63)) & 1) ? "z" : "");
            if (t & 0x40) printf(" b%u", bb);
            if (t & 0x80) printf(" if b%u", cb);
            printf("\n");
        }
        for (int j = 0; j < k; j++) { uint32_t q = qs[j]; bool z = zb ? ((zb[iref >> 6] >> (iref & 63)) & 1) : false; iref++;
            if (isreg[q]) continue; if (z) { if (live[q]) { live[q] = 0; cnt--; } } else { if (!live[q]) { live[q] = 1; cnt++; } } }
        if (t == 0x81) depth++; else if (t == 0x01) depth--;
    }
    return 0;
}
