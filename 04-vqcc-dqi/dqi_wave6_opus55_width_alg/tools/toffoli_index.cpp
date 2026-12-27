// SPDX-License-Identifier: Apache-2.0
// Map Toffoli ordinal -> (op index, stage, condition depth, op type, qubits) for a kickmix .kmb v2.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <windows.h>
template <class T> static T rd(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }
int main(int argc, char** argv) {
    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    LARGE_INTEGER sz; GetFileSizeEx(f, &sz); HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t* p = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    size_t pos = 16; uint32_t nregs = rd<uint32_t>(p + pos + 12); pos += 16;
    uint64_t c[9]; for (int i = 0; i < 9; i++) c[i] = rd<uint64_t>(p + pos + 8 * i); pos += 72;
    for (uint32_t r = 0; r < nregs; r++) { pos += 16; uint32_t nl = rd<uint32_t>(p + pos), rl = rd<uint32_t>(p + pos + 4); pos += 8 + nl + 4 * rl; }
    auto packet = [&](uint64_t nn, size_t isz) { const uint8_t* d = p + pos + 16; pos += 16 + nn * isz; return d; };
    const uint8_t* ops = packet(c[0], 1);
    const uint32_t* q30 = (const uint32_t*)packet(c[1], 4); const uint32_t* q31 = (const uint32_t*)packet(c[1], 4); const uint32_t* q32 = (const uint32_t*)packet(c[1], 4);
    FILE* out = fopen(argv[2], "w");
    int stage = 0, depth = 0; uint64_t i3 = 0;
    for (uint64_t i = 0; i < c[0]; i++) {
        uint8_t t = ops[i];
        if (t == 0x06) stage++;
        if ((t & 0x30) == 0x30) { fprintf(out, "%llu %llu %d %d %02x %u %u %u\n", (unsigned long long)i3, (unsigned long long)i, stage, depth, t, q30[i3], q31[i3], q32[i3]); i3++; }
        if (t == 0x81) depth++; else if (t == 0x01) depth--;
    }
    fclose(out); return 0;
}
