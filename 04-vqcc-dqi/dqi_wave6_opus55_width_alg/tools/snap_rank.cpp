// SPDX-License-Identifier: Apache-2.0
// Affine GF(2) rank of the simulated wire state at each snapshot of a `kmbsim snap` file.
// Usage: snap_rank SNAP.bin NQ NBATCH [W=4]  -> per snapshot: index, nonzero wires, affine rank, deficit
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "rb"); int nq = atoi(argv[2]); int nb = atoi(argv[3]); const int W = 4;
    uint32_t hdr[3]; fread(hdr, 4, 3, f); int ns = hdr[0];
    std::vector<uint64_t> all((size_t)nb * ns * nq * W);
    fread(all.data(), 8, all.size(), f); fclose(f);
    int shots = nb * 256;
    for (int s = 0; s < ns; s++) {
        // build column vectors: for each wire, a bitset over shots (shots/64 words); plus constant-ones column
        int sw = shots / 64;
        std::vector<std::vector<uint64_t>> cols;
        int nonzero = 0;
        for (int q = 0; q < nq; q++) {
            std::vector<uint64_t> c(sw);
            bool any = false;
            for (int b = 0; b < nb; b++) for (int w = 0; w < W; w++) { uint64_t v = all[(((size_t)b * ns + s) * nq + q) * W + w]; c[b * W + w] = v; if (v) any = true; }
            if (any) { cols.push_back(c); nonzero++; }
        }
        cols.push_back(std::vector<uint64_t>(sw, ~0ull));
        // Gaussian elimination on columns (each column is a vector in GF(2)^shots): rank of column set
        std::vector<std::vector<uint64_t>> basis; std::vector<int> piv;
        for (auto& c : cols) {
            std::vector<uint64_t> v = c;
            for (size_t i = 0; i < basis.size(); i++) { int p = piv[i]; if ((v[p >> 6] >> (p & 63)) & 1) for (int w = 0; w < sw; w++) v[w] ^= basis[i][w]; }
            int p = -1; for (int w = 0; w < sw && p < 0; w++) if (v[w]) p = w * 64 + __builtin_ctzll(v[w]);
            if (p >= 0) { basis.push_back(v); piv.push_back(p); }
        }
        int rank = (int)basis.size() - 1; // minus constant column
        printf("%d %d %d %d\n", s, nonzero, rank, nonzero - rank);
    }
    return 0;
}
