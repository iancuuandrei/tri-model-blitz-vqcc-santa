// SPDX-License-Identifier: Apache-2.0
// Exact minimization in the low-three-bit coset for a separable quadratic.
// One worker. Costs are in grid units. Independent target banks share H.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>
extern "C" __declspec(dllexport) void optimal94(int n, int start, int r,
 const uint16_t *idx, const double *centers, const double *weights, double *out) {
    int S=1<<r;
    std::vector<double> best(S);
    for (int i=0;i<n;++i) {
        for (int k=start;k<15;++k) {
            double cost[5][8];
            for (int j=0;j<5;++j) {
                int t=i*75+k*5+j;
                for (int l=0;l<8;++l) {
                    double diff=l+8*std::clamp(std::nearbyint((centers[t]-l)/8.),-4.,3.)-centers[t];
                    cost[j][l]=weights[t]*diff*diff;
                }
            }
            std::fill(best.begin(),best.end(),std::numeric_limits<double>::infinity());
            for(int x=0;x<32768;++x) {
                double d=cost[0][x&7]+cost[1][x>>3&7]+cost[2][x>>6&7]+cost[3][x>>9&7]+cost[4][x>>12];
                best[idx[x]]=std::min(best[idx[x]],d);
            }
            for (int s=0;s<S;++s) out[(i/16)*S+s]+=best[s];
        }
    }
}

