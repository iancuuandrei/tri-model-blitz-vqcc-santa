// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/profile.hpp"
namespace r38 {
struct Evidence {
    uint64_t scans=0, lines=0, pairs=0, tests=0, rank2=0, rank3=0;
    int d=-1,core=-1,active=0,decision=0;
};
// Exact if h=k-d-1<=2 and the optional work guard did not trigger.
// Otherwise return only an actual reduction or UNKNOWN.
int plane38(const Term* input,int k,Term* out,int z,Evidence* detail=nullptr,long long budget=250000);
int space38(const Term* in,int k,Term* out,int z,Evidence* detail=nullptr,long long cap=160000);
}
