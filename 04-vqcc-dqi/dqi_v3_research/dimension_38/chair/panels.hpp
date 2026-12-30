// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../common/dataset.hpp"
namespace r38 {
inline std::vector<Case> cases38(const std::vector<Parent>& ps,U key) {
    auto a=panel(ps,key);
    if(key<38500)return a; // replay the original pilot
    assert(key<65536);
    for(auto& c:a){
        assert(c.pid>=0 && c.pid<(1<<20) && c.rep>=0 && c.rep<65536 && c.k>=0 && c.k<16);
        // Distinct fields, then a permutation of all 64 bits. Reject a zero RNG seed.
        c.seed=mix((key<<48)|(U(c.pid)<<28)|(U(c.rep)<<12)|U(c.k));
        assert(c.seed!=0);
    }
    return a;
}
}
