# SPDX-License-Identifier: Apache-2.0
"""Rate an archive by exact mathematical displacement from its own construction."""
import cosets
def edit(s):
    s=cosets.edit(s)
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('#include "chair/bounded.hpp"','#include "chair/geometry.hpp"\n#include "chair/bounded.hpp"')
    sub('    struct SelfTerm { TU u; TW w; };','    int seed_family=0;\n    struct SelfTerm { TU u; TW w; };')
    sub('        selfs.clear(); pairs.clear();','        seed_family=T.fam_id;\n        selfs.clear(); pairs.clear();')
    sub('        out.nx = nx; out.ny = ny; out.nz = nz; out.R = 0;', '        out.fam_id=seed_family;\n        out.nx = nx; out.ny = ny; out.nz = nz; out.R = 0;')
    sub('    std::atomic<int> best_rank{999999};',r'''    std::atomic<uint64_t> refreshed{0};
    uint64_t base_qualified=0,base_outside=0,base_deep=0;
    int max_outside=0;
    std::atomic<int> best_rank{999999};''')
    sub('        cs.from_tensor(cand);',r'''        cs.from_tensor(cand);
        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(nx==12 && ny==12)
                cs.mixed_terms=geom37::distance(cand.fam_id,r,cand.u,cand.v);
        }''')
    sub('            seen.insert(cand.h);',r'''            seen.insert(cand.h);
            if(nx==12 && ny==12 && dst==0){
                ++base_qualified;
                if(cs.mixed_terms)++base_outside;
                if(cs.mixed_terms>=2)++base_deep;
                max_outside=std::max(max_outside,cs.mixed_terms);
            }''')
    sub('        picked.to_tensor(out, nx, ny, nz);',r'''        picked.to_tensor(out, nx, ny, nz);
        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(nx==12 && ny==12 && geom37::refresh(out.fam_id,out.R,out.u,out.v,out.blk))
                refreshed.fetch_add(1,std::memory_order_relaxed);
        }''')
    sub('        coord.original_seeds.push_back(cs);',r'''        if constexpr(sizeof(TU)==2 && sizeof(TV)==2){
            if(T.nx==12 && T.ny==12){
                geom37::initialize(T.fam_id,T.R,T.u,T.v);
                if(geom37::distance(T.fam_id,T.R,T.u,T.v)!=0)return 21;
                cs.mixed_terms=0;
            }
        }
        coord.original_seeds.push_back(cs);''')
    sub('    std::cout << "[AUG] one="',r'''    if(coord.nx==12)std::cout << "[RELATIVE] refreshed="<<coord.refreshed.load()
        <<" admitted="<<coord.base_qualified<<" outside="<<coord.base_outside<<" deep="<<coord.base_deep
        <<" max_distance="<<coord.max_outside<<std::endl;
    std::cout << "[AUG] one="''')
    sub('    if(windows37::test())return 17;',r'''    if(geom37::test())return 19;
    if(windows37::test())return 17;''')
    sub('    int r=windows37::reduce(sub,k,out,st,30000);',r'''    auto old_skips=st.skipped;
    int r=windows37::reduce(sub,k,out,st,30000);
    // A wide window often misses the exact solver's dimension budget. Preserve
    // order and try successively shorter prefixes until one fits, down to ten.
    while(r<0 && st.skipped!=old_skips && k>10){
        old_skips=st.skipped;
        picked[idx[--k]]=false;
        ++st.width[k-10];
        r=windows37::reduce(sub,k,out,st,30000);
    }''')
    return s
