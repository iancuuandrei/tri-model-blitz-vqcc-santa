// SPDX-License-Identifier: Apache-2.0
// Local scalar test oracle. Field tables supplied by the pinned R29 module.
// Original D,N coordinates only. No support or labels enter this routine.
#include <cstdint>
using u = std::uint16_t;
extern "C" __declspec(dllexport) int tail35(unsigned count, const u* src,
   const u* r, const u* log, const u* exp, const u* inv, u* out) {
    constexpr unsigned q=4027;
    u m[q], mask[q], d[36], dn[35];
    for(unsigned i=0;i<q;++i) mask[i]=log[r[i]];
    for(unsigned k=0;k<count;++k,src+=71,out+=32) {
        for(unsigned j=0;j<71;++j) if(src[j]>4095) return -1;
        if(!src[35]) return -2;
        for(int j=0;j<36;++j) d[j]=log[src[35-j]];
        for(int i=0;i<35;++i) dn[i]=src[70-i];
        const unsigned sc=log[inv[src[35]]];
        for(unsigned i=0;i<q;++i) {
            unsigned w=i<35 ? dn[i] : 0;
            const unsigned last=i<35 ? i : 35;
            for(unsigned j=1;j<=last;++j) w^=exp[d[j]+m[i-j]];
            m[i]=log[exp[sc+log[w]]];
        }
        // T_s=sum R_{j+128s} [z^j]n/d. Decimating T gives every coarser choice.
        for(unsigned i=0;i<32;++i) {
            unsigned t=0;
            const unsigned offset=i*128;
            for(unsigned j=0;j<q-offset;++j) t^=exp[m[j]+mask[j+offset]];
            out[i]=static_cast<u>(t);
        }
    }
    return 0;
}
