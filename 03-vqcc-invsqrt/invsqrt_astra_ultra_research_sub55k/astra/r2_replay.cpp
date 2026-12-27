// SPDX-License-Identifier: Apache-2.0
// Independent packed evaluator for the cut KMX stream and exactly checked HMR-CZ pairs.
// One CPU thread, integer arithmetic throughout, 4096 simulated inputs per pass.
#include <cstdint>
#include <cstring>
#include <algorithm>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
namespace {
using u64=uint64_t;
struct Op{uint8_t kind,a,b,c;};
constexpr int WORDS=64;
struct alignas(64) Bits {u64 d[WORDS];};
void x(Bits& a) {for(int i=0;i<WORDS;i++)a.d[i]=~a.d[i];}
void cnot(const Bits& __restrict a,Bits& __restrict b) {for(int i=0;i<WORDS;i++)b.d[i]^=a.d[i];}
void ccnot(const Bits& __restrict a,const Bits& __restrict b,Bits& __restrict c) {for(int i=0;i<WORDS;i++)c.d[i]^=a.d[i]&b.d[i];}
void cswap(const Bits& __restrict a,Bits& __restrict b,Bits& __restrict c){
    for(int i=0;i<WORDS;i++){u64 h=a.d[i]&(b.d[i]^c.d[i]);b.d[i]^=h;c.d[i]^=h;}
}
}
API int run(const u64* in,int n,const Op* prog,int count,const u64* angles,int nangles,u64* out){
    constexpr int batch=64*WORDS;
    
    Bits st[35],orig[35];
    for(int i=0;i<n;i+=batch){
        int size=std::min(n-i,batch);
        u64 ph[batch]={};
        memset(orig,0,sizeof orig);
        for(int p=0;p<35;p++)for(int k=0;k<size;k++)orig[p].d[k/64]|=((in[i+k]>>p)&1)<<(k%64);
        memcpy(st,orig,sizeof orig);        int angle=0;
        for(int j=0;j<count;j++){
            Op op=prog[j];
            switch(op.kind){
                case 0:x(st[op.a]);break;
                case 1:cnot(st[op.a],st[op.b]);break;
                case 2:ccnot(st[op.a],st[op.b],st[op.c]);break;
                case 3:cswap(st[op.a],st[op.b],st[op.c]);break;
                case 4:{
                    if(angle>=nangles)return -41;
                    auto turns=angles[angle++];
                    for(int w=0;w<WORDS;w++){
                        auto v=st[op.a].d[w];
                        for(int k=0;k<64;k++)ph[w*64+k]+=turns*((v>>k)&1);
                    }
                    break;
                }
                case 5:{
                    // If the measured value equals a*b, every possible measurement
                    // phase (-1)^(m*t) is exactly canceled by CZ(a,b) if m.
                    for(int w=0;w<WORDS;w++){
                        const auto diff=(st[op.a].d[w]&st[op.b].d[w])^st[op.c].d[w];
                        if(diff && w*64<size){
                            int nbits=std::min(64,size-w*64);
                            if(nbits==64 || (diff&((u64(1)<<nbits)-1)))return -44;
                        }
                        st[op.c].d[w]=0;
                    }
                    break;
                }
                default:return -42;
            }
        }
        if(angle!=nangles)return -43;
        // The inverse also restores the padded lanes, independently of legality.
        for(int q=0;q<35;q++)for(int w=0;w<WORDS;w++)
            if(st[q].d[w]!=orig[q].d[w]) return -q-1;
        memcpy(out+i,ph,sizeof(u64)*size);
    }
    return 0;
}

