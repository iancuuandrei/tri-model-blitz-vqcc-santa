// SPDX-License-Identifier: Apache-2.0
// Independent packed evaluator for the exact unitary KMX subset in gates.py.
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
API int run(int first,int n,const Op* prog,int count,const u64* angles,int nangles,u64* out){
    constexpr int batch=64*WORDS;
    if((first-1)%64)return -40;
    Bits st[35],orig[22];
    u64 ls[6]={};
    for(int j=0;j<6;j++)for(int k=0;k<64;k++)if(((k+1)>>j)&1)ls[j]|=u64(1)<<k;
    for(int i=0;i<n;i+=batch){
        int size=std::min(n-i,batch);
        u64 ph[batch]={};
        for(int p=0;p<22;p++)for(int w=0;w<WORDS;w++){
            unsigned base=first+i+64*w;
            // Each packed word starts at 1 mod 64, so the final lane needs
            // the next multiple of 64 for the bits above the low six.
            orig[p].d[w]=(p<6)?ls[p]:(((u64(0)-((base>>p)&1))>>1)|(u64(((base+63)>>p)&1)<<63));
        }
        memcpy(st,orig,sizeof orig);
        memset(st+22,0,sizeof(Bits)*13);
        int angle=0;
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
                default:return -42;
            }
        }
        if(angle!=nangles)return -43;
        // The inverse also restores the padded lanes, independently of legality.
        for(int q=0;q<35;q++)for(int w=0;w<WORDS;w++)
            if(st[q].d[w]!=(q<22?orig[q].d[w]:0)) return -q-1;
        memcpy(out+i,ph,sizeof(u64)*size);
    }
    return 0;
}
