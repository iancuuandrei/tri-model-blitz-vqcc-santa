// Exact GF2 truth-space checks. Inputs in all families vanish at zero.
// Free affine offsets do not affect a product modulo available signals.
// Only integer registers, no circuit serialization, no worker threads.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cassert>
using U=uint64_t;
struct Space {
    U piv[64] = {}; int dim=0;
    U reduce(U x) const {
        for(int i=63;i>=0;i--) if(((x>>i)&1) && piv[i])x^=piv[i];
        return x;
    }
    bool add(U x) {
        while(x) {
            int k=63-__builtin_clzll(x);
            if(!piv[k]) {piv[k]=x;dim++;return true;}
            x^=piv[k];
        }
        return false;
    }
};
static U vec[1<<16];
static void span(const U* B,int n){
    vec[0]=0;
    for(int i=0;i<n;++i) for(int j=0;j<(1<<i);++j)vec[(1<<i)+j]=vec[j]^B[i];
}
static int check_inv(U* B,U* F){
    Space V;
    for(int i=0;i<15;i++)V.add(B[i]);
    assert(V.dim==15);
    Space whole=V;
    for(int i=0;i<6;i++)whole.add(F[i]);
    assert(whole.dim==21);
    span(B,15);
    int ok=0;
    for(int i=1;i<32768;i++){
        Space a=V;
        for(int j=0;j<15;j++)a.add(vec[i]&B[j]);
        const int base=a.dim;
        for(int j=0;j<6;j++)a.add(F[j]);
        ok+=a.dim<base+6;
    }
    return ok;
}
// For a fixed two-gate prefix, V must contain *every* gate as soon as its
// dimension reaches 6+5. Close the available space under all ANDs inside V.
static int check8(U* B,U* F, int depth){
    Space V;
    for(int j=0;j<8;j++)V.add(B[j]);
    if(V.dim!=8)return -1;
    for(int j=0;j<3;j++)V.add(F[j]);
    assert(V.dim==11);
    U elems[16]={};
    for(int j=0;j<8;++j)elems[j]=B[j];
    int p=8;
    Space now;
    for(int j=0;j<p;++j)now.add(elems[j]);
    for(;;){
        int n=p; span(elems,n);
        for(int b=1;b<(1<<n);++b){
            // Solve (vec[b] & y) modulo V for y in the current space,
            // keeping an actual product in the second coordinate.
            U piv[64]={},img[64]={};
            for(int j=0;j<n;++j){
                U r=vec[b]&elems[j],a=V.reduce(r);
                while(a){
                    int q=63-__builtin_clzll(a);
                    if(!piv[q]){piv[q]=a;img[q]=r;break;}
                    a^=piv[q];r^=img[q];
                }
                if(!a && now.add(r)){
                    elems[p++]=r;
                    if(p==11)return p;
                }
            }
        }
        if(n==p)return p;
    }
}
int main(int argc,char**argv){
    assert(argc==2); FILE* f=std::fopen(argv[1],"r"); assert(f);
    unsigned long long x=0;
    auto readword=[&]()->U{int m=std::fscanf(f,"%llx",&x);assert(m==1);return x;};
    U B[15],F[6];
    int count=(int)readword(),hit=0;
    for(int h=0;h<count;++h){
        for(auto&v:B)v=readword();
        for(auto&v:F)v=readword();
        int a=check_inv(B,F);hit+=a;if(a)std::printf("fiber %d %d\n",h,a);
    }
    std::printf("inverse_spaces %d lefts %d hits %d\n",count,count*32767,hit);
    for(int j=0;j<6;++j)B[j]=readword();
    for(int j=0;j<3;++j)F[j]=readword();
    int orbits=(int)readword();
    int totals[13]={};
    for(int k=0;k<orbits;++k){
        B[6]=readword();
        span(B,7);
        U control[128];for(int i=0;i<128;i++)control[i]=vec[i];
        for(int i=1;i<128;i++)for(int j=i+1;j<128;j++)if((i^j)>j){
            B[7]=control[i]&control[j];
            ++totals[check8(B,F,0)+1];
        }
        std::fflush(stdout);
    }
    std::printf("orbits %d dependent %d dim8 %d dim9 %d dim10 %d dim11 %d\n",
        orbits,totals[0],totals[9],totals[10],totals[11],totals[12]);
    std::fclose(f);return (hit||totals[12])?1:0;
}
