// Compare each real unlowered additive map with the extension-field formula.
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cassert>
#include <random>
using W=unsigned long long;
struct Prod{unsigned x,y;W w;};
unsigned lg[4096],ex[8192];
unsigned mul(unsigned x,unsigned y){return x&&y?ex[lg[x]+lg[y]]:0;}
unsigned sqroot(unsigned a){return a?ex[(2048*lg[a])%4095]:0;}
unsigned kap(unsigned t){t*=2;return 2048^t^mul(t,t);}
unsigned product(unsigned x,unsigned y){
    unsigned a=x&4095,b=x>>12,c=y&4095,d=y>>12;
    return (mul(a,c)^mul(2048,mul(b,d))) | ((mul(a,d)^mul(b,c)^mul(b,d))<<12);
}
unsigned cj(unsigned x){return x^(x>>12);}
int main(){
    unsigned z=1;
    for(unsigned i=0;i<4095;i++){
        ex[i]=ex[i+4095]=z;lg[z]=i;
        z<<=1;if(z&4096)z^=0x1053;
    }
    assert(z==1);
    FILE*f=fopen("charts.txt","r");assert(f);
    unsigned a,j,aa,jj,tu,tv;char k;
    std::mt19937_64 g(681204);
    int sites=0;
    while(fscanf(f,"%u %u %c %u %u %u %u",&a,&j,&k,&aa,&jj,&tu,&tv)==7){
        sites++;
        char path[80];sprintf(path,"aligned_terms/%u-%u-%c.txt",a,j,k);
        FILE*tab=fopen(path,"r");assert(tab);
        Prod ts[166];for(auto&p:ts)assert(fscanf(tab,"%u %u %llu",&p.x,&p.y,&p.w)==3);
        fclose(tab);
        unsigned scale=sqroot(kap(aa)^kap(jj));
        assert(scale);
        unsigned t=tu|(tv<<12);
        if(k=='B')t^=ex[4095-lg[scale]];else scale=1;
        for(int i=0;i<102976;i++){
            unsigned h=i<576?1u<<(i/24):unsigned(g()&0xffffff);
            unsigned n=i<576?1u<<(i%24):unsigned(g()&0xffffff);
            unsigned root=sqroot((h&4095)^mul(2048,h>>12))|(sqroot(h>>12)<<12);
            unsigned e=product(scale,product(product(t,root)^cj(root),n)^cj(product(root,n)));
            W dirty=g()&0xffffffffffffULL;
            W ref=dirty^product(h,n)^(W(e)<<24);
            W out=dirty;
            for(auto p:ts)out^=p.w&(0ULL-(std::popcount(p.x&h)&std::popcount(p.y&n)&1));
            if(out!=ref){printf("mismatch at %s row %d\n",path,i);return 1;}
        }
    }
    assert(sites==180);fclose(f);
    printf("{\"maps\":%d,\"basis_per_map\":576,\"random_per_map\":102400,\"total\":%d,\"mismatches\":0}\n",sites,sites*102976);
}
