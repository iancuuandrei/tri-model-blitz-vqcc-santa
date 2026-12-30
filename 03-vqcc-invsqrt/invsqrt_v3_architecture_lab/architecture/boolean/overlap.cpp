// Admission tests for the 9 + 10 digit, one-overlap model.
// Coefficients and phase budget are evaluated off-line, with no division
// by a variable in the emitted correction rule.
#include "../direct/digits.cpp"
using u64=unsigned long long;
extern "C" __declspec(dllexport) void envelope9(const u64*target,const i64*tol,const u64*lut,i64*mins,
                                                int scale,int magbits,int resbits,int dbits,int limit,int mode){
    for(int idx=0;idx<N;idx++){
        int x=idx+1,k=(__builtin_clz(x)-10)/2,n=x<<(2*k);
        if(x<4){k=8;n=x==1?4194301:x==2?1527887:1600561;}
        int d=((int(std::sqrt(n))>>2)|1);
        int g=n-16*d*d;
        int z=2*((4*g+256*d)/d-256)+1;
        int a=8*g-z*d;
        int sign=z<0?-1:1;
        int mz=std::min(std::abs(z)>>(8-magbits),(1<<magbits)-1);
        int ar=(a+512)>>(10-resbits);
        int slot=(((mz<<resbits)+ar)<<dbits)+((d-256)>>(8-dbits));
        int sq=(3*z*z+32*scale)/(64*scale)*scale;
        int oldD=-1000000;
        i64 m=0;
        int base=(a+d)*8;
        auto tab=mins+slot*(2*limit+1);
        for(int t=-limit;t<=limit;t++){
            int K=sq+sign*scale*t;
            int r=base-K;
            if(r< -16*d || r>=16*d){
                tab[t+limit]=-(1LL<<58);continue;
            }
            int S=(z-1)*512;
            for(int j=9;j>=0;j--){
                int sg=r<0?-1:1;
                int v=j>=6?d<<(j-6):(d+(1<<(5-j)))>>(6-j);
                S+=sg*(1<<j);r-=sg*v;
            }
            int D=-S-(r>=0);
            if(D!=oldD){
                int bottom,rem;
                int p=div2(D,d,bottom);
                int U=(2*p+1)^(k==9?3:k==8?1:0);
                int y=quotient(U,d,rem);
                u64 w=observe(y,k);
                u64 e=(w<<28)-target[idx];
                for(int j=0;j<5;j++)e+=lut[256*j+((w>>(8*j))&255)];
                m=tol[idx]-std::abs(i64(e));
                if(U<-(1<<19)||U>=(1<<19)||y<(1<<25)||y>=(1<<26))m=-(1LL<<58);
                oldD=D;
            }
            int b=(~D)>>7;
            int z0=4*(b>>1)+2;
            int chi=(3*z0*z0+2048)>>12;
            int miss=chi-K-r;
            i64 here=(mode && (miss>=32||miss< -32))?-(1LL<<57):m;
            tab[t+limit]=std::min(tab[t+limit],here);
        }
    }
}
