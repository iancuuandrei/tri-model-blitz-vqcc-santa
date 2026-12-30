// Offline minimax screening on integer phase ticks. No floating reference.
#include "../direct/digits.cpp"
using u64=unsigned long long;
extern "C" __declspec(dllexport) void envelope(const u64*target,const i64*tol,const u64*lut,i64*mins){
    for(int idx=0;idx<N;idx++){
        int x=idx+1,k=(__builtin_clz(x)-10)/2,n=x<<(2*k);
        if(x<4){k=8;n=x==1?4194301:x==2?1527887:1600561;}
        int d=((int(std::sqrt(n))>>2)|1);
        int g=n-16*d*d;
        int z=2*((32*g+2048*d)/d-2048)+1;
        int sign=z<0?-1:1;
        int slot=std::min(std::abs(z)>>5,63)*8+((d>>5)&7);
        int sq=3*z*z+2048;
        int old=-1,oldD=0;
        i64 m=0;
        int base=g*64-(z-7)*d;
        for(int t=0;t<=88;t++){
            int K=(sq-sign*(t<<10))>>12;
            if(K!=old){
                int r=base-K;
                int S=(z-7)*64;
                for(int j=8;j>=0;j--){
                    int a=r<0?-1:1;
                    int v=j>=6?d<<(j-6):(d+(1<<(5-j)))>>(6-j);
                    S+=a*(1<<j);r-=a*v;
                }
                int D=-S-(r>=0);
                if(D!=oldD || old==-1){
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
                old=K;
            }
            auto &a=mins[slot*89+t];
            a=std::min(a,m);
        }
    }
}
