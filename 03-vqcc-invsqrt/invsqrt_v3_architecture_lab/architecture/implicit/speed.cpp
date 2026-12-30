// Only div2, quotient, observe are reused. The new divider is below.
#include "../direct/digits.cpp"
inline int adjust(int P,int d,int b,int q,int mode){
    i64 p=std::abs(P),dd=d;
    if(b) p=(std::min(p>>(17-b),(1LL<<b)-1)*2+1)<<(16-b);
    if(q<8)dd=((d>>(8-q))*2+1)<<(7-q);
    i64 quad=3LL*P*P,cube=5*p*p*p;
    int sign=P<0?-1:1;
    if(mode==0)return int((quad*(dd<<17)-sign*cube+(dd<<40))/(dd<<41));
    if(mode>=3){
        int e=mode-2;
        i64 u=((cube<<e)+(dd<<40))/(dd<<41);
        return int((quad+(1<<23)-sign*(u<<(24-e)))>>24);
    }
    int sq=(quad+(1<<23))>>24;
    return sq-(mode==1?sign*int((cube+(dd<<40))/(dd<<41)):0);
}
extern "C" __declspec(dllexport) void shifted(int n,const int *xs,int l,int b,int q,int mode,int f,i64 *w,int *out,int *stats){
    int h=1<<(18-l),bias=512-h;
    for(int idx=0;idx<n;idx++){
        int x=xs?xs[idx]:idx+1;
        int k=(__builtin_clz(x)-10)/2;
        int nrm=x<<(2*k);
        if(x<4){k=8;nrm=x==1?4194301:x==2?1527887:1600561;}
        int d=((int(std::sqrt(nrm))>>2)|1);
        int g=nrm-16*d*d;
        // Folding the exact linear prefix only for this batch screen.
        int P=(2*((g*4096 + d*(2*h)*(1<<l))/(d*(2*h))-(1<<l))+1)*h;
        int K=adjust(P,d,b,q,mode);
        int r=g*64-(P-bias)/64*d-K;
        stats[0]+=r < -8*d || r>=8*d;
        if(f<6)r=(r+(1<<(5-f)))>>(6-f);
        int S=P-bias,base=r;
        for(int j=8;j>=0;j--){
            int a=r<0?-1:1,z=12-f-j;
            int v=z<=0?d<<(-z):(d+(1<<(z-1)))>>z;
            S+=a*(1<<j);r-=a*v;
        }
        int D=-S-(r>=0),bottom,rem;
        int p=div2(D,d,bottom);
        int U=(2*p+1)^(k==9?3:k==8?1:0);
        int y=quotient(U,d,rem);
        stats[1]+=U<-(1<<19)||U>=(1<<19)||y<(1<<25)||y>=(1<<26);
        w[idx]=observe(y,k);
        if(out){auto a=out+6*idx;a[0]=D;a[1]=P;a[2]=K;a[3]=P-bias;a[4]=base;a[5]=r;}
    }
}

