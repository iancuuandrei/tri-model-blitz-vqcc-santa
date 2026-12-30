#include <algorithm>
#include <cmath>
#include <cstdint>
using i64=long long;
constexpr int N=3133452;
inline int trim(int x,int w){return ((x+(1<<(w-1)))&((1<<w)-1))-(1<<(w-1));}
inline int cub(int s,int d,int b,int q){
    if (!s||!b) return 0;
    int j=18-b;
    i64 m=std::min(abs(s)>>j,(1<<(b-1))-1);
    i64 t=(2*m+1)<<(j-1);
    i64 div=(d>>(8-q))*(1<<(8-q))+(1<<(7-q));
    return (s<0?-1:1)*((t*t*t+div*(1LL<<39))/(div<<40));
}
inline int div2(int D,int d,int &bottom){
    int r=2*D,p=-(r<0),old=0;
    for(int i=8;i>=-9;i--){
        int s=r<0,v;
        if(i>=0)v=d<<(i+1);
        else if(i==-1)v=2*((d>>1)+s);
        else if(i==-2){v=2*((d>>2)+((d>>1)&1));old=s;}
        else {
            int j=-i-1;
            if(i==-3)r+=old^((d>>1)&1);
            v=(d>>j)+((d>>(j-2+s))&1);
        }
        r=trim(r+(2*s-1)*v,i+11);
        p=2*p+(r>=0);
    }
    bottom=r&1;
    return p;
}
inline int quotient(int u,int d,int &r){
    int v=(1<<27)+u,y=2*(v/(2*d));
    v-=(y+1)*d;y+=v>=0;
    int old=0;
    for(int i=1;i<=7;i++){
        int s=v<0;
        if(i==2)old=s;
        int j=(i==3 && old==s)?i-2:i-1;
        int c=i==1?s:i==2?1-s:i==7?((d>>7)&1):((d>>j)&1);
        int p=i==7;
        v=trim(v-(1-2*s)*(((d>>(i+p))+c)<<p),10-i);
        y=2*y+(v>=0);
    }
    r=v;return y;
}
inline i64 observe(int y,int k){
    i64 w=i64(y)<<k;
    for(int j=0;j<k;j++)
        w|=((y>>((j&~3)+((j-k)&3)))&1)<<j;
    for(int j=0;j<2;j++) if(((k+3-j)>>2)==3) {
        for(int g:{4,8}) w=(w&~(1LL<<(g+j)))|(((y>>((j-k)&3))&1)<<(g+j));
    }
    int kc=std::min(k,7);return (w&~1LL)|((y^kc^(kc>>1))&1);
}
extern "C" __declspec(dllexport) void go(int n,int *xs,int *params,i64 *w,int *out,int *wraps) {
    // All division and phase decisions use integer arithmetic.
    const int f=params[0],b=params[1],q=params[2],inject=params[3],extra=params[4],mode=params[5],track=params[6];
    for(int i=0;i<18;i++)wraps[i]=0;
    for(int idx=0;idx<n;idx++){
        int x=xs?xs[idx]:idx+1;
        int k=(__builtin_clz(x)-10)/2;
        int nrm=x<<(2*k);
        if(x<4){k=8;nrm=x==1?4194301:x==2?1527887:1600561;}
        int d=((int(std::sqrt(nrm))>>2)|1); // floor(sqrt(n)/8)*2+1
        int g=nrm-16*d*d;
        int s=0,r=g*(1<<f),prev=0,anchor=0;
        for(int j=5;j>=-12;j--){
            int a=r<0?-1:1,t=s+a*(1<<(j+12));
            int h1=30-f; i64 rnd=1LL<<(h1-1);
            i64 dif=3LL*t*t-3LL*s*s;
            int dt=mode==0?((3LL*t*t+rnd)>>h1)-((3LL*s*s+rnd)>>h1):((dif+rnd)>>h1);
            int i=j+f;
            int step=i>=0?(d<<i):((d+(1<<(-i-1)))>>(-i));
            int ch=mode==2?(int)((a*i64(d)*(1LL<<(30+j))+dif+rnd)>>h1):dt+a*step;
            if (j==params[10]) anchor=t;
            if (j<params[10]){
                int bits=params[11],v=17-bits;
                int slope=((3*anchor+(1<<(v-1)))>>v)+(params[12]?0:(d<<bits));
                int z=bits-j-f;
                int ord=z<=0?slope*(1<<(-z)):(slope+(1<<(z-1)))>>z;
                ch=a*(ord+(params[12]?step:0));
            }
            if (b && j>=inject && (track || j==inject)){
                int w=cub(t,d,b,q);
                ch+=(w-prev)*(1<<(f-5));prev=w;
            }
            r-=ch;
            int width=j+10+f+extra;
            int rr=trim(r,width);
            wraps[5-j]+=rr!=r;r=rr;
            s=t;
        }
        int D=-s-(r>=0),bottom;
        int p=div2(D,d,bottom);
        int code=k==9?params[8]:k==8?params[7]:0;
        int lsb=1;
        switch(params[9]){
            case 1:lsb=bottom;break;
            case 2:lsb=0;break;
            case 3:lsb=bottom^1;break;
        }
        int U=(2*p+lsb)^code;
        int rem=0,y=quotient(U,d,rem);
        w[idx]=observe(y,k);
        if(out) {
            auto a=out+9*idx;
            a[0]=k;a[1]=d/2;a[2]=D;a[3]=p;a[4]=U;a[5]=y;a[6]=rem;a[7]=bottom;a[8]=r;
        }
    }
}
