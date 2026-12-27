// SPDX-License-Identifier: Apache-2.0
#include "screen.cpp"
static inline int pick(int code,int standard,int a,int b,int s,int ref){
    if(!code)return standard;
    --code;return (code&1)^((code>>1)&a)^((code>>2)&b)^((code>>3)&s)^((code>>4)&ref);
}
static inline int div2end(int q,int V,int z,int p,const int* opt){
    int d=2*q+1;
    int ref=z;
    for(int j=12;j<=18;++j){
        int i=j-10;
        int b=d>>(i-1)&1, a=d>>(i-2)&1;
        int c=pick(opt[j-12],z?b:a,a,b,z,ref);
        V=signword(V-(1-2*z)*((d>>i)+c),20-j);
        z=V<0;
        p+= (1-z)<<(18-j);
    }
    return p;
}
static inline int mainend(int d,int u,const int* opt,int *rem){
    int a=(1<<27)+u,h=a/(2*d),v=a-(2*h+1)*d,y=2*h+(v>=0),ref=0;
    for(int j=1;j<=7;++j){
        int s=v<0, hi=(d>>(j-1))&1, low=(d>>std::max(0,j-2))&1;
        if(j==2)ref=s;
        int c=j==1?s:j==2?1-s:j<5?(s==ref?low:hi):j==5?(hi|(s^ref^low)):j==6?hi:(d>>7)&1;
        int pos=j==7;
        c=pick(opt[j-1],c,hi,low,s,ref);
        v=signword(v-(1-2*s)*(((d>>(j+pos))+c)<<pos),10-j);
        y=y*2+(v>=0);
    }
    if(rem)*rem=v;
    return y;
}
static inline int64_t obs(int y,int k,int mode){
    int64_t w=int64_t(y)<<k;
    if(k==0)return w;
    if(mode==2)return w;
    for(int j=0;j<k;j++){
        int r=j&3,g=j>>2,p=(k+3-r)>>2;
        int i=(j&~3)+((j-k)&3);
        if(mode!=1 && p==3 && g>=1){
            if(g==2)continue;
            i-=4;
        }
        w|=int64_t(y>>i&1)<<j;
    }
    return w^((k>>1)&1);
}
EXPORT int variant(int n,const int8_t* k,const int16_t* q,const int32_t* p,const int16_t* rem,
                 const int32_t* corr,const int* opt,const int* codes,int mode,int64_t* w){
    int fail=0;
    for(int i=0;i<n;++i){
        int z=1-(p[i]>>7&1);
        int a=div2end(q[i],rem[i],z,p[i]&~127,opt);
        if(k[i]>=7)a^=codes[k[i]-7];
        int u=a*2+corr[(a+262144)>>7];
        if(u>=524288||u< -524288||(u^a)<0)++fail;
        int y=mainend(2*q[i]+1,u,opt+7,nullptr);
        w[i]=obs(y,k[i],mode);
    }
    return fail;
}

