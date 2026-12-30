// SPDX-License-Identifier: Apache-2.0
#define main screen
#include "../research/wildgrid.cc"
#undef main
#include <string>
struct Design{
 int lo1,lo2;unsigned dref[11],pref[7];
};
struct Out {
 U W0,W1;
 I s0,s1;
 int u;
 unsigned char q,k;signed char oct,pad;
};
static_assert(sizeof(Out)==40);
U phaseword(int q,int u,int k,int&y,int&v){
 int d=q*2+1;
 int a=(1<<27)+u,kk=a/(2*d);v=a-(2*kk+1)*d;
 y=kk*2+(v>=0);int ref=0;
 for(int j=1;j<=7;j++){
    int s=v<0;if(j==2)ref=s;
    int a=d>>(j-1)&1,b=d>>max(0,j-2)&1;
    int c=j==1?s:j==2?1-s:j==3?(s==ref?b:a):j<7?a:(d>>7)&1;
    int p=j==7;
    v=sx(v+(s*2-1)*(((d>>(j+p))+c)<<p),10-j);y=2*y+(v>=0);
 }
 U w=U(y)<<k;
 for(int j=0;j<k;j++){
    int p=(j&~3)+((j-k)&3);
    if(k==9&&j==4)p=3;
    if(k==9&&j==8)p=23;
    w|=U((y>>p)&1)<<j;
 }
 int z=min(k,7);return (w&~1ULL)|((y^z^(z>>1))&1);
}
inline I bound(U w,const State&u,const Ref&rr){
 U v0=(U(u.oct)<<61)+(w<<28)+price[0][w&255]+price[1][w>>8&255]+price[2][w>>16&255]+price[3][w>>24&255]+price[4][(w>>32)&1];
 return I(rr.a)-abs(I(v0-rr.t));
}
struct Trace{
 unsigned D1[11],P2[7];int d;
};
inline int front(const Design&cfg,const State&u,int x,Trace&z,int flip=0){
 int r=u.root,t=1-(r>>1&1);
 int v=u.v+((((r>>1)^(r>>3))&1)<<1)+(((r>>1)^(r>>2))&1);
 int D=-((r>>6)&1)*64+(~r&63);
 for(int j=7;j<=17;j++){
    int s=v<0,p=j-4;
    int a=r>>(p-1)&1,b=r>>(p-2)&1;
    // The highest 7 bits of D have a complemented top sign.
    // Store low-to-high in the same order as the literal prefix in DIV1.
    unsigned f=(u.q&127)|((unsigned(D)&((1u<<j)-1))<<7)|(unsigned(u.k)<<(j+7))|(1u<<(j+11));
    z.D1[j-7]=f;
    int direct=(cfg.lo1>>(j-7))&1;
    int control=(s^t)^__builtin_parity(f&cfg.dref[j-7])^(flip==j);
    int c=direct? a^__builtin_parity(f&cfg.dref[j-7])^(flip==j) : (control?a:b);
    v=sx(v+(s*2-1)*((r>>p)+c),20-j);
    D=2*D+(v<0);
 }
 D=x==4?u.D:(D^max(0,int(u.k)-7));z.d=D;
 int d=2*u.q+1,P=-(D<0),s=0;
 v=D*2;
 for(int j=1;j<=11;j++){
   s=(v<0);
   int a=j<=9?d<<(10-j):j==10?2*(u.q+s):2*((d>>2)+(u.q&1));
   v=sx(v+(2*s-1)*a,20-j);P=2*P+(v>=0);
 }
 v+=s^(u.q&1);
 for(int j=12;j<=18;j++){
    int s=v<0,t=j-10,d=2*u.q+1;
    int a=d>>(t-1)&1,b=d>>(t-2)&1;
    unsigned f=(u.q&127)|((unsigned(P)&((1u<<j)-1))<<7)|(unsigned(min(7,int(u.k)))<<(j+7))|(1u<<(j+10));
    z.P2[j-12]=f;
    int shift=__builtin_parity(f&cfg.pref[j-12])^(flip==j+20);
    int c=(cfg.lo2>>(j-12)&1)?a^shift:((s^shift)?a:b);
    v=sx(v+(2*s-1)*((d>>t)+c),20-j);
    P=2*P+(v>=0);
 }
 return P;
}
inline Out result(int P,const State&u,const Ref&rr,bool&bad){
    int a=2*P+H[(P>>7)+2048];int y=0,v=0;
    U w0=phaseword(u.q,a,u.k,y,v);bad=(y>>25)!=1;
    U w1=phaseword(u.q,a^1,u.k,y,v);
    bad|=(a^P)<0||a< -524288||a>524287||P==253056||P==253057||P==253184||P==253312||(y>>25)!=1;
    return {w0,w1,bound(w0,u,rr),bound(w1,u,rr),a,u.q,u.k,u.oct,0};
}
struct Small{int x,P,d;unsigned toggle;Out out;};
static_assert(sizeof(Small)==56);
struct List{
 Design c;int flip=0,id=0,n=0,broken=0,miss=0,orig=0,diffs=0;
 FILE*fo;
};
