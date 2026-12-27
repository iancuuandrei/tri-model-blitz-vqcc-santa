// SPDX-License-Identifier: Apache-2.0
// New single-place continued fraction over the power series ring of a quadratic.
// Word-level analytic experiment. No external binaries, no simulator or Kaggle APIs.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <array>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <stdexcept>
using namespace std;
using P=vector<int>;
using J=array<int,35>;
constexpr int DEL=2048;
int pow2[8192],lg[4096];
int km(int a,int b){return (!a||!b)?0:pow2[lg[a]+lg[b]];}
int rec(int a){assert(a>0);return pow2[4095-lg[a]];}
int divi(int a,int b){return km(a,rec(b));}
int sq(int a){return km(a,a);}
int trace(int a){int r=0;for(int i=0;i<12;i++,a=sq(a))r^=a;return r;}
int el(int a,int b){return a^(b<<12);}
int lo(int a){return a&4095;}
int hi(int a){return a>>12;}
int lm(int x,int y){
 int a=lo(x),b=hi(x),c=lo(y),d=hi(y),p=km(a,c);
 return el(p^km(DEL,km(b,d)),km(a^b,c^d)^p);
}
int inv0(int x){
 if(!x)return 0;
 int a=lo(x),b=hi(x),n=rec(km(a,a^b)^km(DEL,sq(b)));
 return el(km(a^b,n),km(b,n));
}
int frob(int x,int s){for(;s--;x=lm(x,x)){}return x;}
void trim(P& a){while(a.size()&&a.back()==0)a.pop_back();}
int at(const P& a,int k){return k>=int(a.size())?0:a[k];}
P add(P a,const P& b){a.resize(max(a.size(),b.size()));for(size_t i=0;i<b.size();i++)a[i]^=b[i];trim(a);return a;}
P mul(const P& a,const P& b) {
 if(a.empty()||b.empty())return {};
 P c(a.size()+b.size()-1);
 for(unsigned i=0;i<a.size();i++)for(unsigned j=0;j<b.size();j++)c[i+j]^=km(a[i],b[j]);
 trim(c);return c;
}
pair<P,P> qr(P a,const P& b) {
 assert(!b.empty());P c;
 if(a.size()>=b.size())c.resize(a.size()+1-b.size());
 while(a.size()>=b.size()){
   int d=(int)a.size()-(int)b.size(),u=divi(a.back(),b.back());
   c[d]=u;for(int i=0;i<int(b.size());i++)a[i+d]^=km(b[i],u);
   trim(a);
 }
 return {c,a};
}
P mod(const P& a,const P& b){return qr(a,b).second;}
P mon(P a){if(!a.empty()){int u=rec(a.back());for(auto& x:a)x=km(x,u);}return a;}
P deriv(const P& a){P r(a.size());for(int i=1;i<(int)a.size();i+=2)r[i-1]=a[i];trim(r);return r;}
int ev(const P& a,int x){int c=0;for(auto i=a.rbegin();i!=a.rend();i++)c=km(c,x)^*i;return c;}
const P q={DEL,1,1};
P alt(int i){int z=2*(i+1);int c=DEL^sq(z)^z;assert(trace(c)==1&&c!=DEL);return {c,1,1};}
P U={1};
int Uev[4096];
int evalq(const P& a){int r=0;for(auto i=a.rbegin();i!=a.rend();i++)r=lm(4096,r)^*i;return r;}
void init(){
 int x=1;bool seen[4096]={};
 for(int i=0;i<4095;i++){assert(x&&!seen[x]);seen[x]=true;pow2[i]=pow2[i+4095]=x;lg[x]=i;
   x=(x<<1)^((x&2048)?0x1053:0);}
 assert(x==1&&trace(DEL)==1);
 for(int j=0;j<35;j++)U=mul(U,q);
 for(int i=1;i<4096;i++){Uev[i]=ev(U,i);assert(Uev[i]);}
}
J geometry(const P& S){
 // G = polynomial part U(X)*sum_(i=1..70) S_i X^-i.
 // Set X=theta+t+t^2+t^4+... so q(X)=t. This whole map is binary linear.
 J v{};
 for(int i=69;i>=0;i--){
   int g=0;for(int j=1;i+j<=70;j++)g^=km(S[j-1],U[i+j]);
   for(int k=34;k>=0;k--){
     v[k]=lm(4096,v[k]);
     for(int d=1;d<=k;d*=2)v[k]^=v[k-d];
   }
   v[0]^=g;
 }
 return v;
}
struct Price{long long scales=0,cross=0,self=0,linear=0;};
void reciprocal(J& a,int p,int m,Price& h){
 // inv0(a0) on the first word. The rest is an involution even at a0=0.
 // Unit group has exponent dividing 2^ceil(log2(m)).
 int u=a[p]=inv0(a[p]);if(!u)u=1;
 for(int k=1;k<m;k++){a[p+k]=lm(a[p+k],u);h.scales++;}
 for(int step=1;(1<<step)<m;step*=2){
    // U -> U^(1+2^step) with implicit constant 1, in descending order.
    int d=1<<step;
    for(int k=m-1;k>=d;k--)
      for(int i=1;i*d<=k;i++){
        int j=k-d*i;
        a[p+k]^=lm(frob(a[p+i],step),j?a[p+j]:1);
        if(!j)h.linear++;else if(i==j)h.self++;else h.cross++;
      }
 }
 for(int k=1;k<m;k++){a[p+k]=lm(a[p+k],u);h.scales++;}
}
void shear(J& a,int p,int m){for(int d=1;d<m;d*=2)a[p+d]^=hi(a[p]);}
bool strip(J& a,Price& h){
 bool ok=true;
 for(int i=0;i<35;i++){
    if(a[i]==0&&any_of(a.begin()+i+1,a.end(),[](int x){return x!=0;}))ok=false;
    reciprocal(a,i,35-i,h);shear(a,i,35-i);
 }
 return ok;
}
void restore(J& a){Price h;for(int i=34;i>=0;i--){shear(a,i,35-i);reciprocal(a,i,35-i,h);}}
pair<P,P> synth(const J& h,int t,bool fresh){
 P n,d={1};
 for(int i=34-((35-t)&1);i>=0;i--){
    auto m=(!h[i]&&fresh)?alt(i):q;
    P next=add(mul(n,m),mul(d,{lo(h[i]),hi(h[i])}));
    n=d;d=next;
 }
 return {n,d};
}
bool unsynth(P n,P d,const J& h,int t){
 for(int i=0;i<35-((35-t)&1);i++){
   int u=evalq(n),v=evalq(d);
   if(!u&&!v)return false;
   int x=lm(inv0(u),v);
   if(x!=h[i])return false;
   auto r=qr(add(d,mul(n,{lo(x),hi(x)})),x?q:alt(i));
   if(!r.second.empty())return false;
   d=n;n=r.first;
 }
 return n.empty()&&d==P{1};
}
long long modular_products=0,modular_squares=0;
P convert(const P& n,const P& d) {
 // On every actual root a, w(a)=n(a)/D'(a), even with repeated nonbase roots.
 // Exponent chain 1,2,3,5,10,11 for 2^k-1.
 auto product=[&](P x,P y){modular_products++;return mod(mul(x,y),d);};
 auto raise=[&](P a,int k){while(k--){modular_squares++;P x(2*a.size());for(size_t i=0;i<a.size();i++)x[2*i]=sq(a[i]);trim(x);a=mod(x,d);}return a;};
 P a=deriv(d);
 P a2=product(raise(a,1),a),a3=product(raise(a2,1),a),a5=product(raise(a3,2),a2);
 P a10=product(raise(a5,5),a5),a11=product(raise(a10,1),a);
 return product(n,raise(a11,1));
}
P bm(const P& s,long long& count){
 P c(71),b(71);c[0]=b[0]=1;int l=0,m=1,z=1;
 for(int i=0;i<70;i++){
    int e=s[i];
    for(int j=1;j<=l;j++){e^=km(c[j],s[i-j]);count++;}
    if(!e){m++;continue;}
    P t=c;int u=divi(e,z);
    for(int j=0;j+m<=70;j++)if(b[j]){c[j+m]^=km(u,b[j]);count++;}
    if(2*l<=i){l=i+1-l;b=t;z=e;m=1;}else m++;
 }
 c.resize(l+1);reverse(c.begin(),c.end());return c;
}
int main(int argc,char** argv){
 init();int reps=argc==2?atoi(argv[1]):12;
 mt19937 gen(5401187);Price h,h0;
 int roundtrip=0,success=0,badpole=0,common=0,plainfail=0,neg=0,forney=0,parity=0,cases=0;
 long long bmc=0;
 for(int j=0;j<1024;j++){
    J a;for(auto& x:a)x=gen()%16777216;
    if(j%2==0)a[j%35]=0;if(j==0)a.fill(0);
    J b=a;Price trial;strip(b,trial);restore(b);assert(a==b);roundtrip++;
 }
 puts("weight,accepted,pole_events,base_noninvertible_steps,repeated_padding_singular,field_points");
 for(int t=0;t<=35;t++){
    int ok=0,bad0=0,bad1=0,bad2=0;
    for(int j=0;j<reps;j++){
       P s(70),err(4096),L={1};
       for(int r=0;r<t;r++){
          int x=1+gen()%4095;while(err[x])x=1+gen()%4095;
          int y=err[x]=1+gen()%4095;L=mul(L,{x,1});
          for(auto& c:s){y=km(y,x);c^=y;}
       }
       cases++;
       assert(bm(s,bmc)==L);
       auto a=geometry(s);J heads=a;Price z;
       bool passed=strip(heads,z);h=z;
       auto b=heads;restore(b);assert(a==b);
       if(!passed){badpole++;bad0++;continue;}
       int support=35;while(support>0&&!heads[support-1])support--;
       assert(support==t);
       auto [n,d]=synth(heads,t,true);auto base=synth(heads,t,false);
       assert(unsynth(n,d,heads,t));
       if(!unsynth(base.first,base.second,heads,t)){bad1++;plainfail++;}
       if(!evalq(base.second)&&!evalq(deriv(base.second))){bad2++;common++;}
       assert(mod(d,L).empty()&&d.size()==1u+t+2*((35-t)/2));
       P O;
       for(int x=1;x<4096;x++)if(err[x])O=add(O,mul(qr(L,{x,1}).first,{km(err[x],km(x,Uev[x]))}));
       assert(mul(n,L)==mul(d,O));
       P w=convert(n,d);int p=0,expected=0;bool negseen=false;
       for(int x=1;x<4096;x++){
          int got=ev(d,x)==0?divi(ev(w,x),km(x,Uev[x])):0;
          assert(got==err[x]);forney++;
          auto mask=gen()%4096;
          p^=__builtin_parity(got&mask);expected^=__builtin_parity(err[x]&mask);
          if(got&&(ev(w,x)!=got))negseen=true;
       }
       assert(p==expected);parity++;
       neg+=negseen;
       success++;ok++;
    }
    printf("%d,%d,%d,%d,%d,%d\n",t,ok,bad0,bad1,bad2,ok*4095);
 }
 fprintf(stderr,"samples=%d accepted=%d exceptional=%d unconstrained_roundtrip=%d loopback_failure_without_distinct_padding=%d repeated_factor=%d BM_variable_multiplications=%lld\n",cases,success,badpole,roundtrip,plainfail,common,bmc);
 fprintf(stderr,"per_extract scales=%lld off_diagonal=%lld diagonal=%lld linear=%lld powers=35 inverses\n",h.scales,h.cross,h.self,h.linear);
 fprintf(stderr,"forney_checks=%d parity_checks=%d denominator_negative_control_rejected=%d poly_products=%lld poly_squares=%lld\n",forney,parity,neg,modular_products,modular_squares);
 assert(modular_products==6*success&&modular_squares==11*success);
}