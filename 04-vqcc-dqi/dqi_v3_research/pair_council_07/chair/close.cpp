// SPDX-License-Identifier: Apache-2.0
// An alternative H parameterization from 62 moments and four nonsingular residue pairs.
// Scalar and quadratic basis changes are exact field calculations, not a gate implementation.
#include <cassert>
#include "project_unit.cpp"
namespace closure {
constexpr int T=62;
struct Row { F d[74]{},n[74]{};int deg=0; };
void add(F *a,const F *b,F w,int len){
    if(w){
        auto t=ex+lg[w];
        for(int i=0;i<len;i++)if(b[i])a[i]^=t[lg[b[i]]];
    }
}
void ax(Row &a,const Row &b,F c,int j=0){
    if(!c)return;
    add(a.d+j,b.d,c,b.deg+1);
    add(a.n+j,b.n,c,b.deg);
    a.deg=std::max(a.deg,b.deg+j);
}
Row up(const Row &a,F c){
    Row b;ax(b,a,c,1);return b;
}
F value(const Row &a,const F *seq,int t){
    F z=t<a.deg ? a.n[t]:0;
    for(int j=0;j<=std::min(t,a.deg);j++)z^=mul(a.d[j],seq[t-j]);
    return z;
}
void change(Row &a,Row &b,F h){
    if(h && a.deg<b.deg){
        Row next=up(a,si[h]);ax(a,b,h);b=next;
    }else{
        ax(a,b,h);b=up(b,1);
    }
}
void toX(Row &a){
    std::reverse(a.d,a.d+a.deg+1);std::reverse(a.n,a.n+a.deg);
}
struct Pair{ F u=0,v=0; };
Pair sum(Pair a,Pair b){return {F(a.u^b.u),F(a.v^b.v)};}
Pair prod(Pair a,Pair b,F w){
    F l=mul(a.u,b.u),h=mul(a.v,b.v);
    return {F(l^mul(w,h)),F(mul(a.u^a.v,b.u^b.v)^l)};
}
Pair divide(Pair a,Pair b,F w){
    Pair c{F(b.u^b.v),b.v};
    Pair e=prod(b,c,w);assert(e.u && !e.v);
    F l=si[e.u];
    return prod(a,{mul(c.u,l),mul(c.v,l)},w);
}
Pair rem(const F *p,int n,F w){
    Pair y;
    for(int j=n;j>=0;j--)y={F(mul(w,y.v)^p[j]),F(y.u^y.v)};
    return y;
}
Pair residual(const Row &r,Pair e,F w){
    return sum(rem(r.n,r.deg-1,w),prod(e,rem(r.d,r.deg,w),w));
}
Row times(const Row &a,F w){
    Row out;ax(out,a,1,2);ax(out,a,1,1);ax(out,a,w);return out;
}
bool ok(const Pair &a){return a.u||a.v;}
int qstep(Row &a,Row &b,Pair e,F w,I *s){
    if(a.deg>b.deg)std::swap(a,b);
    Pair y=residual(a,e,w),z=residual(b,e,w);
    if(!ok(y)){
        if(!ok(z))return 1;
        s[0]++;b=times(b,w);
    }else{
        Pair h=divide(z,y,w);
        if(!ok(h))s[1]++;
        if(a.deg==b.deg && h.v){
            // Cancellation of the X²-leading column. Both row degrees grow by one.
            s[2]++;Row f;
            ax(f,a,w);ax(f,a,1^mul(h.u,si[h.v]),1);ax(f,b,si[h.v],1);
            ax(b,a,h.u);ax(b,a,h.v,1);a=f;
        }else{
            s[3]++;ax(b,a,h.u);ax(b,a,h.v,1);a=times(a,w);
        }
    }
    if(ok(residual(a,e,w))||ok(residual(b,e,w)))return 2;
    return 0;
}
int rank9(const Row &a,const Row &b,const Pair *e,const F *qs){
    // Residues of nine short basis vectors, only when both fitted rows are relevant.
    const int lower=std::min(a.deg,b.deg);
    if(lower<28)return -1;
    F m[8][9]{};int pos=0;
    for(auto r:{&a,&b}){
        for(int power=0;power<=35-r->deg;power++){
            if(pos>=9)return -2;
            for(int i=0;i<4;i++){
                Pair v=residual(*r,e[i],qs[i]);
                for(int j=0;j<power;j++)v=prod(v,{0,1},qs[i]);
                m[i*2][pos]=v.u;m[i*2+1][pos]=v.v;
            }
            pos++;
        }
    }
    if(pos!=9)return -3;
    int rank=0;
    for(int j=0;j<9&&rank<8;j++){
        int i=rank;while(i<8&&!m[i][j])i++;
        if(i==8)continue;
        std::swap(m[i],m[rank]);
        for(i=rank+1;i<8;i++)add(m[i],m[rank],mul(m[i][j],si[m[rank][j]]),9);
        rank++;
    }
    return rank;
}
void leading(const Row &r,F *out,int n){
    F z=si[r.d[r.deg]];
    for(int j=0;j<n;j++){
        F t=j<r.deg?r.n[r.deg-1-j]:0;
        for(int i=1;i<=std::min(j,r.deg);i++)t^=mul(out[j-i],r.d[r.deg-i]);
        out[j]=mul(t,z);
    }
}
void e_to_s(const F *p,F *s){
    for(int j=0;j<8;j++)s[j]=p[7-j];
    s[7]^=s[0];
}
void restore_pair(const F *out,const F *qs,F *restored){
    // Invert the canonical pair without accessing packet, S, k, row history or individual roots.
    Row p;p.deg=35;p.d[35]=1;
    std::copy(out,out+35,p.n);std::copy(out+35,out+70,p.d);
    F head[8]{}; // Compose the four quadratic residues by CRT, linear 8x8 precomputed outside.
    F tmp[8]{};
    for(int j=0;j<4;j++){
        auto v=divide(rem(p.n,34,qs[j]),rem(p.d,35,qs[j]),qs[j]);
        tmp[2*j]=v.u;tmp[2*j+1]=v.v;
    }
    extern F crt_inverse[8][8];
    for(int i=0;i<8;i++)for(int j=0;j<8;j++)head[i]^=mul(crt_inverse[i][j],tmp[j]);
    e_to_s(head,restored);leading(p,restored+8,T);
}
int run(const F *input,const F *qs,F *out,F *packet,F *restored,I *s){
    // input[0..7] is the original S head. input[8..69] is T=weighted S.
    F e[8]{};for(int j=0;j<8;j++)e[7-j]=input[j];e[0]^=input[0];
    Row a,b;a.d[0]=1;b.n[0]=1;b.deg=1;
    const F *seq=input+8;
    for(int i=0;i<T;i++){
        F h=value(a,seq,i);
        if(value(b,seq,i)!=1||a.d[0]!=1||b.d[0])return 3;
        packet[i]=h;
        change(a,b,h);
        if(a.deg+b.deg!=i+2)return 4;
    }
    // A second pass reconstructs the original 62 terms from the packet alone.
    std::copy(e,e+8,packet+T);
    Row r,t;r.d[0]=1;t.n[0]=1;t.deg=1;
    F recovered[70]{};
    for(int i=0;i<T;i++){
        F old=value(r,recovered,i);
        recovered[i]=packet[i]^old;
        change(r,t,packet[i]);
    }
    if(!std::equal(seq,seq+T,recovered))return 5;
    toX(a);toX(b);toX(r);toX(t);
    if(r.deg!=a.deg||t.deg!=b.deg)return 6;
    F header[8]{};e_to_s(packet+T,header);
    if(!std::equal(header,header+8,input))return 7;
    // From here consume just the chart reconstructed from the compact packet.
    Pair rems[4];for(int i=0;i<4;i++)rems[i]=rem(packet+T,7,qs[i]);
    const int rank=rank9(r,t,rems,qs);
    int h=std::min(r.deg,t.deg);
    if(h>31)return 8;
    s[h]++;
    for(int i=0;i<4;i++){
        int rc=qstep(r,t,rems[i],qs[i],s+80+4*i);
        if(rc)return 10+rc;
        if(r.deg+t.deg!=65+2*i)return 13;
    }
    if(r.deg>t.deg)std::swap(r,t);
    int k=r.deg;
    if(k>35||!r.d[k]||!r.d[0])return 14;
    if(rank>=0 && rank!=k-27)return 15;
    if(rank==-1 && k!=h)return 16;
    if(rank<-1)return 17;
    s[32+k]++;s[69+rank]++;
    F scale=si[r.d[k]];
    std::fill(out,out+70,F(0));
    for(int j=0;j<k;j++){out[35-k+j]=mul(scale,r.n[j]);out[70-k+j]=mul(scale,r.d[j]);}
    restore_pair(out,qs,restored);
    if(!std::equal(restored,restored+70,input))return 18;
    return 0;
}
F crt_inverse[8][8]{};
void prepare(const F *qs){
    F m[8][16]{};
    for(int j=0;j<8;j++){
        F v[8]{};v[j]=1;m[j][j+8]=1;
        for(int i=0;i<4;i++){
            Pair y=rem(v,7,qs[i]);m[2*i][j]=y.u;m[2*i+1][j]=y.v;
        }
    }
    for(int j=0;j<8;j++){
        int k=j;while(k<8&&!m[k][j])k++;
        assert(k<8);std::swap(m[k],m[j]);
        F h=si[m[j][j]];
        for(F &x:m[j])x=mul(x,h);
        for(int i=0;i<8;i++)if(i!=j)add(m[i],m[j],m[i][j],16);
    }
    for(int i=0;i<8;i++)std::copy(m[i]+8,m[i]+16,crt_inverse[i]);
}
}
extern "C" __declspec(dllexport) int solve7(int n,const F *input,const F *qs,F *out,F *packet,F *restored,I *stats){
    using namespace closure;
    init();prepare(qs);
    for(int j=0;j<n;j++){
        int code=run(input+70*j,qs,out+70*j,packet+70*j,restored+70*j,stats);
        if(code){stats[96]=j;return code;}
    }
    return 0;
}


extern "C" __declspec(dllexport) int restore7(int n,const F *out,const F *qs,F *restored){
    init();closure::prepare(qs);
    for(int j=0;j<n;j++,out+=70,restored+=70)closure::restore_pair(out,qs,restored);
    return 0;
}
