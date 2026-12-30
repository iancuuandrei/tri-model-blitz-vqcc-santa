// SPDX-License-Identifier: Apache-2.0
// Algebraic reference and exact serialization. No classical branching here is priced as a gate.
#include "anchors.cpp"
#include <cstdint>
#include <cstring>
#include <cassert>
namespace bin_tree {
using U=std::uint32_t;
using Wide=std::uint64_t;
struct Big {
    static constexpr int words=14;
    U a[words]{};
    Big(U x=0){a[0]=x;}
    bool operator<(const Big &b)const{
        for(int i=words-1;i>=0;i--)if(a[i]!=b.a[i])return a[i]<b.a[i];
        return false;
    }
    void add(const Big &b){
        Wide c=0;
        for(int i=0;i<words;i++){c+=Wide(a[i])+b.a[i];a[i]=U(c);c>>=32;}
        assert(!c);
    }
    void sub(const Big &b){
        Wide c=0;
        for(int i=0;i<words;i++){Wide t=Wide(b.a[i])+c;c=Wide(a[i])<t;a[i]-=U(t);}
        assert(!c);
    }
    void times(U x){
        Wide c=0;
        for(int i=0;i<words;i++){c+=Wide(a[i])*x;a[i]=U(c);c>>=32;}
        assert(!c);
    }
    U divrem(U x){
        Wide c=0;
        for(int i=words-1;i>=0;i--){
            c=(c<<32)|a[i];a[i]=U(c/x);c%=x;
        }
        return U(c);
    }
    int bit(int i)const{return (a[i>>5]>>(i&31))&1;}
    void push(U v,int len){times(1u<<len);a[0]|=v;}
};
Big binom[4097][36],start[13][36],stop[13][36];
F dual[12][12];
F trace(F x){
    F z=0;
    for(int j=0;j<12;j++){z^=x;x=mul(x,x);}
    return z;
}
void setup(){
    init();
    for(int i=0;i<=4096;i++){
        binom[i][0]=Big(1);
        for(int j=1;j<=std::min(i,35);j++){
            binom[i][j]=binom[i-1][j-1];binom[i][j].add(binom[i-1][j]);
        }
    }
    for(int h=1;h<=12;h++){
        Big limit(2048);
        for(int b=1;b<=std::min(35,1<<h);b++){
            Big offset=stop[h][b-1];offset.times(1u<<h);
            start[h][b]=offset;
            Big space=binom[1<<h][b];space.times(binom[34][b-1].a[0]);
            offset.add(space);stop[h][b]=offset;
            limit.times(1u<<h);
            assert(!(limit<offset));
        }
    }
    for(int x=1;x<4096;x++){
        int v=0;
        for(int i=0;i<12;i++)v|=trace(mul(F(x),F(1<<i)))<<i;
        for(int i=0;i<12;i++)if(v==(1<<i))dual[i][0]=F(x);
    }
    for(int i=0;i<12;i++){
        assert(dual[i][0]);
        for(int j=1;j<12;j++)dual[i][j]=mul(dual[i][j-1],dual[i][j-1]);
        for(int x=0;x<4096;x++)assert(trace(mul(F(x),dual[i][0]))==((x>>i)&1));
    }
}
struct Poly { F c[36]{}; F& operator[](int i){return c[i];} F operator[](int i)const{return c[i];} };
struct Node {int id=0,r=0; Poly d,n;};
int deg(const Poly &a,int n=35){while(n>=0&&!a[n])n--;return n;}
void accum(F *target,const F *src,int len,F scale){
    if(!scale)return;
    const auto table=ex+lg[scale];
    for(int i=0;i<len;i++)if(src[i])target[i]^=table[lg[src[i]]];
}
Poly quot(Poly z,const Poly &d,int m,int n){
    Poly q;assert(d[n]==1);
    for(int j=m;j>=n;j--){q[j-n]=z[j];accum(z.c+j-n,d.c,n+1,q[j-n]);}
    assert(deg(z)<0);
    return q;
}
Poly gcd_monic(Poly d,Poly b,int m){
    int n=deg(b,m-1);
    while(n>=0){
        F inv=si[b[n]];
        for(int j=m;j>=n;j--)accum(d.c+j-n,b.c,n+1,mul(d[j],inv));
        std::swap(d,b);m=n;n=deg(b,n-1);
    }
    F inv=si[d[m]];
    for(int j=0;j<=m;j++)d[j]=mul(d[j],inv);
    return d;
}
Poly mod(F *z,int r,const Poly &d){
    for(int j=2*r-2;j>=r;j--)accum(z+j-r,d.c,r,z[j]);
    Poly out;
    std::copy(z,z+r,out.c);
    return out;
}
Poly mask(const Node &v,int bit){
    const int r=v.r;
    Poly b;
    if(r==1){if((v.d[0]>>bit)&1)b=v.n;return b;}
    Poly x,t;x[1]=1;
    for(int i=0;i<12;i++){
        accum(t.c,x.c,r,dual[bit][i]);
        if(i==11)break;
        F z[71]{};
        for(int j=0;j<r;j++)z[2*j]=mul(x[j],x[j]);
        x=mod(z,r,v.d);
    }
    F z[71]{};
    for(int i=0;i<r;i++)accum(z+i,v.n.c,r,t[i]);
    return mod(z,r,v.d);
}
int split(const Node &v,Node *out,int bit){
    // No positions, original moments or rank supplied. All zero factors go to the left.
    Poly b=mask(v,bit);
    Poly l=gcd_monic(v.d,b,v.r);
    int m=deg(l),n=v.r-m;
    Poly r=quot(v.d,l,v.r,m);
    int num=0;
    if(m){
        Poly a=v.n;for(int j=0;j<v.r;j++)a[j]^=b[j];
        out[num++]={2*v.id,m,l,quot(a,r,v.r-1,n)};
    }
    if(n)out[num++]={2*v.id+1,n,r,quot(b,l,v.r-1,m)};
    return num;
}
Node join(const Node &x,const Node &y){
    assert((x.id&1)==0 && x.id+1==y.id);
    Node o;o.id=x.id/2;o.r=x.r+y.r;
    for(int j=0;j<=x.r;j++){
        accum(o.d.c+j,y.d.c,y.r+1,x.d[j]);
        accum(o.n.c+j,y.n.c,y.r,x.d[j]);
        if(j<x.r)accum(o.n.c+j,y.d.c,y.r+1,x.n[j]);
    }
    return o;
}
struct Record {
    unsigned char data[107]{};
    int pos=0;
    void put(U x,int n){
        assert(pos+n<=851);
        for(int i=0;i<n;i++,pos++)data[pos/8]|=((x>>i)&1u)<<(pos%8);
    }
    U get(int n){
        assert(pos+n<=851);
        U s=0;for(int i=0;i<n;i++,pos++)s|=U((data[pos/8]>>(pos%8))&1u)<<i;
        return s;
    }
};
void encode(Record &s,const Node *a,int b,int h){
    Big word;int total=0;U cuts=0;
    for(int i=0;i<b;i++){
        assert(a[i].r && (!i||a[i].id>a[i-1].id));
        word.add(binom[a[i].id][i+1]);
        total+=a[i].r;
        if(i+1<b)cuts+=binom[total-1][i+1].a[0];
    }
    assert(total==35 && cuts<binom[34][b-1].a[0]);
    word.times(binom[34][b-1].a[0]);word.add(Big(cuts));word.add(start[h][b]);
    assert(word<stop[h][b]);
    for(int j=11+h*b-1;j>=0;j--)s.put(word.bit(j),1);
    for(int i=0;i<b;i++){
        const Node &w=a[i];
        for(int j=0;j<w.r;j++)s.put(w.n[j],12);
        for(int j=0;j+1<w.r;j++)s.put(w.d[j],12);
        assert((w.d[w.r-1]>>(12-h))==((w.r&1)?w.id:0));
        s.put(w.d[w.r-1],12-h);
    }
    assert(s.pos==851);
}
int decode(Record &s,Node *o,int h){
    // The depth is public. Read no length, split decisions or other metadata.
    s.pos=0;Big word;
    for(int i=0;i<11;i++)word.push(s.get(1),1);
    int b=0;
    do{
        b++;assert(b<=std::min(35,1<<h));
        for(int j=0;j<h;j++)word.push(s.get(1),1);
    }while(!(word<stop[h][b]));
    word.sub(start[h][b]);
    U cuts=word.divrem(binom[34][b-1].a[0]);
    int lim=1<<h,top=35;
    for(int j=b;j>=1;j--){
        int lo=j-1,hi=lim;
        while(hi>lo+1){int mid=(lo+hi)/2;if(word<binom[mid][j])hi=mid;else lo=mid;}
        word.sub(binom[lo][j]);lim=lo;o[j-1]=Node{};o[j-1].id=lo;
        int prev=0;
        if(j>=2){
            prev=top-1;
            while(binom[prev-1][j-1].a[0]>cuts)prev--;
            cuts-=binom[prev-1][j-1].a[0];
        }
        o[j-1].r=top-prev;top=prev;
    }
    assert(cuts==0 && word<Big(1));
    for(int i=0;i<b;i++){
        Node &v=o[i];
        for(int j=0;j<v.r;j++)v.n[j]=F(s.get(12));
        for(int j=0;j+1<v.r;j++)v.d[j]=F(s.get(12));
        v.d[v.r-1]=F(s.get(12-h)^(((v.r&1)?v.id:0)<<(12-h)));
        v.d[v.r]=1;
    }
    assert(s.pos==851);
    return b;
}
bool eq(const Node &x,const Node &y){
    return x.id==y.id&&x.r==y.r&&std::equal(x.d.c,x.d.c+36,y.d.c)&&std::equal(x.n.c,x.n.c+36,y.n.c);
}
}
extern "C" __declspec(dllexport) int tree_trial(int count,const F *ss,const F *dd,const F *ref,I *stats,unsigned char *at4){
    using namespace bin_tree;
    setup();
    for(int lane=0;lane<count;lane++,ss+=70,dd+=35,ref+=70,at4+=107){
        Node a[35],b[35];Node root;
        root.r=35;root.d[35]=1;
        for(int i=0;i<35;i++)root.d[i]=dd[i];
        for(int i=0;i<35;i++)for(int j=0;j<=i;j++)root.n[34-i]^=mul(ss[j],root.d[35-i+j]);
        int num=1;a[0]=root;
        for(int h=1;h<=12;h++){
            int next=0;
            for(int j=0;j<num;j++)next+=split(a[j],b+next,12-h);
            Record st;encode(st,b,next,h);
            if(h==4)std::copy(st.data,st.data+107,at4);
            num=decode(st,a,h);if(num!=next)return 1;
            for(int j=0;j<num;j++)if(!eq(a[j],b[j]))return 2;
            stats[36*(h-1)+num]++;
        }
        int j=0;
        for(int i=0;i<num;i++){
            const Node &z=a[i];
            if(z.id){
                if(z.r!=1||z.d[0]!=z.id||!z.n[0])return 3;
            }else if(deg(z.n)>=0||deg(z.d,z.r-1)>=0)return 4;
            for(int t=0;t<z.r;t++,j++)if(ref[j]!=z.id||ref[35+j]!=z.n[0])return 5;
        }
        if(j!=35)return 6;
        for(int h=12;h>=1;h--){
            int next=0;
            for(int i=0;i<num;){
                if(i+1<num&&a[i].id/2==a[i+1].id/2){b[next++]=join(a[i],a[i+1]);i+=2;}
                else {b[next]=a[i++];b[next++].id/=2;}
            }
            if(h>1){
                Record st;encode(st,b,next,h-1);
                if(h==5&&!std::equal(st.data,st.data+107,at4))return 7;
                num=decode(st,a,h-1);if(num!=next)return 8;
            }else if(next!=1||!eq(root,b[0]))return 9;
        }
    }
    return 0;
}
