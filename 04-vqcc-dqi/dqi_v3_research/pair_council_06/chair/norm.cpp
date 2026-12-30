// SPDX-License-Identifier: Apache-2.0
// Independent word reference for the two deformed norms of synthesis/SYNTHESIS.md.
// Direct Hasse diagonals and Newton interpolation, without the graded modular inverse.
#include "frontier.cpp"
namespace norms {
using P=bin_tree::Poly;
using bin_tree::Node;
using bin_tree::accum;
using bin_tree::quot;
using local_front::translate;
const F *el,*ix;
struct Jet {P a[18],b[18];};
struct Field {
    int w,q;
    F eta[6],delta,step[6][36]{},normal[36]{};
    void init_field(int bits){
        w=bits;q=1<<bits;F g=el[q],z=g;
        for(int i=0;i<bits;i++)z=mul(z,z);
        delta=z^g;assert(delta && ix[delta]<q);
        normal[0]=1;
        for(int i=1;i<=35;i++)normal[i]=mul(normal[i-1],si[delta]);
        for(int i=0;i<w;i++){
            F b=el[1<<i];
            for(int j=0;j<i;j++)b=mul(b,b^eta[j]);
            eta[i]=b;assert(b);
            step[i][0]=1;
            for(int j=1;j<=35;j++)step[i][j]=mul(b,step[i][j-1]);
        }
    }
};
Field big,tiny;
struct Pair {P a,b;};
Pair extract(P p,int r,const F *powers){
    // Greedy triangular substitution in the basis X^(i mod 2) (X^2+eta X)^floor(i/2).
    Pair out;
    for(int i=r;i>=0;i--){
        F v=p[i];if(!v)continue;
        int j=i>>1;
        (i&1?out.b:out.a)[j]=v;
        for(int k=j;k;k=(k-1)&j)p[i-k]^=mul(v,powers[k]);
    }
    return out;
}
void times(P &o,const P &a,const P &b,int r){
    const int s=r/2,t=(r-1)/2;
    for(int i=0;i<=s;i++)if(a[i])accum(o.c+i,b.c,t+1,a[i]);
}
void project(const Node &v,const Field &f,int h,Jet &g){
    const int r=v.r;
    F c=1;
    for(int j=0;j<=h;j++){
        for(int i=0;i<=r;i++)if(((r-i)&j)==j)g.a[j][i]=mul(v.d[i],c);
        c=mul(f.delta,c);
        if(j<h)for(int i=0;i<r;i++)if(((r-i)&j)==j)g.b[j][i]=mul(v.n[i],c);
    }
    for(int k=0;k<f.w;k++){
        Pair a[18],b[18];
        for(int j=0;j<=h;j++)a[j]=extract(g.a[j],r,f.step[k]);
        for(int j=0;j<h;j++)b[j]=extract(g.b[j],r-1,f.step[k]);
        for(int j=0;j<=h;j++){
            P x,y;
            for(int i=0;i<=j;i++){
                times(x,a[i].a,a[j-i].b,r);
                if(j<h){
                    times(y,a[i].a,b[j-i].b,r);
                    times(y,b[i].a,a[j-i].b,r);
                }
            }
            for(int i=0;i<=r;i++){
                F val=mul(x[i],f.eta[k]);
                if(!(j&1)){
                    F d=(i&1?a[j/2].b:a[j/2].a)[i/2];
                    val^=mul(d,d);
                }
                g.a[j][i]=val;
                if(j<h)g.b[j][i]=mul(y[i],f.eta[k]);
            }
        }
    }
    for(int i=0;i<=r;i++)for(int j=0;j<=h;j++){
        g.a[j][i]=mul(g.a[j][i],f.normal[r-i]);
        if(j<h)g.b[j][i]=mul(g.b[j][i],f.normal[r-i]);
    }
}
F value(const P &p,int r,F u){
    F y=0;
    for(int i=r;i>=0;i--)y=mul(y,u)^p[i];
    return y;
}
F hasse(const P &p,int r,F u,int j){
    F y=0;
    for(int i=r;i>=j;i--)y=mul(y,u)^(((i&j)==j)?p[i]:0);
    return y;
}
int roots(const P &p,int r,const Field &f,Node *out){
    // Fixed small public support for the projected variable only. This independent
    // CPU reference evaluates 64 points directly rather than recursing on F64.
    int n=0,total=0;
    for(int u=0;u<f.q && total<r;u++){
        if(value(p,r,el[u]))continue;
        int m=1;
        while(m<=r && !hasse(p,r,el[u],m))m++;
        if(m>r||n>=r)return -1;
        out[n].id=u;out[n].r=m;out[n].d[m]=1;
        total+=m;n++;
    }
    return total==r?n:-1;
}
void append(Node &z,const Node &v){
    Node p;p.r=z.r+v.r;
    for(int i=0;i<=z.r;i++){
        accum(p.d.c+i,v.d.c,v.r+1,z.d[i]);
        accum(p.n.c+i,v.n.c,v.r,z.d[i]);
        if(i<z.r)accum(p.n.c+i,v.d.c,v.r+1,z.n[i]);
    }
    z=p;
}
void shift(Node &z,F a){
    z.d=translate(z.d,z.r,a);
    z.n=translate(z.n,z.r-1,a);
}
bool equal(const Node &a,const Node &b){
    return a.r==b.r && std::equal(a.d.c,a.d.c+36,b.d.c) && std::equal(a.n.c,a.n.c+36,b.n.c);
}
struct Packet {
    unsigned char data[105]{};
    int pos=0;
    void put(int a,int w){
        assert(0<=a && a<(1<<w) && pos+w<=840);
        for(int j=0;j<w;j++,pos++)data[pos/8]|=((a>>j)&1)<<(pos%8);
    }
    int get(int w){
        int a=0;
        for(int j=0;j<w;j++,pos++)a|=((data[pos/8]>>(pos%8))&1)<<j;
        return a;
    }
};
void write(const Node *g,int n,int r,const P &p,const Field &f,Packet &s){
    for(int j=0;j<r;j++)s.put(ix[p[j]],f.w);
    F a[35]{},d[35]{};
    int t=0;
    for(int j=1;t<r;j++){
        P ay,dy,base;base[0]=1;int k=0;
        for(int i=0;i<n;i++)if(g[i].r>=j){
            F u=el[g[i].id];int at=g[i].r-j;
            F denom=value(base,k,u);assert(denom);
            F x=mul(g[i].d[at]^value(dy,k-1,u),si[denom]);
            F y=mul(g[i].n[at]^value(ay,k-1,u),si[denom]);
            accum(dy.c,base.c,k+1,x);
            accum(ay.c,base.c,k+1,y);
            for(int l=k+1;l>=1;l--)base[l]=base[l-1]^mul(u,base[l]);
            base[0]=mul(u,base[0]);k++;
        }
        assert(k && t+k<=r);
        for(int l=0;l<k;l++){d[t]=dy[l];a[t++]=ay[l];}
    }
    for(int j=0;j<r;j++)s.put(ix[d[j]],f.w);
    for(int j=0;j<r;j++)s.put(ix[a[j]],12);
}
int read(Packet &s,int r,const Field &f,Node *v){
    P p;p[r]=1;
    for(int j=0;j<r;j++)p[j]=el[s.get(f.w)];
    int n=roots(p,r,f,v);
    if(n<=0)return -1;
    F d[35],a[35];
    for(int i=0;i<r;i++)d[i]=el[s.get(f.w)];
    for(int i=0;i<r;i++)a[i]=el[s.get(12)];
    int t=0;
    for(int j=1;t<r;j++){
        int k=0;
        for(int i=0;i<n;i++)k+=v[i].r>=j;
        if(!k||t+k>r)return -1;
        for(int i=0;i<n;i++)if(v[i].r>=j){
            F u=el[v[i].id],x=0,y=0;
            for(int l=t+k-1;l>=t;l--){x=mul(x,u)^d[l];y=mul(y,u)^a[l];}
            v[i].d[v[i].r-j]=x;v[i].n[v[i].r-j]=y;
        }
        t+=k;
    }
    return n;
}
int send(const Node &v,const Field &f,Node *out,Packet &pkt,I *stats){
    int r=v.r;Node nodes[35];Jet j0;
    project(v,f,0,j0);
    int n=roots(j0.a[0],r,f,nodes);
    if(n<1)return -1;
    int pivot=0,h=0;
    for(int i=1;i<n;i++)if(nodes[i].r>nodes[pivot].r)pivot=i;
    for(int i=0;i<n;i++)if(i!=pivot)h=std::max(h,nodes[i].r);
    if(h>17||2*h>r)return -2;
    stats[h]++;
    Jet z;
    if(h)project(v,f,h,z);
    Node product;product.d[0]=1;
    for(int i=0;i<n;i++)if(i!=pivot){
        auto &y=nodes[i];int m=y.r;F u=el[y.id];
        F c=hasse(z.a[0],r,u,m);if(!c)return -3;
        for(int l=0;l<m;l++){
            y.d[l]=mul(hasse(z.a[m-l],r,u,l),si[c]);
            y.n[l]=mul(hasse(z.b[m-1-l],r-1,u,l),si[c]);
        }
        append(product,y);
        shift(y,mul(el[f.q],u));
    }
    auto &p=nodes[pivot];
    p.d=quot(v.d,product.d,r,product.r);
    P t=v.n;
    for(int i=0;i<=p.r;i++)accum(t.c+i,product.n.c,product.r,p.d[i]);
    p.n=quot(t,product.d,r-1,product.r);
    shift(p,mul(el[f.q],el[p.id]));
    write(nodes,n,r,j0.a[0],f,pkt);
    if(pkt.pos!=r*(2*f.w+12))return -4;
    pkt.pos=0;
    if(read(pkt,r,f,out)!=n||pkt.pos!=r*(2*f.w+12))return -5;
    Node back;back.d[0]=1;
    for(int i=0;i<n;i++){
        if(out[i].id!=nodes[i].id||!equal(out[i],nodes[i]))return -6;
        Node y=out[i];shift(y,mul(el[f.q],el[y.id]));append(back,y);
    }
    if(!equal(v,back))return -7;
    return n;
}
int render(const Node &y,int prefix,int offset,F *target){
    for(int i=0;i<y.r;i++){
        target[offset+i]=F(prefix^ix[y.d[i]]);
        target[35+offset+i]=ix[y.n[i]];
    }
    return offset+y.r;
}
}
extern "C" __declspec(dllexport) int norm_apply(int count,const F *parent,const F *elem,const F *coord,
             F *h6,F *h9,unsigned char *compact,I *hist){
    using namespace norms;
    init();el=elem;ix=coord;
    big.init_field(6);tiny.init_field(3);
    for(int k=0;k<count;k++,parent+=70,h6+=70,h9+=70,compact+=105){
        Node top,part[35];top.r=35;top.d[35]=1;
        std::copy(parent,parent+35,top.n.c);std::copy(parent+35,parent+70,top.d.c);
        Packet s;
        const int n=send(top,big,part,s,hist);
        if(n<1)return 100-n;
        std::copy(s.data,s.data+105,compact);
        int a=0,b=0;
        for(int i=0;i<n;i++){
            int p=part[i].id<<6;
            a=render(part[i],p,a,h6);
            Packet t;Node sub[35];
            int m=send(part[i],tiny,sub,t,hist+18);
            if(m<1)return 200-m;
            for(int j=0;j<m;j++)b=render(sub[j],p^(sub[j].id<<3),b,h9);
        }
        if(a!=35||b!=35)return 9;
    }
    return 0;
}
extern "C" __declspec(dllexport) int unmask6(int count,const F* h6,const F *elem,F *out){
    using namespace norms;
    init();
    for(int k=0;k<count;k++,h6+=70,out+=70){
        Node z;z.d[0]=1;
        for(int p=0;p<35;){
            int end=p+1,id=h6[p]>>6;
            while(end<35 && (h6[end]>>6)==id)end++;
            Node y;y.r=end-p;y.d[y.r]=1;
            for(int i=0;i<y.r;i++){y.d[i]=elem[h6[p+i]&63];y.n[i]=elem[h6[35+p+i]];}
            shift(y,elem[id<<6]);append(z,y);p=end;
        }
        if(z.r!=35)return 1;
        std::copy(z.n.c,z.n.c+35,out);
        std::copy(z.d.c,z.d.c+35,out+35);
    }
    return 0;
}
