// SPDX-License-Identifier: Apache-2.0
// Coordinate functions for deformed norms, without the Taylor variable.
// Three exact affine-bilinear maps, 105 + 175 + 315 products on words.
// Dense vectors are classical buffers, not work registers for a quantum circuit.
#include "pencil.cpp"
namespace thin {
using pencil::sq;
using pencil::proj;
using pencil::axpy;
using pencil::eval;
using pencil::Word;
struct Group {
    Word d;
    Word n[8];
};
struct Grid {
    F eta=0;
    F x[35]{},y[35]{},monic[35]{};
    Word lag[35];
    void table(F b){
        eta=b;
        // Two preimages of each public node. Pick the first 35 pairs in ordinary order.
        int p=0;
        for(int j=0;j<4096 && p<35;j++)if(j<(j^b)){
            x[p]=F(j);y[p]=mul(j,j^b);p++;
        }
        assert(p==35 && b);
        for(int j=0;j<35;j++){
            Word &u=lag[j];u.a[0]=1;int m=0;
            for(int i=0;i<35;i++)if(i!=j){
                assert(y[j]!=y[i]);
                for(int l=++m;l>0;l--)u.a[l]=u.a[l-1]^mul(y[i],u.a[l]);
                u.a[0]=mul(y[i],u.a[0]);
            }
            F denom=eval(u.a,34,y[j]);assert(denom);
            for(int l=0;l<=34;l++)u.a[l]=mul(u.a[l],si[denom]);
            for(int i=0;i<35;i++)assert(eval(u.a,34,y[i])==F(j==i));
            monic[j]=y[j]?ex[(35*lg[y[j]])%4095]:0;
        }
    }
    void fold(const Group &a,int size,Group &b,I *count)const{
        b.d.a[35]=1;
        for(int i=0;i<35;i++){
            const F u=x[i],v=u^eta;
            const F l=eval(a.d.a,35,u),h=eval(a.d.a,35,v);
            axpy(b.d.a,lag[i].a,35,mul(l,h)^monic[i]);(*count)++;
            for(int j=0;j<size;j++){
                F r=mul(eval(a.n[j].a,34,u),h);
                F s=mul(eval(a.n[j].a,34,v),l);
                *count+=2;
                axpy(b.n[j].a,lag[i].a,35,mul(si[eta],r^s));
                axpy(b.n[j+size].a,lag[i].a,35,mul(si[eta],mul(u,r)^mul(v,s)));
            }
        }
    }
};
F hasse(const Word &p,F x,int j){
    F y=0;
    for(int i=35;i>=j;i--)y=mul(y,x)^((i&j)==j?p.a[i]:0);
    return y;
}
int run(const F *in,const F *elem,const F *coord,const Grid *steps,const F *keys,
        const F conv[][8],F *out,I *stats){
    Group b[4];b[0].d.a[35]=1;
    std::copy(in,in+35,b[0].n[0].a);std::copy(in+35,in+70,b[0].d.a);
    for(int j=0;j<3;j++)steps[j].fold(b[j],1<<j,b[j+1],stats+j);
    const auto &last=b[3];
    int written=0;
    std::fill(out,out+70,0);
    for(int id=0;id<512;id++){
        F y=keys[id];
        if(eval(last.d.a,35,y))continue;
        int m=1;while(m<=35 && !hasse(last.d,y,m))m++;
        if(m>35 || (id && m>8) || written+m>35)return 1;
        F c=si[hasse(last.d,y,m)],raw[8]{},u[8]{},t[8]{};
        for(int i=0;i<8;i++){
            raw[i]=mul(c,hasse(last.n[i],y,m-1));
            for(int j=0;j<=i;j++)u[i]^=mul(raw[j],conv[i][j]);
        }
        F base=elem[id<<3],pw[8]{1};
        for(int i=1;i<8;i++)pw[i]=mul(pw[i-1],base);
        for(int i=0;i<8;i++)for(int j=i;;j=(j-1)&i){
            t[i]^=mul(pw[i-j],u[j]);if(!j)break;
        }
        bool zero=std::all_of(t,t+8,[](F v){return !v;});
        F d[9]{},n[9]{};
        int r=zero?0:pencil::local(t,d,n);
        if(r<0||r>m||(id && r!=m))return 2;
        if(!r && id)return 3;
        for(int j=0;j<r;j++){
            if(coord[d[j]]>=8)return 4;
            int k=written+m-r+j;
            out[k]=(id<<3)^coord[d[j]];out[35+k]=coord[n[j]];
        }
        if(r && !t[0])stats[3]++;
        stats[4]+=r==8;stats[5]+=m>8;stats[6]+=!r;stats[7]++;
        written+=m;
        if(written==35)break;
    }
    return written==35?0:5;
}
}
extern "C" __declspec(dllexport) int project_thin(int count,const F *pairs,const F *elem,const F *coord,F *out,I *stats){
    using namespace thin;
    init();Grid steps[3];
    F coeff[8][8]{},conv[8][8]{};coeff[0][0]=1;
    F phi[9]{};phi[1]=1;
    for(int j=0;j<3;j++){
        int n=1<<j;
        F eta=eval(phi,n,elem[n]);steps[j].table(eta);
        for(int t=0;t<n;t++)for(int i=0;i<=t;i++)for(int k=0;k<=n;k++)
            coeff[n+t][i+k]^=mul(coeff[t][i],phi[k]);
        F next[9]{};
        for(int k=0;k<=n;k++){next[k*2]^=sq(phi[k]);next[k]^=mul(eta,phi[k]);}
        std::copy(next,next+9,phi);
    }
    for(int j=0;j<=8;j++)if(phi[j]!=(j==8||j==1))return 6;
    for(int i=0;i<8;i++){
        if(coeff[i][i]!=1)return 7;
        conv[i][i]=1;
        for(int j=0;j<i;j++)axpy(conv[i],conv[j],8,coeff[i][j]);
        for(int j=0;j<8;j++){
            F z=0;for(int l=0;l<8;l++)z^=mul(conv[i][l],coeff[l][j]);
            if(z!=int(i==j))return 8;
        }
    }
    F key[512]{};
    for(int i=0;i<512;i++)key[i]=proj(elem[8*i]);
    for(int t=0;t<count;t++,pairs+=70,out+=70){
        int rc=run(pairs,elem,coord,steps,key,conv,out,stats);
        if(rc){stats[8]=t;return rc;}
    }
    return 0;
}
