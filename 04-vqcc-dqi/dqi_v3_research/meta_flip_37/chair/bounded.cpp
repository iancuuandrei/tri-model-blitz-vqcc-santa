// SPDX-License-Identifier: Apache-2.0
// Search for a span of rank-one matrices with at most two extra binary dimensions.
// Products in any one quotient class have a common remainder mod S.
#include "bounded.hpp"
#include <algorithm>
#include <array>
#include <vector>
#include <bit>
#include <cstdio>
#include <random>
#include <cassert>
#include <unordered_map>
namespace windows37 {
static int bit(U x){return std::countr_zero(x);}
static U unpack(const U* basis,unsigned x){
    U r=0;
    while(x){r^=basis[bit(x)];x&=x-1;}
    return r;
}
struct Lin {
    U rows[16]={}; int leading[16]={}; unsigned comb[16]={};
    int d=0;
    U rem(U x,unsigned& v)const{
        for(int i=0;i<d;++i)if((x>>leading[i])&1){x^=rows[i];v^=comb[i];}
        return x;
    }
    bool insert(U x,unsigned& v){
        v=0;
        U r=rem(x,v);if(!r)return false;
        rows[d]=r;leading[d]=bit(r);comb[d]=v^(1u<<d);v=1u<<d;++d;return true;
    }
};
static U product(unsigned x,unsigned y,int b){
    U m=0;
    while(x){m|=U(y)<<(b*bit(x));x&=x-1;}
    return m;
}
struct Atom{U p;unsigned a,b;};
struct Coset{U r;std::vector<Atom> atoms;};
int reduce(const Term* input,int k,Term* out,Stats& st,int budget){
    ++st.trials;
    if(k<3||k>14)return -1;
    U repr[3][16]={};unsigned m[3][16]={};Lin L[3];
    for(int q=0;q<3;++q)for(int t=0;t<k;++t){
        U v=input[t].m[q];
        int i=L[q].d;
        if(L[q].insert(v,m[q][t]))repr[q][i]=v;
    }
    int z=0;
    for(int q=1;q<3;++q)if(L[q].d>L[z].d)z=q;
    int x=(z+1)%3,y=(z+2)%3;
    int a=L[x].d,b=L[y].d,c=L[z].d;
    if(a+b>13||a*b>63||!a||!b){++st.skipped;return -1;}
    U slice[16]={};
    for(int t=0;t<k;++t){
        U prod=product(m[x][t],m[y][t],b);
        for(unsigned v=m[z][t];v;v&=v-1)slice[bit(v)]^=prod;
    }
    Lin S;unsigned aux;
    for(int i=0;i<c;++i)S.insert(slice[i],aux);
    if(S.d==k){++st.proved;return -1;}
    ++st.eligible;
    if(S.d==0){++st.solved[0];return 0;}
    // Build cosets. If all that remains is S itself, do not allocate outside classes.
    std::unordered_map<U,int> ids;
    std::vector<Coset> sets;
    std::vector<Atom> core;
    Lin zero;
    int allowed=k-1-S.d;
    for(unsigned u=1;u<(1u<<a);++u)for(unsigned v=1;v<(1u<<b);++v){
        U p=product(u,v,b);
        unsigned tmp=0;U r=S.rem(p,tmp);
        if(!r){
            if(zero.insert(p,tmp))core.push_back({p,u,v});
        }else if(allowed){
            auto it=ids.try_emplace(r,(int)sets.size());
            if(it.second)sets.push_back({r,{}});
            sets[it.first->second].atoms.push_back({p,u,v});
        }
    }
    // A quotient subspace of dimension h can contribute every class in that space.
    // Rank lower bound d+h must be attained; witnesses are reconstructed from actual slices.
    auto finish=[&](int h,int i,int j,int l)->int{
        ++st.nodes;
        Lin span=zero;
        Atom chosen[16]{};
        for(int u=0;u<(int)core.size();++u)chosen[u]=core[u];
        for(int id:{i,j,l})if(id>=0){
            for(const Atom& e:sets[id].atoms){
                if(span.insert(e.p,aux))chosen[span.d-1]=e;
                if(span.d==S.d+h)break;
            }
        }
        if(span.d!=S.d+h)return -1;
        if(span.d>=k)return -1;
        U w[16]={};
        for(int s=0;s<c;++s){
            unsigned co=0;
            if(span.rem(slice[s],co))return -1;
            for(;co;co&=co-1)w[bit(co)]^=repr[z][s];
        }
        int n=0;
        for(int e=0;e<span.d;++e)if(w[e]){
            out[n].m[x]=unpack(repr[x],chosen[e].a);
            out[n].m[y]=unpack(repr[y],chosen[e].b);
            out[n++].m[z]=w[e];
        }
        ++st.solved[h];return n;
    };
    if(zero.d==S.d)return finish(0,-1,-1,-1);
    const int gap=S.d-zero.d;
    const int r=(int)sets.size();
    if(allowed>0)for(int i=0;i<r;++i){
        if((int)sets[i].atoms.size()<gap+1)continue;
        int n=finish(1,i,-1,-1); if(n>=0)return n;
    }
    if(allowed>1){
        // Need gap+2 independent vectors beyond the core. Search promising branches first.
        std::vector<int> order(r);
        for(int u=0;u<r;++u)order[u]=u;
        auto size=[&](int t){return t<0?0:(int)sets[t].atoms.size();};
        std::sort(order.begin(),order.end(),[&](int i,int j){return size(i)>size(j)||(size(i)==size(j)&&i<j);});
        for(int u=0;u+1<r;++u){
            int i=order[u];
            // Enumerate each triangle once by choosing its largest two occupied classes.
            if(3*size(i)<gap+2)break;
            for(int v=u+1;v<r;++v){
                int j=order[v];
                if(size(i)+2*size(j)<gap+2)break;
                if(--budget<0){++st.blocked;return -1;}
                auto it=ids.find(sets[i].r^sets[j].r);
                int l=it==ids.end()?-1:it->second;
                if(size(l)>size(j)||(size(l)==size(j)&&l<j))continue;
                if(size(i)+size(j)+size(l)<gap+2)continue;
                int n=finish(2,i,j,l);if(n>=0)return n;
            }
        }
    }
    if(allowed<=2)++st.proved;else ++st.blocked;
    return -1;
}
void select(const Term* t,int n,int k,int* out,U r){
    auto rnd=[&]()->U{r^=r<<13;r^=r>>7;r^=r<<17;return r;};
    bool used[192]={};Lin m[3];
    int z=(int)(rnd()%3),anchor=(int)(rnd()%n);
    for(int p=0;p<k;++p){
        int best=0,high=-1;
        if(!p)best=anchor;
        else for(int i=0;i<n;++i)if(!used[i]){
            int s=(int)(rnd()%16);
            for(int q=0;q<3;++q){
                unsigned v=0;
                if(!m[q].rem(t[i].m[q],v))s+=q==z?5:21;
                if(t[i].m[q]==t[anchor].m[q])s+=4;
            }
            if(s>high){high=s;best=i;}
        }
        used[best]=true;out[p]=best;
        unsigned v;
        for(int j=0;j<3;++j)m[j].insert(t[best].m[j],v);
    }
}
static bool same(const Term* x,int n,const Term* y,int m){
    for(int i=0;i<64;i++)for(int j=0;j<64;j++){
        U w=0;
        for(int a=0;a<n;++a)if((x[a].m[0]>>i)&(x[a].m[1]>>j)&1)w^=x[a].m[2];
        for(int a=0;a<m;++a)if((y[a].m[0]>>i)&(y[a].m[1]>>j)&1)w^=y[a].m[2];
        if(w)return false;
    }
    return true;
}
int test(){
    // Compare against a separately enumerated table of all 2x2x3 tensors.
    std::array<int,4096> dist;dist.fill(99);dist[0]=0;
    std::vector<unsigned> moves;
    for(int x=1;x<4;x++)for(int y=1;y<4;y++)for(int z=1;z<8;z++){
        unsigned m=0;
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)if((x>>i)&(y>>j)&1)m|=(unsigned)z<<(3*(2*i+j));
        moves.push_back(m);
    }
    for(int d=0;d<4;++d)for(int t=0;t<4096;++t)if(dist[t]==d)
        for(auto v:moves)dist[t^v]=std::min(d+1,dist[t^v]);
    Stats st;
    for(unsigned t=1;t<4096;++t){
        Term q[16]{},z[16]{};int k=0;
        for(int i=0;i<4;i++)if((t>>(3*i))&7)q[k++]={{1ULL<<(i/2),1ULL<<(i%2),(t>>(3*i))&7}};
        if(k<3)continue;
        int r=reduce(q,k,z,st,100000);
        if((r<0?k:r)!=dist[t]||(r>=0&&!same(q,k,z,r)))return 1;
    }
    std::mt19937_64 rnd(19377);int reduced=0;U attempts=st.trials;
    for(int m=0;m<500;++m){
        Term q[16]{},z[16]{};
        int k=10+m%5;
        for(int i=0;i<k;++i)q[i]={{(1+rnd()%15)<<20,(1+rnd()%15)<<18,(1+rnd()%((1u<<(k-3))-1))<<42}};
        if(m%3==0)q[k-1]=q[0];
        int r=reduce(q,k,z,st,45000);
        if(r>=0){if(r>=k||!same(q,k,z,r))return 2;++reduced;}
    }
    std::printf("[COS_TEST] tiny=%llu wide=500 reduced=%d h=%llu,%llu,%llu\n",
        (unsigned long long)attempts,reduced,(unsigned long long)st.solved[0],(unsigned long long)st.solved[1],(unsigned long long)st.solved[2]);
    return (reduced&&st.solved[0]&&st.solved[1]&&st.solved[2])?0:3;
}
}
#ifdef COS_TEST
int main(){return windows37::test();}
#endif
