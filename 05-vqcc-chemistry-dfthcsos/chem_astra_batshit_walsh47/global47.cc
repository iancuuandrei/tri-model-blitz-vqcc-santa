// SPDX-License-Identifier: Apache-2.0
// Whole-loader Walsh diagnostic, independent of grouped synthesis.
// Instead of looping over 178,940,587 two-planes, index the admissible
// fans by low line, sort and join on fan. The triple of nonzero lines
// determines one plane, and is retained iff both characters are +1.
#include <cstdint>
#include <cstdio>
#include <bit>
#include <algorithm>
#include <vector>
#include <cassert>
using namespace std;
using u=uint32_t;
using z=uint64_t;
struct Row{
    u v[15];
    u dot(u x)const{u f=0;while(x){f^=v[countr_zero(x)];x&=x-1;}return f;}
};
struct Plane{u a,b,f;};
struct Bin{
    int rank=0;u t[30]{};
    void add(u x){
        while(x){
            int i=countr_zero(x);
            if(!t[i]){t[i]=x;rank++;return;}
            x^=t[i];
        }
    }
    void emit(int r,vector<z>& pairs,u y){
        u basis[30]{};int m=0;
        for(int i=0;i<r;++i)if(!t[i]){
            u x=1u<<i;
            for(int j=i-1;j>=0;--j)if(popcount(x&t[j])&1)x|=1u<<j;
            basis[m++]=x;
        }
        assert(m<17);
        u x=0;
        for(int j=1;j<(1<<m);++j){
            x^=basis[countr_zero(unsigned(j))];pairs.push_back((z(x)<<15)|y);
        }
    }
};
static constexpr int W=19;
int main(){
    int r,D,start,steps;
    assert(scanf("%d%d%d%d",&r,&D,&start,&steps)==4);
    vector<Row> E(D+start+steps*W);
    for(auto& row:E)for(auto& x:row.v)assert(scanf("%u",&x)==1);
    int hit=0;vector<z> candidates;vector<u> cur(E.size());
    for(u j=1;j<(1<<15);++j){
        int l=countr_zero(j);
        Bin A,B;
        for(int i=0;i<D;++i){
            cur[i]^=E[i].v[l];
            if(A.rank<r)A.add(cur[i]);
        }
        if(A.rank<r)++hit;
        for(int i=D;i<D+start;++i){cur[i]^=E[i].v[l];B.add(cur[i]);}
        B.emit(r,candidates,j^(j>>1));
    }
    sort(candidates.begin(),candidates.end());
    vector<Plane> planes;
    for(size_t i=0;i<candidates.size();){
        u f=candidates[i]>>15;
        size_t e=i+1;
        while(e<candidates.size()&&(candidates[e]>>15)==f)e++;
        for(size_t j=i;j<e;j++)for(size_t k=j+1;k<e;k++){
            u a=candidates[j]&32767,b=candidates[k]&32767;
            if((a^b)>b)planes.push_back({a,b,f});
        }
        i=e;
    }
    printf("%d %llu\n",hit,(unsigned long long)candidates.size());
    int last=0;
    for(int s=0;s<=steps;s++){
        printf("%d %d %d",start+s,last,int(planes.size()));
        for(auto p:planes)printf(" %u %u %u",p.a,p.b,p.f);
        printf("\n");
        if(s==steps||2*int(planes.size())<15*r-(start+s))break;
        vector<int> h(1<<W);
        vector<pair<int,int>> syn;
        for(auto p:planes){
            int a=0,b=0;
            for(int j=0;j<W;j++){
                auto& row=E[D+start+s*W+j];
                a|=(popcount(row.dot(p.a)&p.f)&1)<<j;
                b|=(popcount(row.dot(p.b)&p.f)&1)<<j;
            }
            syn.emplace_back(a,b);h[a]++;h[b]++;h[a^b]++;
        }
        for(int w=1;w<(1<<W);w*=2)
            for(int i=0;i<(1<<W);i+=2*w)
                for(int j=i;j<i+w;j++){
                    int a=h[j],b=h[j+w];h[j]=a+b;h[j+w]=a-b;
                }
        last=int(max_element(h.begin()+1,h.end())-h.begin());
        int count=(int(planes.size())+h[last])/4,m=0;
        for(int i=0;i<int(planes.size());i++)
            if(!(popcount(unsigned(syn[i].first&last))&1) && !(popcount(unsigned(syn[i].second&last))&1))
                planes[m++]=planes[i];
        assert(m==count);planes.resize(m);
    }
}
