// SPDX-License-Identifier: Apache-2.0
// Independent replay using image/kernel decompositions and packed binary row elimination.
#include <cstdint>
#include <vector>
#include <cstdio>
#include <fstream>
#include <cassert>
#include <algorithm>
#include <array>
using namespace std;
using m=uint64_t;
struct choice { m part; array<int,16> proj; };
using tuple3=array<choice,3>;
int rankmat(m a) {
    // All columns carrying a given pivot are eliminated in parallel.
    constexpr m L=0x0101010101010101ULL;
    int r=0;
    for(m bit=1;bit<256 && a;bit*=2){
        m used=a&(L*bit);if(!used)continue;
        int b=__builtin_ctzll(used)/8;
        m v=255&(a>>(8*b));
        a^=(used/bit)*v;
        ++r;
    }
    return r;
}
vector<unsigned> subspaces[5];
void spaces(){
    for(unsigned a=1;a<65536;a+=2) {
        int n=__builtin_popcount(a);
        if(n&(n-1))continue;
        bool ok=true;
        for(int i=1;i<16;++i)if((a>>i)&1)
            for(int j=1;j<16;++j)if((a>>j)&1)ok&=(a>>(i^j))&1;
        if(ok)subspaces[__builtin_ctz(n)].push_back(a);
    }
    assert(subspaces[2].size()==35);
}
vector<choice> generate(m mat,int k){
    vector<int> val{0};
    for(int j=7;j>=0;--j){
        int v=(mat>>(8*j))&255,sz=int(val.size());
        if(find(val.begin(),val.end(),v)==val.end())
            for(int l=0;l<sz;++l)val.push_back(v^val[l]);
    }
    assert(val.size()==16);
    vector<choice> ret;
    for(unsigned im:subspaces[k])for(unsigned ker:subspaces[4-k])if((im&ker)==1){
        choice c{};
        for(int i=0;i<16;++i)if((im>>i)&1)
            for(int j=0;j<16;++j)if((ker>>j)&1)c.proj[i^j]=i;
        for(int j=0;j<8;++j){
            int v=(mat>>(8*j))&255;
            auto id=find(val.begin(),val.end(),v)-val.begin();
            c.part|=m(val[c.proj[id]])<<(8*j);
        }
        assert(rankmat(c.part)==k && rankmat(mat^c.part)==4-k);
        ret.push_back(c);
    }
    int sizes[]={1,120,560,120,1};
    assert(int(ret.size())==sizes[k]);return ret;
}
bool simultaneous(const tuple3& a,const tuple3& b,const int* common) {
    for(int i=0;i<3;++i){
        auto &x=a[i].proj,&y=b[i].proj;
        int shared=0;
        for(int j=0;j<16;++j){
            if(x[y[j]]!=y[x[j]])return false;
            if(x[j]==j && y[j]==j)++shared;
        }
        if(shared!=1<<common[i])return false;
    }
    return true;
}
vector<tuple3> compute(m a,m mat[3],int* k){
    vector<choice> options[3];
    for(int i=0;i<3;++i)options[i]=generate(mat[i],k[i]);
    int last=0;
    for(int i=1;i<3;++i)if(options[i].size()>=options[last].size())last=i;
    int f=(last+1)%3,g=(last+2)%3;
    vector<tuple3> out;
    for(auto &x:options[f])for(auto &y:options[g]){
        m r=a^x.part^y.part;
        if(rankmat(r)>3+k[last] || rankmat(r^mat[last])>7-k[last])continue;
        for(auto &z:options[last])if(rankmat(r^z.part)<=3){
            tuple3 p;p[f]=x;p[g]=y;p[last]=z;
            out.push_back(p);
        }
    }
    return out;
}
int main(int argc,char** argv){
    assert(argc==2);spaces();
    ifstream f(argv[1]);int id,j,t,u,v;
    m a,b,s[3];int ka[3],kb[3],h[3];
    while(f>>id>>j>>t>>u>>v>>a>>b){
        for(m &x:s)f>>x;
        for(int* p:{ka,kb,h})for(int i=0;i<3;++i)f>>p[i];
        assert(f);
        auto X=compute(a,s,ka);
        if(X.empty()){printf("%d %d 0 -1 0\n",id,j);continue;}
        auto Y=compute(b,s,kb);
        int remain=0;
        for(auto &x:X)for(auto &y:Y)remain+=simultaneous(x,y,h);
        printf("%d %d %d %d %d\n",id,j,int(X.size()),int(Y.size()),remain);
    }
}
