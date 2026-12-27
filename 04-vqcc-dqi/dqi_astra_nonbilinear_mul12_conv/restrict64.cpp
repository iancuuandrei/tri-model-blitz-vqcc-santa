// SPDX-License-Identifier: Apache-2.0
// Exact rank <= 2 search on the restriction to GF64 x GF64 using
// 6x6 binary matrices packed into six bytes (least-significant row first).
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <string>
using namespace std;
using m64=uint64_t;
struct Test {unsigned id,mask; m64 target;};
static m64 rotate_both(m64 a){
    a=((a<<8)&0xffffffffffffULL)|(a>>40);
    return ((a<<1)&0x3e3e3e3e3e3eULL)|((a>>5)&0x010101010101ULL);
}
static m64 dual(m64 a){
    m64 b=0;
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)b|=((a>>(8*i+j))&1)<<(8*j+i);
    return b;
}
static unsigned rank3(m64 a){
    unsigned b=0,c=0;
    for(;a;a>>=8){
        unsigned x=a&63;
        if(!x||x==b||x==c||x==(b^c))continue;
        if(!b)b=x;else if(!c)c=x;else return 3;
    }
    return !!b+!!c;
}
int main(int argc,char** argv){
    bool alternate=argc==2;
    bool join=alternate && string(argv[1])=="join";
    vector<pair<m64,m64>> seven;
    m64 common=0;
    if(join){cin>>common; assert(rank3(common)==3);seven.reserve(2546776);}
    vector<Test> cases;unsigned id,h; m64 s;
    while(cin>>id>>h>>s){
        assert(h<64 && popcount(h)>=2 && rank3(s)==3);
        cases.push_back({id,h,s});
    }
    assert(join || !cases.empty());
    m64 outer[64][64]{};
    for(int u=0;u<64;++u)for(int v=0;v<64;++v)
        for(int i=0;i<6;++i)if(u>>i&1)outer[u][v]|=(m64)v<<(8*i);
    unsigned visited[3]{};
    auto visit=[&](m64 b,unsigned r){
        ++visited[r];
        m64 p[6],c=0,x=b;
        m64 xt=alternate?dual(b):0;
        for(int j=0;j<6;++j){
            p[j]=alternate && (j&1) ? xt:x;
            c^=p[j];
            x=rotate_both(x);if(alternate)xt=rotate_both(xt);
        }
        assert(x==b);
        if(join){
            m64 key=p[0]^p[1]^p[2];
            // First pass indexes all images for support 7. After sorting, the
            // second pass joins all four other supports against the index.
            if(cases.empty()){seven.emplace_back(key,b);return;}
            for(unsigned mask:{3u,5u,15u,23u}){
                m64 z=common;
                for(unsigned q=mask;q;q&=q-1)z^=p[countr_zero(q)];
                auto it=lower_bound(seven.begin(),seven.end(),make_pair(z,m64(0)));
                while(it!=seven.end() && it->first==z){
                    cout<<mask<<" "<<b<<" "<<it->second<<"\n";
                    ++it;
                }
            }
            return;
        }
        for(auto t:cases){
            m64 a=t.target;
            if(popcount(t.mask)==5)a^=c^p[countr_zero(63^t.mask)];
            else for(unsigned q=t.mask;q;q&=q-1)a^=p[countr_zero(q)];
            unsigned z=rank3(a);
            if(z<=2)cout<<t.id<<" "<<a<<" "<<b<<" "<<z<<" "<<r<<"\n";
        }
    };
    auto sweep=[&](){
    visit(0,0);
    for(int u=1;u<64;u++)for(int x=1;x<64;x++)visit(outer[u][x],1);
    // Each two-space has one ordered basis u < v < (u XOR v).
    for(int u=1;u<64;u++)for(int v=u+1;v<64;v++)if(v<(u^v))
        for(int x=1;x<64;x++)for(int y=1;y<64;y++)if(x!=y)
            visit(outer[u][x]^outer[v][y],2);
    assert(visited[0]==1 && visited[1]==3969 && visited[2]==651*63*62);
    };
    sweep();
    if(join){
        sort(seven.begin(),seven.end());
        cases.push_back({0,0,0});
        for(auto& n:visited)n=0;
        sweep();
    }
    cerr<<"targets "<<cases.size()<<" matrices per target "<<visited[0]+visited[1]+visited[2]<<endl;
}
