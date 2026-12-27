// SPDX-License-Identifier: Apache-2.0
// Independent polynomial reference. Test all x and y, including zero.
#include <cstdint>
#include <vector>
#include <iostream>
#include <cassert>
#include <bit>
using namespace std;
struct T { unsigned l,r,w; };
unsigned gf(unsigned a,unsigned b){
    unsigned z=0;
    for(int j=0;j<12;j++)z^=(0u-((b>>j)&1))&(a<<j);
    for(int j=22;j>=12;j--)if((z>>j)&1)z^=0x1053u<<(j-12);
    return z;
}
int main(){
    vector<T> vec[3]; unsigned id,l,r,w;
    while(cin>>id>>l>>r>>w){assert(id<3);vec[id].push_back({l,r,w});}
    assert(vec[0].size()==59 && vec[1].size()==42 && vec[2].size()==62);
    unsigned lin[24]{};
    for(int j=0;j<24;++j)for(auto& t:vec[0])if((t.l&t.r)>>j&1)lin[j]^=t.w;
    unsigned corr[2][4096]{};
    for(int i=0;i<2;++i)for(int j=1;j<4096;++j)corr[i][j]=corr[i][j&(j-1)]^lin[12*i+countr_zero((unsigned)j)];
    uint64_t count=0;
    // 12-bit ANFs are rebuilt from bare factors. No tables shared with tensor.py.
    for(unsigned x=0;x<4096;++x){
        const unsigned sq=gf(x,x);
        for(unsigned y=0;y<4096;++y){
            unsigned z=x|(y<<12);
            unsigned ref=gf(x,y),both=ref|(gf(sq,y)<<12);
            unsigned result[3]={corr[0][x]^corr[1][y],0,0};
            for(int j=0;j<3;j++)
                for(const auto& t:vec[j])result[j]^=-(popcount(t.l&z)&popcount(t.r&z)&1u)&t.w;
            if(result[0]!=ref||result[1]!=ref||result[2]!=both){
                cerr<<x<<" "<<y<<" "<<result[0]<<" "<<result[1]<<" "<<result[2]<<" expected "<<ref<<" "<<both<<endl;
                return 1;
            }
            ++count;
        }
    }
    cout<<"{\"pairs\":"<<count<<",\"errors\":0,\"rank42\":42,\"mixed_with_both_corrections\":59,\"frobenius_pair\":62}"<<endl;
}
