// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <algorithm>
#include <vector>
int main(int argc,char**argv){
    assert(argc>=3);
    FILE*f=fopen(argv[1],"rb"); assert(f);
    std::vector<std::vector<unsigned>> data(32768);
    unsigned z[2];long long n=0;
    while(fread(z,4,2,f)==2){
        assert(z[0]<262144 && z[1]<32768);
        data[z[1]].push_back(z[0]); n++;
    }
    fclose(f);assert(n==3133452);
    FILE*g=fopen(argv[2],"wb");assert(g);
    std::vector<unsigned char> vals(262144);
    for(int t=-1;t<15;t++){
        const unsigned b=t<0?0:1<<t;
        std::fill(vals.begin(),vals.end(),0);
        for(unsigned j=0;j<data.size();j++)if(!(j&b)){
            const auto &r=data[j^b];
            for(auto x:data[j]){
                for(auto y:r)vals[x^y]=1;
            }
        }
        fwrite(vals.data(),1,vals.size(),g);
    }
    fclose(g);
}
