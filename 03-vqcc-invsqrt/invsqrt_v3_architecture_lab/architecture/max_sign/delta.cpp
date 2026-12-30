// Independent certificate builder. For low differences use *projected*
// (address,label) windows in place of 17-dimensional lifts.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace std;
int main(){
    constexpr int N=3133452, K=1<<15;
    vector<uint32_t> vals(N);
    FILE* f=fopen("pairs.tmp","rb"); assert(f);
    assert(fread(vals.data(),4,N,f)==N); fclose(f);
    vector<uint8_t> v(N);
    f=fopen("tag.tmp","rb"); assert(f);
    assert(fread(v.data(),1,N,f)==N); fclose(f);
    vector<vector<int>> hi(K);
    for (int i=0;i<N;i++) hi[vals[i]>>17].push_back(((vals[i]&131071)<<1)|v[i]);
    vector<uint8_t> flags(131072);
    for(auto &bucket:hi) for(int i=0;i<(int)bucket.size();i++) for(int j=0;j<=i;j++){
        int d=bucket[i]^bucket[j];
        flags[d>>1] |= (1<<(d&1));
    }
    f=fopen("delta.tmp","wb"); assert(f);
    fwrite(flags.data(),1,flags.size(),f);
    // Both candidate extensions are checked against the *same* independently replayed data.
    for(int sel=0;sel<2;sel++){
        vector<vector<int>> reduced(K);
        for(int i=0;i<K;i++){
            bool seen[512]={};
            for(int e:hi[i]){
                int a=((e>>1)&127)|(((e>>(16+sel))&1)<<7);
                int b=(e&1)^((e>>17)&(1-sel));
                if (!seen[2*a+b]) reduced[i].push_back(2*a+b);
                seen[2*a+b]=true;
            }
        }
        for(int bit=1;bit<K;bit*=2){
            uint8_t observed[512]={};
            for(int i=0;i<K;i++) if(i&bit){
                for(int l:reduced[i]) for(int r:reduced[i^bit]) observed[l^r]=1;
            }
            fwrite(observed,1,512,f);
        }
    }
    fclose(f);
}
