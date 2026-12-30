// SPDX-License-Identifier: Apache-2.0
#include <windows.h>
#include <psapi.h>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <cstdlib>
#include <cassert>
#include <vector>
#include <map>
#include <tuple>
using I=int64_t;using U=uint64_t;
struct Term{int care,bits,P,y,w;};
struct Input{int x,n;};
struct Atom{I pos;int x,n,code,cover,word,base;I slack;};
struct Choice{int count,zero;};
static Term raw[1<<17];
struct Target{I value,tolerance;};
static Target refs[3133452];
int main(int argc,char**argv){
 FILE*stream=fopen("scratch/rowcloud.bin","rb");assert(stream);
 FILE*tar=fopen("scratch/targets.u64","rb");assert(tar&&fread(refs,sizeof(Target),3133452,tar)==3133452);fclose(tar);
 FILE*out=fopen(argv[1],"wb");assert(out);
 I offset=0;Input g;I hist[4][11]={};I written=0;
 while(fread(&g,sizeof(g),1,stream)==1){
    assert(g.x<=3133452&&g.x>1048575&&g.n<=(1<<17));
    assert(fread(raw,sizeof(Term),g.n,stream)==g.n);
    auto r=refs[g.x-1];int ctr=0;
    for(int version=0;version<3;version++){
        std::map<int,Choice> data;
        for(int i=0;i<g.n;i++){
           auto t=raw[i];if(!t.y)continue;
           int key;
           if(version<2){
               key=(t.y+version)>>1;if(key!=((t.w+version)>>1))continue;
           }else{
               auto enc=[](int v){return ((v>>2)<<2)+((v&3)==0?0:(v&3)==3?2:1);};
               key=enc(t.y);if(key!=enc(t.w))continue;
           }
           I val=version<2?I(key)*(1<<29)+(version?-1:1)*(1<<27):I(key&~3)*(1<<28)+I(key&3)*3*(1<<27);
           I cost=r.tolerance-std::abs(val-r.value);
           if(cost>142000000)continue;
           auto &c=data[key];c.count+=1<<(17-__builtin_popcount(t.care));if(!t.bits)c.zero=1;
        }
        for(const auto &[z,c]:data){
            I val=version<2?I(z)*(1<<29)+(version?-1:1)*(1<<27):I(z&~3)*(1<<28)+I(z&3)*3*(1<<27);
            I cost=r.tolerance-std::abs(val-r.value);
            Atom a={offset,g.x,g.n,version,c.count,z,c.zero,cost};
            hist[version][c.count*10/(1<<17)]++;written++;
            assert(fwrite(&a,sizeof(a),1,out)==1);
        }
    }
    offset+=sizeof(g)+g.n*sizeof(Term);
 }
 assert(offset==_ftelli64(stream));fclose(stream);fclose(out);
 PROCESS_MEMORY_COUNTERS p{};GetProcessMemoryInfo(GetCurrentProcess(),&p,sizeof(p));
 printf("count %lld size %d peak %llu s %.2f\n",written,int(sizeof(Atom)),(unsigned long long)p.PeakWorkingSetSize,clock()/double(CLOCKS_PER_SEC));
 for(int v=0;v<3;v++){for(auto j:hist[v])printf("%lld ",j);puts("");}
}
