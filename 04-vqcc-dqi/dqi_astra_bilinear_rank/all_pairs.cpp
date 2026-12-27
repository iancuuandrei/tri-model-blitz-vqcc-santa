// Exhaustively evaluate a file of binary 12 x 12 x 12 decompositions.
// Every lane represents a distinct b. The reference uses schoolbook polynomial
// long division, independently of the Python embedding and interpolation code.
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
using namespace std;
using u64=uint64_t;
struct Term {unsigned u,v,w;};
struct alignas(64) Plane {u64 x[64];};
struct Row {Plane p[12];};
static Plane masks[4096];
static Row want[4096];
static int product(int x,int y){
    int z=0;
    for(int j=0;j<12;j++)z^=(-(y>>j&1))&(x<<j);
    for(int j=22;j>=12;j--)z^=(-(z>>j&1))&(0x1053<<(j-12));
    return z;
}
int main(int argc,char** argv){
    if(argc!=2){cerr<<"use all_pairs results/pairs.in\n";return 2;}
    for(int v=0;v<4096;v++)for(int b=0;b<4096;b++)
        masks[v].x[b>>6]|=u64(__builtin_parity(b&v))<<(b&63);
    for(int a=0;a<4096;a++)for(int b=0;b<4096;b++){
        unsigned z=product(a,b);
        for(;z;z&=z-1)want[a].p[countr_zero(z)].x[b>>6]|=u64(1)<<(b&63);
    }
    ifstream in(argv[1]);
    if(!in){cerr<<"input not accessible\n";return 1;}
    string name;int r,num=0;
    cout<<"source,terms,pairs,mismatches\n";
    while(in>>name){
        if(!(in>>r)||r<1||r>128)throw runtime_error("bad term count");
        vector<Term> rows(r);
        for(auto& t:rows)if(!(in>>t.u>>t.v>>t.w)||!t.u||!t.v||!t.w||(t.u|t.v|t.w)>4095)
            throw runtime_error("bad term");
        for(unsigned a=0;a<4096;a++){
            Row got{};
            for(auto [u,v,w]:rows)if(__builtin_parity(u&a)){
                for(;w;w&=w-1){
                    Plane &p=got.p[countr_zero(w)];
                    const auto &m=masks[v];
                    for(int j=0;j<64;j++)p.x[j]^=m.x[j];
                }
            }
            if(memcmp(&got,&want[a],sizeof got)){
                cerr<<name<<" failed for a="<<a<<"\n";return 1;
            }
        }
        cout<<name<<","<<r<<",16777216,0\n";
        num++;
    }
    cerr<<"Checked every 12-bit input pair for "<<num<<" files\n";
    return !num;
}
