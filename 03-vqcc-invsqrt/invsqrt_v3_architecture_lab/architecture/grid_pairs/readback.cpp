// SPDX-License-Identifier: Apache-2.0
// Standalone bit-sliced KMB v2 reader. Consume actual primitive opcodes,
// including every HMR, classical guard, signed phase and final swap.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <vector>
#include <array>
#include <bit>
#include <random>
#include <iostream>
using namespace std;
using U=uint32_t;
using W=uint64_t;
struct Stream{
    FILE *f=nullptr;
    vector<uint8_t> buf=vector<uint8_t>(1<<19);
    size_t i=0,n=0;W left=0;
    void open(W start,W length){
        f=fopen("invsqrt.kmb","rb");assert(f);int status=fseek(f,long(start),SEEK_SET);assert(!status);
        left=length;
    }
    inline uint8_t byte(){
        if(i==n){n=fread(buf.data(),1,min<W>(buf.size(),left),f);assert(n);i=0;left-=n;}
        return buf[i++];
    }
    inline U u32(){
        U v=0;
        if(i+4<=n){__builtin_memcpy(&v,&buf[i],4);i+=4;}
        else for(int j=0;j<4;++j)v|=U(byte())<<(8*j);
        return v;
    }
    inline W u64(){W v=u32();return v|(W(u32())<<32);}
    bool done()const{return left==0&&i==n;}
    ~Stream(){if(f)fclose(f);}
};
template<typename T>T readword(FILE*f){T t;auto len=fread(&t,sizeof(T),1,f);assert(len==1);return t;}
int main(int argc,char**argv){
    const W seed=argc>1?stoull(argv[1]):8107;
    mt19937_64 rnd(seed);
    array<Stream,12>s;
    FILE *f=fopen("invsqrt.kmb","rb");assert(f);
    assert(readword<W>(f)==0x26d329c3d5c750d7ULL&&readword<W>(f)==0xbfb8f234689fcce3ULL);
    assert(readword<U>(f)==2&&readword<U>(f)==36);
    U bits=readword<U>(f);assert(readword<U>(f)==1);
    W nums[9];for(W& x:nums)x=readword<W>(f);
    W l[12];
    for(int i=0;i<12;i++){
        assert(readword<W>(f)==W(i));l[i]=readword<W>(f);
        s[i].open(ftell(f),l[i]);int status=fseek(f,long(l[i]),SEEK_CUR);assert(!status);
    }
    assert(fgetc(f)==EOF);fclose(f);
    assert(nums[0]==l[1]&&nums[1]*4==l[2]&&nums[2]*4==l[5]&&nums[3]*4==l[7]&&nums[4]*4==l[8]&&nums[5]*4==l[9]&&nums[6]*16==l[10]);
    assert(s[0].u32()==1&&s[0].u32()==22&&s[0].byte()=='x');
    for(int j=0;j<22;++j)assert(s[0].u32()==(0x80000000u+unsigned(j)));
    assert(s[11].u64()==0);
    vector<W> cb(bits);vector<bool> known(bits);
    W q[36]={},angle[64]={},sign=0,active=~W(0),products=0,static_cost=0,measurements=0;
    U x[64];W expected[64];
    for(int i=0;i<64;++i){
        cin>>x[i]>>expected[i];assert(cin&&x[i]&&x[i]<=3133452);
        for(int j=0;j<22;j++)if((x[i]>>j)&1)q[j]|=W(1)<<i;
    }
    vector<W> stack;
    for(W i=0;i<nums[0];++i){
        unsigned op=s[1].byte();
        W mask=active;
        if(op&128){
            U b=s[9].u32();assert(b<bits&&known[b]);mask&=cb[b];
            if(op==129){stack.push_back(active);active=mask;continue;}
            op^=128;
        }
        int r=(op>>4)&3;
        U a=0,b=0,c=0,id=0;
        if(r==1)a=s[7].u32();
        if(r==2){a=s[5].u32();b=s[6].u32();assert(a!=b);}
        if(r==3){a=s[2].u32();b=s[3].u32();c=s[4].u32();assert(a!=b&&b!=c&&a!=c);products+=popcount(mask);++static_cost;}
        if(op&64){id=s[8].u32();assert(id<bits);}
        assert(a<36&&b<36&&c<36);
        switch(op){
          case 0:sign^=mask;break;
          case 1:assert(!stack.empty());active=stack.back();stack.pop_back();break;
          case 16:sign^=q[a]&mask;break;
          case 17:q[a]^=mask;break;
          case 19:{
            assert(s[10].u64()==0);W t=s[10].u64(),z=mask&q[a];
            while(z){angle[countr_zero(z)]+=t;z&=z-1;}
            break;
          }
          case 32:sign^=q[a]&q[b]&mask;break;
          case 33:q[b]^=q[a]&mask;break;
          case 34:{W v=(q[a]^q[b])&mask;q[a]^=v;q[b]^=v;break;}
          case 48:sign^=q[a]&q[b]&q[c]&mask;break;
          case 49:q[c]^=q[a]&q[b]&mask;break;
          case 50:{W v=(q[c]^q[b])&q[a]&mask;q[c]^=v;q[b]^=v;break;}
          case 64:assert(known[id]);cb[id]&=~mask;break;
          case 66:assert(known[id]);cb[id]^=mask;break;
          case 80:
            assert(!known[id]);known[id]=true;++measurements;
            cb[id]=rnd()&mask;sign^=q[a]&cb[id];q[a]&=~mask;break;
          default:cerr<<"unexpected operation "<<op<<endl;return 3;
        }
    }
    assert(stack.empty());for(auto& t:s)assert(t.done());
    for(int i=0;i<64;i++){
        W v=0;for(int j=0;j<36;++j)v|=((q[j]>>i)&1)<<j;
        W actual=angle[i]+((sign>>i)<<63);
        if(v!=x[i]||actual!=expected[i]){
            cerr<<"mismatch "<<x[i]<<" data "<<v<<" phase "<<actual<<" vs "<<expected[i]<<endl;
            return 1;
        }
    }
    cout<<nums[0]<<" "<<measurements<<" "<<static_cost<<" "<<products<<endl;
}
