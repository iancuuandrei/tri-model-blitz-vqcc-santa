// SPDX-License-Identifier: Apache-2.0
// Based on grid_pairs/readback.cpp. Load all KMB streams once, execute
// 1024 independent shots per packet and check every legal input.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstring>
#include <vector>
#include <array>
#include <bit>
#include <thread>
#include <random>
#include <iostream>
#include <fstream>
#include <atomic>
#include <string>
#include <algorithm>
using namespace std;
using U=uint32_t;
using W=uint64_t;
struct Stream{
    vector<uint8_t> v;
    size_t i=0;
    template<class T>T read(){
        assert(i+sizeof(T)<=v.size());
        T z;memcpy(&z,v.data()+i,sizeof(T));i+=sizeof(T);return z;
    }
    U u32(){return read<U>();}
    W u64(){return read<W>();}
    U byte(){return read<uint8_t>();}
};
struct Gate{
    uint8_t op,a,b,c;
    U cond,bit;
    W angle;
};
struct Row{W expected,target,tol;};
static constexpr int L=16,N=3133452,shots=L*64;
struct alignas(64) Vec { W v[L]; };
struct Totals {
    W count=0,cost=0,margin=~W(0),mx=0;
    double ratio=0.;
    int worst=0;
};
template<class T>T nextval(ifstream& in){
    T a;in.read((char*)&a,sizeof(T));assert(in);return a;
}
int main(int argc,char**argv){
    assert(argc==5);
    int nt=stoi(argv[3]);W seed=stoull(argv[4]);assert(nt>0&&nt<=16);
    ifstream in(argv[1],ios::binary);assert(in);
    assert(nextval<W>(in)==0x26d329c3d5c750d7ULL&&nextval<W>(in)==0xbfb8f234689fcce3ULL);
    assert(nextval<U>(in)==2&&nextval<U>(in)==36);
    U bits=nextval<U>(in);assert(nextval<U>(in)==1);
    W nums[9];for(W& x:nums)x=nextval<W>(in);
    Stream s[12];
    for(int i=0;i<12;i++){
        assert(nextval<W>(in)==W(i));size_t size=nextval<W>(in);
        s[i].v.resize(size);if(size)in.read((char*)s[i].v.data(),size);assert(in);
    }
    assert(in.peek()==EOF);
    assert(s[0].u32()==1&&s[0].u32()==22&&s[0].byte()=='x');
    for(int j=0;j<22;j++)assert(s[0].u32()==(0x80000000u+unsigned(j)));
    assert(s[11].u64()==0);
    vector<Gate> ops;vector<bool> known(bits);
    int depth=0;W static_cost=0;
    for(W i=0;i<nums[0];++i){
        U op=s[1].byte();
        U cond=bits;
        if(op&128){
            cond=s[9].u32();assert(cond<bits&&known[cond]);
            if(op!=129)op^=128;
        }
        int r=(op>>4)&3;
        U a=0,b=0,c=0,id=0;
        if(r==1)a=s[7].u32();
        if(r==2){a=s[5].u32();b=s[6].u32();assert(a!=b);}
        if(r==3){a=s[2].u32();b=s[3].u32();c=s[4].u32();assert(a!=b&&b!=c&&a!=c);++static_cost;}
        if(op&64){id=s[8].u32();assert(id<bits);}
        assert(a<36&&b<36&&c<36);
        if(op==80){assert(!known[id]);known[id]=true;}
        if(op==64||op==66)assert(known[id]);
        if(op==129)++depth;
        if(op==1)--depth;
        assert(depth>=0&&depth<32);
        W angle=0;
        if(op==19){assert(s[10].u64()==0);angle=s[10].u64();}
        ops.push_back({uint8_t(op),uint8_t(a),uint8_t(b),uint8_t(c),cond,id,angle});
    }
    assert(depth==0);
    for(auto& a:s)assert(a.i==a.v.size());
    ifstream ref(argv[2],ios::binary);vector<Row> oracle(N);
    ref.read((char*)oracle.data(),N*sizeof(Row));assert(ref&&ref.peek()==EOF);
    vector<Totals> result(nt);
    vector<thread> threads;
    #define ALL for(int lane=0;lane<L;lane++)
    #define A q[o.a].v[lane]
    #define B q[o.b].v[lane]
    #define C q[o.c].v[lane]
    #define M (mask.v[lane]&cb[o.cond].v[lane])
    for(int worker=0;worker<nt;worker++)threads.emplace_back([&,worker](){
        vector<Vec> cb(bits+1);for(W& x:cb[bits].v)x=~W(0);
        auto& z=result[worker];
        for(int base=worker*shots;base<N;base+=nt*shots){
            int limit=min(N-base,shots),sp=0;
            mt19937_64 rnd(seed+base);
            Vec q[36]={},sign={},mask=cb[bits],stack[32],valid={};
            W angles[shots]={};W products=0;
            for(int j=0;j<limit;j++){
                W bit=W(1)<<(j&63);valid.v[j>>6]|=bit;
                U x=base+j+1;
                for(int k=0;k<22;k++)if((x>>k)&1)q[k].v[j>>6]|=bit;
            }
            // Unconditional products are counted at the end in one step.
            W fixed=static_cost;
            for(const auto& o:ops){
                if(o.op>=48&&o.op<=50&&(o.cond!=bits||sp)){
                    --fixed;ALL products+=popcount(M&valid.v[lane]);
                }
                switch(o.op){
                  case 0:ALL sign.v[lane]^=M;break;
                  case 1:mask=stack[--sp];break;
                  case 129:stack[sp++]=mask;ALL mask.v[lane]&=cb[o.cond].v[lane];break;
                  case 16:ALL sign.v[lane]^=A&M;break;
                  case 17:ALL A^=M;break;
                  case 19:ALL{
                    W m=A&M;
                    while(m){angles[64*lane+countr_zero(m)]+=o.angle;m&=m-1;}
                  }break;
                  case 32:ALL sign.v[lane]^=A&B&M;break;
                  case 33:ALL B^=A&M;break;
                  case 34:ALL{W y=(A^B)&M;A^=y;B^=y;}break;
                  case 48:ALL sign.v[lane]^=A&B&C&M;break;
                  case 49:ALL C^=A&B&M;break;
                  case 50:ALL{W y=(C^B)&A&M;C^=y;B^=y;}break;
                  case 64:ALL cb[o.bit].v[lane]&=~M;break;
                  case 66:ALL cb[o.bit].v[lane]^=M;break;
                  case 80:ALL{W y=rnd()&M;sign.v[lane]^=A&y;A&=~M;cb[o.bit].v[lane]=y;}break;
                  default:cerr<<"unexpected op "<<int(o.op)<<endl;abort();
                }
            }
            assert(!sp);
            z.cost+=fixed*limit+products;
            for(int j=0;j<limit;j++){
                W restored=0;int b=j&63;
                for(int k=0;k<36;k++)restored|=((q[k].v[j>>6]>>b)&1)<<k;
                W actual=angles[j]+((sign.v[j>>6]>>b)<<63);
                const Row& r=oracle[base+j];W err=min(actual-r.target,r.target-actual);
                if(restored!=W(base+j+1)||actual!=r.expected||err>=r.tol){
                    cerr<<"mismatch at x="<<base+j+1<<" data="<<restored<<" phase="<<actual<<" expected="<<r.expected<<" error="<<err<<endl;abort();
                }
                if(r.tol-err<z.margin){z.margin=r.tol-err;z.worst=base+j+1;}
                z.ratio=max(z.ratio,double(err)/r.tol);
                z.count++;
            }
        }
    });
    for(auto& th:threads)th.join();
    Totals out;
    for(auto& r:result){
        out.cost+=r.cost;out.count+=r.count;
        if(r.margin<out.margin){out.margin=r.margin;out.worst=r.worst;}
        out.ratio=max(out.ratio,r.ratio);
    }
    assert(out.count==N);
    cout.precision(17);
    cout<<"{\"status\":\"PASS\",\"shots\":"<<out.count<<",\"operations\":"<<ops.size()
        <<",\"static\":"<<static_cost<<",\"measured\":"<<double(out.cost)/N
        <<",\"seed\":"<<seed<<",\"margin\":"<<out.margin<<",\"min_margin_x\":"<<out.worst
        <<",\"max_ratio\":"<<out.ratio<<",\"phase_mismatches\":0,\"dirty\":0}"<<endl;
}

