// SPDX-License-Identifier: Apache-2.0
// Truth vectors on all valid addresses. Each word bit has an implicit,
// immutable independent symbol, since word controls are forbidden.
#include <immintrin.h>
#include <cstdint>
#include <array>
#include <string>
#include <vector>
#include <fstream>
#include <cstdio>
#include <charconv>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <iostream>
using namespace std;
#ifndef WORD_BITS
#define WORD_BITS 7
#endif
#ifndef ADDR_COUNT
#define ADDR_COUNT 1219
#endif
constexpr int N=ADDR_COUNT,B=WORD_BITS,START=11+5*B;
static_assert(N<=1536 && B>=7 && B<=12);
static void check(bool v,const char* msg){if(!v)throw runtime_error(msg);}
struct alignas(64) Bits {
    __m512i p[3];
    void set(int j){
        p[j/512]=_mm512_or_si512(p[j/512],_mm512_maskz_set1_epi64(1u<<((j/64)&7),1ull<<(j%64)));
    }
    void operator^=(const Bits& b){for(int j=0;j<3;j++)p[j]=_mm512_xor_si512(p[j],b.p[j]);}
    Bits operator&(const Bits& b)const{
        Bits r;for(int j=0;j<3;j++)r.p[j]=_mm512_and_si512(p[j],b.p[j]);return r;
    }
    bool operator==(const Bits& b)const{
        for(int j=0;j<3;j++)if(_mm512_cmpneq_epi64_mask(p[j],b.p[j]))return false;
        return true;
    }
};
static bool word(int i){return i>=11&&i<START;}
static int wire(const char* x,char c,int cap=128){
    check(*x==c,"wire prefix");int v=-1;
    auto r=from_chars(x+1,x+strlen(x),v);
    check(r.ec==errc()&&*r.ptr=='\0'&&v>=0&&v<cap,"index");return v;
}
struct Report {int ccx=0,hmr=0,peak=0;};
static Report execute(string file,array<Bits,128>& q,const Bits& one){
    ifstream f(file);check(f.good(),"circuit");
    string line;vector<Bits> phase;
    Report r;
    while(getline(f,line)){
        if(line.empty())continue;
        char op[48]{},a[48]{},b[48]{},c[48]{},d[48]{},e[48]{};
        int n=sscanf(line.c_str(),"%47s %47s %47s %47s %47s %47s",op,a,b,c,d,e);
        string_view gate(op);
        if(gate=="APPEND_TO_REGISTER"||gate=="REGISTER")continue;
        auto id=[&](const char* x){int i=wire(x,'q');r.peak=max(r.peak,i+1);return i;};
        auto ctl=[&](const char* x){int i=id(x);check(!word(i),"word control");return i;};
        if(gate=="X"&&n==2)q[id(a)]^=one;
        else if(gate=="CX"&&n==3){
            int i=ctl(a),j=id(b);check(i!=j,"alias");q[j]^=q[i];
        } else if(gate=="CCX"&&n==4){
            int i=ctl(a),j=ctl(b),k=id(c);
            check(i!=j&&i!=k&&j!=k,"alias");q[k]^=q[i]&q[j];r.ccx++;
        } else if(gate=="HMR"&&n==3){
            int i=id(a);check(i>=START&&wire(b,'b',50000)==r.hmr,"HMR");
            phase.push_back(q[i]);q[i]=Bits{};r.hmr++;
        } else {
            auto guard=[&](const char* test,const char* idx)->Bits&{
                check(string_view(test)=="if","guard");return phase.at(wire(idx,'b',r.hmr));
            };
            if(gate=="NEG"&&n==3)guard(a,b)^=one;
            else if(gate=="Z"&&n==4)guard(b,c)^=q[ctl(a)];
            else if(gate=="CZ"&&n==5)guard(c,d)^=q[ctl(a)]&q[ctl(b)];
            else throw runtime_error("unrecognized: "+line);
        }
    }
    check(f.eof(),"input error");
    for(auto& v:phase)check(v==Bits{},"nonzero HMR sign");
    for(int i=START;i<128;i++)check(q[i]==Bits{},"scratch");
    return r;
}
int main(int argc,char**argv){
    check(argc==2,"proof folder");
    string root=string(argv[1])+"/";
    array<uint16_t,N*75> w{};
    ifstream F(root+"words.bin",ios::binary);
    F.read((char*)w.data(),sizeof(w));check(F.gcount()==sizeof(w)&&F.peek()==EOF,"angle file");
    array<Bits,128> init{};Bits one{};
    for(int a=0;a<N;a++){
        one.set(a);
        for(int j=0;j<11;j++)if(a>>j&1)init[j].set(a);
    }
    auto q=init;
    int total=0,m=0,peak=0;
    for(int step=0;step<30;step++){
        int k=step<15?step:29-step;
        auto r=execute(root+to_string(k)+".kmx",q,one);
        if(step<15){total+=r.ccx;m+=r.hmr;peak=max(peak,r.peak);}
        for(int i=0;i<11;i++)check(q[i]==init[i],"selection");
        int block=step<15?k:k-1;
        for(int i=0;i<5*B;i++){
            Bits v{};
            if(block>=0)for(int a=0;a<N;a++){
                int x=w[a*75+5*block+i/B];check(x<(1<<B),"word width");
                if((x>>(i%B))&1)v.set(a);
            }
            check(q[11+i]==v,"incorrect partial XOR");
        }
    }
    check(q==init&&total>0&&m>0,"round trip");
    cout<<"{\"status\":\"PASS\",\"avx512\":true,\"valid_addresses\":"<<N
        <<",\"formal_input_bits\":"<<5*B<<",\"forward_stages\":15,\"reverse_stages\":15,"
          "\"word_controls\":0,\"peak_wire_plus_one\":"<<peak<<",\"hmr_per_pass\":"<<m
          <<",\"ccx_per_pass\":"<<total<<",\"phase_free\":true,\"restores_input\":true}\n";
}
