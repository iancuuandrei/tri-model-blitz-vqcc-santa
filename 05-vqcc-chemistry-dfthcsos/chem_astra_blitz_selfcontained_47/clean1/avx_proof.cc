// SPDX-License-Identifier: Apache-2.0
// Independent bit-sliced simulation of Google's deserialized instructions.
// The reverse traversal applies the same XOR loader in reverse batch order,
// as required by the verifier. HMR is a reset with a formal random sign.
#include <cstdint>
#include <immintrin.h>
#include <cstdlib>
#include <array>
#include <vector>
#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace std;
void require(bool ok,const string& msg){if(!ok)throw runtime_error(msg);}
constexpr int N=1219;
struct alignas(64) Bits {
    __m512i a[3]{};
    void set(int j){reinterpret_cast<uint64_t*>(a)[j/64]|=1ull<<(j%64);}
    Bits operator&(const Bits& b)const{
        Bits x;for(int i=0;i<3;i++)x.a[i]=_mm512_and_si512(a[i],b.a[i]);return x;
    }
    void operator^=(const Bits& b){for(int i=0;i<3;i++)a[i]=_mm512_xor_si512(a[i],b.a[i]);}
    bool operator==(const Bits& b)const{
        for(int i=0;i<3;i++)if(_mm512_cmpneq_epi64_mask(a[i],b.a[i]))return false;
        return true;
    }
};
using Wire=array<Bits,128>;
using Output=array<Bits,35>;
int id(const string&s,char c){require(s.size()>=2&&s[0]==c,"token");int k=stoi(s.substr(1));require(k>=0&&(c=='b'||k<128),"width");return k;}
void apply(const string& filename,Wire& q,const Bits& all,int &tof,int &hmr){
    ifstream f(filename);require(bool(f),filename);string line;map<int,Bits> m;
    while(getline(f,line)){
        istringstream in(line);string op;
        if(!(in>>op)||op=="REGISTER"||op=="APPEND_TO_REGISTER")continue;
        string t;vector<int> qs;int bit=-1;bool cond=false;
        while(in>>t){
            if(t=="if"){cond=true;continue;}
            if(t.front()=='b'){bit=id(t,'b');continue;}
            int i=id(t,'q');for(int j:qs)require(i!=j,"alias");
            qs.push_back(i);
        }
        if(op=="HMR"){
            require(qs.size()==1&&qs[0]>=46&&!cond&&bit>=0&&!m.count(bit),"HMR");
            m[bit]=q[qs[0]];q[qs[0]]={};hmr++;continue;
        }
        bool phase=op=="NEG"||op=="Z"||op=="CZ";
        require(phase||op=="X"||op=="CX"||op=="CCX","whitelist "+line);
        require(phase==cond&&(phase?m.count(bit)!=0:bit<0),"condition");
        int degree=(op=="CCX"||op=="CZ")?2:(op=="CX"||op=="Z")?1:0;
        require(qs.size()==size_t(degree+!phase),"arity");
        Bits x=all;
        for(int j=0;j<degree;j++){
            require(qs[j]<11||qs[j]>=46,"word control");
            x=x&q[qs[j]];
        }
        if(phase)m[bit]^=x;
        else{q[qs.back()]^=x;tof+=op=="CCX";}
    }
    for(auto&kv:m)require(kv.second==Bits{},"phase coefficient");
}
int main(int argc,char** argv){
    require(argc==2,"pass a proof_inputs folder");string d=string(argv[1])+"/";
    array<Output,16> expected{};
    Wire q{};Bits all;
    for(int i=0;i<N;i++){all.set(i);for(int j=0;j<11;j++)if(i>>j&1)q[j].set(i);}
    // 35 additional coordinates carry the independent input coefficients.
    for(int i=0;i<35;i++)q[11+i].set(N+i);
    Wire base=q;
    for(int k=0;k<15;k++){
        ifstream f(d+to_string(k)+".bin",ios::binary);
        for(int i=0;i<N;i++){
            uint64_t x;f.read((char*)&x,8);require(bool(f)&&x<(1ull<<35),"table");
            for(int j=0;j<35;j++)if(x>>j&1)expected[k+1][j].set(i);
        }
        require(f.peek()==EOF,"length");
    }
    int counts[2]{},hmrs[2]{};
    for(int i=0;i<30;i++){
        int rev=i>=15,k=rev?29-i:i;
        apply(d+to_string(k)+".txt",q,all,counts[rev],hmrs[rev]);
        auto target=base;
        for(int j=0;j<35;j++)target[11+j]^=expected[k+!rev][j];
        require(q==target,"bad batch "+to_string(k));
    }
    require(q==base&&counts[0]==counts[1],"roundtrip");
    cout<<"{\"avx512\":true,\"addresses\":1219,\"independent_input_bits\":35,\"forward\":15,\"reverse\":15,\"ccx_per_pass\":"<<counts[0]<<",\"hmr_per_pass\":"<<hmrs[0]<<",\"all_phase_coefficients_zero\":true,\"restored\":true}\n";
}
