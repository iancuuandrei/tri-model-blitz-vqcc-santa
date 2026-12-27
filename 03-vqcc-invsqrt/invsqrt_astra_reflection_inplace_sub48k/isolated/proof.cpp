// SPDX-License-Identifier: Apache-2.0
// Universal HMR proof for the emitted gate subset. Track the coefficient
// (a truth table of x) of each independent measurement in the phase sign.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>
#include <map>
#include <array>
using namespace std;
using U=uint64_t;
struct Op{int code,a,b,c,m;};
constexpr int N=3133452, B=512;
int main(int argc,char **argv){
    if(argc!=4)throw runtime_error("proof FILE.kmx angles.tsv words.raw");
    ifstream text(argv[1]),dict(argv[2]);
    if(!text||!dict)throw runtime_error("missing source");
    ofstream word(argv[3],ios::binary);
    map<string,int> angles;
    string s,angle; int id;
    while(dict>>id>>angle)angles[angle]=id;
    int nw=0,nm=0,nreg=0,registered=0,nrots=0;
    vector<int> seen,scope,uses;
    int block=-1,blocks=0;
    vector<Op> op;
    map<string,int> code{{"X",0},{"CX",1},{"CCX",2},{"CSWAP",3},{"HMR",4},{"Z",5},{"CZ",6},{"NEG",7},{"Z_POW",8}};
    U rots=0;
    while(getline(text,s)){
        istringstream f(s);string g,t;
        if(!(f>>g))continue;
        if(g=="REGISTER"){if(s!="REGISTER r0 \"x\""||registered++)throw runtime_error("schema"); continue;}
        if(g=="APPEND_TO_REGISTER"){
            if(s!="APPEND_TO_REGISTER q"+to_string(nreg++)+" r0")throw runtime_error("register");
            continue;
        }
        if(g=="PUSH_CONDITION"){
            if(block>=0||!(f>>t)||t!="if"||!(f>>t)||t[0]!='b')throw runtime_error("invalid PUSH");
            block=stoi(t.substr(1));
            if(!seen.at(block)||scope.at(block)!=-1||op.empty()||op.back().code!=4||op.back().m!=block)
                throw runtime_error("missing independent HMR before block");
            op.push_back({9,0,0,0,block});blocks++;
            continue;
        }
        if(g=="POP_CONDITION"){
            if(block<0)throw runtime_error("unbalanced conditions");
            op.push_back({10,0,0,0,block});block=-1;continue;
        }
        int k=code.at(g); Op o{k,0,0,0,-1}; int *qq[]={&o.a,&o.b,&o.c};
        int ar[]={1,2,3,3,1,1,2,0,1};
        for(int i=0;i<ar[k];i++){
            if(!(f>>t)||t[0]!='q')throw runtime_error("qubit");
            *qq[i]=stoi(t.substr(1));
            nw=max(nw,*qq[i]+1);
        }
        if(k>=4 && k<=7){
            if(k!=4&&(!(f>>t)||t!="if"))throw runtime_error("unconditional phase");
            if(!(f>>t)||t[0]!='b')throw runtime_error("bit");
            o.m=stoi(t.substr(1));nm=max(nm,o.m+1);seen.resize(nm);
            scope.resize(nm,-1);uses.resize(nm,-2);
            if(k==4){if(seen.at(o.m)++)throw runtime_error("bit reuse");scope[o.m]=block;}
            else {
                if(!seen.at(o.m))throw runtime_error("before HMR");
                if(scope.at(o.m)!=block && o.m!=block)throw runtime_error("conditional phase escaping its block");
                if(uses.at(o.m)!=-2 && uses.at(o.m)!=block)throw runtime_error("phase shared across scopes");
                uses[o.m]=block;
            }
        }else if(k==8){
            if(block!=-1)throw runtime_error("conditional fine phase");
            f>>t;
            o.b=angles.at(t);nrots++;
            if(o.b<0||o.b>=64||(rots>>o.b&1))throw runtime_error("rotation collision");
            rots|=U(1)<<o.b;
        }
        if(f>>t)throw runtime_error("unsupported branch or trailing token");
        op.push_back(o);
    }
    if(nreg!=22||registered!=1||block!=-1)throw runtime_error("wrong schema");
    vector<array<U,B>> q(nw),debt(nm);
    vector<U> w(B*64);
    for(int base=1;base<=N;base+=B*64){
        int n=min(B*64,N+1-base),z=(n+63)/64;
        for(auto &a:q)fill_n(a.data(),z,0);
        fill(w.begin(),w.end(),0);
        for(int i=0;i<n;i++)for(int j=0;j<22;j++)q[j][i>>6]|=U((base+i)>>j&1)<<(i&63);
        const auto initial=q;
        auto boundary=q;
        for(const auto &o:op){
            auto a=q[o.a].data(),b=q[o.code==8?0:o.b].data(),c=q[o.c].data();
            auto d=o.m<0?nullptr:debt[o.m].data();
            switch(o.code){
            case 0: for(int i=0;i<z;i++)a[i]=~a[i];break;
            case 1: for(int i=0;i<z;i++)b[i]^=a[i];break;
            case 2: for(int i=0;i<z;i++)c[i]^=a[i]&b[i];break;
            case 3: for(int i=0;i<z;i++){U u=a[i]&(b[i]^c[i]);b[i]^=u;c[i]^=u;}break;
            case 4: for(int i=0;i<z;i++){d[i]=a[i];a[i]=0;}break;
            case 5: for(int i=0;i<z;i++)d[i]^=a[i];break;
            case 6: for(int i=0;i<z;i++)d[i]^=a[i]&b[i];break;
            case 7: for(int i=0;i<z;i++)d[i]=~d[i];break;
            case 8: for(int i=0;i<n;i++)w[i]|=((a[i>>6]>>(i&63))&1)<<o.b;break;
            case 9: boundary=q;break;
            case 10:
                // Every PUSH is evaluated with its independent trigger on. A skipped
                // block is identity. No interior outcome is referenced outside it.
                for(int j=0;j<nw;j++)for(int i=0;i<z;i++){
                    U v=q[j][i]^boundary[j][i];
                    if(i==z-1&&n%64)v&=(U(1)<<(n%64))-1;
                    if(v)throw runtime_error("a PUSH changes data");
                }
                break;
            }
        }
        for(int j=0;j<nw+nm;j++)for(int i=0;i<z;i++){
            U v=(j<nw?q[j][i]^initial[j][i]:debt[j-nw][i]);
            if(i==z-1&&n%64)v&=(U(1)<<(n%64))-1;
            if(v){
                printf("failure x=%d %s%d\n",base+64*i+__builtin_ctzll(v),j<nw?"q":"m",j<nw?j:j-nw);
                return 1;
            }
        }
        word.write((char*)w.data(),8*n);
    }
    if(!word)throw runtime_error("output write");
    printf("{\"n\":%d,\"Q\":%d,\"hmr_variables\":%d,\"rotations_including_clifford\":%d,\"branch_residuals\":0,\"bad_outputs\":0,\"ops\":%lld,\"conditional_replays\":%d}\n",N,nw,nm,nrots,(long long)op.size(),blocks);
}
