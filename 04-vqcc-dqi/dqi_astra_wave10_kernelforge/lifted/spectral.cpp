// SPDX-License-Identifier: Apache-2.0
// Explicit XOR/AND circuit generator for 4095 zero indicators, with unconstrained width.
// Each recovered norm bit depends only on the sampled prefix and prior work.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <vector>
using namespace std;
constexpr int N=4095;
int ex[2*N],lg[N+1];
int mul(int x,int y){return x&&y?ex[lg[x]+lg[y]]:0;}
int powf2(int x,int e){return e?(x?ex[lg[x]*e%N]:0):1;}
int trace4(int a){
    int u=0;
    for(int i=0;i<6;i++)u^=a,a=powf2(a,4);
    assert(powf2(u,4)==u);
    return u;
}
void init(){
    int v=1;
    for(int i=0;i<N;i++){
        assert(!lg[v]&&(v!=1||i==0));
        ex[i]=ex[N+i]=v;lg[v]=i;v*=2;if(v&4096)v^=0x1053;
    }
    assert(v==1);
}
vector<int> insert_root(const vector<int>& a,int root){
    vector<int>b(a.size()+1);
    for(int i=0;i<(int)a.size();i++){b[i]^=mul(a[i],root);b[i+1]^=a[i];}
    return b;
}
struct Step{
    int samples,columns[2];
    vector<int> taps;
    vector<vector<int>> feedback;
};
vector<int> support(const vector<int>& bits){
    vector<int> out;
    for(int j=0;j<(int)bits.size();j++){assert(bits[j]<=1);if(bits[j])out.push_back(j);}
    return out;
}
void arr(ostream& o,const vector<int>& a){
    o<<'[';bool first=true;
    for(int i:a){if(!first)o<<',';o<<i;first=false;}o<<']';
}
array<Step,6> synth(){
    array<set<int>,N> modes;
    // Use ordered even/odd twists. This does not rely on an interval approximation.
    for(int s=0;s<12;s+=2)for(int t=1;t<12;t+=2)for(int a=0;a<36;a++)for(int b=0;b<36;b++)
        modes[((a<<s)+(b<<t))%N].insert(((1<<s)+(1<<t))%13);
    int h[7]={};for(auto&a:modes)h[min(6,(int)a.size())]++;
    array<Step,6> steps{};
    int total=0;
    ofstream out("receipts/spectral_xor_circuit.json");
    out<<"{\"modulus\":4179,\"primitive\":2,\"order13\":"<<ex[315]<<",\"steps\":[\n";
    for(int r=0;r<6;r++){
        auto &st=steps[r];
        int gamma=ex[315*r];
        for(int j=0;j<12;j++){
            int u=trace4(mul(gamma,1<<j));
            assert(u==0||u==1||u==ex[1365]||u==(1^ex[1365]));
            if(u==1||u==(1^ex[1365]))st.columns[0]|=1<<j;
            if(u==ex[1365]||u==(1^ex[1365]))st.columns[1]|=1<<j;
        }
        vector<vector<int>> coeff(r,vector<int>(N));
        vector<int> rec{1};
        for(int k=0;k<N;k++){
            if((int)modes[k].size()>r){rec=insert_root(rec,ex[k]);continue;}
            if(modes[k].empty())continue;
            vector<int> minimal{1};
            for(int e:modes[k])minimal=insert_root(minimal,ex[315*e]);
            vector<int> p(r+1);p[r]=1;
            for(int j=r;j>=(int)minimal.size()-1;j--){
                int m=p[j];
                for(int l=0;l<(int)minimal.size();l++)
                    p[j-l]^=mul(m,minimal[minimal.size()-1-l]);
            }
            assert(p[r]==0);
            for(int j=0;j<r;j++)coeff[j][k]=p[j];
            for(int e:modes[k]){
                int got=0;
                for(int j=r-1;j>=0;j--)got=mul(got,ex[315*e])^p[j];
                assert(got==ex[(315*e*r)%N]);
            }
        }
        st.samples=(int)rec.size()-1;
        total+=st.samples;assert(rec.back()==1);rec.pop_back();st.taps=support(rec);
        if(r)out<<",\n";
        out<<"{\"forms\":["<<st.columns[0]<<","<<st.columns[1]<<"],\"sample_count\":"<<st.samples<<",\"recurrence\":";
        arr(out,st.taps);out<<",\"cyclic_filters\":[";
        for(int j=0;j<r;j++){
            vector<int> kernel(N);
            for(int k=0;k<N;k++)if(coeff[j][k]){
                assert(coeff[j][(2*k)%N]==mul(coeff[j][k],coeff[j][k]));
                int z=lg[coeff[j][k]];
                for(int s=0;s<N;s++){
                    kernel[s]^=ex[z];
                    z-=k;if(z<0)z+=N;
                }
            }
            st.feedback.push_back(support(kernel));
            if(j)out<<',';
            arr(out,st.feedback.back());
        }
        out<<"]}";
    }
    out<<"\n]}\n";
    cout<<"rank histogram";for(auto i:h)cout<<' '<<i;
    cout<<"\nsample lengths";for(auto &u:steps)cout<<' '<<u.samples;
    cout<<"\npair ANDs "<<total<<", final ANDs "<<5*N<<", full ANDs "<<total+5*N<<'\n';
    assert(total==14082);
    for(int v=0;v<=N;v++){
        bool zero=true;
        for(auto& step:steps)for(int l:step.columns)if(popcount(unsigned(l&v))%2)zero=false;
        assert(zero==(v==0));
    }
    return steps;
}
#include "optimized.hpp"
int main(int argc,char**){
    init();
    auto rules=argc>1?synth_optimized():synth();
    mt19937 gen(20261226);
    // Packed 64 independent assignment tests, including non-split, constant and zero polynomials.
    static uint64_t raw[12][N],truth[N],word[6][N];
    for(int t=0;t<64;t++){
        int a[36]={};
        if(t==1)a[0]=1;
        if(t==2)a[35]=1;
        if(t==3)a[0]=a[35]=1;
        if(t>=4)for(int& x:a)x=gen()%4096;
        if(t>=4&&t<32){
            // Distinct assigned roots, exact factorization.
            fill(a,a+36,0);a[0]=1;
            for(int d=0;d<35;d++){
                int z=ex[(157*d+29*t)%N];
                for(int j=d+1;j>=0;j--)a[j]=(j?a[j-1]:0)^mul(a[j],z);
            }
        }
        for(int i=0;i<N;i++){
            int x=0;
            for(int j=35;j>=0;j--)x=mul(x,ex[i])^a[j];
            truth[i]|=uint64_t(x==0)<<t;
            for(int j=0;j<12;j++)raw[j][i]|=uint64_t(x>>j&1)<<t;
        }
    }
    int ands=0;
    for(int r=0;r<6;r++){
        auto &st=rules[r];
        vector<uint64_t> sub(N);
        for(int j=0;j<r;j++)for(int s:st.feedback[j])for(int i=0;i<N;i++)
            sub[i]^=word[j][(i+s)%N];
        uint64_t residual[N]={};
        for(int i=0;i<N;i++){
            uint64_t a[2]={};
            for(int z=0;z<2;z++)for(int b=0;b<12;b++)if(st.columns[z]>>b&1)a[z]^=raw[b][i];
            // Norm of a+b*w equals a+b+ab. Only a sampled bit uses an AND.
            if(i<st.samples){
                residual[i]=(a[0]^a[1]^(a[0]&a[1]))^sub[i];ands++;
            }else{
                for(int p:st.taps)residual[i]^=residual[i-st.samples+p];
            }
            word[r][i]=residual[i]^sub[i];
            assert(word[r][i]==(a[0]|a[1])); // reference only
        }
    }
    for(int i=0;i<N;i++){
        uint64_t z=~word[0][i];
        for(int j=1;j<6;j++)z&=~word[j][i],ands++;
        assert(z==truth[i]);
    }
    if(argc>1)assert(ands<=32891);
    else assert(ands==34557);
    cout<<"PASS binary reconstruction for 64 assignments, "<<N*64<<" indicator values\n";
}
