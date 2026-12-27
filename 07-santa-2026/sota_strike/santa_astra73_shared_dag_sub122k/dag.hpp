// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <stdexcept>
using namespace std;
using U=uint64_t;
using Wide=__uint128_t;
constexpr int N=384, K=48;
struct Rng {
    U state=1;
    U next(){state^=state<<13;state^=state>>7;state^=state<<17;return state;}
    int operator()(int n){return (next()>>16)%n;}
    template<class T> void shuffle(vector<T>& a){for(int i=(int)a.size()-1;i>0;--i)swap(a[i],a[(*this)(i+1)]);}
};
inline U mix(U v){v^=v>>32; v*=0xd6e8feb86659fd93ULL; return v^(v>>32);}
struct Inst { char op; int a,b,z; };
using Program=vector<Inst>;
struct Puzzle {string id; vector<U> start,targets; U lim; Program prog; string raw; int priority=10000;};
struct Edge { int16_t a=-1,b=-1; char op=0;
    Edge()=default;
    Edge(int x,int y,char o):a(x),b(y),op(o){}
};
inline U calc(U x,U y,char o,U lim) {
    if(!x||!y)return 0;
    switch(o){
        case '+':return x+y<=lim?x+y:0;
        case '-':return x>y?x-y:0;
        case '*':return Wide(x)*y<=lim?x*y:0;
        case '/':return x%y==0?x/y:0;
    }
    return 0;
}
inline Edge inverse(int z,Edge e,bool first){
    if(first){
        switch(e.op){
            case '+': return {z,e.b,'-'};
            case '-': return {z,e.b,'+'};
            case '*': return {z,e.b,'/'};
            default: return {z,e.b,'*'};
        }
    }
    switch(e.op){
        case '+':return {z,e.a,'-'};
        case '-':return {e.a,z,'-'};
        case '*':return {z,e.a,'/'};
        default:return {e.a,z,'/'};
    }
}
template<class F> inline void pairs(int i,int j,U a,U b,U L,F&& emit) {
    if(a<b)swap(a,b),swap(i,j);
    if(a+b<=L)emit(a+b, Edge(i,j,'+'));
    if(a>b)emit(a-b,Edge(i,j,'-'));
    if(Wide(a)*b<=L)emit(a*b,Edge(i,j,'*'));
    if(a%b==0)emit(a/b,Edge(i,j,'/'));
}
inline vector<U> nums(const string& s){
    vector<U> out;
    for(size_t i=0;i<s.size();){
        if(s[i]<'0'||s[i]>'9'){++i;continue;}
        U v=0;
        while(i<s.size()&&s[i]>='0'&&s[i]<='9')v=10*v+s[i++]-'0';
        out.push_back(v);
    }
    return out;
}
inline vector<Puzzle> load(const string& puzzle,const string& submission) {
    ifstream input(puzzle), csv(submission);
    string s;vector<Puzzle>P(1000);
    getline(input,s);getline(csv,s);
    while(getline(input,s)){
        if(s.empty())continue;
        string id=s.substr(0,s.find(','));
        Puzzle& p=P.at(stoi(id.substr(7))-1);p.id=id;
        auto x=s.find(']'), y=s.find(']',x+1);
        p.start=nums(s.substr(s.find('['),x-s.find('[')));
        p.targets=nums(s.substr(x+1,y-x)); auto tail=nums(s.substr(y+1));
        p.lim=tail.at(0);if(tail.at(1)!=K)throw runtime_error("capacity");
    }
    while(getline(csv,s)){
        if(s.empty())continue;
        if(s.back()=='\r')s.pop_back();
        string id=s.substr(0,s.find(','));
        Puzzle& p=P.at(stoi(id.substr(7))-1); if(p.id!=id)throw runtime_error("id");p.raw=s;
        auto v=nums(s.substr(s.find(',')));int j=0;
        for(char o:s)if(o=='+'||o=='-'||o=='*'||o=='/'){
            p.prog.push_back({o,int(v.at(j)),int(v.at(j+1)),int(v.at(j+2))});j+=3;
        }
    }
    ifstream pri("priority_independent.csv");getline(pri,s);int i=0;
    while(getline(pri,s))if(!s.empty())P.at(stoi(s.substr(7))-1).priority=i++;
    for(auto& p:P)if(p.raw.empty())throw runtime_error("missing row");
    return P;
}
inline string encode(const Puzzle& p,const Program& prog){
    string s=p.id+",\"["; char b[80];
    for(auto i:prog){if(s.back()!= '[')s+=',';snprintf(b,80,"[\"\"%c\"\",%d,%d,%d]",i.op,i.a,i.b,i.z);s+=b;}
    return s+"]\"";
}
struct Dag {
    int m=0,n=0; U lim=0;
    array<U,N> v{};
    array<bool,N> goal{};
    array<Edge,N> e;
    Dag()=default;
    Dag(const Puzzle& p,const Program& prog):lim(p.lim){
        int reg[K];fill_n(reg,K,-1);
        for(U x:p.start){reg[n]=n;v[n++]=x;}
        m=n;
        if(n+prog.size()+8>=N)throw runtime_error("N exceeded");
        for(auto [o,a,b,d]:prog){
            int i=reg[a],j=reg[b];if(i<0||j<0)throw runtime_error("undefined");
            U z=calc(v[i],v[j],o,lim); if(!z)throw runtime_error("arithmetic");
            int h=find(v.begin(),v.begin()+n,z)-v.begin();
            if(h==n){v[n]=z; e[n++]={i,j,o};}
            reg[d]=h;
        }
        for(U x:p.targets){
            int h=find(v.begin(),v.begin()+n,x)-v.begin();if(h==n)throw runtime_error("missing target");goal[h]=true;
        }
    }
    int cost()const{return n-m;}
    // Trace demands to eliminate unreachable cones, keeping original indices for scheduling.
    template<class E> int trim(const E& def,bool* keep,int len) const {
        fill_n(keep,len,false);
        int stack[2*N],top=0;
        for(int i=m;i<len;i++)if(goal[i])stack[top++]=i,keep[i]=true;
        while(top){
            int i=stack[--top];auto e=def[i];
            if(e.a<0)return N;
            for(int j:{e.a,e.b})if(!keep[j]){keep[j]=true;if(j>=m)stack[top++]=j;}
        }
        return count(keep+m,keep+len,true);
    }
    // A program is accepted only if virtual live ranges can actually be assigned physical registers.
    bool assign(const int* order,int r,Program& prog) const{
        int slots[N],use[N]{};U free=(U(1)<<K)-1;
        for(int i=0;i<r;i++){Edge x=e[order[i]];++use[x.a];++use[x.b];}
        for(int i=0;i<m;i++){slots[i]=i;if(use[i])free&=~(1ULL<<i);}
        prog.clear();
        for(int i=0;i<r;i++){
            int z=order[i];auto [a,b,o]=e[z];int x=slots[a],y=slots[b];
            if(!--use[a])free|=1ULL<<x;
            if(!--use[b])free|=1ULL<<y;
            if(!free)return false;
            int d=countr_zero(free);slots[z]=d;if(use[z])free&=free-1;
            prog.push_back({o,x,y,d});
        }
        return true;
    }
    // Reverse topological scheduling. The live cut is the exact set of already placed
    // consumers' outstanding operands. A dead target still requires one writable slot.
    bool schedule(Program& out,Rng& rng,int passes=9)const{
        bool keep[N];int r=trim(e,keep,n);
        if(r>=N)return false;
        int indeg[N]{},ord[N],ready[N],last[N]{};
        bool sorted=true;
        for(int z=m;z<n;z++)if(keep[z]){
            auto [a,b,o]=e[z];indeg[a]++;indeg[b]++;
            last[a]=max(last[a],z);last[b]=max(last[b],z);
            if(a>=z||b>=z)sorted=false;
            if(calc(v[a],v[b],o,lim)!=v[z])throw runtime_error("bad edge");
        }
        if(sorted){
            int j=0;for(int z=m;z<n;z++)if(keep[z])ord[j++]=z;
            if(assign(ord,r,out))return true;
        }
        // First pass delays definitions until the last unmet dependency of an early consumer.
        int rank[N];for(int i=0;i<n;i++)rank[i]=i;
        for(int k=0;k<6;k++)for(int i=m;i<n;i++)if(keep[i]){
            for(int j:{e[i].a,e[i].b})rank[j]=min(rank[j],rank[i]-1);
        }
        for(int pass=0;pass<passes;pass++){
            int deg[N];copy_n(indeg,n,deg);int q=0,live=0,pos=r;
            for(int i=m;i<n;i++)if(keep[i]&&!deg[i])ready[q++]=i;
            int w=pass==0?0:pass==1?3:pass==2?10:pass==3?24:1+rng(50);
            int noise=pass<4?0:1+rng(32);
            while(q){
                int pick=-1,hi=INT32_MIN;
                for(int j=0;j<q;j++){
                    int z=ready[j];auto [a,b,o]=e[z];
                    int inc=(deg[a]==indeg[a])+(a!=b&&deg[b]==indeg[b])-(indeg[z]!=0);
                    if(live+inc>K||(!indeg[z]&&live>=K))continue;
                    int score=rank[z]-w*inc+(noise?rng(noise):0);
                    if(score>hi)hi=score,pick=j;
                }
                if(pick<0)break;
                int z=ready[pick];ready[pick]=ready[--q];ord[--pos]=z;
                live-=indeg[z]!=0;
                for(int i:{e[z].a,e[z].b}){
                    live+=deg[i]==indeg[i];
                    if(!--deg[i]&&i>=m)ready[q++]=i;
                }
            }
            if(!pos&&assign(ord,r,out))return true;
        }
        return false;
    }
#include "sift.inc"
};


