#pragma once
#include "raw_io.hpp"
// Exact feasibility in larger intervals, with a state budget. Inconclusive
// windows report UNKNOWN rather than infeasible when the budget is reached.
// This uses a fixed derivation DAG and freezes the two external orders.
struct Ideal:RawSolver {
    using RawSolver::RawSolver;
    using Bits=array<u64,MV/64>;
    struct Hash {
        size_t operator()(const Bits& a)const{
            u64 h=334895;for(auto x:a)h=hsh(h^x)^(h>>11);return h;
        }
    };
    unordered_set<Bits,Hash> memoIdeal;
    Bits done,ready;
    Slot deps[MV],refs[MV],out[MV],path[MV];
    int lo,hi,top,live,limit,depthBest,freeze;
    ll budget,states;
    static void setbit(Bits& b,int i){b[i/64]|=1ull<<(i%64);}
    static void clrbit(Bits& b,int i){b[i/64]&=~(1ull<<(i%64));}
    int dying(int x)const{
        auto r=p.r[x];return (refs[r.a]==1)+(r.a!=r.b&&refs[r.b]==1);
    }
    void take(int i){
        int x=p.q[i];auto r=p.r[x];path[top++]=x;
        live+=out[x]-dying(x);
        --refs[r.a];if(r.b!=r.a)--refs[r.b];
        for(int y:users[x])if(ix[y]<hi&&!--deps[y])setbit(ready,ix[y]);
        clrbit(ready,i);setbit(done,i);
    }
    void rollback(int prev){
        while(top>prev){
            int x=path[--top];auto r=p.r[x];int i=ix[x];
            for(int y:users[x])if(ix[y]<hi&&!deps[y]++)clrbit(ready,ix[y]);
            ++refs[r.a];if(r.b!=r.a)++refs[r.b];
            live+=dying(x)-out[x];
            setbit(ready,i);clrbit(done,i);
        }
    }
    // A ready instruction releasing at least one operand can always be
    // pulled forward: its result replaces that operand, and other remaining
    // users can only die earlier. A sink with a spare slot is equally safe.
    int forced()const{
        for(int j=lo/64;j<=(hi-1)/64;++j){
            for(u64 w=ready[j];w;w&=w-1){
                int i=j*64+__builtin_ctzll(w),x=p.q[i];
                if(dying(x)||(!out[x]&&live<limit))return i;
            }
        }
        return -1;
    }
    bool descend(){
        int i;while((i=forced())>=0)take(i);
        depthBest=max(depthBest,top);
        if(top==hi)return true;
        if(live>=limit||states>=budget)return false;
        if(!memoIdeal.insert(done).second)return false;
        ++states;
        int prev=top;
        for(int j=lo/64;j<=(hi-1)/64;++j){
            for(u64 w=ready[j];w;w&=w-1){
                int k=j*64+__builtin_ctzll(w);
                take(k);if(descend())return true;rollback(prev);
                if(states>=budget)return false;
            }
        }
        return false;
    }
    int solve(int l,int h,int cap,ll maxStates){
        profile();rebuildUsers();budget=maxStates;states=0;limit=cap;lo=l;hi=h;top=l;depthBest=l;
        if(l<0||h>p.n||l>=h)throw runtime_error("interval");
        live=before[l];if(live>cap)return 0;
        memoIdeal.clear();ready.fill(0);done.fill(0);
        for(int i=0;i<nal;++i){
            int x=al[i];int n=0;
            for(int y:users[x])n+=ix[y]>=l;
            refs[x]=n;out[x]=(n!=0);
        }
        for(int i=l;i<h;++i){
            int x=p.q[i];auto r=p.r[x];
            deps[x]=(ix[r.a]>=l)+(r.b!=r.a&&ix[r.b]>=l);
            if(!deps[x])setbit(ready,i);
        }
        if(!descend())return states>=budget?-1:0;
        copy(path+l,path+h,p.q+l);
        profile();if(!check()||*max_element(need+l,need+h)>cap)throw runtime_error("invalid exact order");
        return 1;
    }
};
