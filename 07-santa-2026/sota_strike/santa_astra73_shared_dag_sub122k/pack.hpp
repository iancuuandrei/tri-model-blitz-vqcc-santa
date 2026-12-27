// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dag.hpp"
#include <bitset>
// Bounded search in the exact topological state space of one fixed DAG.
// Remove every immediately safe non-growing instruction. A last user that
// can already recycle a slot cannot increase the peaks of a continuation.
struct Pack{
    using Bits=bitset<N>;
    const Dag& g;Rng& rng;
    Bits outputs[N],all;
    int order[N],last=0,low=0,high=0,visits=0,budget=0,maxdepth=0;
    bool reverse=false;vector<U> cache;
    int branchNoise=0;
    Pack(const Dag& d,Rng& r):g(d),rng(r),cache(1<<20){
        for(int i=g.m;i<g.n;i++){
            Edge e=g.e[i];outputs[e.a].set(i);outputs[e.b].set(i);all.set(i);
        }
    }
    struct State{Bits placed,live;U hash=0;int width=0;};
    int delta(const State& st,int z)const{
        auto [a,b,o]=g.e[z];
        if(reverse){
            if((outputs[z]&~st.placed).any())return 1000;
            if(st.width==K&&!st.live[z])return 1000;
            return int(!st.live[a])+int(b!=a&&!st.live[b])-int(st.live[z]);
        }else{
            if(!st.placed[a]||!st.placed[b])return 1000;
            int frees=0;
            Bits more=~st.placed;more.reset(z);
            frees+=(outputs[a]&more).none();frees+=a!=b&&(outputs[b]&more).none();
            if(st.width+1-frees>K)return 1000;
            return int(outputs[z].any())-frees;
        }
    }
    void push(State& st,int z,int change,int q){
        order[reverse?g.n-1-q:g.m+q]=z;
        st.placed.set(z);st.hash^=mix(z+18283);st.width+=change;
        if(reverse){
            st.live.reset(z);st.live.set(g.e[z].a);st.live.set(g.e[z].b);
        }
    }
    bool dfs(const State& start,int q){State st=start;
        if(++visits>budget)return false;
        int choice[N],values[N],n;
        while(true){
            if(q>maxdepth)maxdepth=q;
            if(q==last)return true;
            int forced=-1,inc=0;n=0;
            for(int j=low;j<high;j++){
                int z=reverse?high+low-1-j:j;if(st.placed[z])continue;
                int change=delta(st,z);
                if(change<=0){forced=z;inc=change;break;}
                if(st.width+change<=K){
                    int score=(reverse?-z:z)+(((change-1)*12))+(branchNoise?rng(branchNoise):0);
                    choice[n]=z;values[n++]=score;
                }
            }
            if(forced<0)break;
            push(st,forced,inc,q++);
        }
        if(!n)return false;
        int key=mix(st.hash)&(cache.size()-1);
        if(cache[key]==st.hash&&st.hash)return false;
        cache[key]=st.hash;
        for(int j=0;j<n;j++){
            int b=j;for(int k=j+1;k<n;k++)if(values[k]<values[b])b=k;
            swap(choice[b],choice[j]);swap(values[b],values[j]);
            State trial=st;push(trial,choice[j],delta(st,choice[j]),q);
            if(dfs(trial,q+1))return true;
            if(visits>=budget)return false;
        }
        return false;
    }
    bool run(Program& prog,int a,int b,bool rev,int maxvis,int noise=0){
        reverse=rev;visits=0;maxdepth=0;budget=maxvis;branchNoise=noise;
        low=max(g.m,g.m+a);high=min(g.n,g.m+b);
        fill(cache.begin(),cache.end(),0);
        State st;int q=0;
        if(!rev)for(int i=0;i<g.m;i++){st.placed.set(i);st.width+=outputs[i].any();}
        for(int z=g.m;z<g.n;z++)order[z]=z;
        for(int i=0;i<(rev?g.n-high:low-g.m);i++){
            int z=rev?g.n-1-i:g.m+i;
            int d=delta(st,z);if(st.width+d>K)return false;
            push(st,z,d,q++);
        }
        last=q+high-low;
        if(!dfs(st,q))return false;
        return g.assign(order+g.m,g.cost(),prog);
    }
};


