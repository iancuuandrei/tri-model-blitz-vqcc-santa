#pragma once
#include "dag.hpp"
// Search legal register schedules from both ends of a DAG. Deduplicate equivalent
// prefixes by the set of placed vertices. Keep a preference for the incumbent
// order so late, unrelated outputs don't crowd out a narrow feasible prefix.
namespace schedule {
struct Bits {
    U x[5]={};
    void set(int i){x[i>>6]|=1ULL<<(i&63);}
    bool has(int i)const{return (x[i>>6]>>(i&63))&1;}
    void clear(int i){x[i>>6]&=~(1ULL<<(i&63));}
    bool covers(const Bits& b)const{
        for(int i=0;i<5;i++)if(b.x[i]&~x[i])return false;
        return true;
    }
    template<class F> void each(F f)const{
        for(int k=0;k<5;k++)for(U w=x[k];w;w&=w-1)f(k*64+countr_zero(w));
    }
};
struct State {
    Bits done,ready,live;
    int count=0,dist=0;
    U hash=0;
};
struct Option {
    unsigned short src,k;
    int score,delta;
    bool operator<(const Option& o)const{return score<o.score;}
};
struct Beam {
    const Graph& g;
    const int n,m;
    vector<Bits> inputs,outputs;
    vector<U> zob;
    mt19937_64 gen;
    Beam(const Graph& graph):g(graph),n(g.nstart),m(g.nodes.size()),inputs(m),outputs(m),zob(m),gen(93101){
        if(m>320)throw runtime_error("beam size");
        for(int i=n;i<m;i++){
            int a=g.nodes[i].a,b=g.nodes[i].b;
            inputs[i].set(a);inputs[i].set(b);
            outputs[a].set(i);outputs[b].set(i);
            zob[i]=gen()|1;
        }
    }
    template<bool rev> int solve(int width,int bias,int noise,Program& prog){
        vector<State> beam(1),next;
        State& init=beam[0];
        for(int i=0;i<n;i++){
            init.done.set(i);
            if(!rev&&g.uses[i]){init.live.set(i);init.count++;}
        }
        for(int i=n;i<m;i++)
            if(rev?!g.uses[i]:init.done.covers(inputs[i]))init.ready.set(i);
        I tableSize=bit_ceil(unsigned(width*64));
        vector<U> key(tableSize,0);
        vector<I> epoch(tableSize,0);
        vector<Option> candidates;
        vector<pair<unsigned short,unsigned short>> path(size_t(m-n)*width);
        for(int step=0;step<m-n;step++){
            const int pos=rev?m-1-step:n+step;
            candidates.clear();
            for(int i=0;i<int(beam.size());i++){
                auto& s=beam[i];
                s.ready.each([&](int k){
                    auto& d=g.nodes[k];
                    int delta;
                    if constexpr(rev){
                        if(s.count+!g.uses[k]>g.regs)return;
                        delta=!s.live.has(d.a)+(d.a!=d.b&&!s.live.has(d.b))-!!g.uses[k];
                        if(s.count+delta>g.regs)return;
                    }else{
                        auto done=s.done;done.set(k);
                        delta=!!g.uses[k]-int(done.covers(outputs[d.a]))-int(d.a!=d.b&&done.covers(outputs[d.b]));
                        if(s.count+delta+!g.uses[k]>g.regs)return;
                    }
                    U h=s.hash^zob[k];
                    I idx=(h^(h>>32))&(tableSize-1);
                    for(int t=0;t<12;t++,idx=(idx+1)&(tableSize-1)){
                        if(epoch[idx]!=I(step+1)){key[idx]=h;epoch[idx]=step+1;break;}
                        if(key[idx]==h)return;
                    }
                    int dist=s.dist+(rev?pos-k:k-pos);
                    int score=dist*16+(s.count+delta)*bias;
                    if(noise)score+=int(gen()%noise);
                    candidates.push_back({(unsigned short)i,(unsigned short)k,score,delta});
                });
            }
            if(candidates.empty())return step;
            if(int(candidates.size())>width){
                nth_element(candidates.begin(),candidates.begin()+width,candidates.end());
                candidates.resize(width);
            }
            next.clear();
            for(auto& c:candidates){
                int k=c.k;
                path[size_t(step)*width+next.size()]={c.src,c.k};
                auto& s=next.emplace_back(beam[c.src]);
                s.done.set(k);s.ready.clear(k);s.hash^=zob[k];s.count+=c.delta;
                s.dist+=rev?pos-k:k-pos;
                if constexpr(rev){
                    s.live.clear(k);
                    inputs[k].each([&](int j){
                        s.live.set(j);
                        if(j>=n&&s.done.covers(outputs[j]))s.ready.set(j);
                    });
                }else{
                    if(g.uses[k])s.live.set(k);
                    inputs[k].each([&](int j){if(s.done.covers(outputs[j]))s.live.clear(j);});
                    outputs[k].each([&](int j){if(s.done.covers(inputs[j]))s.ready.set(j);});
                }
            }
            next.swap(beam);
        }
        vector<int> order(m-n);int p=0;
        for(int j=m-n-1;j>=0;j--){
            auto [prev,k]=path[size_t(j)*width+p];
            order[rev?m-n-1-j:j]=k;p=prev;
        }
        if(!g.emit(order,prog))throw runtime_error("beam verification");
        return m-n;
    }
    bool search(int width,int bias,int noise,string method){
        Program p;
        int r=solve<true>(width,bias,noise,p),f=0;
        if(r<m-n)f=solve<false>(width,bias,noise,p);
        cout<<"BEAM "<<g.id<<" "<<method<<" "<<width<<" "<<bias<<" "<<noise<<" "<<r<<" "<<f<<" of "<<m-n<<endl;
        if(max(r,f)<m-n)return false;
        g.save(p,method);return true;
    }
};
inline bool accept(Graph& g,const Path& path,const string& method,int trials=600){
    if(g.improve(path,method,trials))return true;
    auto h=g.patch(path);
    if(!h)return false;
    Beam b(*h);
    if(!b.search(128,24,0,method+"_beam"))return false;
    h->incumbent=int(h->nodes.size())-h->nstart;
    g=move(*h);return true;
}
}
