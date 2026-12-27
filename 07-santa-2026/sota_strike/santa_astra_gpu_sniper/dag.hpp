#pragma once
#include <bits/stdc++.h>
#include <immintrin.h>
using namespace std;
using U = unsigned long long;
using W = unsigned __int128;
using I = unsigned;
using Clock = chrono::steady_clock;
inline double secs(){return chrono::duration<double>(Clock::now().time_since_epoch()).count();}
struct Magic {
    U inv, bound, shift;
    explicit Magic(U d):inv(d >> countr_zero(d)), bound(~U(0)/d), shift(countr_zero(d)) {
        const U odd = inv;
        for(int i=0;i<5;i++) inv *= 2-odd*inv;
    }
    U div(U n) const {
        U q=rotr(n*inv,int(shift));
        return q<=bound ? q : 0;
    }
};
struct Recipe { U z,x,y; char op; };
using Path=vector<Recipe>;
Recipe derive(U z,U x,U y){
    if(x+y==z) return {z,x,y,'+'};
    if(x<y) swap(x,y);
    if(x-y==z) return {z,x,y,'-'};
    if(W(x)*y==z) return {z,x,y,'*'};
    if(W(y)*z==x) return {z,x,y,'/'};
    throw runtime_error("invalid inverse");
}
bool valid(Recipe e,U L){
    auto [z,x,y,op]=e;
    if(!x||!y||!z||x>L||y>L||z>L) return false;
    switch(op){
    case '+': return x+y==z;
    case '-': return x>y && x-y==z;
    case '*': return W(x)*y==z;
    case '/': return W(y)*z==x;
    }
    return false;
}
// Inverse and forward sets coincide for positive arithmetic, with either operand order.
template<class F> void ops(U x,U y,U L,F f){
    if(x!=y) f(x>y?x-y:y-x);
    if(x+y<=L) f(x+y);
    if(W(x)*y<=L) f(x*y);
    if(x<y) swap(x,y);
    if(x%y==0) f(x/y);
}
struct Node { U v; int a=-1,b=-1; char op='?'; bool target=false; };
struct Cone { int r; vector<int> cut; vector<U> leaf; };
struct Instruction { char op; int a,b,z; };
using Program=vector<Instruction>;
struct Graph {
    string id;
    U L;
    int regs,nstart,incumbent,rank;
    vector<Node> nodes;
    vector<int> uses;
    unordered_map<U,int> ix;
    bool read(istream &f,int index){
        int nt;
        if(!(f>>id>>L>>regs>>nstart>>nt>>incumbent)) return false;
        rank=index;
        if(regs>48||L>1000000000000000000ULL) throw runtime_error("bounds");
        for(int i=0;i<nstart;i++){U x;f>>x;ix.emplace(x,i);nodes.push_back({x});}
        vector<U> targets(nt);for(U& x:targets) f>>x;
        for(int i=0;i<incumbent;i++){
            Recipe e;f>>e.op>>e.x>>e.y>>e.z;
            if(!f||!valid(e,L)) throw runtime_error("bad input "+id);
            if(ix.count(e.z)) continue;
            int a=ix.at(e.x),b=ix.at(e.y);
            ix[e.z]=int(nodes.size());nodes.push_back({e.z,a,b,e.op});
        }
        for(U t:targets) nodes[ix.at(t)].target=true;
        users();
        return true;
    }
    void users(){
        uses.assign(nodes.size(),0);
        for(int i=nstart;i<int(nodes.size());i++){
            auto [z,a,b,o,t]=nodes[i];uses[a]++; if(a!=b)uses[b]++;
        }
    }
    vector<Cone> cones(int lo) const{
        vector<Cone> out;
        for(int r=nstart;r<int(nodes.size());r++){
            auto ref=uses;vector<int> q{r};
            for(size_t j=0;j<q.size();j++){
                const auto& d=nodes[q[j]];
                auto drop=[&](int i){if(!--ref[i]&&i>=nstart&&!nodes[i].target)q.push_back(i);};
                drop(d.a); if(d.b!=d.a)drop(d.b);
            }
            if(int(q.size())<lo)continue;
            vector<char> blocked(nodes.size());
            for(int x:q) blocked[x]=1;
            vector<U> v;
            for(int i=0;i<int(nodes.size());i++){
                auto& d=nodes[i];
                if(i>=nstart) blocked[i]|=blocked[d.a]|blocked[d.b];
                if(!blocked[i])v.push_back(d.v);
            }
            out.push_back({r,move(q),move(v)});
        }
        stable_sort(out.begin(),out.end(),[](auto& a,auto& b){return a.cut.size()>b.cut.size();});
        return out;
    }
    // Topological DFS keeps the old order wherever possible, prunes dead code,
    // imports dependencies from either side of the replaced cone and rejects cycles.
    optional<Graph> patch(const Path& path) const{
        Graph h=*this;
        h.nodes.resize(nstart); h.ix.clear();
        for(int i=0;i<nstart;i++) h.ix.emplace(nodes[i].v,i);
        unordered_map<U,Recipe> gen;
        for(auto e:path) {
            if(!valid(e,L)) throw runtime_error("bad replacement");
            gen[e.z]=e;
        }
        unordered_set<U> visiting;
        auto visit=[&](auto&& self,U v)->int {
            if(auto it=h.ix.find(v);it!=h.ix.end())return it->second;
            if(!visiting.insert(v).second)return -1;
            Recipe e;
            if(auto it=gen.find(v);it!=gen.end())e=it->second;
            else{
                auto old=ix.find(v);if(old==ix.end())return -1;
                const auto& d=nodes[old->second];
                e={v,nodes[d.a].v,nodes[d.b].v,d.op};
            }
            int a=self(self,e.x),b=self(self,e.y);
            if(a<0||b<0)return -1;
            visiting.erase(v);
            int k=int(h.nodes.size());h.ix[v]=k;h.nodes.push_back({v,a,b,e.op});
            return k;
        };
        for(auto d:nodes) if(d.target){
            int k=visit(visit,d.v);if(k<0)return nullopt;
            h.nodes[k].target=true;
        }
        if(int(h.nodes.size())-nstart>=incumbent)return nullopt;
        // Restore the original tie-break order. A value pulled from a later cone
        // is moved forward with all of its prerequisites.
        vector<Node> sorted(h.nodes.begin(),h.nodes.begin()+nstart);
        vector<int> idx(h.nodes.size(),-1);
        iota(idx.begin(),idx.begin()+nstart,0);
        auto add=[&](auto&& self,int i)->int{
            if(idx[i]>=0)return idx[i];
            Node d=h.nodes[i];d.a=self(self,d.a);d.b=self(self,d.b);
            idx[i]=int(sorted.size());sorted.push_back(d);return idx[i];
        };
        for(auto& d:nodes)if(h.ix.count(d.v)) add(add,h.ix.at(d.v));
        h.nodes=move(sorted);
        for(auto& [x,i]:h.ix)i=idx[i];
        h.users();return h;
    }
    bool emit(const vector<int>& order,Program& prog) const{
        vector<int> slot(nodes.size(),-1),rem=uses;U free=(U(1)<<regs)-1;
        for(int i=0;i<nstart;i++){slot[i]=i;if(rem[i]) free&=~(1ULL<<i);}
        prog.clear();
        for(int j:order){
            auto d=nodes[j];int a=slot[d.a],b=slot[d.b];
            if(a<0||b<0)return false;
            if(!--rem[d.a])free|=1ULL<<a;
            if(d.a!=d.b&&!--rem[d.b])free|=1ULL<<b;
            if(!free)return false;
            int c=countr_zero(free);if(rem[j])free&=~(1ULL<<c);
            slot[j]=c;prog.push_back({d.op,a,b,c});
        }
        return true;
    }
    bool schedule(Program& p,int trials=1600) const{
        int m=int(nodes.size());
        vector<int> order(m-nstart);iota(order.begin(),order.end(),nstart);
        if(emit(order,p))return true;
        mt19937 gen(31337+rank);
        // Reverse ready queues. If a target is dead on entry to the suffix, its
        // destination still needs one free register for that instruction.
        vector<int> ref,ready;
        for(int trial=0;trial<trials;trial++){
            ref=uses;ready.clear();
            for(int i=nstart;i<m;i++)if(!ref[i])ready.push_back(i);
            int live=0,depth=m-nstart;
            int bias=(trial%7==0)?0:((trial%7==1)?500:1200);
            int noise=trial<3?0:(10+(trial%19)*21);
            while(!ready.empty()){
                int win=-1,score=INT_MIN,dl=0;
                for(int j=0;j<int(ready.size());j++){
                    int k=ready[j];auto d=nodes[k];
                    int delta=(ref[d.a]==uses[d.a])+(d.b!=d.a&&ref[d.b]==uses[d.b])-!!uses[k];
                    if(live+delta>regs||live+!uses[k]>regs)continue;
                    int sc=4*k-delta*bias+(noise?int(gen()%noise):0);
                    if(sc>score){score=sc;win=j;dl=delta;}
                }
                if(win<0)break;
                int k=ready[win];ready[win]=ready.back();ready.pop_back();live+=dl;
                order[--depth]=k;
                auto update=[&](int a){if(!--ref[a]&&a>=nstart)ready.push_back(a);};
                update(nodes[k].a);if(nodes[k].b!=nodes[k].a)update(nodes[k].b);
            }
            if(!depth && emit(order,p))return true;
        }
        return false;
    }
    void save(const Program& p,const string& method) const{
        U v[48]={};unordered_set<U> seen;
        for(int i=0;i<nstart;i++){v[i]=nodes[i].v;seen.insert(v[i]);}
        stringstream buf;
        buf<<"{\"id\":\""<<id<<"\",\"method\":\""<<method<<"\",\"program\":[";
        for(size_t i=0;i<p.size();i++){
            auto [op,a,b,z]=p[i];U x=v[a],y=v[b];
            if(!x||!y)throw runtime_error("uninitialized");
            U val=op=='+'?x+y:op=='-'?x-y:op=='/'?x/y:x*y;
            if(!valid({val,x,y,op},L))throw runtime_error("bad schedule");
            v[z]=val;seen.insert(val);
            if(i)buf<<',';
            buf<<"[\""<<op<<"\","<<a<<','<<b<<','<<z<<']';
        }
        for(auto d:nodes)if(d.target&&!seen.count(d.v))throw runtime_error("lost target");
        buf<<"]}\n";
        string name="wins/"+id+"_"+to_string(p.size())+"_"+method+".json";
        ofstream f(name+".part");f<<buf.str(); f.close();
        if(!f)throw runtime_error("output");
        filesystem::rename(name+".part",name);
        osyncstream(cout)<<"WIN "<<name<<endl;
    }
    bool improve(const Path& path,string method,int trials=1600){
        auto h=patch(path);if(!h)return false;
        Program p;
        if(!h->schedule(p,trials))return false;
        h->incumbent=int(p.size());h->save(p,method);*this=move(*h);return true;
    }
};
