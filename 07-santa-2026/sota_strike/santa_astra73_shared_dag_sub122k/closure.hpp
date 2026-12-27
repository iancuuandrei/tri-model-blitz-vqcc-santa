// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dag.hpp"
// A bucket is a potential shared helper. Each stored equation w = op(x,y)
// is also a way to restore x from w,y, or y from w,x.
struct Bank {
    struct Link {Edge e;int next;};
    struct Cell { U v=0;int head=-1,stamp=-1;};
    vector<Cell> table; vector<Link> links;
    array<vector<int>,N> by;
    int mask=0;
    void reset(int n) {
        int wanted=bit_ceil(unsigned(n*n*4+64));
        if((int)table.size()<wanted)table.resize(wanted);
        mask=wanted-1;fill_n(table.data(),wanted,Cell{});
        links.clear();links.reserve(n*n*2);
        for(int i=0;i<n;++i)by[i].clear();
    }
    int key(U v)const{
        int pos=mix(v)&mask;
        while(table[pos].v&&table[pos].v!=v)pos=(pos+1)&mask;
        return pos;
    }
    void add(U v,Edge e) {
        int k=key(v);Cell& c=table[k];
        links.push_back({e,c.head});c.head=int(links.size())-1;c.v=v;
    }
    template<class F> void each(int k,F f)const{
        for(int j=table[k].head;j!=-1;j=links[j].next)f(links[j].e);
    }
};
struct Arcs{
    struct Arc{int16_t z;Edge e;};
    array<vector<Arc>,N> out;
    array<vector<Edge>,N> in;
    void clear(int n){for(int i=0;i<n;i++)out[i].clear(),in[i].clear();}
    void add(int z,Edge e){
        if(z==e.a||z==e.b)return;
        in[z].push_back(e);
        out[e.a].push_back({(int16_t)z,e});if(e.a!=e.b)out[e.b].push_back({(int16_t)z,e});
    }
};
struct Stats {
    long long cuts=0,tested=0,neutral=0,proved=0,rejected=0,improved=0;
    long long groups=0,trees=0,shared=0,linked=0;
};
struct Search {
    Dag g;Bank bank;Arcs arcs;Stats st;
    Rng rng;
    bool ok[N]{},ban[N]{};
    array<vector<int>,N> children;
    array<Edge,N> proof;
    int blocked[N],nb=0,stack[N],ns=0,nmissing=0;
    int h=0,serial=0;
    vector<int> del;
    Program best; int neutralCount=0;Dag plateau;
    int schedulePasses=15; bool probing=false;
    void init(const Dag& in,bool bridges=true){
        g=in;h=g.n;bank.reset(h);
        arcs.clear(h+4);del.clear();proof=g.e;
        fill_n(ok,h,true);fill_n(ban,h+4,false);
        for(int i=0;i<h;i++){children[i].clear();if(i>=g.m&&!g.goal[i])del.push_back(i);}
        for(int i=g.m;i<h;i++){
            Edge e=g.e[i];children[e.a].push_back(i);if(e.a!=e.b)children[e.b].push_back(i);
        }
        // Direct reversible equations on the node set. A separate dense key table
        // avoids a general purpose hash lookup for each generated pair.
        int slot[2048];fill_n(slot,2048,-1);
        auto findslot=[&](U x){
            int k=mix(x)&2047;while(slot[k]>=0&&g.v[slot[k]]!=x)k=(k+1)&2047;
            return k;
        };
        for(int i=0;i<h;i++)slot[findslot(g.v[i])]=i;
        for(int i=0;i<h;i++)for(int j=0;j<=i;j++)
            pairs(i,j,g.v[i],g.v[j],g.lim,[&](U x,Edge e){
                int z=slot[findslot(x)];
                if(z>=0){if(z>=g.m)arcs.add(z,e);}
                else if(bridges)bank.add(x,e);
            });
        if(!bridges)return;
        // A helper can also produce a doubled or squared node by itself.
        for(int z=g.m;z<h;z++){
            U v=g.v[z],s=U(sqrt((double)v));
            if(v%2==0){
                int k=bank.key(v/2);
                if(bank.table[k].v)bank.by[z].push_back(k);
            }
            if(s*s==v){int k=bank.key(s);if(bank.table[k].v)bank.by[z].push_back(k);}
        }
        for(int k=0;k<=bank.mask;k++){
            auto c=bank.table[k];if(!c.v||bank.links[c.head].next<0)continue;
            bank.each(k,[&](Edge e){
                if(e.a==e.b)return;
                if(e.a>=g.m)bank.by[e.a].push_back(k);
                if(e.b>=g.m)bank.by[e.b].push_back(k);
            });
        }
    }
    void drop(int x){
        if(ok[x]){ok[x]=false;blocked[nb++]=x;nmissing+=g.goal[x];}
    }
    void restore(int z,Edge e){
        if(!ok[z]&&!ban[z]&&ok[e.a]&&ok[e.b]){
            ok[z]=true;stack[ns++]=z;proof[z]=e;nmissing-=g.goal[z];
        }
    }
    void propagate(int q) {
        for(;q<ns;q++)for(auto [z,e]:arcs.out[stack[q]])restore(z,e);
    }
    // Cutting all descendants first makes cyclic proofs impossible. Reopen
    // using alternate derivations, including operands later in the input.
    void cut(const int* rm,int count){
        ++st.cuts;nb=ns=nmissing=0;
        for(int i=0;i<count;i++)ban[rm[i]]=true,drop(rm[i]);
        for(int i=0;i<nb;i++)for(int z:children[blocked[i]])drop(z);
        for(int i=0;i<nb;i++){
            int z=blocked[i];if(ban[z]||ok[z])continue;
            for(Edge e:arcs.in[z]){restore(z,e);if(ok[z])break;}
        }
        propagate(0);
    }
    void uncut(){
        for(int i=0;i<nb;i++){
            int z=blocked[i];ok[z]=true;ban[z]=false;proof[z]=g.e[z];
        }
        ok[h]=false;nb=ns=0;
    }
    void rewind(int keep){
        while(ns>keep){int z=stack[--ns];ok[z]=false;nmissing+=g.goal[z];}
    }
    bool accept(int len,bool allowTie){
        if(nmissing)return false;
        bool keep[N];int c=g.trim(proof,keep,len);
        if(c>(int)best.size()||c>=N)return false;
        if(c==(int)best.size()||(probing&&c==g.cost())){
            if(allowTie&&len>h&&keep[h]){
                ++st.neutral;
                if(!rng(++neutralCount)){
                    plateau=g;plateau.e=proof;plateau.n=len;
                }
            }
            return false;
        }
        st.proved++;
        Dag d=g;d.n=len;d.e=proof;
        Program prog;
        if(!d.schedule(prog,rng,schedulePasses)&&!(len>h+1&&d.sift(prog,rng,35))){st.rejected++;return false;}
        if((int)prog.size()!=c)throw runtime_error("cost");
        best.swap(prog);++st.improved;
        return true;
    }
    // Introduce one new vertex, then saturate all consequences jointly.
    bool bridge(int k,bool ties){
        auto& c=bank.table[k];
        if(c.stamp==serial)return false;
        c.stamp=serial;
        ++st.tested;
        Edge source;bool productive=false;
        bank.each(k,[&](Edge e){
            if(ok[e.a]&&ok[e.b])source=e;
            else if((ok[e.a]&&!ban[e.b])||(ok[e.b]&&!ban[e.a]))productive=true;
        });
        if(source.a<0)return false;
        U w=c.v;
        if(!productive){
            for(int j=0;j<nb;j++){
                int z=blocked[j];if(ok[z]||ban[z])continue;
                if(g.v[z]==w+w||Wide(w)*w==g.v[z]){productive=true;break;}
            }
            if(!productive)return false;
        }
        int save=ns;
        ok[h]=true;proof[h]=source;g.v[h]=w;
        bank.each(k,[&](Edge e){
            if(e.a==e.b)return;
            if(!ok[e.a])restore(e.a,inverse(h,e,true));
            if(!ok[e.b])restore(e.b,inverse(h,e,false));
        });
        if(!productive || ns==save) {
            for(int j=0;j<nb;j++){
                int z=blocked[j];if(ok[z]||ban[z])continue;
                if(g.v[z]==w+w)restore(z,{h,h,'+'});
                else if(Wide(w)*w==g.v[z])restore(z,{h,h,'*'});
            }
        }
        propagate(save);
        // Some second-order uses have both operands in the original lost cone.
        for(int prev=save;prev<ns&&nmissing;){
            prev=ns;
            bank.each(k,[&](Edge e){
                if(e.a==e.b)return;
                if(!ok[e.a])restore(e.a,inverse(h,e,true));
                if(!ok[e.b])restore(e.b,inverse(h,e,false));
            });
            propagate(prev);
        }
        bool success=accept(h+1,ties);
        rewind(save);ok[h]=false;return success;
    }
    bool simplify(bool ties){
        rng.shuffle(del);
        for(int u:del){
            cut(&u,1);bool found=accept(h,false);uncut();if(found)return true;
        }
        for(int u:del){
            cut(&u,1);++serial;
            bool found=false;
            for(int j=0;j<nb&&!found;j++){
                int z=blocked[j];if(ok[z]||ban[z])continue;
                for(int k:bank.by[z])if(bridge(k,ties)){found=true;break;}
            }
            uncut();if(found)return true;
        }
        return false;
    }
    Program solve(const Puzzle& p,int rounds,int level);
};



