// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "closure.hpp"
#include <bitset>
// A compact replacement rooted at an original node. Helper indices start at h.
// The union of multiple replacements is charged only once for a common value.
struct Rewrite {
    Edge e[3]; U val[2]{}; int count=1;
    Rewrite(Edge x):e{x}{}
    Rewrite(Edge x,U v,Edge y):e{x,y},val{v},count(2){}
    Rewrite(Edge x,U v,Edge y,U w,Edge z):e{x,y,z},val{v,w},count(3){}
};
using Mask=bitset<N>;
struct Forest{
    Search& s;
    Dag& g;
    Bank& bank;
    const int h;
    array<Mask,N> anc,desc;
    int refs[N]{},pc[N]{};
    unsigned tails[N]{};
    vector<int> targets;
    array<vector<Rewrite>,N> options;
    bool built[N]{},deep[N]{};
    vector<int> unique;
    int level;
    Forest(Search& q,int l):s(q),g(q.g),bank(q.bank),h(q.h),level(l){
        for(int i=0;i<h;i++){
            if(g.goal[i]&&i>=g.m){tails[i]=1u<<targets.size();targets.push_back(i);}
            if(i>=g.m){
                auto [a,b,o]=g.e[i];anc[i]=anc[a]|anc[b];refs[a]++;refs[b]++;
            }
            anc[i].set(i);
        }
        for(int i=h;i-->g.m;){
            auto [a,b,o]=g.e[i];desc[i].set(i);
            for(int j:{a,b}){desc[j]|=desc[i];tails[j]|=tails[i];}
        }
        for(int i=g.m;i<h;i++){
            auto [a,b,o]=g.e[i];pc[i]=1;
            for(int j:{a,b})if(!g.goal[j]&&refs[j]==1)pc[i]+=pc[j];
        }
        for(int i=0;i<=bank.mask;i++)if(bank.table[i].v)unique.push_back(i);
    }
    void cheap(int z){
        if(built[z])return;
        built[z]=true;auto& v=options[z];
        v.emplace_back(g.e[z]);
        auto blocked=[&](Edge e){return desc[z][e.a]||desc[z][e.b];};
        for(auto e:s.arcs.in[z])if(!blocked(e)&&(e.a!=g.e[z].a||e.b!=g.e[z].b))v.emplace_back(e);
        // Reverse residuals z op c must themselves be present in the pair hash.
        auto take=[&](U x,Edge out){
            int k=bank.key(x);if(!bank.table[k].v)return;
            bank.each(k,[&](Edge src){if(!blocked(src))v.emplace_back(src,x,out);});
        };
        for(int c=0;c<h;c++)if(!desc[z][c])
            pairs(z,c,g.v[z],g.v[c],g.lim,[&](U x,Edge e){take(x,inverse(h,e,e.a==z));});
        if(g.v[z]%2==0)take(g.v[z]/2,{h,h,'+'});
        U y=U(sqrt((double)g.v[z]));if(y*y==g.v[z])take(y,{h,h,'*'});
        s.st.trees+=v.size();
    }
    // Both binary tree shapes of depth <=3 operations. In a chain, invert the
    // last two equations first. In a fork, hash-join the two one-step banks.
    void depth3(int z){
        if(deep[z])return;
        deep[z]=true;cheap(z);
        auto& v=options[z];int orig=v.size();
        U t=g.v[z],L=g.lim;
        auto good=[&](Edge e){return !desc[z][e.a]&&!desc[z][e.b];};
        auto room=[&](){return (int)v.size()-orig<850;};
        auto chain=[&](U y,Edge last){
            for(int c=0;c<h&&room();c++)if(!desc[z][c]){
                pairs(h+1,c,y,g.v[c],L,[&](U x,Edge e){
                    if(x==y||x==t)return;
                    int k=bank.key(x);
                    if(!bank.table[k].v)return;
                    Edge mid=inverse(h,e,e.a==h+1);
                    bank.each(k,[&](Edge f){if(good(f))v.emplace_back(f,x,mid,y,last);});
                });
            }
        };
        for(int c=0;c<h&&room();c++)if(!desc[z][c]){
            pairs(z,c,t,g.v[c],L,[&](U y,Edge e){
                if(y!=t)chain(y,inverse(h+1,e,e.a==z));
            });
        }
        for(int i:unique){
            if(!room())break;
            U x=bank.table[i].v;
            pairs(z,h,t,x,L,[&](U y,Edge e){
                if(y<=x)return;
                int j=bank.key(y);if(!bank.table[j].v)return;
                Edge last=inverse(h+1,e,e.a==z);
                bank.each(i,[&](Edge a){
                    if(good(a))bank.each(j,[&](Edge b){if(good(b)&&room())v.emplace_back(a,x,b,y,last);});
                });
            });
        }
        s.st.trees+=v.size()-orig;
    }
    struct Choice {Mask uses; int i;int price;};
    struct Plan {
        Mask uses;
        U val[12]{};
        int id[6]{};
        int cost=0,nval=0,shares=0;
        bool operator<(const Plan& b)const{return cost!=b.cost?cost<b.cost:shares>b.shares;}
    };
    bool materialize(const vector<int>& roots,const Plan& plan){
        Dag d=g;
        for(int i=0;i<(int)roots.size();i++){
            int z=roots[i];const Rewrite& r=options[z][plan.id[i]];
            int map[2]{};
            for(int j=0;j<r.count;j++){
                Edge e=r.e[j];
                if(e.a>=h)e.a=map[e.a-h];
                if(e.b>=h)e.b=map[e.b-h];
                if(j==r.count-1)d.e[z]=e;
                else{
                    U x=r.val[j];int slot=find(d.v.begin()+h,d.v.begin()+d.n,x)-d.v.begin();
                    if(slot==d.n){d.v[slot]=x;d.e[slot]=e;d.goal[slot]=false;d.n++;}
                    map[j]=slot;
                }
            }
        }
        bool keep[N];int n=d.trim(d.e,keep,d.n);
        if(n>=(int)s.best.size())return false;
        if(g.cost()<(int)s.best.size()&&d.n==g.n)return false;
        ++s.st.proved;
        Program prog;
        if(!d.schedule(prog,s.rng,32)&&!d.sift(prog,s.rng,g.cost()<(int)s.best.size()?3:22)){s.st.rejected++;return false;}
        if(n!=(int)prog.size())throw runtime_error("cost");
        s.best=move(prog);s.st.improved++;s.st.shared+=plan.shares;
        if(roots.size()>1)++s.st.linked;
        return true;
    }
    bool bundle(vector<int> roots,bool triple){
        if(roots.empty()||roots.size()>6)return false;
        // Exact backward deletion by consumer counts. Each other live value is
        // protected. Reopening its original ancestors is priced by set union.
        int ref[N];copy_n(refs,h,ref);
        Mask skip,lost,bad;
        for(int z:roots){skip.set(z);bad|=desc[z];}
        int todo[N],n=0;
        for(int z:roots)todo[n++]=z;
        for(int j=0;j<n;j++){
            auto [a,b,o]=g.e[todo[j]];
            for(int i:{a,b})if(!--ref[i]&&i>=g.m&&!g.goal[i]&&!skip[i]){lost.set(i);todo[n++]=i;}
        }
        int budget=lost.count()+(g.cost()<(int)s.best.size());
        if(!budget)return false;
        if(roots.size()>1)++s.st.groups;
        vector<Plan> beam(1),next;
        // Preserve the best low-cost anchors for each distinguished residual.
        for(int pos=0;pos<(int)roots.size();pos++){
            int z=roots[pos];cheap(z);
            if(triple&&budget>=3&&(pc[z]>=3||(g.cost()<(int)s.best.size()&&pc[z]>=2)))depth3(z);
            vector<Choice> choices;
            const auto& recipes=options[z];
            for(int i=0;i<(int)recipes.size();i++){
                auto& r=recipes[i];if(r.count>budget)continue;
                Mask m;bool legal=true;
                for(int j=0;j<r.count;j++){
                    for(int t:{r.e[j].a,r.e[j].b})if(t<h){
                        if(bad[t]&&!skip[t]){legal=false;break;}
                        m|=anc[t];
                    }
                }
                if(!legal)continue;
                m&=lost;int price=int(m.count())+r.count-1;
                if(price>=budget)continue;
                choices.push_back({m,i,price});
            }
            if(choices.empty())return false;
            if(roots.size()==1){
                Plan p;
                for(auto& c:choices){if(c.i==0)continue;p.id[0]=c.i;if(materialize(roots,p))return true;}
                return false;
            }
            constexpr int W=26;
            int cap=128;
            if((int)choices.size()>cap){
                nth_element(choices.begin(),choices.begin()+cap,choices.end(),[](auto& a,auto& b){return a.price<b.price;});choices.resize(cap);
            }
            next.clear();
            for(auto& c:choices)for(auto& old:beam){
                Plan p=old;p.uses|=c.uses;p.id[pos]=c.i;
                auto& r=recipes[c.i];
                for(int j=0;j<r.count-1;j++){
                    if(find(p.val,p.val+p.nval,r.val[j])==p.val+p.nval)p.val[p.nval++]=r.val[j];
                    else ++p.shares;
                }
                p.cost=p.nval+p.uses.count();
                if(p.cost<budget)next.push_back(p);
            }
            if(next.empty())return false;
            if(next.size()>W){nth_element(next.begin(),next.begin()+W,next.end());next.resize(W);}
            beam.swap(next);
        }
        sort(beam.begin(),beam.end());
        for(auto& p:beam)if(materialize(roots,p))return true;
        return false;
    }
    bool run(){
        // A whole-cone move cuts all target readers of a shared vertex. Also
        // try its immediate consumers as internal goals to preserve the upper DAG.
        vector<unsigned> masks;
        for(int z=s.h;z-->g.m;){
            if(pc[z]>=(g.cost()<(int)s.best.size()?2:4)&&bundle({z},true))return true;
            if(g.goal[z])continue;
            int k=popcount(tails[z]);if(k>=2&&k<=6)masks.push_back(tails[z]);
        }
        sort(masks.begin(),masks.end());masks.erase(std::unique(masks.begin(),masks.end()),masks.end());
        for(unsigned bits:masks){
            vector<int> roots;
            for(;bits;bits&=bits-1)roots.push_back(targets[countr_zero(bits)]);
            if(bundle(roots,true))return true;
        }
        for(int z:s.del){
            const auto& kids=s.children[z];
            if(kids.size()>=2&&kids.size()<=6&&bundle(kids,level>=2))return true;
        }
        return false;
    }
};




