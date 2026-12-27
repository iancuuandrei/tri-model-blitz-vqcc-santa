// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "closure.hpp"
#include <bitset>
// For each candidate helper, map the original vertices whose whole fanout
// it can repair by itself. Join two such maps, but recompute the full closure
// with all displaced vertices absent: separate repairs need not compose.
struct Joint {
    Search& s;
    Bank& bank;Dag& g;int h;
    struct Hub {int k;vector<int> replacements;bitset<N> touched;};
    array<bitset<N>,N> lostBy;
    vector<Hub> hubs;
    vector<int> index;
    int loc[2048];
    int maxPromises=80;
    Joint(Search& x):s(x),bank(x.bank),g(x.g),h(x.h){
        index.assign(bank.mask+1,-1);fill_n(loc,2048,-1);
        for(int i=0;i<h;i++){int j=mix(g.v[i])&2047;while(loc[j]>=0)j=(j+1)&2047;loc[j]=i;}
        g.goal[h]=g.goal[h+1]=false;
    }
    int id(U v)const{
        int j=mix(v)&2047;while(loc[j]>=0&&g.v[loc[j]]!=v)j=(j+1)&2047;
        return loc[j];
    }
    // Equations are reversible. Saturate new constraints together with the old
    // directed arcs and recheck all target obligations after each fixed point.
    void relation(int z,Edge e){
        if(!s.ok[z]&&s.ok[e.a]&&s.ok[e.b]){
            if(z>=h){s.ok[z]=true;s.proof[z]=e;}
            else s.restore(z,e);
        }
        if(e.a!=e.b&&s.ok[z]){
            auto get=[&](int i,Edge f){
                if(s.ok[i]||!s.ok[f.a]||!s.ok[f.b])return;
                if(i>=h)s.ok[i]=true,s.proof[i]=f;else s.restore(i,f);
            };
            get(e.a,inverse(z,e,true));get(e.b,inverse(z,e,false));
        }
    }
    bool activate(int k,int l=-1,bool commit=false){
        int saved=s.ns;g.v[h]=bank.table[k].v;s.ok[h]=s.ok[h+1]=false;
        if(l>=0)g.v[h+1]=bank.table[l].v;
        auto fill=[&](int p,int i){
            bank.each(p,[&](Edge e){relation(i,e);});
            if(!s.ok[i])return;
            U x=g.v[i];
            if(int j=id(x+x);j>=0)relation(j,{i,i,'+'});
            if(Wide(x)*x<=g.lim)if(int j=id(x*x);j>=0)relation(j,{i,i,'*'});
        };
        bool change=true;
        while(change){
            int q=s.ns;bool before=s.ok[h],before2=s.ok[h+1];
            fill(k,h);
            if(l>=0){
                fill(l,h+1);
                pairs(h,h+1,g.v[h],g.v[h+1],g.lim,[&](U x,Edge e){
                    int j=id(x);if(j>=0)relation(j,e);
                });
            }
            s.propagate(q);change=q<s.ns||before!=s.ok[h]||before2!=s.ok[h+1];
            if(!s.nmissing)break;
        }
        bool ok=!s.nmissing;
        if(ok&&commit){
            if(l>=0)++s.st.linked;
            ++s.st.shared;
            ok=s.accept(h+1+(l>=0),false);
        }
        s.rewind(saved);s.ok[h]=s.ok[h+1]=false;return ok;
    }
    bool test(int k,int l,int i,int j,int z=-1){
        if(i==j||z==i||z==j)return false;
        int ban[3]={i,j,z};
        s.cut(ban,z<0?2:3);++s.st.groups;
        bool win=activate(k,l,true);s.uncut();return win;
    }
    void discover(){
        for(int u:s.del){
            s.cut(&u,1);++s.serial;
            for(int j=0;j<s.nb;j++){
                int z=s.blocked[j];if(s.ok[z]||s.ban[z])continue;
                lostBy[z].set(u);
                for(int k:bank.by[z]){
                    auto& c=bank.table[k];if(c.stamp==s.serial)continue;
                    c.stamp=s.serial;
                    bool source=false,ready=false;
                    bank.each(k,[&](Edge e){
                        source|=s.ok[e.a]&&s.ok[e.b];
                        ready|=(s.ok[e.a]&&!s.ok[e.b]&&!s.ban[e.b])||(s.ok[e.b]&&!s.ok[e.a]&&!s.ban[e.a]);
                    });
                    if(!source||(!ready&&g.v[z]!=c.v+c.v&&Wide(c.v)*c.v!=g.v[z]))continue;
                    ++s.st.tested;
                    if(!activate(k))continue;
                    if(index[k]<0){index[k]=hubs.size();hubs.push_back({k,{},{}});}
                    hubs[index[k]].replacements.push_back(u);
                }
            }
            s.uncut();
        }
        for(auto& x:hubs){
            bank.each(x.k,[&](Edge e){x.touched|=lostBy[e.a]|lostBy[e.b];});
            U w=bank.table[x.k].v;
            if(int j=id(w+w);j>=0)x.touched|=lostBy[j];
            if(Wide(w)*w<=g.lim)if(int j=id(w*w);j>=0)x.touched|=lostBy[j];
        }
    }
#include "extended.inc"
#include "latent.inc"
    bool run(bool full=false){
        discover();
        for(auto& x:hubs)for(int u:x.replacements)for(int v:x.replacements)if(u<v&&test(x.k,-1,u,v))return true;
        // A two-helper component can repair three dropped original values.
        // Look especially for a third residual satisfied by neither helper alone.
        for(int a=0;a<(int)hubs.size();a++)for(int b=0;b<a;b++){
            auto& x=hubs[a];auto& y=hubs[b];
            U w=bank.table[x.k].v,t=bank.table[y.k].v;
            bitset<N> joint=x.touched&y.touched;
            pairs(h,h+1,w,t,g.lim,[&](U v,Edge){int j=id(v);if(j>=0)joint|=lostBy[j];});
            if(joint.none())continue;
            for(int z:s.del)if(joint[z]){
                if(find(x.replacements.begin(),x.replacements.end(),z)!=x.replacements.end())continue;
                if(find(y.replacements.begin(),y.replacements.end(),z)!=y.replacements.end())continue;
                s.cut(&z,1);bool can=activate(x.k,y.k);s.uncut();if(!can)continue;
                for(int u:x.replacements)for(int v:y.replacements)if(test(x.k,y.k,u,v,z))return true;
                if(s.st.proved>maxPromises)return false;
            }
        }
        return full&&extended();
    }
};




