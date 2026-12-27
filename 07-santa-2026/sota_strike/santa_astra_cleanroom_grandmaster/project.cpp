// Recombine a cooled value graph with an existing valid SSA program.
// Keep windows whose values feed the untouched suffix as required outputs.
// Check register counts globally, including a width-128 reverse beam.
#include <bits/stdc++.h>
#include <x86intrin.h>
#include "beam.hpp"
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main library_driver
namespace {
#include "gcg.cpp"
}
#undef main
struct Lift {
    Graph g;
    int tries=0,probes=0,beams=0,beamwins=0,partial=0,whole=0,negative=0,rawgain=0;
    Program ans;
    bool test(const Path& path,bool full){
        auto h=g.patch(path);if(!h)return false;
        int n=(int)h->nodes.size()-h->nstart;
        if(n>=g.incumbent)return false;
        ++probes;
        Program p;
        bool ok=h->schedule(p,18);
        if(!ok&&h->nodes.size()<=320&&beams<24){
            schedule::Beam beam(*h);beams++;
            ok=beam.solve<true>(128,28,0,p)==n;
            if(!ok)ok=beam.solve<false>(128,24,0,p)==n;
            if(ok)++beamwins;
        }
        if(!ok)return false;
        if((int)p.size()!=n)throw runtime_error(g.id+" emit size");
        if(full)whole+=g.incumbent-n;else partial+=g.incumbent-n;
        h->incumbent=n;
        g=move(*h);ans=move(p);
        return true;
    }
    bool absorb(GC& w,int left,int right){
        w.gcMode=false;w.pruneAll(-1);
        int delta=right-left-w.cost();
        if(delta>0){++negative;rawgain+=delta;}
        if(!w.buildSupport())throw runtime_error("invalid cooled state");
        Path all;
        unordered_map<U,int> ix;
        for(int i=0;i<w.nal;i++){
            int u=w.que[i];if(w.isS[u])continue;
            U z=w.val[u];
            if(u==w.one){
                U a=w.P.start[0];
                if(a==1)continue;
                all.push_back({1,a,a,'/'});
            }else{
                int t=w.sup[u];if(t<0)throw runtime_error("no support");
                int a=w.ta[t],b=w.tb[t],c=w.tc[t];
                if(a==u)a=c;else if(b==u)b=c;
                all.push_back(derive(z,w.val[a],w.val[b]));
            }
            ix[z]=int(all.size())-1;
        }
        if(delta>0&&test(all,true))return true;
        // A common value with a lost parent marks the boundary of an edit.
        // Cut the new witness at old values and try profitable subgraphs separately.
        vector<int> roots;Path changed;
        for(int j=left;j<right;j++){
            auto a=g.nodes[j];
            if(!ix.count(a.v))continue;
            auto lost=[&](int k){return k>=left&&k<right&&!ix.count(g.nodes[k].v);};
            if(lost(a.a)||lost(a.b))roots.push_back(ix.at(a.v));
        }
        if(roots.empty())return false;
        vector<int> owner(all.size(),-1);
        vector<vector<int>> parts(roots.size());
        for(int j=0;j<(int)roots.size();j++){
            auto add=[&](auto&& self,int k)->void{
                if(owner[k]==j)return;
                if(owner[k]<0)changed.push_back(all[k]);
                owner[k]=j;parts[j].push_back(k);
                auto a=all[k];
                for(U z:{a.x,a.y})if(!g.ix.count(z)&&ix.count(z))self(self,ix.at(z));
            };
            add(add,roots[j]);
        }
        if(test(changed,false))return true;
        if(parts.size()<2)return false;
        vector<int> group(parts.size());iota(group.begin(),group.end(),0);
        auto root=[&](int a){while(a!=group[a])a=group[a];return a;};
        unordered_map<U,int> used;
        auto link=[&](U x,int j){
            auto [it,ok]=used.emplace(x,j);
            if(!ok)group[root(j)]=root(it->second);
        };
        for(int j=0;j<(int)parts.size();j++){
            for(int k:parts[j])link(all[k].z,j);
            const auto v=g.ix.at(all[roots[j]].z);
            auto add=[&](auto&& self,int k)->void{
                if(k<left||k>=right||ix.count(g.nodes[k].v))return;
                if(used.count(g.nodes[k].v)){link(g.nodes[k].v,j);return;}
                link(g.nodes[k].v,j);
                self(self,g.nodes[k].a);self(self,g.nodes[k].b);
            };
            add(add,g.nodes[v].a);add(add,g.nodes[v].b);
        }
        map<int,Path> pieces;
        for(int j=0;j<(int)parts.size();j++)
            for(int k:parts[j])pieces[root(j)].push_back(all[k]);
        for(auto& [idx,p]:pieces)if(test(p,false))return true;
        for(auto& v:parts){
            Path p;for(int i:v)p.push_back(all[i]);
            if(test(p,false))return true;
        }
        return false;
    }
    void run(double budget,ll key){
        double start=clk();mt19937_64 gen(key);
        test({},true);
        do{
            int begin=g.nstart,end=g.nodes.size();
            int left=begin,right=end;
            vector<int> last(end,-1);
            for(int i=begin;i<end;i++){last[g.nodes[i].a]=last[g.nodes[i].b]=i;}
            if((tries%4)!=0&&end-begin>120){
                int len=min(end-begin,int(45+gen()%94));
                left+=gen()%(end-begin-len+1);right=left+len;
            }
            Puzzle sub;sub.id=g.id;sub.L=g.L;
            vector<u64> v;
            for(int i=0;i<left;i++){
                if(i<begin||last[i]>=left||gen()%11==0)sub.start.push_back(g.nodes[i].v);
            }
            for(int i=left;i<right;i++){
                v.push_back(g.nodes[i].v);
                if(last[i]>=right||g.nodes[i].target)sub.targets.push_back(g.nodes[i].v);
            }
            ++tries;
            if(sub.targets.empty())continue;
            auto w=make_unique<GC>(sub,gen());
            if(!w->loadSet(v))throw runtime_error("window "+g.id);
            w->reuseRm=false;w->rbShare=tries%3==0?.79:.47;w->cap=3;w->rbUpP=.075;
            w->oDeep=1;w->oH=1;w->oM=150;w->oRmCap=9;w->gHot=.72;
            w->best=w->startLen=v.size();w->jobSeed=gen();
            double tim=min(.135,max(.01,budget-(clk()-start)));
            w->coolLoop(clk(),tim,tries%4==1?.40:1.55,.015);
            absorb(*w,left,right);
        }while(clk()-start<budget);
    }
};
int main(int argc,char** argv){
    if(argc!=5)return 2;
    ios::sync_with_stdio(false);cin.tie(nullptr);cerr<<nounitbuf;gCpuClk=true;
    double budget=stod(argv[1]);int first=stoi(argv[2]),last=stoi(argv[3]);ll seed=stoll(argv[4]);
    for(int k=1;k<=last;k++){
        Lift h;if(!h.g.read(cin,k))break;if(k<first)continue;
        int old=h.g.incumbent;double start=clk();
        h.run(budget,seed+stoll(h.g.id.substr(7))*7919);
        if(!h.ans.empty()){
            cout<<"R "<<h.g.id<<" "<<old<<" "<<h.ans.size()<<"\n";
            for(auto& [op,a,b,c]:h.ans)cout<<op<<" "<<a<<" "<<b<<" "<<c<<"\n";
            cout.flush();
        }
        cerr<<h.g.id<<" "<<old<<" "<<h.g.incumbent<<" "<<h.tries<<" "<<h.negative<<" "<<h.rawgain<<" "<<h.probes<<" "<<h.beams<<" "<<h.beamwins<<" "<<h.whole<<" "<<h.partial<<" "<<clk()-start<<"\n";
        if(k%12==0)cerr.flush();
    }
}