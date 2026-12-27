// Register scheduling extensions. Reuse the Apache 2.0 goodpjw2008 triwalk hypergraph,
// P reader and physical register emitter from the read-only local vendor directory.
#pragma once
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main unused_upstream_main
#include "triwalk.cpp"
#undef main
#pragma GCC diagnostic pop
using Prog=vector<array<int,4>>;
using Slot=short;
struct Recipe { Slot a,b; char op; bool operator==(const Recipe&) const = default; };
struct Plan {
    int n=0;
    Slot q[MV]{};
    Recipe r[MV]{};
    void rot(int from,int to){
        Slot x=q[from];
        if(from<to) memmove(q+from,q+from+1,2*(to-from));
        else if(from>to) memmove(q+to+1,q+to,2*(from-to));
        q[to]=x;
    }
};
struct Cost {
    int peak=0,wall=0,over=0,area=0;
    int score()const {return over*10000+(peak>48?(peak-48)*11000:0)+wall*10+area;}
};
struct Solver:Engine {
    using Engine::Engine;
    Plan p,seed;
    Slot ix[MV]{},last[MV]{},need[MV]{},before[MV]{};
    vector<int> users[MV];
    ll steps=0,beams=0,rescues=0;
    Recipe recipe(int t,int x)const{
        int a=ta[t],b=tb[t],c=tc[t];
        if(c==x)return {(Slot)a,(Slot)b,(char)(tt[t]?'*':'+')};
        return {(Slot)c,(Slot)(x==a?b:a),(char)(tt[t]?'/':'-')};
    }
    bool init(const Prog &prog) {
        vector<u64> v=P.start,S;
        v.resize(P.regs);
        set<u64> seen(P.start.begin(),P.start.end());
        struct Instruction{u64 x,y,z;char op;};
        vector<Instruction>d;
        for(auto [op,a,b,c]:prog){
            u64 x=v[a],y=v[b],z=op=='+'?x+y:op=='-'?x-y:op=='*'?x*y:x/y;
            v[c]=z;
            if(seen.insert(z).second){d.push_back({x,y,z,(char)op});S.push_back(z);}
        }
        loadSet(S);
        if(!closureOK(-1))return false;
        p.n=0;
        for(auto [a,b,x,o]:d){int u=look(x);p.q[p.n++]=u;p.r[u]={(Slot)look(a),(Slot)look(b),o};}
        seed=p;
        best=prog.size();bestProg=prog;
        return true;
    }
    // Dead sinks still need a write slot, and dying sources can be overwritten.
    Cost profile(){
        Cost c; memset(last,-1,sizeof last); memset(ix,-1,sizeof ix);
        int m=0;
        for(int i=p.n-1;i>=0;--i){
            int x=p.q[i]; ix[x]=i;
            m-=last[x]>=0; int z=need[i]=m+1;
            c.peak=max(c.peak,z);c.wall+=z>=48;c.over+=max(0,z-48);c.area+=max(0,z-45);
            auto [a,b,o]=p.r[x];
            if(last[a]<0){last[a]=i;++m;}
            if(last[b]<0){last[b]=i;++m;}
            before[i]=m;
        }
        return c;
    }
    bool check(){
        bool done[MV]={};
        for(int s:startSlots)done[s]=true;
        for(int i=0;i<p.n;++i){
            int x=p.q[i];auto [a,b,o]=p.r[x];
            if(!alive[x]||done[x]||!done[a]||!done[b])return false;
            u64 u=val[a],v=val[b],w=val[x];
            if(!(o=='+'?u+v==w:o=='-'?u>v&&u-v==w:o=='*'?(__uint128_t)u*v==w:o=='/'&&u%v==0&&u/v==w))return false;
            done[x]=true;
        }
        for(u64 x:P.targets)if(look(x)<0||!done[look(x)])return false;
        return true;
    }
    bool emit(Prog &o){
        if(!check()||profile().peak>P.regs)return false;
        sc.seq.assign(p.q,p.q+p.n);
        for(int x:sc.seq){sc.da[x]=p.r[x].a;sc.db[x]=p.r[x].b;sc.op[x]=p.r[x].op;}
        return emitSchedule(o);
    }
    void save(const string &fn){
        Prog o; if(!emit(o))throw runtime_error("invalid emission");
        string tmp=fn+".partial";ofstream f(tmp);
        f<<"R "<<P.id<<" "<<P.prog.size()<<" "<<o.size()<<"\n";
        for(auto [op,a,b,c]:o)f<<char(op)<<" "<<a<<" "<<b<<" "<<c<<"\n";
        f.close(); if(!f||rename(tmp.c_str(),fn.c_str()))throw runtime_error("output");
    }
    void rebuildUsers(){
        for(int i=0;i<nal;++i)users[al[i]].clear();
        for(int i=0;i<p.n;++i){int x=p.q[i];auto [a,b,o]=p.r[x];users[a].push_back(x);if(b!=a)users[b].push_back(x);}
    }
    // Local moves. Propagate a forced set of children/ancestors across a cut in one step.
    bool cascade(int i,int j) {
        bool moved[MV]={};Slot a[MV],b[MV];int na=0,nb=0;
        if(i<j){
            moved[p.q[i]]=true;
            for(int t=i;t<=j;t++){int x=p.q[t];auto r=p.r[x];
                if(moved[x]||moved[r.a]||moved[r.b])moved[x]=true,b[nb++]=x;else a[na++]=x;}
            if(!na)return false;
            memcpy(p.q+i,a,na*2);memcpy(p.q+i+na,b,nb*2);
        }else{
            moved[p.q[i]]=true;
            for(int t=i;t>=j;t--){int x=p.q[t];auto r=p.r[x];
                if(moved[x]){moved[r.a]=moved[r.b]=true;a[na++]=x;}else b[nb++]=x;}
            if(!nb)return false;
            for(int t=0;t<na;t++)p.q[j+t]=a[na-1-t];
            for(int t=0;t<nb;t++)p.q[j+na+t]=b[nb-1-t];
        }
        return true;
    }
    // Simulated annealing inside the register scheduler. Keep the best endpoint.
    int optimize(int iters,double t0,double t1,int goal=48,double warm=.05) {
        rebuildUsers(); Cost c=profile();Plan opt=p;
        if(c.peak<=goal)return c.peak;
        int n=p.n;
        double phi[MV];
        for(int i=0;i<MV;i++)phi[i]=max(0,i-goal)+warm*(i>=goal)+warm*.1*(i>=goal-1)+warm*.01*(i>=goal-2);
        auto eval=[&](){double s=0;for(int i=0;i<n;++i)s+=phi[need[i]];return s;};
        double e=eval(),be=e,temp=t0;
        int stamp[MV]={};Slot oldLast[MV],touched[MV],N[MV],B[MV];
        for(int k=1;k<=iters;++k){
            steps++;
            if((k&255)==0)temp=t0*pow(t1/t0,double(k)/iters);
            int i=rng(n),x=p.q[i],type=rng(32);
            if(type<3){
                Plan prev=p;
                if(type==0){
                    if(inc[x].size()<2)continue;
                    int t=inc[x][rng(inc[x].size())];if(!derives(t,x))continue;
                    Recipe r=recipe(t,x);if(r==p.r[x]||ix[r.a]>=i||ix[r.b]>=i||(!isS[r.a]&&ix[r.a]<0)||(!isS[r.b]&&ix[r.b]<0))continue;
                    p.r[x]=r;
                }else{int j=rng(n);if(i==j||!cascade(i,j))continue;}
                Cost nc=profile();double e2=eval();
                if(e2<=e||rng.u()<exp((e-e2)/temp)){
                    if(type==0)rebuildUsers();
                    e=e2;if(nc.peak<=goal)return nc.peak;
                    if(e<be){opt=p;be=e;}
                }else{p=prev;profile();}
                continue;
            }
            auto [a,b,o]=p.r[x];int lo=max(ix[a],ix[b])+1,hi=n-1;
            for(int y:users[x])hi=min(hi,ix[y]-1);
            if(lo>=hi)continue;
            int j=type<15?lo+rng(hi-lo+1):clamp(i+(rng(2)?-1:1)*(1+int(rng(12))),lo,hi);
            if(i==j)continue;
            int l=min(i,j),h=max(i,j);
            p.rot(i,j);int nt=0;
            // Last consumer positions inside [l,h] are the only ones that can change.
            for(int t=h;t>=l;--t){
                auto r=p.r[p.q[t]];
                for(int u:{r.a,r.b})if(last[u]<=h&&stamp[u]!=k){
                    stamp[u]=k;touched[nt]=u;oldLast[nt++]=last[u];last[u]=t;
                }
            }
            int m=before[l];double delta=0;
            for(int t=l;t<=h;++t){
                int y=p.q[t];auto r=p.r[y];B[t]=m;m-=(last[r.a]==t)+(r.a!=r.b&&last[r.b]==t);
                N[t]=m+1;delta+=phi[m+1]-phi[need[t]];m+=last[y]>=0;
            }
            if(delta<=0||rng.u()<exp(-delta/temp)){
                e+=delta;
                for(int t=l;t<=h;++t){ix[p.q[t]]=t;need[t]=N[t];before[t]=B[t];}
                if(e<be){opt=p;be=e;}
                if(e<1+warm*n&&*max_element(need,need+n)<=goal)return profile().peak;
            }else{
                p.rot(j,i);
                for(int t=0;t<nt;t++)last[touched[t]]=oldLast[t];
            }
        }
        p=opt;return profile().peak;
    }
};
