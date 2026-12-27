#pragma once
#include "pack.hpp"
// Source side = executed ideal. Charge 1 to an executed producer if ANY of
// its users is still on the sink side. Reverse infinite edges enforce precedence.
struct MinCut {
    struct Edge { int to, rev, cap; };
    vector<vector<Edge>> g;
    vector<int> level,ptr;
    static constexpr int INF=100000;
    MinCut(int n):g(n),level(n),ptr(n){}
    void add(int u,int v,int c){
        int i=g[u].size(),j=g[v].size();
        g[u].push_back({v,j,c});g[v].push_back({u,i,0});
    }
    bool bfs(int s,int t){
        fill(level.begin(),level.end(),-1);
        vector<int> q{s};level[s]=0;
        for(size_t i=0;i<q.size();++i)for(auto e:g[q[i]])if(e.cap&&level[e.to]==-1){
            level[e.to]=level[q[i]]+1;q.push_back(e.to);
        }
        return level[t]>=0;
    }
    int dfs(int x,int t,int f){
        if(x==t)return f;
        for(int &j=ptr[x];j<(int)g[x].size();++j){
            auto &e=g[x][j];if(!e.cap||level[e.to]!=level[x]+1)continue;
            int k=dfs(e.to,t,min(f,e.cap));if(k){
                e.cap-=k;g[e.to][e.rev].cap+=k;return k;
            }
        }
        return 0;
    }
    int flow(int s,int t){
        int total=0;
        while(bfs(s,t)){
            fill(ptr.begin(),ptr.end(),0);
            while(int x=dfs(s,t,INF))total+=x;
        }
        return total;
    }
};
struct CutSolver:Solver{
    using Solver::Solver;
    ll nFlow=0,nDP=0,dpStates=0;
    // Exact min cut under frozen prefix, suffix and optional pins. The order
    // inside either partition is stable and can be improved by a later sweep.
    int cut(int lo,int hi,int mid,int pin){
        rebuildUsers();profile();++nFlow;
        int s=2*MV,t=s+1;
        MinCut d(t+1);
        for(int i=0;i<nal;++i){
            int x=al[i];int g=x+MV;
            if(ix[x]<lo||(ix[x]<mid&&rng(100)<(u64)pin))d.add(s,x,d.INF);
            else if(ix[x]>=hi||(ix[x]>=mid&&rng(100)<(u64)pin))d.add(x,t,d.INF);
            if(!users[x].empty()){
                d.add(x,g,1);
                for(int y:users[x]){d.add(g,y,d.INF);d.add(y,x,d.INF);}
            }
        }
        int minLive=d.flow(s,t);
        stable_partition(p.q+lo,p.q+hi,[&](int x){return d.level[x]>=0;});
        return minLive;
    }
    // Exact dynamic programming over all topological prefix cuts in a window.
    // The register count after a prefix depends only on the prefix set. The
    // write must fit even when its result dies immediately. Deliberately allow
    // last-read overwrite. First minimize peak, then excess area, then #48+.
    struct DpNode { int peak,over,wall; short pick; };
    vector<DpNode> memo;
    unsigned deps[20],use[MV];int left,width,floorPeak=0;
    static bool lessD(DpNode a,DpNode b){return tie(a.peak,a.over,a.wall)<tie(b.peak,b.over,b.wall);}
    DpNode dfsDP(unsigned mask,int live){
        if(!mask)return {floorPeak,0,0,-1};
        DpNode &res=memo[mask];
        if(res.pick>=0)return res;
        ++dpStates;res.peak=MV;
        for(unsigned bits=mask;bits;bits&=bits-1){
            int j=__builtin_ctz(bits);if(mask&deps[j])continue;
            int x=p.q[left+j];auto [a,b,o]=p.r[x];unsigned next=mask^(1u<<j);
            unsigned future=next|(1u<<30);
            int afterKill=live-!(use[a]&future)-(a!=b&&!(use[b]&future));
            int demand=afterKill+1;
            auto tail=dfsDP(next,afterKill+bool(use[x]&future));
            DpNode tmp{max(tail.peak,demand),tail.over+max(0,demand-48),tail.wall+(demand>=48),(Slot)j};
            if(lessD(tmp,res))res=tmp;
        }
        return res;
    }
    DpNode window(int lo,int hi){
        ++nDP;profile();left=lo;width=hi-lo;
        if(width<1||width>20||lo<0||hi>p.n)throw runtime_error("bad window");
        memset(use,0,sizeof use);
        for(int i=lo;i<p.n;++i){
            int x=p.q[i];auto r=p.r[x];
            unsigned mask=i>=hi?1u<<30:1u<<(i-lo);
            use[r.a]|=mask;use[r.b]|=mask;
            if(i<hi){
                unsigned req=0;
                for(int a:{r.a,r.b})if(ix[a]>=lo)req|=1u<<(ix[a]-lo);
                deps[i-lo]=req;
            }
        }
        memo.assign(1u<<width,{0,0,0,-1});
        unsigned bits=(1u<<width)-1;
        floorPeak=0; floorPeak=dfsDP(bits,before[lo]).peak;
        memo.assign(1u<<width,{0,0,0,-1});
        DpNode ans=dfsDP(bits,before[lo]);
        Slot order[20];int n=0;
        while(bits){
            int pick=memo[bits].pick;
            if(pick<0)throw runtime_error("DAG cycle");
            order[n++]=p.q[lo+pick];bits^=1u<<pick;
        }
        memcpy(p.q+lo,order,n*sizeof(Slot));
        return ans;
    }
    // The physical assignment in emitSchedule reuses only slots with no
    // remaining reads (infinite Belady next use). No spill is hidden from cost.
    Cost repair(int passes,int effort){
        auto low=profile();Plan ans=p;
        for(int t=0;t<passes&&low.peak>48;++t){
            p=ans;profile();
            int h=-1,n=0;
            for(int i=0;i<p.n;++i)if(need[i]>=low.peak&&rng(++n)==0)h=i;
            if(t%3==0){
                int w=min(p.n,12+(int)rng(4)),l=clamp(h-w/2,0,p.n-w);
                window(l,l+w);
            }else{
                int w=12+rng(65);
                cut(max(0,h-w),min(p.n,h+w),h,10+rng(35));
            }
            optimize(effort,t%3?.55:1.75,.035,48,.025);
            auto c=profile();
            if(c.score()<low.score()||(c.score()==low.score()&&rng(2))){ans=p;low=c;}
        }
        p=ans;return profile();
    }
};
