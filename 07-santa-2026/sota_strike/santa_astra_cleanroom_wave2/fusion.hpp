// Fuse two expression DAGs over the same starts and targets. Only the original
// seed and live search snapshots supply expressions. A source-side vertex uses
// the new derivation. For old-only operands, dependencies point from operand to
// consumer. For new-only operands they point from consumer to operand. A cut
// therefore pays each necessary private value once, even with multiple users.
// Shared nodes terminate these implications. DFS rejects mixed cyclic recipes.
#pragma once
struct Flow {
    struct Arc {int y,cap,back;};
    vector<vector<Arc>> e;
    vector<int> level,ptr;
    int s,t;
    Flow(int n):e(n+2),level(n+2),ptr(n+2),s(n),t(n+1){}
    void add(int i,int j,int c){
        if(!c||i==j)return;
        int a=e[i].size(),b=e[j].size();
        e[i].push_back({j,c,b});e[j].push_back({i,0,a});
    }
    bool bfs(){
        fill(level.begin(),level.end(),-1);
        vector<int> q{s};level[s]=0;
        for(size_t h=0;h<q.size();h++){
            int i=q[h];
            for(auto a:e[i])if(a.cap&&level[a.y]<0){level[a.y]=level[i]+1;q.push_back(a.y);}
        }
        return level[t]>=0;
    }
    int push(int i,int f){
        if(i==t)return f;
        for(int&j=ptr[i];j<(int)e[i].size();j++){
            auto &a=e[i][j];if(!a.cap||level[a.y]!=level[i]+1)continue;
            int b=push(a.y,min(f,a.cap));if(!b)continue;
            a.cap-=b;e[a.y][a.back].cap+=b;return b;
        }
        return 0;
    }
    void cut(){
        while(bfs()){fill(ptr.begin(),ptr.end(),0);while(push(s,1<<28)){}}
    }
};
struct Crossover {
    struct R {int a=-1,b=-1; char op=0;};
    struct V {U v; R oldr,newr; bool target=false;};
    vector<V> a;
    unordered_map<U,int> ids;
    vector<int> diff;
    int n,m;
    const Graph& base;
    int id(U v){
        auto [it,ok]=ids.emplace(v,(int)a.size());
        if(ok)a.push_back(V{v,{},{},false});
        return it->second;
    }
    Crossover(const Graph& g,GC& q):n(g.nstart),m(g.nodes.size()),base(g){
        a.reserve(512);ids.reserve(512);
        for(auto d:g.nodes){
            int x=id(d.v);a[x].oldr={d.a,d.b,d.op};a[x].target=d.target;
        }
        if(!q.buildSupport())throw runtime_error("snapshot lost closure");
        for(int j=0;j<q.nal;j++){
            int k=q.que[j];if(q.isS[k])continue;
            int x=id(q.val[k]);
            if(k==q.one){a[x].newr={0,0,'/'};continue;}
            int t=q.sup[k],u=q.ta[t],v=q.tb[t],z=q.tc[t];
            if(u==k)u=z;else if(v==k)v=z;
            auto p=derive(q.val[k],q.val[u],q.val[v]);
            int l=ids.at(p.x),r=ids.at(p.y);
            a[x].newr={l,r,p.op};
        }
        for(int i=n;i<m;i++){
            R p=a[i].oldr,r=a[i].newr;
            if(!r.op)continue;
            if((p.a==r.a&&p.b==r.b)||(p.a==r.b&&p.b==r.a))a[i].newr=p;
            else diff.push_back(i);
        }
    }
    vector<char> choose(int penalty,int focus=-1,int block=-1){
        Flow f(a.size());
        constexpr int inf=1000000;
        for(int i=n;i<(int)a.size();i++){
            auto p=a[i].oldr,q=a[i].newr;
            if(!p.op)f.add(i,f.t,100+penalty/2);
            if(!q.op)f.add(f.s,i,100);
            if(p.op)for(int j:{p.a,p.b})if(j>=n&&!a[j].newr.op)f.add(j,i,inf);
            if(q.op)for(int j:{q.a,q.b})if(j>=n&&!a[j].oldr.op)f.add(i,j,inf);
        }
        for(int i:diff)f.add(i,f.t,penalty);
        if(focus>=0)f.add(f.s,focus,inf);
        if(block>=0)f.add(block,f.t,inf);
        f.cut();
        vector<char> out(a.size());
        for(int i=n;i<(int)a.size();i++)out[i]=f.level[i]>=0;
        return out;
    }
    // Compute the exact reachable subgraph. Preserve the seed order wherever
    // possible by taking newly required dependencies just before first use.
    optional<Graph> mix(const vector<char>& chosen,int limit,int& distance,U& code){
        vector<int> state(a.size());vector<int> needed;
        auto rec=[&](auto&& self,int x)->bool{
            if(x<n||state[x]==2)return true;
            if(state[x]==1)return false;
            state[x]=1;
            auto r=(x>=m||(chosen[x]&&a[x].newr.op))?a[x].newr:a[x].oldr;
            if(!r.op||!self(self,r.a)||!self(self,r.b))return false;
            needed.push_back(x);state[x]=2;return true;
        };
        for(int i=n;i<m;i++)if(a[i].target&&!rec(rec,i))return nullopt;
        if((int)needed.size()>=limit)return nullopt;
        code=0;distance=0;
        for(int x:needed){
            code^=mix64(a[x].v);
            if(x>=m)++distance;
        }
        Graph g;g.id=base.id;g.L=base.L;g.rank=base.rank;g.nstart=n;g.regs=base.regs;g.incumbent=needed.size();
        g.nodes.assign(base.nodes.begin(),base.nodes.begin()+n);
        vector<int> loc(a.size(),-1);iota(loc.begin(),loc.begin()+n,0);
        auto go=[&](auto&& self,int x)->int{
            if(loc[x]>=0)return loc[x];
            auto r=(x>=m||(chosen[x]&&a[x].newr.op))?a[x].newr:a[x].oldr;
            int u=self(self,r.a),v=self(self,r.b);
            loc[x]=g.nodes.size();g.nodes.push_back({a[x].v,u,v,r.op,a[x].target});
            return loc[x];
        };
        for(int j=n;j<m;j++)if(state[j]==2)go(go,j);
        if(g.nodes.size()!=n+needed.size())throw runtime_error("mix length");
        for(int j=0;j<(int)g.nodes.size();j++)g.ix.emplace(g.nodes[j].v,j);
        g.users();return g;
    }
};
