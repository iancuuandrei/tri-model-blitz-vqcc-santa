#define BRIDGE_LIB
#include "bridge.cpp"
struct Forks:Bridge{
    using Bridge::Bridge;
    using Mask=bitset<MV>;
    Mask reach[MV]; // bit u is set exactly when a proof avoiding u exists
    struct Option{u64 val; Mask revived;};
    vector<Option> choices[MV];
    ll forkTests=0,neutralTests=0,improvedPairs=0;
    int missing=0,revivable=0;
    vector<Mask> changed;
    void allRemovals(){
        for(int i=0;i<nal;++i){
            int x=al[i];reach[x].reset();
            if(fre(x)){reach[x].set();reach[x].reset(x);}
        }
        bool more=true;
        while(more){
            more=false;
            for(int i=0;i<p.n;++i){
                int x=p.q[i];if(fre(x))continue;
                auto m=reach[x];
                for(int t:inc[x])if(derives(t,x)){
                    auto r=recipe(t,x);m|=reach[r.a]&reach[r.b];
                }
                m.reset(x);
                if(m!=reach[x]){reach[x]=m;more=true;}
            }
        }
        rebuildUsers();update();
    }
    void options(){
        Plan orig=p;
        for(u64 w:pt.cand){
            if(w<=1||w>L||look(w)>=0)continue;
            enumerate(w);if(nrel<2||rel[0].k>=4)continue;
            int s=addLight(w);Mask ready;
            for(int t:inc[s])if(derives(t,s)){
                auto r=recipe(t,s);ready|=reach[r.a]&reach[r.b];
            }
            vector<int> opt;
            for(int t:inc[s])for(int x:{ta[t],tb[t],tc[t]}){
                if(x==s||fre(x)||!derives(t,x))continue;
                auto d=recipe(t,x);int other=d.a==s?d.b:d.a;
                auto possible=ready&~reach[x];
                if(other!=s)possible&=reach[other];
                possible.reset(x);
                for(size_t u=possible._Find_first();u<MV;u=possible._Find_next(u)){
                    if(!alive[u]||u==(size_t)s||!removable(u))continue;
                    if(!crit[u]&&find(opt.begin(),opt.end(),(int)u)==opt.end())opt.push_back(u);
                    if(degree[u]<=1||degree[u]>6)continue;
                    auto &v=choices[u];
                    if(v.empty()||v.back().val!=w)v.push_back({w,{}});
                    v.back().revived.set(x);
                }
            }
            for(int u:opt){
                if(warm(orig,u,-1,1)&&p.n<=orig.n){
                    int deg2[MV]={};
                    for(int i=0;i<p.n;++i){auto r=p.r[p.q[i]];++deg2[r.a];if(r.b!=r.a)++deg2[r.b];}
                    Mask dif;
                    for(int j=0;j<orig.n;++j){
                        int a=orig.q[j];if(a!=u&&removable(a)&&deg2[a]<degree[a])dif.set(a);
                    }
                    bank.push_back({w,u});changed.push_back(dif);
                    if(p.n<orig.n)improve();
                }
                p=orig;
            }
            delLight(s);
        }
    }
    void evaluate(int u,int v,u64 a,u64 b){
        if(a==b||best<p.n)return;
        Plan old=p;int base=nal;
        for(u64 w:{a,b}){enumerate(w);addLight(w);}
        if(warm(old,u,v,2)&&p.n<old.n){
            ++improvedPairs;
            improve();
        }
        p=old;while(nal>base)delLight(al[nal-1]);
    }
    void searchForks(int mode){
        double t0=now();
        allRemovals();options();
        for(int i=0;i<p.n;++i){
            int u=p.q[i];if(choices[u].empty())continue;
            Mask need,can;
            for(int y:users[u])if(!reach[y][u])need.set(y);
            if(need.none())continue;
            ++missing;
            for(auto& c:choices[u])can|=c.revived;
            if((can&need)!=need)continue;
            ++revivable;
            auto& a=choices[u];int n=a.size();
            int spare=0;auto du=p.r[u];
            for(int x:{du.a,du.b})spare+=removable(x)&&degree[x]==1;
            for(int y:users[u]){
                auto r=p.r[y];int b=r.a==u?r.b:r.a;
                spare+=b!=u&&removable(b)&&degree[b]==1;
            }
            if(!spare&&mode<2)continue;
            for(int j=0;j<n;++j)for(int k=0;k<j;++k){
                if(((a[j].revived|a[k].revived)&need)!=need)continue;
                if((a[j].revived&need).none()||(a[k].revived&need).none())continue;
                if((a[j].revived&need)==need&&(a[k].revived&need)==need&&mode<2)continue;
                ++forkTests;evaluate(u,-1,a[j].val,a[k].val);
            }
        }
        for(int j=0;j<(int)bank.size();++j)for(int k=0;k<j;++k){
            auto a=bank[j],b=bank[k];if(a.u==b.u||a.w==b.w)continue;
            if(mode<1&&(changed[j]&changed[k]).none())continue;
            ++neutralTests;evaluate(a.u,b.u,a.w,b.w);
        }
        if(mode>0){
            for(auto b:bank)for(auto r:roots){
                auto d=p.r[r.x];
                if(r.x==b.u||r.v==b.u)continue;
                u64 w=b.w;
                invs(val[r.x],w,[&](u64 y){if(possible(y))tryHit(b.u,r.v,w,y);});
                for(int i=0;i<nal;++i){
                    int a=al[i];if(a==b.u||a==r.x||a==r.v)continue;
                    invs(val[r.x],av[i],[&](u64 y){
                        if(y==w||present(y))return;
                        invs(y,w,[&](u64 z){if(present(z))tryHit(b.u,r.v,w,y);});
                    });
                }
            }
        }
        cout<<P.id<<" "<<P.prog.size()<<" "<<best<<" bank "<<bank.size()<<" cuts "<<missing<<" revivable "<<revivable
            <<" forks "<<forkTests<<" neutral "<<neutralTests<<" rawhits "<<rawHits<<" time "<<fixed<<setprecision(3)<<now()-t0<<endl;
    }
};
int main(int argc,char**argv){
    if(argc<5)return 2;
    CPU_CLOCK=true;Puzzle p;int idx=-1;
    while(readPuzzle(cin,p)){
        ++idx;if(idx<stoi(argv[2])||idx>=stoi(argv[3]))continue;
        rng.s=hsh(48132)^hash<string>{}(p.id);
        auto h=make_unique<Forks>(p);h->prefix=argv[1];h->trace=true;
        if(!h->init(p.prog))throw runtime_error("init");
        h->findRoots();h->searchForks(stoi(argv[4]));
    }
}