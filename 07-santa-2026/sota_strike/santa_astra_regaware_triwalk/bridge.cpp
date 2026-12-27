// Simultaneous rewrite of two cones, including an inverse edge between them.
#define REG_LIB
#include "reg_triwalk.cpp"
struct Bridge:RegWalk{
    using RegWalk::RegWalk;
    struct Offer{u64 w;int u;};
    struct Root{int x,v,k;};
    vector<Offer> bank;
    vector<Root> roots;
    long long attempts=0,rawHits=0;
    int maxMode=0;
    // A fixed bank helper w can be neutral in its own cone and save an
    // extra step elsewhere, only when we change the other cone as well.
    void bankOffers(){
        Plan orig=p;
        for(u64 w:pt.cand){
            if(w<=1||w>L||look(w)>=0)continue;
            enumerate(w);if(nrel<2||rel[0].k>=4)continue;
            int s=addLight(w);
            // Dependency inversions can cross non-removable nodes, e.g.
            // X used to produce 2X, now X is recovered from 2X by division.
            bool marked[MV]={};
            vector<int> queue,opt;
            auto follow=[&](int x){
                if(x!=s&&!fre(x)&&!marked[x]){
                    queue.push_back(x);marked[x]=true;
                }
            };
            for(int t:inc[s])for(int x:{ta[t],tb[t],tc[t]})if(derives(t,x))follow(x);
            for(size_t j=0;j<queue.size();++j){
                int x=queue[j];auto r=p.r[x];
                for(int u:{r.a,r.b}){
                    if(removable(u)&&!crit[u]&&find(opt.begin(),opt.end(),u)==opt.end())opt.push_back(u);
                    if(!fre(u)&&deg[u]>=2)follow(u);
                }
            }
            for(int u:opt){
                if(warm(orig,u,-1,1)&&p.n<=orig.n){
                    bank.push_back({w,u});if(p.n<orig.n)improve();
                }
                p=orig;
            }
            delLight(s);
        }
    }
    void improve(){
        if(p.n>=best)return;
        ++rawHits;
        auto c=profile();
        if(c.peak>48&&(c.over<=minOver||rawHits<4)){
            optimize(22000,1.0,.03,48,.025);
            c=repair(4,11000);
        }
        if(!check())throw runtime_error("invalid raw bridge");
        record(c);
    }
    void findRoots(){
        update();
        for(int i=p.n-1;i>=0;--i){
            int x=p.q[i];auto r=p.r[x];int v=-1;
            for(int a:{r.a,r.b})if(removable(a)&&degree[a]==1){v=a;break;}
            if(v<0)continue;
            int rem[MV];memcpy(rem,degree,sizeof degree);
            int q[MV]={x};int n=1;
            for(int k=0;k<n;++k){
                auto d=p.r[q[k]];
                if(removable(d.a)&&!--rem[d.a])q[n++]=d.a;
                if(d.b!=d.a&&removable(d.b)&&!--rem[d.b])q[n++]=d.b;
            }
            if(n>=3)roots.push_back({x,v,n-1});
        }
    }
    bool present(u64 x)const{return look(x)>=0;}
    bool possible(u64 x)const{return pt.cnt[pt.find(x)]>0;}
    bool ok=0;
    void tryHit(int u,int v,u64 w,u64 y,u64 z=0){
        if(y==w||present(y)||u==v||z==w||z==y||(z&&present(z)))return;
        ++attempts;
        Plan old=p;int base=nal;
        for(u64 a:{w,y,z})if(a){
            enumerate(a);if(nTri+nrel>=MT-6)break;addLight(a);
        }
        int add=nal-base;
        int v2=-1;
        for(int a:{p.r[v].a,p.r[v].b})if(removable(a)&&degree[a]==1){v2=a;break;}
        if(add==2+!!z&&warm(old,u,v,add,v2)&&p.n<old.n)improve();
        p=old;
        while(nal>base)delLight(al[nal-1]);
    }
    // With w supplied for free, replace at least two private values of X
    // by one y, or three by y and z. Operand order includes exact division.
    void join(Offer b,Root h){
        const auto [w,u]=b;const auto [x,v,k]=h;
        if(u==v||x==u)return;
        u64 X=val[x];bool deep=(maxMode>=1&&k>=3);
        auto newVal=[&](u64 y){return y!=w&&y!=X&&!present(y);};
        invs(X,w,[&](u64 y){
            if(!newVal(y))return;
            if(possible(y))tryHit(u,v,w,y);
            if(deep)for(int j=0;j<nal;++j){
                if(al[j]==v||al[j]==u||al[j]==x)continue;
                invs(y,av[j],[&](u64 z){if(possible(z))tryHit(u,v,w,y,z);});
            }
        });
        for(int i=0;i<nal;++i){
            int a=al[i];if(a==x||a==u||a==v)continue;
            invs(X,av[i],[&](u64 y){
                if(!newVal(y))return;
                invs(y,w,[&](u64 z){
                    if(present(z))tryHit(u,v,w,y);
                    else if(deep&&possible(z))tryHit(u,v,w,y,z);
                });
            });
            if(deep)invs(w,av[i],[&](u64 y){
                if(!newVal(y))return;
                invs(X,y,[&](u64 z){if(possible(z))tryHit(u,v,w,y,z);});
            });
        }
    }
    void search(){
        double t0=now();
        findRoots();bankOffers();
        int n3=0,n4=0;
        for(auto r:roots){
            n3+=r.k>=3;n4+=r.k>=4;
            for(auto b:bank)join(b,r);
        }
        cerr<<P.id<<" "<<P.prog.size()<<" "<<best<<" bank "<<bank.size()<<" roots "<<roots.size()<<" n3 "<<n3<<" n4 "<<n4<<" attempts "<<attempts<<" rawhits "<<rawHits<<" time "<<fixed<<setprecision(3)<<now()-t0<<endl;
    }
};
#ifndef BRIDGE_LIB
int main(int argc,char**argv){
    if(argc<5)return 2;
    CPU_CLOCK=true;Puzzle p;int idx=-1;
    while(readPuzzle(cin,p)){
        ++idx;if(idx<stoi(argv[2])||idx>=stoi(argv[3]))continue;
        rng.s=hsh(47322)^hash<string>{}(p.id);
        auto h=make_unique<Bridge>(p);h->prefix=argv[1];h->maxMode=stoi(argv[4]);h->trace=true;
        if(!h->init(p.prog))throw runtime_error("init");
        h->search();
    }
}
#endif