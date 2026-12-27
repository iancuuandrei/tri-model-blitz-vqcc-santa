// Match one new paid helper across two otherwise independent cones.
// Work from the required outputs backwards, using an exact S1 index.
#define BRIDGE_LIB
#include "bridge.cpp"
struct Demand:Bridge{
    using Bridge::Bridge;
    struct Use {int root,evict;u64 other;int next;};
    struct Cell {u64 value;int first=-1;unsigned short a=0,b=0;bool many=false;};
    vector<Use> uses;
    vector<Cell> cells;
    vector<int> index;
    vector<unsigned char> bloom;
    int bits,mask;
    bool bad[MV];int cleanup[MV];
    ll pairsSeen=0,offers=0;
    int maxDepth=0;
    inline int lookup(u64 x)const{
        u64 h=hsh(x);
        unsigned b=h>>44;
        if(!(bloom[b>>3]&(1u<<(b&7))))return -1;
        int i=h>>(64-bits),j;
        while((j=index[i])!=-1){
            if(cells[j].value==x)return j;
            i=(i+1)&mask;
        }
        return -1;
    }
    void addPair(u64 x,int a,int b){
        if(!x||look(x)>=0)return;
        u64 h=hsh(x);unsigned z=h>>44;
        bloom[z>>3]|=1u<<(z&7);
        int i=h>>(64-bits),j;
        while((j=index[i])!=-1){
            if(cells[j].value==x){cells[j].many=true;return;}
            i=(i+1)&mask;
        }
        index[i]=cells.size();cells.push_back({x,-1,(unsigned short)a,(unsigned short)b,false});
    }
    void initIndex(){
        int n=nal;
        bits=11;while((1<<bits)<n*n*6)++bits;
        mask=(1<<bits)-1;
        bloom.assign(1<<17,0);index.assign(1<<bits,-1);cells.reserve(n*n*2);
        for(int i=0;i<n;++i)for(int j=0;j<=i;++j){
            int a=al[i],b=al[j];
            invs(av[i],av[j],[&](u64 x){addPair(x,a,b);});
        }
    }
    inline bool valid(int i)const{
        if(i<0)return false;auto &c=cells[i];
        return c.many||(!bad[c.a]&&!bad[c.b]);
    }
    void joint(int u,int v,u64 w,u64 y,u64 z){
        if(best<p.n||u==v)return;
        ++pairsSeen;
        Plan old=p;int base=nal;
        for(u64 x:{w,y,z})if(x&&look(x)<0){
            enumerate(x);
            if(nTri+nrel>=MT-6)break;
            addLight(x);
        }
        if(warm(old,u,v,nal-base)&&p.n<old.n)improve();
        p=old;
        while(nal>base)delLight(al[nal-1]);
    }
    void offer(int i,int root,int u,u64 y){
        if(i<0)return;
        auto& cell=cells[i];auto w=cell.value;
        if(w==y)return;
        for(int j=cell.first;j>=0;j=uses[j].next){
            auto& z=uses[j];
            if(z.root==root&&z.evict==u&&z.other==y)return;
            if(z.root==root||z.evict==u||z.evict==root||z.root==u)continue;
            if(z.other||y)joint(z.evict,u,w,y,z.other);
        }
        ++offers;
        uses.push_back({root,u,y,cell.first});cell.first=uses.size()-1;
    }
    // A chain with two private nodes: remove its first two nodes and
    // forbid any operand whose current proof depends on the output.
    void expand(Root h){
        auto [x,v,k]=h;u64 X=val[x];
        memset(bad,0,sizeof bad);
        bad[x]=true;
        for(int j=0;j<p.n;++j){
            int n=p.q[j];auto r=p.r[n];
            if(bad[r.a]||bad[r.b])bad[n]=true;
        }
        bad[v]=true;
        auto r=p.r[x];int sib=r.a==v?r.b:r.a;
        if(sib!=v&&removable(sib)&&degree[sib]==1)bad[sib]=true;
        else{
            auto b=p.r[v];
            if(removable(b.a)&&degree[b.a]==1)bad[b.a]=true;
            else if(removable(b.b)&&degree[b.b]==1)bad[b.b]=true;
        }
        int sz=cells.size();
        // X = w op y with both w and y available in one instruction
        for(int i=0;i<sz;++i)if(valid(i)){
            u64 w=cells[i].value;
            invs(X,w,[&](u64 y){
                if(y<=w)return;
                int j=lookup(y);if(!valid(j))return;
                offer(i,x,v,y);offer(j,x,v,w);
            });
        }
        // X = (w op a) op b
        if(maxDepth<2)return;
        for(int i=0;i<nal;++i)if(!bad[al[i]]){
            invs(X,av[i],[&](u64 y){
                if(y==X||look(y)>=0)return;
                for(int j=0;j<nal;++j)if(!bad[al[j]]){
                    invs(y,av[j],[&](u64 w){
                        int l=lookup(w);if(valid(l))offer(l,x,v,y);
                    });
                }
            });
        }
    }
    void runDemand(int depth){
        maxDepth=depth;
        double t0=now();
        findRoots();bankOffers();initIndex();
        for(auto b:bank)offer(lookup(b.w),-1,b.u,0);
        for(auto r:roots)expand(r);
        cerr<<P.id<<" "<<P.prog.size()<<" "<<best<<" bank "<<bank.size()<<" roots "<<roots.size()<<" offers "<<offers
            <<" pairs "<<pairsSeen<<" rawhits "<<rawHits<<" time "<<fixed<<setprecision(3)<<now()-t0<<endl;
    }
};
#ifndef DEMAND_LIB
int main(int argc,char**argv){
    if(argc<5)return 2;
    CPU_CLOCK=true;Puzzle p;int idx=-1;
    while(readPuzzle(cin,p)){
        ++idx;if(idx<stoi(argv[2])||idx>=stoi(argv[3]))continue;
        rng.s=hsh(43911)^hash<string>{}(p.id);
        auto h=make_unique<Demand>(p);h->prefix=argv[1];h->trace=true;
        if(!h->init(p.prog))throw runtime_error("init");
        h->runDemand(stoi(argv[4]));
    }
}
#endif