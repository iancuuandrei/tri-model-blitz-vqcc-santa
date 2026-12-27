// Reassociate equal-cost two and three step formulas before scheduling shorter graphs.
#include "dictionary.hpp"
#include "beam.hpp"
struct Variant {
    Graph g;
    int score=0,dist=0;
    U sig=0;
    explicit Variant(Graph&& h):g(move(h)){
        vector<int> rem=g.uses;
        int live=0;
        for(int i=0;i<g.nstart;i++)live+=!!rem[i];
        for(int i=g.nstart;i<int(g.nodes.size());i++){
            auto [z,a,b,op,t]=g.nodes[i];
            sig^=hash64(z+rotl(g.nodes[a].v,13)+rotl(g.nodes[b].v,29));
            live-=!--rem[a];if(b!=a)live-=!--rem[b];
            score+=10000*max(0,live+1-g.regs)+max(0,live+4-g.regs);
            live+=!!rem[i];
        }
    }
};
struct Explore {
    unique_ptr<Table> tab=make_unique<Table>();
    unordered_set<U> seen;
    vector<Variant> pool;
    mt19937 gen{20261225};
    int tests=0;
    bool observe(const Graph& g,Path p,int depth){
        auto h=g.patch(p);if(!h)return false;
        Variant r(move(*h));if(!seen.insert(r.sig).second)return false;
        tests++;
        Program prog;
        schedule::Beam beam(r.g);
        int n=r.g.nodes.size()-r.g.nstart;
        int a=beam.solve<true>(12,16,0,prog),b=0;
        if(a<n)b=beam.solve<false>(12,16,0,prog);
        if(max(a,b)==n){
            r.g.save(prog,"deduplicate_reassociate");return true;
        }
        r.dist=n-a-b;
        r.score+=r.dist*1300+depth*18+int(gen()%200);
        pool.emplace_back(move(r));
        return false;
    }
    bool expand(const Graph& g,int depth){
        for(auto& c:g.cones(2)){
            if(c.cut.size()>3)continue;
            U t=g.nodes[c.r].v;
            tab->build(c.leaf,g.L);
            Rows r,ps;r.prepare(c.leaf,g.L);
            vector<Path> options;
            if(c.cut.size()==2){
                scan(*tab,t,r,g.L,[&](U a,Recipe p){
                    if(!g.ix.contains(p.z))options.push_back({p,derive(t,p.z,a)});
                });
            }else{
                ps.prepare(tab->val,g.L);
                scan(*tab,t,ps,g.L,[&](U a,Recipe p){
                    if(p.z<=a&&(!g.ix.contains(p.z)||!g.ix.contains(a)))
                        options.push_back({*tab->find(a),p,derive(t,p.z,a)});
                });
                for(U a:c.leaf)ops(t,a,g.L,[&](U y){
                    if(t==y)return;
                    scan(*tab,y,r,g.L,[&](U b,Recipe p){
                        if(!g.ix.contains(y)||!g.ix.contains(p.z))
                            options.push_back({p,derive(y,p.z,b),derive(t,y,a)});
                    });
                });
            }
            for(auto& path:options)if(observe(g,path,depth))return true;
        }
        return false;
    }
    void run(Graph original){
        Variant current(move(original));seen.insert(current.sig);
        for(int step=0;step<40;step++){
            if(expand(current.g,step))return;
            if(pool.empty())return;
            sort(pool.begin(),pool.end(),[](auto& a,auto& b){return a.score<b.score;});
            if(pool.size()>50)pool.erase(pool.begin()+50,pool.end());
            cout<<"ROUND "<<current.g.id<<" "<<step<<" tested="<<tests<<" best="<<pool[0].score<<" gap="<<pool[0].dist<<endl;
            int k=step%4?0:gen()%min<int>(pool.size(),6);
            current=move(pool[k]);pool.erase(pool.begin()+k);
            schedule::Beam b(current.g);
            if(b.search(256,64,100,"reassociate_beam"))return;
        }
    }
};
int main(int argc,char** argv){
    int lo=stoi(argv[1]),hi=stoi(argv[2]);
    ifstream f(argc>=4?argv[3]:"cases.txt");
    for(int i=1;i<=hi;i++){
        Graph g;if(!g.read(f,i))return 1;
        if(i<lo)continue;
        if(auto h=g.patch({})){
            Explore e;e.run(move(*h));
        }
    }
}
