// Equal-size substitutions on graphs with a redundant write. The objective here
// is to free a register without losing the one-instruction reduction.
#include "cuda_host.hpp"
struct Retry {
    Graph base;
    unordered_set<U> seen;
    vector<Path> changes;
    int count=0;
    explicit Retry(Graph graph):base(move(graph)){}
    bool test(const Path& p,int width){
        auto h=base.patch(p);
        if(!h)return false;
        U sig=0;
        for(auto d:h->nodes)if(d.a>=0)
            sig^=hash64(d.v+rotl(h->nodes[d.a].v,17)+rotl(h->nodes[d.b].v,27));
        if(!seen.insert(sig).second)return false;
        count++;
        schedule::Beam beam(*h);Program pg;
        int n=h->nodes.size()-h->nstart;
        int a=beam.solve<true>(width,24,0,pg);
        int b=a==n?0:beam.solve<false>(width,24,0,pg);
        if(max(a,b)==n){
            h->save(pg,"cuda_repack");return true;
        }
        if(a+b>=n-5){
            cout<<"CLOSE "<<h->id<<" "<<a<<" "<<b<<" "<<n<<endl;
            if(beam.search(1024,180,180,"cuda_repack_wide"))return true;
        }
        return false;
    }
    void run(cuda::Device& gpu,Table& tab){
        for(auto& c:base.cones(4)){
            U t=base.nodes[c.r].v;
            tab.build(c.leaf,base.L);gpu.setup(tab,c.leaf,t,base.L);
            auto hits=gpu.run(min(6,int(c.cut.size())));
            sort(hits.begin(),hits.end());
            for(auto& h:hits){
                auto p=cuda::restore(h,tab,c.leaf,t,base.L);
                int old=count;
                if(test(p,80))return;
                if(count>old)changes.push_back(move(p));
            }
            cout<<"REPACK "<<base.id<<" root="<<c.r<<" cut="<<c.cut.size()<<" matches="<<hits.size()<<" variants="<<changes.size()<<endl;
        }
        for(size_t a=0;a<changes.size()&&count<8000;a++)for(size_t b=0;b<a&&count<8000;b++){
            if(changes[a].back().z==changes[b].back().z)continue;
            Path p=changes[a];p.insert(p.end(),changes[b].begin(),changes[b].end());
            if(test(p,16))return;
        }
        cout<<"REPACK_DONE "<<base.id<<" tested="<<count<<endl;
    }
};
int main(int argc,char** argv){
    int lo=stoi(argv[1]),hi=stoi(argv[2]);
    ifstream f(argc>=4?argv[3]:"cases.txt");
    auto tab=make_unique<Table>();
    cuda::Device gpu;
    for(int i=1;i<=hi;i++){
        Graph g;if(!g.read(f,i))return 1;
        if(i<lo)continue;
        if(auto h=g.patch({})){
            Retry e(move(*h));e.run(gpu,*tab);
        }
    }
}
