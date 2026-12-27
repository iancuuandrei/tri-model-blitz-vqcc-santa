#include "common.hpp"
int main(int argc,char**argv){
    auto all=load();ifstream bin("all.edges",ios::binary);
    ofstream decisions("decisions.txt"),stats("cover.csv"),starts("pool_start.csv"),pool("pool.csv");
    starts<<"id,program\n";pool<<"id,starting_values,targets,value_limit,registers\n";
    stats<<"id,pair,triple,chain,shifted_hub,division,pool_size,initial_pool_cost,objective\n";
    int count=0;uint64_t total=0;vector<Edge> edges;double t0=nowSec();
    for(auto &p:all){
        uint64_t n;bin.read((char*)&n,8);assert(bin&&n<50000000);
        edges.resize(n);bin.read((char*)edges.data(),n*sizeof(Edge));assert(bin);total+=n;
        Cover c(p);Rng rng(p.L^0x738b83);
        c.build(edges);c.solve(rng,10);
        sort(c.pool.begin(),c.pool.end());
        decisions<<p.id<<' '<<c.pool.size();
        for(auto x:c.pool)decisions<<' '<<x;
        decisions<<'\n';
        for(auto &r:c.routes)decisions<<r.kind<<' '<<r.a<<' '<<r.b<<' '<<r.c<<' '<<r.parent<<' '<<r.shift<<' '<<r.delta<<' '<<r.q<<'\n';
        Program best;
        if(!c.pool.empty()){
            Puzzle q=p;q.targets=c.pool;
            for(int i=0;i<3;i++){
                Builder b(q,rng.next());b.small(q.targets,i);
                Program pr=Schedule(q,b.order).compile(rng);
                if(!pr.empty()&&(best.empty()||pr.size()<best.size()))best=move(pr);
            }
            if(best.empty()||validateProg(q,best)<0)throw runtime_error(p.id);
            puzzle(pool,q);program(starts,p.id,best);
        }
        stats<<p.id<<','<<c.pairCount<<','<<c.tripleCount<<','<<c.chainCount<<','<<c.hubCount<<','<<c.divCount<<','<<c.pool.size()<<','<<best.size()<<','<<c.objective<<'\n';
        if(++count%50==0){
            stats.flush();decisions.flush();starts.flush();pool.flush();
            cerr<<count<<" recovered in "<<nowSec()-t0<<" s, "<<total<<" edges\n";
        }
        if(argc>1&&count>=atoi(argv[1]))break;
    }
}
