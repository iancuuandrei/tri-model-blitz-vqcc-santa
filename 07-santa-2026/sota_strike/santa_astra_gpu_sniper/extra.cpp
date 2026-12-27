#include "cuda_host.hpp"
#include "beam.hpp"
int main(int argc,char** argv){
    int lo=stoi(argv[1]),hi=stoi(argv[2]);
    ifstream f(argc>3?argv[3]:"cases.txt");
    vector<pair<Graph,string>> todo;
    map<pair<int,int>,int> need;
    for(string file:{"gpu.log","deep.log"}){
        ifstream log(file);
        for(string line;getline(log,line);){
            string tag,id;int rank,root;
            istringstream in(line);
            if(in>>tag>>rank>>id>>root && tag=="MATCH"){
                need[{rank,root}]=file=="deep.log"?6:5;
            }
        }
    }
    unique_ptr<cuda::Device> dev;
    auto tab=make_unique<Table>();
    for(int i=1;i<=hi;i++){
        Graph g;if(!g.read(f,i))return 1;
        if(i<lo)continue;
        if(auto h=g.patch({}))todo.emplace_back(move(*h),"deduplicate_beam");
        for(auto& c:g.cones(5)){
            if(!need.count({i,c.r}))continue;
            if(!dev)dev=make_unique<cuda::Device>();
            U t=g.nodes[c.r].v;
            tab->build(c.leaf,g.L);dev->setup(*tab,c.leaf,t,g.L);
            auto hits=dev->run(min(need.at({i,c.r}),int(c.cut.size())-1));
            sort(hits.begin(),hits.end());
            set<vector<U>> seen;
            for(auto& h:hits){
                auto path=cuda::restore(h,*tab,c.leaf,t,g.L);
                auto cand=g.patch(path);
                if(!cand)continue;
                vector<U> sig;
                for(auto& v:cand->nodes)sig.push_back(v.v);
                if(!seen.insert(sig).second)continue;
                cout<<"UNPACKED "<<i<<" "<<g.id<<" "<<h.kind<<" "<<cand->nodes.size()-g.nstart;
                for(auto e:path)cout<<" "<<e.z<<"="<<e.x<<e.op<<e.y;
                cout<<endl;
                todo.emplace_back(move(*cand),"cuda_"+string(h.kind<10?"H":"split")+to_string(h.kind)+"_beam");
            }
        }
    }
    dev.reset();
    set<string> won;
    for(auto [width,bias,noise]:vector<array<int,3>>{{128,24,0},{512,420,32},{768,0,160},{2048,80,40},{2048,700,400},{4096,1800,1200},{8192,0,0}}){
        for(auto& [g,label]:todo){
            if(won.contains(g.id))continue;
            schedule::Beam b(g);
            if(b.search(width,bias,noise,label))won.insert(g.id);
        }
    }
}
