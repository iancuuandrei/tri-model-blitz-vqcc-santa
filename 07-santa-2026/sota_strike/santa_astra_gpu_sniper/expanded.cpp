// Cover the balanced version of (3,1), where the three-operation side
// combines two independent one-operation results, not a length-three chain.
#include "cuda_host.hpp"
int main(int argc,char** argv){
    int lo=stoi(argv[1]),hi=stoi(argv[2]);
    ifstream f(argc>=4?argv[3]:"cases.txt");
    auto tab=make_unique<Table>();
    cuda::Device gpu;
    auto& d=gpu.d;
    auto& drv=gpu.drv;
    vector<U> blocks(1<<15);
    for(int i=1;i<=hi;i++){
        Graph g;if(!g.read(f,i))return 1;
        if(i<lo)continue;
        int n=0,saved=g.incumbent;U tried=0,hits=0;double start=secs();
        for(;;){
            bool changed=false;
            for(auto& c:g.cones(6)){
                U t=g.nodes[c.r].v;
                tab->build(c.leaf,g.L);
                gpu.setup(*tab,c.leaf,t,g.L);
                // Reuse the triple kernel with the RIGHT branch shortened to one op.
                // Its exact table uses the same slot hash. Remap only the filter words.
                d.mask=TSIZE-1;d.blockMask=blocks.size()-1;d.deep=d.small;
                fill(blocks.begin(),blocks.end(),0);
                for(U v:tab->val){
                    U h=hash64(v);
                    blocks[(h>>32)&d.blockMask]|=(1ULL<<(h&63))|(1ULL<<((h>>9)&63))|(1ULL<<((h>>18)&63));
                }
                drv.put(d.blocks,blocks.data(),sizeof(U)*blocks.size());
                for(I offset=0;offset<d.np;offset+=256){
                    I end=min(d.np,offset+256);
                    drv.launch("triple",d.np*(end-offset),d,offset,end);
                }
                n++;tried+=U(d.np)*(d.np+1)/2;
                I count[2];drv.get(count,d.count,sizeof count);
                if(count[0]>d.cap||count[1])throw runtime_error("candidate overflow");
                hits+=count[0];if(!count[0])continue;
                vector<cuda::Hit> result(count[0]);drv.get(result.data(),d.hits,sizeof(cuda::Hit)*count[0]);
                sort(result.begin(),result.end());
                for(auto [a,b,x,y,z,w,kind]:result){
                    if(!tab->find(a)||!tab->find(b)||!tab->find(z))throw runtime_error("triple verification");
                    Path p={*tab->find(a),*tab->find(b),*tab->find(z),derive(y,a,b),derive(t,y,z)};
                    if(schedule::accept(g,p,"cuda_balanced31",600)){changed=true;break;}
                }
                if(changed)break;
            }
            if(!changed)break;
        }
        cout<<"GPU "<<i<<" "<<g.id<<" "<<n<<" "<<tried<<" "<<hits<<" "<<saved-g.incumbent<<" "<<secs()-start<<endl;
    }
}
