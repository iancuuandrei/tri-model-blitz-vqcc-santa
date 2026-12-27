// Schedule the value graph in a smaller register file by walking legal topological orders.
#include "dag.hpp"
struct Order {
    int m,n;
    vector<int> seq,pos;
    vector<vector<int>> next;
    Graph g;
    mt19937 gen;
    int ref[512],pressure[512];
    int over;
    Order(Graph graph):m(graph.nodes.size()),n(graph.nstart),seq(m),pos(m),next(m),g(move(graph)),gen(1234567){
        iota(seq.begin(),seq.end(),0);
        for(int i=n;i<m;i++){
            next[g.nodes[i].a].push_back(i);next[g.nodes[i].b].push_back(i);
        }
    }
    void reset(){for(int i=0;i<m;i++)pos[seq[i]]=i;}
    int score(int weight){
        int live=0,cost=0;over=0;
        fill_n(ref,m,0);
        for(int i=m-1;i>=n;i--){
            int k=seq[i];auto& d=g.nodes[k];
            int need=live+!ref[k];pressure[i]=need;
            int extra=max(0,need-g.regs);
            cost+=weight*extra*extra+max(0,need-g.regs+3);
            over+=extra;
            live+=!ref[d.a]++;live+=!ref[d.b]++;live-=!!ref[k];
        }
        return cost;
    }
    void shift(int i,int j){
        int k=seq[i],s=j>i?1:-1;
        for(;i!=j;i+=s){
            seq[i]=seq[i+s];pos[seq[i]]=i;
        }
        seq[j]=k;pos[k]=j;
    }
    bool search(int attempts){
        auto best=seq;int bestover=100000;
        for(int round=0;round<attempts;round++){
            if(round%3)iota(seq.begin(),seq.end(),0);else seq=best;
            reset();
            int weight=round%3==0?100:round%3==1?35:10;
            int cost=score(weight);
            int steps=400000;
            double temp=weight*(0.2+0.12*(round%5)),decay=pow(.004,1.0/steps);
            for(int t=0;t<steps;t++,temp*=decay){
                int i=n+gen()%(m-n);
                int k=seq[i];auto& d=g.nodes[k];
                int lo=max({n,pos[d.a]+1,pos[d.b]+1}),hi=m-1;
                for(int u:next[k])hi=min(hi,pos[u]-1);
                int radius=1u<<(gen()%8);
                lo=max(lo,i-radius);hi=min(hi,i+radius);
                if(lo>=hi)continue;
                int j=lo+gen()%(hi-lo);if(j>=i)j++;
                shift(i,j);
                int s=score(weight);
                if(over<bestover){
                    best=seq;bestover=over;
                    cout<<"PACK "<<g.id<<" round="<<round<<" move="<<t<<" overflow="<<over<<endl;
                    if(!over){
                        Program p;if(!g.emit(vector<int>(seq.begin()+n,seq.end()),p))throw runtime_error("emit");
                        g.save(p,"reg_order");return true;
                    }
                }
                if(s<=cost||double(gen())/4294967296.<exp(double(cost-s)/temp))cost=s;
                else shift(j,i);
            }
        }
        return false;
    }
};
int main(int argc,char** argv){
    int first=stoi(argv[1]),last=stoi(argv[2]);
    ifstream f(argc>=4?argv[3]:"cases.txt");
    for(int i=1;i<=last;i++){
        Graph g;if(!g.read(f,i))return 1;
        if(i<first)continue;
        if(auto h=g.patch({})){
            Order o(move(*h));o.search(24);
        }
    }
}
