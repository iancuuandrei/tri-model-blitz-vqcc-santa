#include "pack.hpp"
struct Walk:Solver {
    using Solver::Solver;
    void survey(int verbose){
        int swaps=0,live=0,win=0,del=0;
        auto initial=profile();
        for(int i=0;i<p.n;++i){int u=p.q[i]; if(removable(u)&&!crit[u]&&tryRemove(u)){
            ++del;if(verbose)cerr<<"drop "<<i<<" "<<val[u]<<endl;
        }}
        for(auto w:pt.cand){
            if(look(w)>=0||w>L)continue;
            enumerate(w);
            if(nrel<2||rel[0].k>=4)continue;
            int s=addLight(w);sup[s]=sole(s);
            vector<int> rem;
            for(int i=0;i<p.n;++i){
                int u=p.q[i];if(!removable(u)||crit[u]||!tryRemove(u))continue;
                rem.push_back(u);swaps++;
                if(verbose)cerr<<"swap "<<i<<" "<<val[u]<<" -> "<<w<<"  ("<<ns.size()<<") "<<"use ";
                bool spans=false;
                for(int t:inc[s])for(int j:{(int)ta[t],(int)tb[t],(int)tc[t]})if(j!=s&&verbose)cerr<<ix[j]<<" ";
                if(verbose)cerr<<endl;
            }
            if(!rem.empty())live++;
            if(rem.size()>=2)for(int u:rem)for(int v:rem)if(u<v){
                lost[v]=gone[v]=true;
                if(tryRemove(u)&&closureOK(u)){++win;}
                lost[v]=gone[v]=false;
            }
            delLight(s);
        }
        cout<<P.id<<" n "<<p.n<<" peak "<<initial.peak<<" wall "<<initial.wall<<" cand "<<pt.cand.size()<<" tri "<<nTri<<" del "<<del<<" swaps "<<swaps<<" distinct "<<live<<" check "<<win<<endl;
    }
};
int main(int argc,char**argv){
    Puzzle p;
    while(readPuzzle(cin,p)){
        auto h=make_unique<Walk>(p);
        if(!h->init(p.prog))return 2;
        h->survey(argc>1);
    }
}